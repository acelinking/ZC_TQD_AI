#include "ml307_board.h"

#include "application.h"
#include "display.h"
#include "assets/lang_config.h"

#include <esp_log.h>
#include <esp_timer.h>
#include <esp_event.h>
#include <esp_netif.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <font_awesome.h>
#include <opus_encoder.h>

static const char *TAG = "Ml307Board";

Ml307Board::Ml307Board(gpio_num_t tx_pin, gpio_num_t rx_pin, gpio_num_t dtr_pin) : tx_pin_(tx_pin), rx_pin_(rx_pin), dtr_pin_(dtr_pin) {
}

std::string Ml307Board::GetBoardType() {
    return "ml307";
}

std::string Ml307Board::GetIccid() const {
    if (modem_ == nullptr) {
        return "";
    }
    ESP_LOGI(TAG, "Get4G---Iccid: %s", modem_->GetIccid().c_str());
    return modem_->GetIccid();
}

void Ml307Board::StartNetwork() {
    auto& application = Application::GetInstance();
    auto display = Board::GetInstance().GetDisplay();
    display->SetStatus(Lang::Strings::DETECTING_MODULE);

    // 先扫周边 AP（约 2~3 秒）并释放 Wi-Fi 栈，再探测 4G：两者并行会打坏 lwIP
    RunWifiScan();

    while (true) {
        modem_ = AtModem::Detect(tx_pin_, rx_pin_, dtr_pin_, 921600);
        if (modem_ != nullptr) {
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(1000));
    }

    modem_->OnNetworkStateChanged([&application](bool network_ready) {
        if (network_ready) {
            ESP_LOGI(TAG, "Network is ready");
        } else {
            ESP_LOGE(TAG, "Network is down");
            auto device_state = application.GetDeviceState();
            if (device_state == kDeviceStateListening || device_state == kDeviceStateSpeaking) {
                application.Schedule([&application]() {
                    application.SetDeviceState(kDeviceStateIdle);
                });
            }
        }
    });

    // Wait for network ready
    display->SetStatus(Lang::Strings::REGISTERING_NETWORK);
    while (true) {
        auto result = modem_->WaitForNetworkReady();
        if (result == NetworkStatus::ErrorInsertPin) {
            application.Alert(Lang::Strings::ERROR, Lang::Strings::PIN_ERROR, "triangle_exclamation", Lang::Sounds::OGG_ERR_PIN);
        } else if (result == NetworkStatus::ErrorRegistrationDenied) {
            application.Alert(Lang::Strings::ERROR, Lang::Strings::REG_ERROR, "triangle_exclamation", Lang::Sounds::OGG_ERR_REG);
        } else {
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(10000));
    }

    // Print the ML307 modem information
    std::string module_revision = modem_->GetModuleRevision();
    std::string imei = modem_->GetImei();
    std::string iccid = modem_->GetIccid();
    ESP_LOGI(TAG, "ML307 Revision: %s", module_revision.c_str());
    ESP_LOGI(TAG, "ML307 IMEI: %s", imei.c_str());
    ESP_LOGI(TAG, "ML307 ICCID: %s", iccid.c_str());
}

NetworkInterface* Ml307Board::GetNetwork() {
    return modem_.get();
}

const char* Ml307Board::GetNetworkStateIcon() {
    if (modem_ == nullptr || !modem_->network_ready()) {
        return FONT_AWESOME_SIGNAL_OFF;
    }
    int csq = modem_->GetCsq();
    if (csq == -1) {
        return FONT_AWESOME_SIGNAL_OFF;
    } else if (csq >= 0 && csq <= 14) {
        return FONT_AWESOME_SIGNAL_WEAK;
    } else if (csq >= 15 && csq <= 19) {
        return FONT_AWESOME_SIGNAL_FAIR;
    } else if (csq >= 20 && csq <= 24) {
        return FONT_AWESOME_SIGNAL_GOOD;
    } else if (csq >= 25 && csq <= 31) {
        return FONT_AWESOME_SIGNAL_STRONG;
    }

    ESP_LOGW(TAG, "Invalid CSQ: %d", csq);
    return FONT_AWESOME_SIGNAL_OFF;
}

std::string Ml307Board::GetBoardJson() {
    // Set the board type for OTA
    std::string board_json = std::string("{\"type\":\"" BOARD_TYPE "\",");
    board_json += "\"name\":\"" BOARD_NAME "\",";
    board_json += "\"revision\":\"" + modem_->GetModuleRevision() + "\",";
    board_json += "\"carrier\":\"" + modem_->GetCarrierName() + "\",";
    board_json += "\"csq\":\"" + std::to_string(modem_->GetCsq()) + "\",";
    board_json += "\"imei\":\"" + modem_->GetImei() + "\",";
    board_json += "\"iccid\":\"" + modem_->GetIccid() + "\",";
    // 模组 LBS 定位结果（无 radius/descr，OneOs 平台不返回），网关用它预填城市
    board_json += "\"lbs\":" + GetLbsJson() + ",";
    // 周边 AP 列表，网关优先拿它调腾讯 Wi-Fi 定位，失败才回退上面的 LBS
    board_json += "\"wifi_scan\":" + GetWifiScanJson() + ",";
    board_json += "\"cereg\":" + modem_->GetRegistrationState().ToString() + "}";
    return board_json;
}

void Ml307Board::RefreshLbs() {
    auto uart = modem_->GetAtUart();
    if (uart == nullptr) {
        return;
    }
    struct LbsFix {
        std::mutex mutex;
        bool done = false;
        int stat = -1;
        double lng = 0.0;
        double lat = 0.0;
    } fix;
    auto callback = [&fix](const std::string& command, const std::vector<AtArgumentValue>& arguments) {
        if (command != "MLBSLOC" || arguments.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(fix.mutex);
        fix.stat = arguments[0].int_value;
        if (arguments.size() >= 3) {
            fix.lng = arguments[1].type == AtArgumentValue::Type::Double
                          ? arguments[1].double_value
                          : std::atof(arguments[1].string_value.c_str());
            fix.lat = arguments[2].type == AtArgumentValue::Type::Double
                          ? arguments[2].double_value
                          : std::atof(arguments[2].string_value.c_str());
        }
        fix.done = true;
    };
    // MLBSLOC 的结果是异步 URC，用回调 + 轮询把它同步化
    auto iterator = uart->RegisterUrcCallback(callback);
    bool sent = uart->SendCommand("AT+MLBSLOC", 5000);
    for (int i = 0; sent && i < 80; ++i) {
        {
            std::lock_guard<std::mutex> lock(fix.mutex);
            if (fix.done) {
                break;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(100));
    }
    uart->UnregisterUrcCallback(iterator);

    std::lock_guard<std::mutex> lock(fix.mutex);
    if (fix.done && fix.stat == 100 && (fix.lng != 0.0 || fix.lat != 0.0)) {
        lbs_lng_ = fix.lng;
        lbs_lat_ = fix.lat;
        lbs_valid_ = true;
        lbs_at_us_ = esp_timer_get_time();
        ESP_LOGI(TAG, "LBS 定位：%.6f,%.6f", lbs_lng_, lbs_lat_);
    } else {
        ESP_LOGW(TAG, "LBS 定位未成功：stat=%d", fix.stat);
    }
}

std::string Ml307Board::GetLbsJson() {
    if (modem_ == nullptr || !modem_->network_ready()) {
        return "{}";
    }
    // 一分钟内复用上次结果，避免每次 hello 都多等一两秒
    if (!lbs_valid_ || esp_timer_get_time() - lbs_at_us_ > 60LL * 1000 * 1000) {
        RefreshLbs();
    }
    if (!lbs_valid_) {
        return "{}";
    }
    char buffer[64];
    snprintf(buffer, sizeof(buffer), "{\"lng\":%.6f,\"lat\":%.6f}", lbs_lng_, lbs_lat_);
    return std::string(buffer);
}

void Ml307Board::SetPowerSaveMode(bool enabled) {
    // TODO: Implement power save mode for ML307
}

// 4G 板不上 Wi-Fi，但服务端要用周边 AP（BSSID+信号强度）调腾讯 Wi-Fi 定位，
// 精度比模组 LBS 高。扫描必须放在 4G 探测之前、串行做完并彻底释放 Wi-Fi 栈：
// 实测 Wi-Fi 的 init/deinit 与 4G 的 PPP 上号并行会把 lwIP 打坏——OTA（走模组
// 自己的 HTTP）还能通，但 WebSocket 一直连不上。
void Ml307Board::RunWifiScan() {
    std::string json = "[]";
    esp_netif_init();
    esp_event_loop_create_default();  // 已存在会返回 ESP_ERR_INVALID_STATE，忽略

    wifi_init_config_t init_config = WIFI_INIT_CONFIG_DEFAULT();
    // 开机时内部 DMA 内存紧张（默认 3 个静态 rx + 16 个静态 tx 会 malloc 失败），
    // 压到 2/8：够扫一圈，也不至于把音频那边挤爆。
    init_config.static_rx_buf_num = 2;
    init_config.dynamic_rx_buf_num = 4;
    init_config.static_tx_buf_num = 8;
    init_config.dynamic_tx_buf_num = 8;
    if (esp_wifi_init(&init_config) == ESP_OK) {
        esp_wifi_set_storage(WIFI_STORAGE_RAM);
        esp_wifi_set_mode(WIFI_MODE_STA);
        esp_wifi_set_country_code("CN", true);
        if (esp_wifi_start() == ESP_OK) {
            wifi_scan_config_t scan_config = {};
            scan_config.show_hidden = true;
            if (esp_wifi_scan_start(&scan_config, true) == ESP_OK) {
                uint16_t count = 20;
                wifi_ap_record_t records[20] = {};
                esp_wifi_scan_get_ap_records(&count, records);
                json = "[";
                for (uint16_t i = 0; i < count; ++i) {
                    char item[96];
                    snprintf(item, sizeof(item),
                             "%s{\"mac\":\"%02x%02x%02x%02x%02x%02x\",\"rssi\":%d}",
                             i == 0 ? "" : ",", records[i].bssid[0], records[i].bssid[1],
                             records[i].bssid[2], records[i].bssid[3], records[i].bssid[4],
                             records[i].bssid[5], records[i].rssi);
                    json += item;
                }
                json += "]";
                ESP_LOGI(TAG, "周边 AP：%d 个", count);
            } else {
                ESP_LOGW(TAG, "周边 AP 扫描失败");
            }
            esp_wifi_stop();
        } else {
            ESP_LOGW(TAG, "Wi-Fi 启动失败，跳过周边 AP 扫描");
        }
        esp_wifi_deinit();
    } else {
        ESP_LOGW(TAG, "Wi-Fi 初始化失败，跳过周边 AP 扫描");
    }

    std::lock_guard<std::mutex> lock(wifi_scan_mutex_);
    wifi_scan_json_ = json;
    wifi_scan_done_ = true;
}

std::string Ml307Board::GetWifiScanJson() {
    std::lock_guard<std::mutex> lock(wifi_scan_mutex_);
    return wifi_scan_json_;
}

std::string Ml307Board::GetDeviceStatusJson() {
    /*
     * 返回设备状态JSON
     * 
     * 返回的JSON结构如下：
     * {
     *     "audio_speaker": {
     *         "volume": 70
     *     },
     *     "screen": {
     *         "brightness": 100,
     *         "theme": "light"
     *     },
     *     "battery": {
     *         "level": 50,
     *         "charging": true
     *     },
     *     "network": {
     *         "type": "cellular",
     *         "carrier": "CHINA MOBILE",
     *         "csq": 10
     *     }
     * }
     */
    auto& board = Board::GetInstance();
    auto root = cJSON_CreateObject();

    // Audio speaker
    auto audio_speaker = cJSON_CreateObject();
    auto audio_codec = board.GetAudioCodec();
    if (audio_codec) {
        cJSON_AddNumberToObject(audio_speaker, "volume", audio_codec->output_volume());
    }
    cJSON_AddItemToObject(root, "audio_speaker", audio_speaker);

    // Screen brightness
    auto backlight = board.GetBacklight();
    auto screen = cJSON_CreateObject();
    if (backlight) {
        cJSON_AddNumberToObject(screen, "brightness", backlight->brightness());
    }
    auto display = board.GetDisplay();
    if (display && display->height() > 64) { // For LCD display only
        auto theme = display->GetTheme();
        if (theme != nullptr) {
            cJSON_AddStringToObject(screen, "theme", theme->name().c_str());
        }
    }
    cJSON_AddItemToObject(root, "screen", screen);

    // Battery
    int battery_level = 0;
    bool charging = false;
    bool discharging = false;
    if (board.GetBatteryLevel(battery_level, charging, discharging)) {
        cJSON* battery = cJSON_CreateObject();
        cJSON_AddNumberToObject(battery, "level", battery_level);
        cJSON_AddBoolToObject(battery, "charging", charging);
        cJSON_AddItemToObject(root, "battery", battery);
    }

    // Network
    auto network = cJSON_CreateObject();
    cJSON_AddStringToObject(network, "type", "cellular");
    cJSON_AddStringToObject(network, "carrier", modem_->GetCarrierName().c_str());
    int csq = modem_->GetCsq();
    if (csq == -1) {
        cJSON_AddStringToObject(network, "signal", "unknown");
    } else if (csq >= 0 && csq <= 14) {
        cJSON_AddStringToObject(network, "signal", "very weak");
    } else if (csq >= 15 && csq <= 19) {
        cJSON_AddStringToObject(network, "signal", "weak");
    } else if (csq >= 20 && csq <= 24) {
        cJSON_AddStringToObject(network, "signal", "medium");
    } else if (csq >= 25 && csq <= 31) {
        cJSON_AddStringToObject(network, "signal", "strong");
    }
    cJSON_AddItemToObject(root, "network", network);

    auto json_str = cJSON_PrintUnformatted(root);
    std::string json(json_str);
    cJSON_free(json_str);
    cJSON_Delete(root);
    return json;
}
