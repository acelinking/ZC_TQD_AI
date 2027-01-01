#include "application.h"
#include "board.h"
#include "display.h"
#include "system_info.h"
#include "audio_codec.h"
#include "mqtt_protocol.h"
#include "websocket_protocol.h"
#include "assets/lang_config.h"
#include "mcp_server.h"
#include "assets.h"
#include "settings.h"
#ifdef HAVE_LVGL
#include "display/lcd_display.h"
#include "display/clock_desktop_ui.h"
#include "display/settings_page_ui.h"
#endif

#include <cstring>
#include <esp_log.h>
#include <esp_system.h>
#include <cJSON.h>
#include <driver/gpio.h>
#include <arpa/inet.h>
#include <font_awesome.h>

#define TAG "Application"


// 播报期抢话判定：按 60ms 采样累计"有声"时长，累计到 300ms 才认抢话。
// 120ms 太小：车里一句"嗯"、乘客说话、路面噪声都能让 VAD 有声 2~3 帧，
// 实测把"严师傅已接单…""司机还有 X 分钟"这类关键播报切在开头一两秒。
// 300ms 仍能打断 `可以/好的`（350~500ms），`是`这种单字会漏，但保证不误切。
// 单帧（60ms）噪声凑不够，播报起头 500ms 内回声最重，仍不参与判定。
static constexpr int kBargeInGuardMs = 500;
static constexpr int kBargeInVoicedMs = 300;
static constexpr int kBargeInSilenceResetMs = 300;
static constexpr int kBargeInTickIntervalUs = 60000;

// 单工（BOOT 键切换）聆听超时：manual 模式下服务端不会自己收尾，
// 用户按了 BOOT 不说话、或说完忘了按键时，麦克风会一直开着往上送环境音。
// 5 秒没有有效语音就按"说完了"处理：发 listen stop 回待命。
static constexpr int kSimplexListenTimeoutMs = 5000;
static constexpr int kSimplexListenTickIntervalUs = 500000;
// 播报看门狗：解码队列空了这么久还没有新音频，就认为服务端这一段的收尾
// （end_session）丢了——4G 半开连接时下发不报错、设备却收不到，屏幕会一直
// 卡在“说话”，用户以为还在播。到点自己回待机。
static constexpr int kSpeakingIdleTimeoutMs = 6000;

static const char* const STATE_STRINGS[] = {
    "unknown",
    "starting",
    "configuring",
    "idle",
    "connecting",
    "listening",
    "speaking",
    "upgrading",
    "activating",
    "audio_testing",
    "fatal_error",
    "invalid_state"
};

Application::Application() {
    event_group_ = xEventGroupCreate();

#if CONFIG_USE_DEVICE_AEC && CONFIG_USE_SERVER_AEC
#error "CONFIG_USE_DEVICE_AEC and CONFIG_USE_SERVER_AEC cannot be enabled at the same time"
#elif CONFIG_USE_DEVICE_AEC
    aec_mode_ = kAecOnDeviceSide;
#elif CONFIG_USE_SERVER_AEC
    aec_mode_ = kAecOnServerSide;
#else
    aec_mode_ = kAecOff;
#endif

    Settings settings("aec", true);
    // AEC 菜单已删除，不再允许用户把 AEC 关掉：两种形态都要求设备侧 AEC 常开
    // （单工播报期整个 AFE 都不跑，本来就没有回声；聆听期必须有 AEC）。
    // 老固件在 NVS 里留下的 "aec/mode" 必须清掉，否则升级后仍会带着
    // kAecOff 运行，变成没有回声消除、还退化成 AutoStop 的聆听模式。
    settings.EraseKey("mode");

    Settings simplex_settings("simplex", true);
    simplex_mode_ = simplex_settings.GetBool("enabled", false);

    esp_timer_create_args_t clock_timer_args = {
        .callback = [](void* arg) {
            Application* app = (Application*)arg;
            // 主循环卡死兜底：主任务被阻塞时什么事件都处理不了，表现就是
            // "设备死机、按键和唤醒词都没反应、只能断电"。这里每秒比对一次
            // 主循环心跳，连续 45 秒没推进就主动复位自愈。
            // 取 45 秒而不是更短：建立连接本身就可能在主任务里阻塞 20 秒左右，
            // 阈值太紧会把正常的长等待误判成卡死。
            static uint32_t last_ticks = 0;
            static int stalled = 0;
            uint32_t ticks = app->main_loop_ticks_;
            if (ticks == last_ticks) {
                stalled++;
                if (stalled >= 45) {
                    ESP_LOGE(TAG, "主循环 %d 秒无心跳，判定卡死，主动重启", stalled);
                    esp_restart();
                }
            } else {
                last_ticks = ticks;
                stalled = 0;
            }
            xEventGroupSetBits(app->event_group_, MAIN_EVENT_CLOCK_TICK);
        },
        .arg = this,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "clock_timer",
        .skip_unhandled_events = true
    };
    esp_timer_create(&clock_timer_args, &clock_timer_handle_);

    // 掉线自动重连：会话进行中网络断了，别让设备停在待机等用户再唤醒
    esp_timer_create_args_t reconnect_timer_args = {
        .callback = [](void* arg) {
            Application* app = (Application*)arg;
            app->Schedule([app]() {
                if (app->device_state_ != kDeviceStateIdle || app->protocol_ == nullptr) {
                    return;
                }
                if (app->protocol_->IsAudioChannelOpened()) {
                    return;
                }
                // 单工形态不自动重连：重连等价于自动开麦进聆听，
                // 用户没按键就收音正好违背了单工的初衷。掉线就回待命等按键。
                if (app->simplex_mode_) {
                    ESP_LOGW(TAG, "单工形态掉线，回待命等待按键唤醒");
                    return;
                }
                ESP_LOGW(TAG, "第 %d 次自动重连音频通道", app->reconnect_attempts_);
                app->StartListening();
            });
        },
        .arg = this,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "reconnect_timer",
        .skip_unhandled_events = true
    };
    esp_timer_create(&reconnect_timer_args, &reconnect_timer_handle_);

    // 单工聆听超时看门狗：每 500ms 看一次有没有有效语音，超时自动收尾
    esp_timer_create_args_t listen_timeout_timer_args = {
        .callback = [](void* arg) {
            Application* app = (Application*)arg;
            app->Schedule([app]() {
                app->CheckListenTimeout();
                app->CheckSpeakingTimeout();
            });
        },
        .arg = this,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "listen_timeout",
        .skip_unhandled_events = true
    };
    esp_timer_create(&listen_timeout_timer_args, &listen_timeout_timer_handle_);
}

Application::~Application() {
    if (clock_timer_handle_ != nullptr) {
        esp_timer_stop(clock_timer_handle_);
        esp_timer_delete(clock_timer_handle_);
    }
    if (reconnect_timer_handle_ != nullptr) {
        esp_timer_stop(reconnect_timer_handle_);
        esp_timer_delete(reconnect_timer_handle_);
    }
    if (listen_timeout_timer_handle_ != nullptr) {
        esp_timer_stop(listen_timeout_timer_handle_);
        esp_timer_delete(listen_timeout_timer_handle_);
    }
    vEventGroupDelete(event_group_);
}

void Application::CheckAssetsVersion() {
    auto& board = Board::GetInstance();
    auto display = board.GetDisplay();
    auto& assets = Assets::GetInstance();

    if (!assets.partition_valid()) {
        ESP_LOGW(TAG, "Assets partition is disabled for board %s", BOARD_NAME);
        return;
    }
    
    Settings settings("assets", true);
    // Check if there is a new assets need to be downloaded
    std::string download_url = settings.GetString("download_url");

    if (!download_url.empty()) {
        settings.EraseKey("download_url");

        char message[256];
        snprintf(message, sizeof(message), Lang::Strings::FOUND_NEW_ASSETS, download_url.c_str());
        Alert(Lang::Strings::LOADING_ASSETS, message, "cloud_arrow_down", Lang::Sounds::OGG_UPGRADE);
        
        // Wait for the audio service to be idle for 3 seconds
        vTaskDelay(pdMS_TO_TICKS(3000));
        SetDeviceState(kDeviceStateUpgrading);
        board.SetPowerSaveMode(false);
        display->SetChatMessage("system", Lang::Strings::PLEASE_WAIT);

        bool success = assets.Download(download_url, [display](int progress, size_t speed) -> void {
            std::thread([display, progress, speed]() {
                char buffer[32];
                snprintf(buffer, sizeof(buffer), "%d%% %uKB/s", progress, speed / 1024);
                display->SetChatMessage("system", buffer);
            }).detach();
        });

        board.SetPowerSaveMode(true);
        vTaskDelay(pdMS_TO_TICKS(1000));

        if (!success) {
            Alert(Lang::Strings::ERROR, Lang::Strings::DOWNLOAD_ASSETS_FAILED, "circle_xmark", Lang::Sounds::OGG_EXCLAMATION);
            vTaskDelay(pdMS_TO_TICKS(2000));
            return;
        }
    }
    display->SetChatMessage("system", "");
    display->SetEmotion("microchip_ai");
}

void Application::CheckNewVersion(Ota& ota) {
    const int MAX_RETRY = 10;
    int retry_count = 0;
    int retry_delay = 10; // 初始重试延迟为10秒

    auto& board = Board::GetInstance();
    while (true) {
        SetDeviceState(kDeviceStateActivating);
        auto display = board.GetDisplay();
        display->SetStatus(Lang::Strings::CHECKING_NEW_VERSION);

        esp_err_t err = ota.CheckVersion();
        if (err != ESP_OK) {
            retry_count++;
            if (retry_count >= MAX_RETRY) {
                ESP_LOGE(TAG, "Too many retries, exit version check");
                return;
            }

            char error_message[128];
            snprintf(error_message, sizeof(error_message), "code=%d, url=%s", err, ota.GetCheckVersionUrl().c_str());
            char buffer[256];
            snprintf(buffer, sizeof(buffer), Lang::Strings::CHECK_NEW_VERSION_FAILED, retry_delay, error_message);
            Alert(Lang::Strings::ERROR, buffer, "cloud_slash", Lang::Sounds::OGG_EXCLAMATION);

            ESP_LOGW(TAG, "Check new version failed, retry in %d seconds (%d/%d)", retry_delay, retry_count, MAX_RETRY);
            for (int i = 0; i < retry_delay; i++) {
                vTaskDelay(pdMS_TO_TICKS(1000));
                if (device_state_ == kDeviceStateIdle) {
                    break;
                }
            }
            retry_delay *= 2; // 每次重试后延迟时间翻倍
            continue;
        }
        retry_count = 0;
        retry_delay = 10; // 重置重试延迟时间

        if (ota.HasNewVersion()) {
            if (UpgradeFirmware(ota)) {
                return; // This line will never be reached after reboot
            }
            // If upgrade failed, continue to normal operation (don't break, just fall through)
        }

        // No new version, mark the current version as valid
        ota.MarkCurrentVersionValid();
        if (!ota.HasActivationCode() && !ota.HasActivationChallenge()) {
            xEventGroupSetBits(event_group_, MAIN_EVENT_CHECK_NEW_VERSION_DONE);
            // Exit the loop if done checking new version
            break;
        }

        display->SetStatus(Lang::Strings::ACTIVATION);
        // Activation code is shown to the user and waiting for the user to input
        if (ota.HasActivationCode()) {
            ShowActivationCode(ota.GetActivationCode(), ota.GetActivationMessage());
        }

        // This will block the loop until the activation is done or timeout
        for (int i = 0; i < 10; ++i) {
            ESP_LOGI(TAG, "Activating... %d/%d", i + 1, 10);
            esp_err_t err = ota.Activate();
            if (err == ESP_OK) {
                xEventGroupSetBits(event_group_, MAIN_EVENT_CHECK_NEW_VERSION_DONE);
                break;
            } else if (err == ESP_ERR_TIMEOUT) {
                vTaskDelay(pdMS_TO_TICKS(3000));
            } else {
                vTaskDelay(pdMS_TO_TICKS(10000));
            }
            if (device_state_ == kDeviceStateIdle) {
                break;
            }
        }
    }
}

void Application::ShowActivationCode(const std::string& code, const std::string& message) {
    struct digit_sound {
        char digit;
        const std::string_view& sound;
    };
    static const std::array<digit_sound, 10> digit_sounds{{
        digit_sound{'0', Lang::Sounds::OGG_0},
        digit_sound{'1', Lang::Sounds::OGG_1}, 
        digit_sound{'2', Lang::Sounds::OGG_2},
        digit_sound{'3', Lang::Sounds::OGG_3},
        digit_sound{'4', Lang::Sounds::OGG_4},
        digit_sound{'5', Lang::Sounds::OGG_5},
        digit_sound{'6', Lang::Sounds::OGG_6},
        digit_sound{'7', Lang::Sounds::OGG_7},
        digit_sound{'8', Lang::Sounds::OGG_8},
        digit_sound{'9', Lang::Sounds::OGG_9}
    }};

    // This sentence uses 9KB of SRAM, so we need to wait for it to finish
    Alert(Lang::Strings::ACTIVATION, message.c_str(), "link", Lang::Sounds::OGG_ACTIVATION);

    for (const auto& digit : code) {
        auto it = std::find_if(digit_sounds.begin(), digit_sounds.end(),
            [digit](const digit_sound& ds) { return ds.digit == digit; });
        if (it != digit_sounds.end()) {
            audio_service_.PlaySound(it->sound);
        }
    }
}

void Application::Alert(const char* status, const char* message, const char* emotion, const std::string_view& sound) {
    ESP_LOGW(TAG, "Alert [%s] %s: %s", emotion, status, message);
    auto display = Board::GetInstance().GetDisplay();
    display->SetStatus(status);
    display->SetEmotion("error");
    display->SetChatMessage("system", message);
    if (!sound.empty()) {
        audio_service_.PlaySound(sound);
    }
}

void Application::DismissAlert() {
    if (device_state_ == kDeviceStateIdle) {
        auto display = Board::GetInstance().GetDisplay();
        display->SetStatus(Lang::Strings::STANDBY);
        display->SetEmotion("neutral");
        display->SetChatMessage("system", "");
    }
}

void Application::ToggleChatState() {
    if (device_state_ == kDeviceStateActivating) {
        SetDeviceState(kDeviceStateIdle);
        return;
    } else if (device_state_ == kDeviceStateWifiConfiguring) {
        audio_service_.EnableAudioTesting(true);
        SetDeviceState(kDeviceStateAudioTesting);
        return;
    } else if (device_state_ == kDeviceStateAudioTesting) {
        audio_service_.EnableAudioTesting(false);
        SetDeviceState(kDeviceStateWifiConfiguring);
        return;
    }

    if (!protocol_) {
        ESP_LOGE(TAG, "Protocol not initialized");
        return;
    }

    if (device_state_ == kDeviceStateIdle) {
        Schedule([this]() {
            if (!protocol_->IsAudioChannelOpened()) {
                SetDeviceState(kDeviceStateConnecting);
                if (!protocol_->OpenAudioChannel()) {
                    // 连接失败，设置表情为error
                    auto display = Board::GetInstance().GetDisplay();
                    if (display != nullptr) {
                        display->SetEmotion("error");
                    }
                    return;
                }
            }

            SetListeningMode(GetDefaultListeningMode());
            // BOOT 键从待命唤醒：和语音唤醒一样先回一句"我来了，请说"。
            // 必须放在 SetListeningMode 之后，否则会被 ResetDecoder() 清掉。
            audio_service_.PlaySound(Lang::Sounds::OGG_HELLO);
        });
    } else if (device_state_ == kDeviceStateSpeaking) {
        Schedule([this]() {
            if (simplex_mode_) {
                // 单工：播报期 AFE 全关，既没有本地 VAD 也没有预录环，
                // 按 BOOT 等同原来"语音打断之后"的流程：停播、清队列、直接进聆听。
                audio_service_.ResetDecoder();
                AbortSpeaking(kAbortReasonWakeWordDetected);
                SetListeningMode(kListeningModeManualStop);
            } else {
                AbortSpeaking(kAbortReasonNone);
            }
        });
    } else if (device_state_ == kDeviceStateListening) {
        Schedule([this]() {
            if (simplex_mode_) {
                // 单工：BOOT 是"我说完了"。只结束这一轮识别，保留 WebSocket，
                // 下次按键立刻可用，不用重连等连接重建。
                protocol_->SendStopListening();
                SetDeviceState(kDeviceStateIdle);
            } else {
                protocol_->CloseAudioChannel();
            }
        });
    }
}

ListeningMode Application::GetDefaultListeningMode() const {
    // 单工只能由按键结束这一轮，必须 manual：否则播完会自动回到聆听、
    // 麦克风自动打开，环境噪音和旁边人说话又会被当成用户输入。
    if (simplex_mode_) {
        return kListeningModeManualStop;
    }
    return aec_mode_ == kAecOff ? kListeningModeAutoStop : kListeningModeRealtime;
}

void Application::StartListening() {
    if (device_state_ == kDeviceStateActivating) {
        SetDeviceState(kDeviceStateIdle);
        return;
    } else if (device_state_ == kDeviceStateWifiConfiguring) {
        audio_service_.EnableAudioTesting(true);
        SetDeviceState(kDeviceStateAudioTesting);
        return;
    }

    if (!protocol_) {
        ESP_LOGE(TAG, "Protocol not initialized");
        return;
    }
    
    if (device_state_ == kDeviceStateIdle) {
        Schedule([this]() {
            if (!protocol_->IsAudioChannelOpened()) {
                SetDeviceState(kDeviceStateConnecting);
                if (!protocol_->OpenAudioChannel()) {
                    // 连接失败，设置表情为error
                    auto display = Board::GetInstance().GetDisplay();
                    if (display != nullptr) {
                        display->SetEmotion("error");
                    }
                    return;
                }
            }

            SetListeningMode(kListeningModeManualStop);
        });
    } else if (device_state_ == kDeviceStateSpeaking) {
        Schedule([this]() {
            AbortSpeaking(kAbortReasonNone);
            SetListeningMode(kListeningModeManualStop);
        });
    }
}

void Application::StopListening() {
    if (device_state_ == kDeviceStateAudioTesting) {
        audio_service_.EnableAudioTesting(false);
        SetDeviceState(kDeviceStateWifiConfiguring);
        return;
    }

    const std::array<int, 3> valid_states = {
        kDeviceStateListening,
        kDeviceStateSpeaking,
        kDeviceStateIdle,
    };
    // If not valid, do nothing
    if (std::find(valid_states.begin(), valid_states.end(), device_state_) == valid_states.end()) {
        return;
    }

    Schedule([this]() {
        if (device_state_ == kDeviceStateListening) {
            protocol_->SendStopListening();
            SetDeviceState(kDeviceStateIdle);
        }
    });
}

void Application::Start() {
    auto& board = Board::GetInstance();
    auto display = board.GetDisplay();

    auto& assets = Assets::GetInstance();
    if (assets.partition_valid() && assets.checksum_valid()) {
        assets.Apply();
    }
    
    SetDeviceState(kDeviceStateStarting);
    
    #ifdef HAVE_LVGL
    auto lcd_display = dynamic_cast<LcdDisplay*>(display);
    if (lcd_display != nullptr && !lcd_display->GetTextMode()) {
        display->SetEmotion("error");
    }
    #endif

    // Print board name/version info
    display->SetChatMessage("system", SystemInfo::GetUserAgent().c_str());

    /* Setup the audio service */
    auto codec = board.GetAudioCodec();
    audio_service_.Initialize(codec);
    audio_service_.Start();

    AudioServiceCallbacks callbacks;
    callbacks.on_send_queue_available = [this]() {
        xEventGroupSetBits(event_group_, MAIN_EVENT_SEND_AUDIO);
    };
    callbacks.on_wake_word_detected = [this](const std::string& wake_word) {
        xEventGroupSetBits(event_group_, MAIN_EVENT_WAKE_WORD_DETECTED);
    };
    callbacks.on_vad_change = [this](bool speaking) {
        xEventGroupSetBits(event_group_, MAIN_EVENT_VAD_CHANGE);
    };
    audio_service_.SetCallbacks(callbacks);

    
    SetAecMode(aec_mode_);

    // Start the main event loop task with priority 3
    xTaskCreate([](void* arg) {
        ((Application*)arg)->MainEventLoop();
        vTaskDelete(NULL);
    }, "main_event_loop", 2048 * 4, this, 3, &main_event_loop_task_handle_);

    /* Start the clock timer to update the status bar */
    esp_timer_start_periodic(clock_timer_handle_, 1000000);

    // 播报中被用户打断：播报期间设备不上行，只能靠 AEC 之后的本地 VAD。
    // 这里只负责每 60ms 采样一次，判定逻辑在 CheckBargeIn 里按累计时长做。
    esp_timer_create_args_t barge_in_timer_args = {
        .callback = [](void* arg) {
            auto app = (Application*)arg;
            app->Schedule([app]() { app->CheckBargeIn(); });
        },
        .arg = this,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "barge_in",
        .skip_unhandled_events = true,
    };
    esp_timer_create(&barge_in_timer_args, &barge_in_timer_handle_);

    /* Wait for the network to be ready */
    board.StartNetwork();

    // Update the status bar immediately to show the network state
    display->UpdateStatusBar(true);

    // Check for new assets version
    CheckAssetsVersion();

    // Check for new firmware version or get the MQTT broker address
    Ota ota;
    CheckNewVersion(ota);

    // Initialize the protocol
    display->SetStatus(Lang::Strings::LOADING_PROTOCOL);

    // Add MCP common tools before initializing the protocol
    auto& mcp_server = McpServer::GetInstance();
    mcp_server.AddCommonTools();
    mcp_server.AddUserOnlyTools();

    if (ota.HasMqttConfig()) {
        protocol_ = std::make_unique<MqttProtocol>();
    } else if (ota.HasWebsocketConfig()) {
        protocol_ = std::make_unique<WebsocketProtocol>();
    } else {
        ESP_LOGW(TAG, "No protocol specified in the OTA config, using MQTT");
        protocol_ = std::make_unique<MqttProtocol>();
    }

    protocol_->OnConnected([this]() {
        DismissAlert();
    });

    protocol_->OnNetworkError([this](const std::string& message) {
        last_error_message_ = message;
        // 设置表情为error
        auto display = Board::GetInstance().GetDisplay();
        if (display != nullptr) {
            display->SetEmotion("error");
        }
        xEventGroupSetBits(event_group_, MAIN_EVENT_ERROR);
    });
    protocol_->OnIncomingAudio([this](std::unique_ptr<AudioStreamPacket> packet) {
        if (device_state_ == kDeviceStateSpeaking) {
            audio_service_.PushPacketToDecodeQueue(std::move(packet));
        }
    });
    protocol_->OnAudioChannelOpened([this, codec, &board]() {
        board.SetPowerSaveMode(false);
        if (protocol_->server_sample_rate() != codec->output_sample_rate()) {
            ESP_LOGW(TAG, "Server sample rate %d does not match device output sample rate %d, resampling may cause distortion",
                protocol_->server_sample_rate(), codec->output_sample_rate());
        }
    });
    protocol_->OnAudioChannelClosed([this, &board]() {
        board.SetPowerSaveMode(true);
        Schedule([this]() {
            auto display = Board::GetInstance().GetDisplay();
            display->SetChatMessage("system", "");
            // 会话进行中掉线（正在播报/聆听）：自动重连，别让设备停在待机
            // 等用户重新唤醒。网关侧支持重连补播上一轮追问。
            bool mid_session = (device_state_ == kDeviceStateSpeaking ||
                                device_state_ == kDeviceStateListening);
            SetDeviceState(kDeviceStateIdle);
            if (mid_session && reconnect_timer_handle_ != nullptr && reconnect_attempts_ < 3) {
                reconnect_attempts_++;
                int delay_ms = 2000 * reconnect_attempts_;  // 2s / 4s / 6s
                ESP_LOGW(TAG, "会话中掉线，%d ms 后自动重连（第 %d 次）",
                         delay_ms, reconnect_attempts_);
                esp_timer_stop(reconnect_timer_handle_);
                esp_timer_start_once(reconnect_timer_handle_, (uint64_t)delay_ms * 1000);
            }
        });
    });
    protocol_->OnIncomingJson([this, display](const cJSON* root) {
        // Parse JSON data
        auto type = cJSON_GetObjectItem(root, "type");
        if (strcmp(type->valuestring, "tts") == 0) {
            auto state = cJSON_GetObjectItem(root, "state");
            if (strcmp(state->valuestring, "start") == 0) {
                Schedule([this]() {
                    aborted_ = false;
                    if (device_state_ == kDeviceStateIdle || device_state_ == kDeviceStateListening) {
                        SetDeviceState(kDeviceStateSpeaking);
                    }
                });
            } else if (strcmp(state->valuestring, "stop") == 0) {
                auto reason = cJSON_GetObjectItem(root, "reason");
                bool interrupt = cJSON_IsString(reason) &&
                                 strcmp(reason->valuestring, "interrupt") == 0;
                Schedule([this, interrupt]() {
                    if (device_state_ == kDeviceStateSpeaking) {
                        if (interrupt) {
                            // 用户抢话：解码队列里还压着好几秒没播的音频，
                            // 不清掉的话 stop 之后设备会继续把上一轮播完
                            audio_service_.ResetDecoder();
                        }
                        if (listening_mode_ == kListeningModeManualStop) {
                            SetDeviceState(kDeviceStateIdle);
                        } else {
                            SetDeviceState(kDeviceStateListening);
                        }
                    }
                });
            } else if (strcmp(state->valuestring, "sentence_start") == 0) {
                auto text = cJSON_GetObjectItem(root, "text");
                if (cJSON_IsString(text)) {
                    ESP_LOGI(TAG, "<< %s", text->valuestring);
                    Schedule([display, message = std::string(text->valuestring)]() {
                        display->SetChatMessage("assistant", message.c_str());
                    });
                }
            }
        } else if (strcmp(type->valuestring, "stt") == 0) {
            auto text = cJSON_GetObjectItem(root, "text");
            if (cJSON_IsString(text)) {
                ESP_LOGI(TAG, ">> %s", text->valuestring);
                Schedule([display, message = std::string(text->valuestring)]() {
                    display->SetChatMessage("user", message.c_str());
                });
            }
        } else if (strcmp(type->valuestring, "llm") == 0) {
            auto emotion = cJSON_GetObjectItem(root, "emotion");
            if (cJSON_IsString(emotion)) {
                Schedule([display, emotion_str = std::string(emotion->valuestring)]() {
                    display->SetEmotion(emotion_str.c_str());
                });
            }
        } else if (strcmp(type->valuestring, "mcp") == 0) {
            auto payload = cJSON_GetObjectItem(root, "payload");
            if (cJSON_IsObject(payload)) {
                McpServer::GetInstance().ParseMessage(payload);
            }
        } else if (strcmp(type->valuestring, "system") == 0) {
            auto command = cJSON_GetObjectItem(root, "command");
            if (cJSON_IsString(command)) {
                ESP_LOGI(TAG, "System command: %s", command->valuestring);
                if (strcmp(command->valuestring, "reboot") == 0) {
                    // Do a reboot if user requests a OTA update
                    Schedule([this]() {
                        Reboot();
                    });
                } else if (strcmp(command->valuestring, "end_session") == 0) {
                    // 服务端宣布这轮对话结束：回到待机但保留 websocket 连接。
                    // 公网重新建连要 6 秒，保持连接才能让下次唤醒立刻进入聆听。
                    Schedule([this]() {
                        if (device_state_ == kDeviceStateListening) {
                            protocol_->SendStopListening();
                        }
                        if (device_state_ == kDeviceStateSpeaking) {
                            // 收尾时同样不能把没播完的缓冲留在解码队列里
                            audio_service_.ResetDecoder();
                        }
                        if (device_state_ == kDeviceStateListening ||
                            device_state_ == kDeviceStateSpeaking) {
                            SetDeviceState(kDeviceStateIdle);
                        }
                    });
                } else if (strcmp(command->valuestring, "ping") == 0) {
                    // 保活：刷新设备侧的通道超时计时，不需要任何动作
                } else {
                    ESP_LOGW(TAG, "Unknown system command: %s", command->valuestring);
                }
            }
        } else if (strcmp(type->valuestring, "alert") == 0) {
            auto status = cJSON_GetObjectItem(root, "status");
            auto message = cJSON_GetObjectItem(root, "message");
            auto emotion = cJSON_GetObjectItem(root, "emotion");
            if (cJSON_IsString(status) && cJSON_IsString(message) && cJSON_IsString(emotion)) {
                Alert(status->valuestring, message->valuestring, emotion->valuestring, Lang::Sounds::OGG_VIBRATION);
            } else {
                ESP_LOGW(TAG, "Alert command requires status, message and emotion");
            }
#if CONFIG_RECEIVE_CUSTOM_MESSAGE
        } else if (strcmp(type->valuestring, "custom") == 0) {
            auto payload = cJSON_GetObjectItem(root, "payload");
            ESP_LOGI(TAG, "Received custom message: %s", cJSON_PrintUnformatted(root));
            if (cJSON_IsObject(payload)) {
                Schedule([this, display, payload_str = std::string(cJSON_PrintUnformatted(payload))]() {
                    display->SetChatMessage("system", payload_str.c_str());
                });
            } else {
                ESP_LOGW(TAG, "Invalid custom message format: missing payload");
            }
#endif
        } else {
            ESP_LOGW(TAG, "Unknown message type: %s", type->valuestring);
        }
    });
    bool protocol_started = protocol_->Start();

    SystemInfo::PrintHeapStats();
    SetDeviceState(kDeviceStateIdle);

    has_server_time_ = ota.HasServerTime();
    if (protocol_started) {
        std::string message = std::string(Lang::Strings::VERSION) + ota.GetCurrentVersion();
        display->ShowNotification(message.c_str());
        display->SetChatMessage("system", "");
        // Play the success sound to indicate the device is ready
        audio_service_.PlaySound(Lang::Sounds::OGG_SUCCESS);
    }
}

// Add a async task to MainLoop
void Application::Schedule(std::function<void()> callback) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        main_tasks_.push_back(std::move(callback));
    }
    xEventGroupSetBits(event_group_, MAIN_EVENT_SCHEDULE);
}

// The Main Event Loop controls the chat state and websocket connection
// If other tasks need to access the websocket or chat state,
// they should use Schedule to call this function
void Application::MainEventLoop() {
    while (true) {
        auto bits = xEventGroupWaitBits(event_group_, MAIN_EVENT_SCHEDULE |
            MAIN_EVENT_SEND_AUDIO |
            MAIN_EVENT_WAKE_WORD_DETECTED |
            MAIN_EVENT_VAD_CHANGE |
            MAIN_EVENT_CLOCK_TICK |
            MAIN_EVENT_ERROR, pdTRUE, pdFALSE, portMAX_DELAY);

        if (bits & MAIN_EVENT_ERROR) {
            SetDeviceState(kDeviceStateIdle);
            // 设置表情为error（Alert中也会设置，但这里确保error表情被设置）
            auto display = Board::GetInstance().GetDisplay();
            if (display != nullptr) {
                display->SetEmotion("error");
            }
            Alert(Lang::Strings::ERROR, last_error_message_.c_str(), "circle_xmark", Lang::Sounds::OGG_EXCLAMATION);
        }

        if (bits & MAIN_EVENT_SEND_AUDIO) {
            while (auto packet = audio_service_.PopPacketFromSendQueue()) {
                if (protocol_ && !protocol_->SendAudio(std::move(packet))) {
                    break;
                }
            }
        }

        if (bits & MAIN_EVENT_WAKE_WORD_DETECTED) {
            OnWakeWordDetected();
        }

        if (bits & MAIN_EVENT_VAD_CHANGE) {
            if (device_state_ == kDeviceStateListening) {
                auto led = Board::GetInstance().GetLed();
                led->OnStateChanged();
            }
            // 播报期的抢话判定交给 barge_in 定时器按 60ms 采样累计：
            // 短句说完立刻转静音，若跟着 VAD 事件一次性计时，窗口永远凑不满。
        }

        if (bits & MAIN_EVENT_SCHEDULE) {
            std::unique_lock<std::mutex> lock(mutex_);
            auto tasks = std::move(main_tasks_);
            lock.unlock();
            for (auto& task : tasks) {
                task();
            }
        }

        if (bits & MAIN_EVENT_CLOCK_TICK) {
            clock_ticks_++;
            main_loop_ticks_++;
            auto display = Board::GetInstance().GetDisplay();
            display->UpdateStatusBar();

            // 网络发送卡死时编码队列会持续丢帧：主动断开并回待机，
            // 否则设备会永久停在聆听/播报状态，按键和唤醒词都失灵
            int dropped = audio_service_.TakeDroppedAudioFrames();
            if (dropped > 20) {
                audio_congestion_ticks_++;
                // 4G 上行带宽窄，播报长文本时偶发整秒丢帧很正常。
                // 这里只累计秒数，不立刻退出——立刻断开会把订单在途的会话弄丢，
                // 用户想取消订单还得重新唤醒。
                ESP_LOGW(TAG, "音频上报拥塞（1 秒丢弃 %d 帧，连续 %d 秒）",
                         dropped, audio_congestion_ticks_);
            } else {
                audio_congestion_ticks_ = 0;
            }
            // 下行丢帧会让播放出现爆音/少字，打出来才能确认是不是网络突发把队列撑满
            int dropped_decode = audio_service_.TakeDroppedDecodePackets();
            if (dropped_decode > 0) {
                ESP_LOGW(TAG, "下行解码队列满，丢弃 %d 帧（播放会有爆音/少字）", dropped_decode);
            }
            // 连续 3 秒整秒丢帧才认定发送真卡死（设备会永久停在聆听/播报、按键失灵），
            // 这时才断开重连；短时抖动一律容忍。
            if (audio_congestion_ticks_ >= 3 && (device_state_ == kDeviceStateListening ||
                                                 device_state_ == kDeviceStateSpeaking)) {
                audio_congestion_ticks_ = 0;
                ESP_LOGW(TAG, "音频上报连续 3 秒阻塞，断开连接回到待机");
                protocol_->CloseAudioChannel();
                SetDeviceState(kDeviceStateIdle);
            }
        
            // Print the debug info every 10 seconds
            if (clock_ticks_ % 10 == 0) {
                // SystemInfo::PrintTaskCpuUsage(pdMS_TO_TICKS(1000));
                // SystemInfo::PrintTaskList();
                SystemInfo::PrintHeapStats();
            }
        }
    }
}

void Application::OnWakeWordDetected() {
    if (!protocol_) {
        return;
    }
    if (device_state_ == kDeviceStateIdle) {
        audio_service_.EncodeWakeWord();

        if (!protocol_->IsAudioChannelOpened()) {
            SetDeviceState(kDeviceStateConnecting);
            if (!protocol_->OpenAudioChannel()) {
                // 连接失败，设置表情为error
                auto display = Board::GetInstance().GetDisplay();
                if (display != nullptr) {
                    display->SetEmotion("error");
                }
                audio_service_.EnableWakeWordDetection(true);
                return;
            }
        }

        auto wake_word = audio_service_.GetLastWakeWord();
        ESP_LOGI(TAG, "Wake word detected: %s", wake_word.c_str());
#if CONFIG_SEND_WAKE_WORD_DATA
        // Encode and send the wake word data to the server
        while (auto packet = audio_service_.PopWakeWordPacket()) {
            protocol_->SendAudio(std::move(packet));
        }
        // Set the chat state to wake word detected
        protocol_->SendWakeWordDetected(wake_word);
        SetListeningMode(GetDefaultListeningMode());
        // 提示音必须在 SetListeningMode 之后播：进入聆听时 EnableVoiceProcessing(true)
        // 会调用 ResetDecoder() 清空解码队列，先播就被清掉了。
        audio_service_.PlaySound(Lang::Sounds::OGG_HELLO);
#else
        SetListeningMode(GetDefaultListeningMode());
        // 唤醒应答：用"我来了，请说"代替原来的提示音
        audio_service_.PlaySound(Lang::Sounds::OGG_HELLO);
#endif
    } else if (device_state_ == kDeviceStateSpeaking) {
        AbortSpeaking(kAbortReasonWakeWordDetected);
    } else if (device_state_ == kDeviceStateActivating) {
        SetDeviceState(kDeviceStateIdle);
    }
}

void Application::AbortSpeaking(AbortReason reason) {
    ESP_LOGI(TAG, "Abort speaking");
    aborted_ = true;
    if (protocol_) {
        protocol_->SendAbortSpeaking(reason);
    }
}

void Application::CheckBargeIn() {
    // 每 60ms 采样一次，累计"有声"时长。短句（"可以""是"）说完就转静音，
    // 按"到点仍在说话"判定永远等不到，这里改成累计——只要凑够 120ms 就认。
    // 单工形态没有"语音打断"这个入口：播报期 AFE 全关、抢话定时器也不启动，
    // 这里再兜一层，防止模式切换瞬间残留的定时器把播报误切了。
    if (simplex_mode_ || device_state_ != kDeviceStateSpeaking) {
        barge_voiced_ms_ = 0;
        barge_silent_ms_ = 0;
        return;
    }
    auto now = std::chrono::steady_clock::now();
    // 播报刚起头时扬声器回声最重，这段时间内的判定一律作废
    if (now - speaking_started_at_ <= std::chrono::milliseconds(kBargeInGuardMs)) {
        barge_voiced_ms_ = 0;
        barge_silent_ms_ = 0;
        barge_last_tick_ = now;
        return;
    }
    int elapsed_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - barge_last_tick_).count());
    barge_last_tick_ = now;
    if (elapsed_ms < 0) {
        elapsed_ms = 0;
    } else if (elapsed_ms > 200) {
        // 主任务被拖慢时不要把整段空档都算成有声
        elapsed_ms = 200;
    }
    if (audio_service_.IsVoiceDetected()) {
        barge_voiced_ms_ += elapsed_ms;
        barge_silent_ms_ = 0;
    } else {
        barge_silent_ms_ += elapsed_ms;
        // 说完了：停顿够久才清零，一句话里的自然停顿不算分开
        if (barge_silent_ms_ >= kBargeInSilenceResetMs) {
            barge_voiced_ms_ = 0;
        }
    }
    if (barge_voiced_ms_ < kBargeInVoicedMs) {
        return;
    }
    ESP_LOGI(TAG, "播报中用户开口（累计有声 %dms），本地立即打断播报", barge_voiced_ms_);
    barge_voiced_ms_ = 0;
    barge_silent_ms_ = 0;
    // 先清掉解码/播放队列里还没播的音频
    audio_service_.ResetDecoder();
    // 通知服务端作废本轮还没推完的回复。这一步必须发在补发音频之前：
    // 服务端要收到 abort 才会把这一轮状态清掉、重新接受设备上行，
    // 顺序反过来的话补发的那 1 秒会被服务端当成播报期的残留丢掉。
    AbortSpeaking(kAbortReasonWakeWordDetected);
    // 把播报期攒下的最近 1 秒麦克风音频整段补发：VAD 要 250ms 才确认
    // 有人说话，不补这一段的话用户打断时说的"第一个"到 ASR 只剩一个"个"。
    audio_service_.FlushPrerollToEncodeQueue();
    SetDeviceState(kDeviceStateListening);
}

void Application::CheckListenTimeout() {
    if (!simplex_mode_ || device_state_ != kDeviceStateListening) {
        return;
    }
    auto now = std::chrono::steady_clock::now();
    // 有有效语音就重新计时：一句话里的自然停顿不该被切断
    if (audio_service_.IsVoiceDetected()) {
        last_voice_at_ = now;
        return;
    }
    if (now - last_voice_at_ < std::chrono::milliseconds(kSimplexListenTimeoutMs)) {
        return;
    }
    ESP_LOGI(TAG, "单工聆听 %d 秒无有效语音，自动结束本轮", kSimplexListenTimeoutMs / 1000);
    last_voice_at_ = now;
    Schedule([this]() {
        if (device_state_ != kDeviceStateListening) {
            return;
        }
        if (protocol_) {
            protocol_->SendStopListening();
        }
        SetDeviceState(kDeviceStateIdle);
    });
}

void Application::CheckSpeakingTimeout() {
    static constexpr auto kNone = std::chrono::steady_clock::time_point{};
    if (device_state_ != kDeviceStateSpeaking) {
        speaking_idle_since_ = kNone;
        return;
    }
    if (!audio_service_.IsPlaybackIdle()) {
        // 还在播/还有货：正常，重新计时
        speaking_idle_since_ = kNone;
        return;
    }
    auto now = std::chrono::steady_clock::now();
    if (speaking_idle_since_ == kNone) {
        speaking_idle_since_ = now;
        return;
    }
    if (now - speaking_idle_since_ < std::chrono::milliseconds(kSpeakingIdleTimeoutMs)) {
        return;
    }
    // 播报队列空了一大截还没新音频：服务端这一段的 end_session 多半丢在半开
    // 的 4G 连接里了（下发不报错、设备收不到）。自己回待机，别卡在“说话”。
    ESP_LOGW(TAG, "播报队列空了 %d 秒仍无新音频，自动回待机", kSpeakingIdleTimeoutMs / 1000);
    speaking_idle_since_ = kNone;
    SetDeviceState(kDeviceStateIdle);
}

void Application::SetListeningMode(ListeningMode mode) {
    listening_mode_ = mode;
    SetDeviceState(kDeviceStateListening);
}
void Application::SetDeviceState(DeviceState state) {
    if (device_state_ == state) {
        return;
    }
    
    clock_ticks_ = 0;
    auto previous_state = device_state_;
    if (state == kDeviceStateSpeaking && previous_state != kDeviceStateSpeaking) {
        speaking_started_at_ = std::chrono::steady_clock::now();
        // 抢话采样随播报一起开始：每 60ms 累计一次 VAD 有声时长
        barge_voiced_ms_ = 0;
        barge_silent_ms_ = 0;
        barge_last_tick_ = speaking_started_at_;
        // 单工形态播报期没有 AFE、没有本地 VAD，抢话采样根本不启动
        if (!simplex_mode_ && barge_in_timer_handle_ != nullptr) {
            esp_timer_stop(barge_in_timer_handle_);
            esp_timer_start_periodic(barge_in_timer_handle_, kBargeInTickIntervalUs);
        }
        // 能进入播报说明链路是通的，重连计数清零
        reconnect_attempts_ = 0;
    } else if (previous_state == kDeviceStateSpeaking && state != kDeviceStateSpeaking) {
        // 已经离开播报（本地打断或播完），停掉抢话采样
        if (barge_in_timer_handle_ != nullptr) {
            esp_timer_stop(barge_in_timer_handle_);
        }
        barge_voiced_ms_ = 0;
        barge_silent_ms_ = 0;
    }
    if (previous_state == kDeviceStateListening && state != kDeviceStateListening) {
        // 离开聆听就停掉单工超时看门狗
        if (listen_timeout_timer_handle_ != nullptr) {
            esp_timer_stop(listen_timeout_timer_handle_);
        }
    }
    device_state_ = state;
    ESP_LOGI(TAG, "STATE: %s", STATE_STRINGS[device_state_]);
    // 播报期间不再上传麦克风音频：4G 上连续发几十秒会偶发 Ml307Tcp 发送失败，
    // 失败即整条 WebSocket 断开（播报中掉线回待机）。AEC/VAD 仍在本地运行，
    // 用户一开口就能按下面的 CheckBargeIn 本地打断。
    audio_service_.SetUploadPaused(state == kDeviceStateSpeaking);

    // Send the state change event
    DeviceStateEventManager::GetInstance().PostStateChangeEvent(previous_state, state);

    auto& board = Board::GetInstance();
    auto display = board.GetDisplay();
    auto led = board.GetLed();
    led->OnStateChanged();
    switch (state) {
        case kDeviceStateStarting: {
            display->SetStatus(Lang::Strings::INITIALIZING);
            display->SetEmotion("error");
            break;
        }
        case kDeviceStateWifiConfiguring: {
            display->SetStatus(Lang::Strings::WIFI_CONFIG_MODE);
            display->SetEmotion("error");
            break;
        }
        case kDeviceStateUnknown:
        case kDeviceStateIdle:
            display->SetStatus(Lang::Strings::STANDBY);
            display->SetEmotion("neutral");
            display->SetChatMessage("system", "");
            audio_service_.EnableVoiceProcessing(false);
            audio_service_.EnableWakeWordDetection(true);
            break;
        case kDeviceStateConnecting:
            display->SetStatus(Lang::Strings::CONNECTING);
            display->SetEmotion("neutral");
            display->SetChatMessage("system", "");
            break;
        case kDeviceStateListening:
            display->SetStatus(Lang::Strings::LISTENING);
            display->SetEmotion("neutral");

            // Make sure the audio processor is running
            if (!audio_service_.IsAudioProcessorRunning()) {
                // Send the start listening command
                protocol_->SendStartListening(listening_mode_);
                audio_service_.EnableVoiceProcessing(true);
                audio_service_.EnableWakeWordDetection(false);
            }
            // 单工：manual 模式下服务端不会自己收尾，这里兜一个"5 秒无有效语音
            // 就自动结束本轮"，避免用户按了 BOOT 不说话、或说完忘了按键时
            // 麦克风一直开着往上送环境音。
            if (simplex_mode_ && listen_timeout_timer_handle_ != nullptr) {
                last_voice_at_ = std::chrono::steady_clock::now();
                esp_timer_stop(listen_timeout_timer_handle_);
                esp_timer_start_periodic(listen_timeout_timer_handle_, kSimplexListenTickIntervalUs);
            }
            break;
        case kDeviceStateSpeaking:
            display->SetStatus(Lang::Strings::SPEAKING);

            if (simplex_mode_) {
                // 单工：播报期 AFE 全关——不取麦克风、不跑 AEC/VAD/NS，
                // 既省 CPU 又彻底避免"环境噪音、旁边人说话"触发打断。
                // 打断只认 BOOT 键（见 ToggleChatState 的 Speaking 分支）。
                audio_service_.EnableVoiceProcessing(false);
                audio_service_.EnableWakeWordDetection(false);
                audio_service_.ResetDecoder();
            } else {
                // 播报期间必须保持 AFE 运行：本地语音打断完全依赖它的 VAD。
                // 原来在非 Realtime 模式会关掉处理，导致播报中说任何话都没有反应。
                // 上行音频已由 SetUploadPaused(true) 停掉，这里只跑本地处理，不占网络。
                audio_service_.EnableVoiceProcessing(true);
                audio_service_.EnableWakeWordDetection(false);
                audio_service_.ResetDecoder();
            }
            break;
        case kDeviceStateActivating: {
            display->SetEmotion("error");
            break;
        }
        default:
            // Do nothing
            break;
    }
}

void Application::Reboot() {
    ESP_LOGI(TAG, "Rebooting...");
    // Disconnect the audio channel
    if (protocol_ && protocol_->IsAudioChannelOpened()) {
        protocol_->CloseAudioChannel();
    }
    protocol_.reset();
    audio_service_.Stop();

    vTaskDelay(pdMS_TO_TICKS(1000));
    esp_restart();
}

bool Application::UpgradeFirmware(Ota& ota, const std::string& url) {
    auto& board = Board::GetInstance();
    auto display = board.GetDisplay();
    
    // Use provided URL or get from OTA object
    std::string upgrade_url = url.empty() ? ota.GetFirmwareUrl() : url;
    std::string version_info = url.empty() ? ota.GetFirmwareVersion() : "(Manual upgrade)";
    
    // Close audio channel if it's open
    if (protocol_ && protocol_->IsAudioChannelOpened()) {
        ESP_LOGI(TAG, "Closing audio channel before firmware upgrade");
        protocol_->CloseAudioChannel();
    }
    ESP_LOGI(TAG, "Starting firmware upgrade from URL: %s", upgrade_url.c_str());
    
    Alert(Lang::Strings::OTA_UPGRADE, Lang::Strings::UPGRADING, "download", Lang::Sounds::OGG_UPGRADE);
    vTaskDelay(pdMS_TO_TICKS(3000));

    SetDeviceState(kDeviceStateUpgrading);
    
    std::string message = std::string(Lang::Strings::NEW_VERSION) + version_info;
    display->SetChatMessage("system", message.c_str());

    board.SetPowerSaveMode(false);
    audio_service_.Stop();
    vTaskDelay(pdMS_TO_TICKS(1000));

    bool upgrade_success = ota.StartUpgradeFromUrl(upgrade_url, [display](int progress, size_t speed) {
        std::thread([display, progress, speed]() {
            char buffer[32];
            snprintf(buffer, sizeof(buffer), "%d%% %uKB/s", progress, speed / 1024);
            display->SetChatMessage("system", buffer);
        }).detach();
    });

    if (!upgrade_success) {
        // Upgrade failed, restart audio service and continue running
        ESP_LOGE(TAG, "Firmware upgrade failed, restarting audio service and continuing operation...");
        audio_service_.Start(); // Restart audio service
        board.SetPowerSaveMode(true); // Restore power save mode
        Alert(Lang::Strings::ERROR, Lang::Strings::UPGRADE_FAILED, "circle_xmark", Lang::Sounds::OGG_EXCLAMATION);
        vTaskDelay(pdMS_TO_TICKS(3000));
        return false;
    } else {
        // Upgrade success, reboot immediately
        ESP_LOGI(TAG, "Firmware upgrade successful, rebooting...");
        display->SetChatMessage("system", "Upgrade successful, rebooting...");
        vTaskDelay(pdMS_TO_TICKS(1000)); // Brief pause to show message
        Reboot();
        return true;
    }
}

void Application::WakeWordInvoke(const std::string& wake_word) {
    if (!protocol_) {
        return;
    }


    audio_service_.EncodeWakeWord();

    if (!protocol_->IsAudioChannelOpened()) {
        SetDeviceState(kDeviceStateConnecting);
        if (!protocol_->OpenAudioChannel()) {
            // 连接失败，设置表情为error
            auto display = Board::GetInstance().GetDisplay();
            if (display != nullptr) {
                display->SetEmotion("error");
            }
            audio_service_.EnableWakeWordDetection(true);
            return;
        }
    }

    ESP_LOGI(TAG, "Wake word detected: %s", wake_word.c_str());
#if CONFIG_USE_AFE_WAKE_WORD || CONFIG_USE_CUSTOM_WAKE_WORD
    // Encode and send the wake word data to the server
    while (auto packet = audio_service_.PopWakeWordPacket()) {
        protocol_->SendAudio(std::move(packet));
    }
    // Set the chat state to wake word detected
    protocol_->SendWakeWordDetected(wake_word);
    SetListeningMode(GetDefaultListeningMode());
#else
    SetListeningMode(GetDefaultListeningMode());
    // Play the pop up sound to indicate the wake word is detected
    audio_service_.PlaySound(Lang::Sounds::OGG_POPUP);
#endif
}

bool Application::CanEnterSleepMode() {
    if (device_state_ != kDeviceStateIdle) {
        return false;
    }

    if (protocol_ && protocol_->IsAudioChannelOpened()) {
        return false;
    }

    if (!audio_service_.IsIdle()) {
        return false;
    }

    // Now it is safe to enter sleep mode
    return true;
}

void Application::SendMcpMessage(const std::string& payload) {
    if (protocol_ == nullptr) {
        return;
    }

    // Make sure you are using main thread to send MCP message
    if (xTaskGetCurrentTaskHandle() == main_event_loop_task_handle_) {
        protocol_->SendMcpMessage(payload);
    } else {
        Schedule([this, payload = std::move(payload)]() {
            protocol_->SendMcpMessage(payload);
        });
    }
}

void Application::SetAecMode(AecMode mode) {
    aec_mode_ = mode;
    Settings settings("aec", true);
    settings.SetInt("mode", static_cast<int32_t>(aec_mode_));
    Schedule([this]() {
        auto& board = Board::GetInstance();
        auto display = board.GetDisplay();
        switch (aec_mode_) {
        case kAecOff:
            audio_service_.EnableDeviceAec(false);
            display->ShowNotification(Lang::Strings::RTC_MODE_OFF);
            audio_service_.PlaySound(Lang::Sounds::OGG_AEC_OFF);
            break;
        case kAecOnServerSide:
            audio_service_.EnableDeviceAec(false);
            display->ShowNotification(Lang::Strings::RTC_MODE_ON);
            audio_service_.PlaySound(Lang::Sounds::OGG_AEC_ON);
            break;
        case kAecOnDeviceSide:
            audio_service_.EnableDeviceAec(true);
            // AEC 在两种形态下都是常开的，但"语音打断"只在现形态有效：
            // 单工形态播报期 AFE 全关、只能按 BOOT 打断，开机提示音不能
            // 再报"语音打断已开启"，否则和实际行为矛盾。
            if (simplex_mode_) {
                display->ShowNotification("BOOT键切换已启用");
                audio_service_.PlaySound(Lang::Sounds::OGG_AEC_OFF);
            } else {
                display->ShowNotification(Lang::Strings::RTC_MODE_ON);
                audio_service_.PlaySound(Lang::Sounds::OGG_AEC_ON);
            }
            break;
        }

        // Re-apply output volume so AEC-mode-dependent scaling takes effect immediately.
        if (auto codec = board.GetAudioCodec(); codec) {
            codec->SetOutputVolume(codec->output_volume());
        }

        // If the AEC mode is changed, close the audio channel
        if (protocol_ && protocol_->IsAudioChannelOpened()) {
            protocol_->CloseAudioChannel();
        }
    });
}

void Application::SetSimplexMode(bool enabled) {
    if (simplex_mode_ == enabled) {
        return;
    }
    simplex_mode_ = enabled;
    Settings settings("simplex", true);
    settings.SetBool("enabled", enabled);
    ESP_LOGI(TAG, "BOOT 键切换形态：%s", enabled ? "启用" : "停止");

    Schedule([this, enabled]() {
        auto& board = Board::GetInstance();
        auto display = board.GetDisplay();
        // 模式决定"播报期跑不跑 AFE""聆听怎么结束"，会话中途切换没有意义：
        // 直接收尾回待命，避免两种语义混在同一条会话里。
        if (device_state_ == kDeviceStateListening || device_state_ == kDeviceStateSpeaking) {
            if (protocol_) {
                if (device_state_ == kDeviceStateListening) {
                    protocol_->SendStopListening();
                } else {
                    protocol_->SendAbortSpeaking(kAbortReasonNone);
                }
            }
            audio_service_.ResetDecoder();
            SetDeviceState(kDeviceStateIdle);
        }
        // 两种形态都要求设备侧 AEC 常开：单工播报期整个 AFE 都不跑，
        // 聆听期必须靠 AEC 消掉上一轮播报的残留回声。
        audio_service_.EnableDeviceAec(true);
        if (display != nullptr) {
            display->ShowNotification(enabled ? "已启用BOOT键切换" : "已停止BOOT键切换");
        }
    });
}

void Application::PlaySound(const std::string_view& sound) {
    audio_service_.PlaySound(sound);
}
