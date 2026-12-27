// QEMU 仿真板：不带 I2C/I2S/摄像头/ADC 外设，仅用于在 qemu-system-xtensa 中运行固件。
#include "board.h"
#include "audio_codec.h"
#include "esp_network.h"

#include <cstring>

#include <esp_eth.h>
#include <esp_eth_mac_openeth.h>
#include <esp_event.h>
#include <esp_log.h>
#include <esp_netif.h>
#include <freertos/FreeRTOS.h>
#include <freertos/event_groups.h>

#define TAG "QemuSimBoard"

namespace {

EventGroupHandle_t s_eth_events = nullptr;
constexpr EventBits_t kEthGotIpBit = BIT0;

void EthEventHandler(void* arg, esp_event_base_t base, int32_t id, void* data) {
    if (base == ETH_EVENT) {
        if (id == ETHERNET_EVENT_CONNECTED) {
            ESP_LOGI(TAG, "Ethernet link up");
        } else if (id == ETHERNET_EVENT_DISCONNECTED) {
            ESP_LOGW(TAG, "Ethernet link down");
        }
        return;
    }
    if (base == IP_EVENT && id == IP_EVENT_ETH_GOT_IP) {
        auto* event = static_cast<ip_event_got_ip_t*>(data);
        ESP_LOGI(TAG, "Got IP: " IPSTR, IP2STR(&event->ip_info.ip));
        if (s_eth_events != nullptr) {
            xEventGroupSetBits(s_eth_events, kEthGotIpBit);
        }
    }
}

// QEMU 不模拟 ES8311/ES7210，用静音编解码器撑起 AudioService。
class NullAudioCodec : public AudioCodec {
public:
    NullAudioCodec() {
        duplex_ = true;
        input_reference_ = false;
        input_sample_rate_ = 16000;
        output_sample_rate_ = 24000;
        input_channels_ = 1;
        output_channels_ = 1;
    }

    void Start() override {
        AudioCodec::Start();
        ESP_LOGI(TAG, "Null audio codec ready (I2S disabled)");
    }

protected:
    int Read(int16_t* dest, int samples) override {
        std::memset(dest, 0, samples * sizeof(int16_t));
        vTaskDelay(pdMS_TO_TICKS(20));
        return samples;
    }

    int Write(const int16_t* data, int samples) override {
        vTaskDelay(pdMS_TO_TICKS(20));
        return samples;
    }
};

}  // namespace

class QemuSimBoard : public Board {
private:
    NullAudioCodec codec_;
    EspNetwork network_;

    void InitEthernet() {
        s_eth_events = xEventGroupCreate();

        ESP_ERROR_CHECK(esp_netif_init());
        esp_netif_config_t netif_cfg = ESP_NETIF_DEFAULT_ETH();
        esp_netif_t* eth_netif = esp_netif_new(&netif_cfg);

        eth_mac_config_t mac_cfg = ETH_MAC_DEFAULT_CONFIG();
        eth_phy_config_t phy_cfg = ETH_PHY_DEFAULT_CONFIG();
        phy_cfg.autonego_timeout_ms = 100;

        esp_eth_mac_t* mac = esp_eth_mac_new_openeth(&mac_cfg);
        esp_eth_phy_t* phy = esp_eth_phy_new_dp83848(&phy_cfg);
        esp_eth_config_t eth_cfg = ETH_DEFAULT_CONFIG(mac, phy);

        esp_eth_handle_t eth_handle = nullptr;
        ESP_ERROR_CHECK(esp_eth_driver_install(&eth_cfg, &eth_handle));

        esp_eth_netif_glue_handle_t glue = esp_eth_new_netif_glue(eth_handle);
        ESP_ERROR_CHECK(esp_netif_attach(eth_netif, glue));

        ESP_ERROR_CHECK(esp_event_handler_register(ETH_EVENT, ESP_EVENT_ANY_ID,
                                                   &EthEventHandler, nullptr));
        ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_ETH_GOT_IP,
                                                   &EthEventHandler, nullptr));
        ESP_ERROR_CHECK(esp_eth_start(eth_handle));
    }

public:
    QemuSimBoard() {
        uuid_ = GenerateUuid();
    }

    std::string GetBoardType() override {
        return "qemu-sim";
    }

    AudioCodec* GetAudioCodec() override {
        return &codec_;
    }

    NetworkInterface* GetNetwork() override {
        return &network_;
    }

    void StartNetwork() override {
        ESP_LOGI(TAG, "Starting openeth network");
        InitEthernet();

        // 等待 DHCP，拿不到 IP 也继续启动，避免仿真环境直接卡死。
        EventBits_t bits = xEventGroupWaitBits(s_eth_events, kEthGotIpBit,
                                               pdFALSE, pdTRUE,
                                               pdMS_TO_TICKS(15000));
        if ((bits & kEthGotIpBit) == 0) {
            ESP_LOGW(TAG, "No IP within 15s, continue anyway");
        }
    }

    const char* GetNetworkStateIcon() override {
        return "";
    }

    void SetPowerSaveMode(bool enabled) override {
    }

    std::string GetBoardJson() override {
        return R"({"type":")" + GetBoardType() + R"(","name":"qemu-sim"})";
    }

    std::string GetDeviceStatusJson() override {
        return "{}";
    }
};

DECLARE_BOARD(QemuSimBoard);
