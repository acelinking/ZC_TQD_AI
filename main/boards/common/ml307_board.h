#ifndef ML307_BOARD_H
#define ML307_BOARD_H

#include <memory>
#include <mutex>
#include <string>
#include <at_modem.h>
#include "board.h"


class Ml307Board : public Board {
protected:
    std::unique_ptr<AtModem> modem_;
    gpio_num_t tx_pin_;
    gpio_num_t rx_pin_;
    gpio_num_t dtr_pin_;

    virtual std::string GetBoardJson() override;

public:
    Ml307Board(gpio_num_t tx_pin, gpio_num_t rx_pin, gpio_num_t dtr_pin = GPIO_NUM_NC);
    virtual std::string GetBoardType() override;
    virtual void StartNetwork() override;
    virtual NetworkInterface* GetNetwork() override;
    virtual const char* GetNetworkStateIcon() override;
    virtual void SetPowerSaveMode(bool enabled) override;
    virtual AudioCodec* GetAudioCodec() override { return nullptr; }
    virtual std::string GetDeviceStatusJson() override;
    std::string GetIccid() const;
    // 模组自带 LBS（AT+MLBSLOC，method=40 走中移 OneOs，内置鉴权，不需要 apikey）
    std::string GetLbsJson();
    void RefreshLbs();

    // 周边 AP 列表：4G 板不上 Wi-Fi，但服务端要 BSSID+信号强度调腾讯 Wi-Fi 定位，
    // 开机时（4G 探测之前）扫一次，扫完释放 Wi-Fi 栈
    void RunWifiScan();
    std::string GetWifiScanJson();

    bool lbs_valid_ = false;
    double lbs_lng_ = 0.0;
    double lbs_lat_ = 0.0;
    int64_t lbs_at_us_ = 0;

    bool wifi_scan_done_ = false;
    std::mutex wifi_scan_mutex_;
    std::string wifi_scan_json_ = "[]";
};

#endif // ML307_BOARD_H
