#ifndef _APPLICATION_H_
#define _APPLICATION_H_

#include <freertos/FreeRTOS.h>
#include <freertos/event_groups.h>
#include <freertos/task.h>
#include <esp_timer.h>

#include <string>
#include <mutex>
#include <deque>
#include <memory>

#include "protocol.h"
#include "ota.h"
#include "audio_service.h"
#include "device_state_event.h"


#define MAIN_EVENT_SCHEDULE (1 << 0)
#define MAIN_EVENT_SEND_AUDIO (1 << 1)
#define MAIN_EVENT_WAKE_WORD_DETECTED (1 << 2)
#define MAIN_EVENT_VAD_CHANGE (1 << 3)
#define MAIN_EVENT_ERROR (1 << 4)
#define MAIN_EVENT_CHECK_NEW_VERSION_DONE (1 << 5)
#define MAIN_EVENT_CLOCK_TICK (1 << 6)


enum AecMode {
    kAecOff,
    kAecOnDeviceSide,
    kAecOnServerSide,
};

class Application {
public:
    static Application& GetInstance() {
        static Application instance;
        return instance;
    }
    // 删除拷贝构造函数和赋值运算符
    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    void Start();
    void MainEventLoop();
    DeviceState GetDeviceState() const { return device_state_; }
    bool IsVoiceDetected() const { return audio_service_.IsVoiceDetected(); }
    void Schedule(std::function<void()> callback);
    void SetDeviceState(DeviceState state);
    void Alert(const char* status, const char* message, const char* emotion = "", const std::string_view& sound = "");
    void DismissAlert();
    void AbortSpeaking(AbortReason reason);
    void ToggleChatState();
    void StartListening();
    void StopListening();
    void Reboot();
    void WakeWordInvoke(const std::string& wake_word);
    bool UpgradeFirmware(Ota& ota, const std::string& url = "");
    bool CanEnterSleepMode();
    void SendMcpMessage(const std::string& payload);
    void SetAecMode(AecMode mode);
    AecMode GetAecMode() const { return aec_mode_; }
    // 单工 BOOT 键切换形态：播报期 AFE 全关，打断/唤醒只认 BOOT 键
    void SetSimplexMode(bool enabled);
    bool IsSimplexMode() const { return simplex_mode_; }
    void PlaySound(const std::string_view& sound);
    AudioService& GetAudioService() { return audio_service_; }

private:
    Application();
    ~Application();

    std::mutex mutex_;
    std::deque<std::function<void()>> main_tasks_;
    std::unique_ptr<Protocol> protocol_;
    EventGroupHandle_t event_group_ = nullptr;
    esp_timer_handle_t clock_timer_handle_ = nullptr;
    esp_timer_handle_t barge_in_timer_handle_ = nullptr;
    // 掉线自动重连
    esp_timer_handle_t reconnect_timer_handle_ = nullptr;
    int reconnect_attempts_ = 0;
    // 主循环心跳：主任务被阻塞时由时钟定时器比对，长时间不推进就复位自愈
    volatile uint32_t main_loop_ticks_ = 0;
    // 进入播报态的时刻：播报刚开始的半秒里回声最强，不参与抢话判定
    std::chrono::steady_clock::time_point speaking_started_at_;
    // 抢话判定：播报期按 60ms 采样累计"有声"时长。短句说完就转静音，
    // 用一次性窗口必然漏掉"可以""是"这类两三个字的确认短语。
    int barge_voiced_ms_ = 0;
    int barge_silent_ms_ = 0;
    std::chrono::steady_clock::time_point barge_last_tick_;
    volatile DeviceState device_state_ = kDeviceStateUnknown;
    ListeningMode listening_mode_ = kListeningModeAutoStop;
    AecMode aec_mode_ = kAecOff;
    // 单工 BOOT 键切换形态（持久化在 NVS 的 simplex/enabled）
    bool simplex_mode_ = false;
    // 单工聆听超时：manual 模式下服务端不会自己收尾，靠这个看门狗兜底
    esp_timer_handle_t listen_timeout_timer_handle_ = nullptr;
    std::chrono::steady_clock::time_point last_voice_at_;
    // 播报看门狗：解码队列空着的起始时刻（服务端音频断了就给设备回待机）
    std::chrono::steady_clock::time_point speaking_idle_since_;
    std::string last_error_message_;
    AudioService audio_service_;

    bool has_server_time_ = false;
    bool aborted_ = false;
    int clock_ticks_ = 0;
    // 上行音频连续整秒丢帧的秒数：4G 抖动时只统计，连续多秒才判定卡死
    int audio_congestion_ticks_ = 0;
    TaskHandle_t check_new_version_task_handle_ = nullptr;
    TaskHandle_t main_event_loop_task_handle_ = nullptr;

    void OnWakeWordDetected();
    void CheckBargeIn();
    void CheckListenTimeout();
    void CheckSpeakingTimeout();
    ListeningMode GetDefaultListeningMode() const;
    void CheckNewVersion(Ota& ota);
    void CheckAssetsVersion();
    void ShowActivationCode(const std::string& code, const std::string& message);
    void SetListeningMode(ListeningMode mode);
};


class TaskPriorityReset {
public:
    TaskPriorityReset(BaseType_t priority) {
        original_priority_ = uxTaskPriorityGet(NULL);
        vTaskPrioritySet(NULL, priority);
    }
    ~TaskPriorityReset() {
        vTaskPrioritySet(NULL, original_priority_);
    }

private:
    BaseType_t original_priority_;
};

#endif // _APPLICATION_H_
