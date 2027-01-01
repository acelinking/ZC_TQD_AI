#ifndef AUDIO_SERVICE_H
#define AUDIO_SERVICE_H

#include <memory>
#include <deque>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <mutex>

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/event_groups.h>
#include <esp_timer.h>
#include <model_path.h>

#include <opus_encoder.h>
#include <opus_decoder.h>
#include <opus_resampler.h>

#include "audio_codec.h"
#include "audio_processor.h"
#include "processors/audio_debugger.h"
#include "wake_word.h"
#include "protocol.h"


/*
 * There are two types of audio data flow:
 * 1. (MIC) -> [Processors] -> {Encode Queue} -> [Opus Encoder] -> {Send Queue} -> (Server)
 * 2. (Server) -> {Decode Queue} -> [Opus Decoder] -> {Playback Queue} -> (Speaker)
 *
 * We use one task for MIC / Speaker / Processors, and one task for Opus Encoder / Opus Decoder.
 * 
 * Decode Queue and Send Queue are the main queues, because Opus packets are quite smaller than PCM packets.
 * 
 */

#define OPUS_FRAME_DURATION_MS 60
/* 编码队列原来只有 2 帧（120ms），网络或解码一波动就满；满了之后 AFE 取数任务
   会在 PushTaskToEncodeQueue 里同步等 2 秒，期间 feed 环冲区必然溢出、
   麦克风音频成片丢失（串口大量 "Ringbuffer of AFE(FEED) is full"）。
   16 帧约 1 秒 PCM（约 30KB），足够吸收抖动。
   抢话补发一次要压入 1.5 秒预录（25 帧），16 帧装不下、每个还要最多等 300ms，
   累计能把主任务拖住好几秒（表现就是"打断后设备卡死"），因此放大到 32 帧：
   25 帧预录可一次入队，不触发等待。 */
#define MAX_ENCODE_TASKS_IN_QUEUE 32
#define MAX_PLAYBACK_TASKS_IN_QUEUE 2
/* 下行解码缓冲按 14.4 秒（240 帧）准备：公网 Wi-Fi 抖动时数据会在 TCP 里攒成
   突发一次性到达，原来 2.4 秒的缓冲一冲就满，满了直接丢帧；丢帧后 Opus 预测
   状态断开，听感就是两个字之间“叭”一声（爆音）加一次短停顿。 */
#define MAX_DECODE_PACKETS_IN_QUEUE (14400 / OPUS_FRAME_DURATION_MS)
#define MAX_SEND_PACKETS_IN_QUEUE (2400 / OPUS_FRAME_DURATION_MS)
#define AUDIO_TESTING_MAX_DURATION_MS 10000
#define MAX_TIMESTAMPS_IN_QUEUE 3

#define AUDIO_POWER_TIMEOUT_MS 15000
#define AUDIO_POWER_CHECK_INTERVAL_MS 1000


#define AS_EVENT_AUDIO_TESTING_RUNNING      (1 << 0)
#define AS_EVENT_WAKE_WORD_RUNNING          (1 << 1)
#define AS_EVENT_AUDIO_PROCESSOR_RUNNING    (1 << 2)
#define AS_EVENT_PLAYBACK_NOT_EMPTY         (1 << 3)

struct AudioServiceCallbacks {
    std::function<void(void)> on_send_queue_available;
    std::function<void(const std::string&)> on_wake_word_detected;
    std::function<void(bool)> on_vad_change;
    std::function<void(void)> on_audio_testing_queue_full;
};


enum AudioTaskType {
    kAudioTaskTypeEncodeToSendQueue,
    kAudioTaskTypeEncodeToTestingQueue,
    kAudioTaskTypeDecodeToPlaybackQueue,
};

struct AudioTask {
    AudioTaskType type;
    std::vector<int16_t> pcm;
    uint32_t timestamp;
};

struct DebugStatistics {
    uint32_t input_count = 0;
    uint32_t decode_count = 0;
    uint32_t encode_count = 0;
    uint32_t playback_count = 0;
};

class AudioService {
public:
    AudioService();
    ~AudioService();

    void Initialize(AudioCodec* codec);
    void Start();
    void Stop();
    void EncodeWakeWord();
    std::unique_ptr<AudioStreamPacket> PopWakeWordPacket();
    const std::string& GetLastWakeWord() const;
    bool IsVoiceDetected() const { return voice_detected_; }
    bool IsIdle();
    // 下行播放侧是否空着（不带麦克风上行队列）：播报看门狗用
    bool IsPlaybackIdle();
    bool IsWakeWordRunning() const { return xEventGroupGetBits(event_group_) & AS_EVENT_WAKE_WORD_RUNNING; }
    bool IsAudioProcessorRunning() const { return xEventGroupGetBits(event_group_) & AS_EVENT_AUDIO_PROCESSOR_RUNNING; }
    bool IsAfeWakeWord();

    void EnableWakeWordDetection(bool enable);
    void EnableVoiceProcessing(bool enable);
    void EnableAudioTesting(bool enable);
    void EnableDeviceAec(bool enable);
    // 播报期间暂停麦克风音频上行：4G 上连续发包会偶发 Ml307Tcp 发送失败，
    // 一旦失败整条 WebSocket 就被断开（实测播报中掉线回待机）。
    // 暂停只影响上行，AEC/VAD/唤醒词仍在本地运行，打断能力不受影响。
    // 进入暂停时同时丢掉已经编码好、排队待发的残留：实测播报开头仍会有
    // 约 2.4 秒（编码队列 16 帧 + 发送队列 40 帧）的存量继续往 4G 上灌，
    // 掉线窗口并没有真正关闭。
    void SetUploadPaused(bool paused);

    // 播报期间保留最近 1 秒麦克风音频：用户抢话时连这 1 秒一起补发，
    // 否则 VAD 确认前的那 250ms 会被丢掉，ASR 只收到半句（"第一个"变成"个"）
    void AppendPreroll(const std::vector<int16_t>& data);
    void FlushPrerollToEncodeQueue();

    void SetCallbacks(AudioServiceCallbacks& callbacks);

    bool PushPacketToDecodeQueue(std::unique_ptr<AudioStreamPacket> packet, bool wait = false);
    std::unique_ptr<AudioStreamPacket> PopPacketFromSendQueue();
    // 编码队列持续满时丢弃的麦克风帧数（取走即清零），用于发现网络发送卡死
    int TakeDroppedAudioFrames();
    // 解码队列满时丢弃的下行音频帧数（取走即清零）：丢帧会让播放出现爆音/少字
    int TakeDroppedDecodePackets();
    void PlaySound(const std::string_view& sound);
    bool ReadAudioData(std::vector<int16_t>& data, int sample_rate, int samples);
    void ResetDecoder();
    void SetModelsList(srmodel_list_t* models_list);

private:
    AudioCodec* codec_ = nullptr;
    AudioServiceCallbacks callbacks_;
    std::unique_ptr<AudioProcessor> audio_processor_;
    std::unique_ptr<WakeWord> wake_word_;
    std::unique_ptr<AudioDebugger> audio_debugger_;
    std::unique_ptr<OpusEncoderWrapper> opus_encoder_;
    std::unique_ptr<OpusDecoderWrapper> opus_decoder_;
    OpusResampler input_resampler_;
    OpusResampler reference_resampler_;
    OpusResampler output_resampler_;
    DebugStatistics debug_statistics_;
    srmodel_list_t* models_list_ = nullptr;

    EventGroupHandle_t event_group_;

    std::atomic<int> dropped_audio_frames_{0};
    std::atomic<int> dropped_decode_packets_{0};
    std::atomic<bool> upload_paused_{false};

    // 播报期的预录环：1.5 秒（16kHz 单声道，48 KB），优先放 PSRAM。
    // 抢话确认要 500ms、VAD 确认还要 ~250ms，1 秒只剩 250ms 余量，
    // 声音轻的用户会把话头挤出环外，所以放到 1.5 秒。
    static constexpr size_t kPrerollCapacity = 24000;
    int16_t* preroll_buf_ = nullptr;
    size_t preroll_write_ = 0;
    size_t preroll_count_ = 0;

    // Audio encode / decode
    TaskHandle_t audio_input_task_handle_ = nullptr;
    TaskHandle_t audio_output_task_handle_ = nullptr;
    TaskHandle_t opus_codec_task_handle_ = nullptr;
    std::mutex audio_queue_mutex_;
    std::condition_variable audio_queue_cv_;
    std::deque<std::unique_ptr<AudioStreamPacket>> audio_decode_queue_;
    std::deque<std::unique_ptr<AudioStreamPacket>> audio_send_queue_;
    std::deque<std::unique_ptr<AudioStreamPacket>> audio_testing_queue_;
    std::deque<std::unique_ptr<AudioTask>> audio_encode_queue_;
    std::deque<std::unique_ptr<AudioTask>> audio_playback_queue_;
    // For server AEC
    std::deque<uint32_t> timestamp_queue_;

    bool wake_word_initialized_ = false;
    bool audio_processor_initialized_ = false;
    bool voice_detected_ = false;
    bool service_stopped_ = true;
    bool audio_input_need_warmup_ = false;

    esp_timer_handle_t audio_power_timer_ = nullptr;
    std::chrono::steady_clock::time_point last_input_time_;
    std::chrono::steady_clock::time_point last_output_time_;

    void AudioInputTask();
    void AudioOutputTask();
    void OpusCodecTask();
    void PushTaskToEncodeQueue(AudioTaskType type, std::vector<int16_t>&& pcm,
                              int wait_ms = 300);
    void SetDecodeSampleRate(int sample_rate, int frame_duration);
    void CheckAndUpdateAudioPowerState();
};

#endif