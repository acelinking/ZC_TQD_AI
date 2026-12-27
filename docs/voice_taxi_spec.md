# 语音打车链路规格书（设备端 / 网关 / 滴滴智能体）

- 文档版本：v1.0（按当前工作区代码整理，非设计稿）
- 事实来源：`main/`（设备固件）、`server/`（语音网关）、`C:\Users\admin\Trae\Didi`（打车智能体）的实际代码与 `.env`；所有阈值、字段名、日志文本均可回溯到代码
- 适用链路：设备语音 → 星辰 ASR → 滴滴智能体 → 星辰 TTS → 设备播报
- 敏感信息：`TELECOM_APP_KEY`、`CHAT_API_KEY`、`DIDI_LLM_API_KEY` 在本文只保留前缀，实际值在各自 `.env`

---

## 1. 系统总览

### 1.1 拓扑

```
┌──────────────────────────┐        wss (公网)        ┌────────────────────────────┐
│  设备 zhengchen-qudou     │  dialect.icyes.net/      │  cloudflared 隧道           │
│  ESP32-S3 / 4G+WiFi        │  xiaozhi/v1/  ────────▶  │  → 127.0.0.1:8000           │
│  ES7210 麦克风 + ES8311 喇叭│ ◀──────── 下行 Opus ──── │  语音网关 server/app.py     │
└──────────────────────────┘                          └──────────┬─────────────────┘
         │ 语音（近场）                                              │ HTTP JSON
         │                                                          ▼
         │                                          ┌────────────────────────────┐
         └──────────── 语音 ──────────────────────▶  │  滴滴打车智能体 didi_taxi    │
                                                    │  FastAPI :8100              │
                                                    │  /v1/chat-messages          │
                                                    └───────┬──────────┬─────────┘
                                                            │          │
                                                  MCP tools│          │OpenAI 兼容
                                                            ▼          ▼
                                                   滴滴 MCP 服务    tokenplus
                                                   (prod/sandbox)  deepseek-v4.1-flash
```

星辰（天翼云 MaaS）两个接口由网关直接调用，不在图上：

- ASR：`wss://api-maas.teleai.com.cn/aipaas/voice/v1/realtimeAsrMultiZk/asr`（`.env` 的 `TELECOM_ASR_PATH`）
- TTS：`wss://api-maas.teleai.com.cn/aipaas/voice/v1/tts/supernaturalrt`（`TELECOM_TTS_PATH`，bearer 鉴权）

### 1.2 组件与端口

| 组件 | 位置 | 进程/端口 | 启动方式 | 日志 |
|---|---|---|---|---|
| 设备固件 | `main/`（板型 `zhengchen-qudou`） | ESP32-S3 | 烧录 | 串口（`tools/capture_serial.py`） |
| 语音网关 | `server/` | `0.0.0.0:8000` | 计划任务 `ZC_VoiceGateway` → `server\launch_gateway.ps1` | `server\gateway.log`（stderr）、`server\gateway.access.log` |
| 打车智能体 | `C:\Users\admin\Trae\Didi` | `0.0.0.0:8100` | 计划任务 `ZC_DidiService` → `Didi\launch_didi.ps1` | `Didi\didi.log`（stderr） |
| 公网入口 | cloudflared | `dialect.icyes.net` → `127.0.0.1:8000` | 独立进程 | cloudflared 自身日志 |

两个计划任务实测状态均为 `Running`、`Logon Mode: Interactive only`。启动脚本必须写成单行命令（PowerShell 5.1 反引号续行会失败）。

### 1.3 端到端时序（正常一次叫车）

```
设备          网关(8000)         星辰 ASR        滴滴(8100)        星辰 TTS
 │  唤醒"小美同学" │                    │                │                 │
 │──listen start─▶│                    │                │                 │
 │──Opus 上行────▶│──16k PCM 实时推───▶│                │                 │
 │                │◀──中间/终稿文本────│                │                 │
 │◀──stt 文本─────│ (仅用于设备屏显)                     │                 │
 │                │──POST query──────────────────────▶  │                 │
 │                │                    │   intent→MCP   │                 │
 │                │◀──────────────────answer 文本──────│                 │
 │◀──tts start────│──synthesize(text)──────────────────────────────────────▶│
 │◀──sentence_start(text)             │                │                 │
 │◀──Opus 帧（按 60ms 匀速）           │                │                 │
 │  播报中用户插话 │                    │                │                 │
 │──Opus 上行────▶│ 能量判抢话 → tts stop(interrupt)     │                 │
 │                │ 作废旧轮次 → 新一轮进入            │                 │
 │◀──tts stop─────│                    │                │                 │
```

---

## 2. 设备端规格（固件）

### 2.1 运行环境与板级

| 项 | 值 | 依据 |
|---|---|---|
| 芯片 | `esp32s3` | `sdkconfig: CONFIG_IDF_TARGET` |
| 板型 | `ZHENGCHEN_QUDOU` | `sdkconfig: CONFIG_BOARD_TYPE_ZHENGCHEN_QUDOU` |
| 网络 | 双网络板，WiFi + ML307 4G 模组 | `DualNetworkBoard(ML307_TX_PIN, ML307_RX_PIN)` |
| 音频编解码 | ES8311（DAC 输出）+ ES7210（ADC 麦克风阵列） | `config.h: AUDIO_CODEC_ES8311_ADDR / ES7210_ADDR` |
| IO 扩展 | PCA9557 @ 0x19：IO0 LCD、IO1 功放、IO2 相机电源、IO3/IO4 音量键、IO5 关机、IO6 充电检测 | `zhengchen_qudou.cc: Pca9557` |
| 显示屏 | ST7789 320×240（SPI3，80MHz） | `config.h` + `InitializeSt7789Display()` |
| 摄像头 | 代码存在但**默认不实例化**（`camera_ = nullptr`，为省内部 RAM） | `InitializeCamera()` 注释 |
| 语言 | `zh-CN` | `CONFIG_LANGUAGE_ZH_CN=y` |

### 2.2 音频参数

| 项 | 值 | 依据 |
|---|---|---|
| 采样率（ADC/DAC） | 输入 24000 / 输出 24000 | `config.h: AUDIO_INPUT_SAMPLE_RATE / AUDIO_OUTPUT_SAMPLE_RATE` |
| 参考通道 | 开启（`AUDIO_INPUT_REFERENCE true`） | 同上 |
| 设备侧 AEC | **开启**，`AEC_MODE_VOIP_HIGH_PERF`，AFE 类型 VC / HIGH_PERF | `CONFIG_USE_DEVICE_AEC=y`；`afe_audio_processor.cc` |
| 服务端 AEC | 未启用（无 `CONFIG_USE_SERVER_AEC`），hello 里不带 `features.aec` | `websocket_protocol.cc: GetHelloMessage()` |
| 降噪 / VAD | NSNET 降噪模型 + WebRTC VAD（`CONFIG_SR_NSN_WEBRTC / SR_VADN_WEBRTC`） | `afe_audio_processor.cc` |
| Opus 帧长 | 60 ms | `audio_service.h: OPUS_FRAME_DURATION_MS 60` |
| 上行声明 | `format=opus, sample_rate=16000, channels=1, frame_duration=60` | `GetHelloMessage()` |
| 下行采样率 | 跟随服务端 hello：网关下发 `sample_rate=24000`，与设备输出一致，**不重采样** | `ParseServerHello()`、网关 `server_hello()` |

### 2.3 唤醒

| 项 | 值 |
|---|---|
| 引擎 | AFE Wake Word（`CONFIG_USE_AFE_WAKE_WORD=y`） |
| 唤醒词 | 小美同学（`CONFIG_SR_WN_WN9_XIAOMEITONGXUE_TTS=y`，量化模型） |
| 唤醒后动作 | 发 `listen detect`（带唤醒词文本）→ 进入 Listening |

网关对 `listen/detect` 不做处理（只处理 `state=start/stop`），因此唤醒词不会被误当成叫车需求。

### 2.4 通信协议（小智 WebSocket v3）

握手：

1. 设备 `GET /xiaozhi/ota/` 取回 `websocket.url / token / version`（当前 `version=3`，`PROTOCOL_VERSION=3`）。
2. 建 WS，带请求头 `Protocol-Version`、`Device-Id`（MAC）、`Client-Id`（板子 UUID）、可选 `Authorization: Bearer <token>`。
3. 设备发 `hello`（见下），**10 秒内**必须收到服务端 `hello`，否则报 `SERVER_TIMEOUT`。

设备 hello：

```json
{"type":"hello","version":3,"features":{"mcp":true},"transport":"websocket",
 "audio_params":{"format":"opus","sample_rate":16000,"channels":1,"frame_duration":60}}
```

服务端 hello（网关 `xiaozhi_protocol.server_hello`）：

```json
{"type":"hello","transport":"websocket","session_id":"<uuid hex>",
 "audio_params":{"format":"opus","sample_rate":24000,"channels":1,"frame_duration":60}}
```

上行 JSON（设备 → 网关）：

| type | state | 附带 | 含义 |
|---|---|---|---|
| `listen` | `detect` | `text=唤醒词` | 唤醒（网关忽略） |
| `listen` | `start` | `mode=realtime\|auto\|manual` | 开始聆听（设备侧 AEC 开启 → `realtime`） |
| `listen` | `stop` | — | 停止聆听 |
| `abort` | — | `reason=wake_word_detected` | 设备本地打断播报 |
| `mcp` | — | `payload` | 设备工具消息（网关未使用） |

下行 JSON（网关 → 设备）：

| type | 字段 | 设备行为 |
|---|---|---|
| `tts` `state=start` | — | Idle/Listening → Speaking |
| `tts` `state=sentence_start` | `text` | 屏幕显示助手文本 |
| `tts` `state=stop` | `reason=interrupt` | 结束播报；`interrupt` 时 **清空解码队列**（`ResetDecoder()`） |
| `stt` | `text` | 屏幕显示用户文本 |
| `system` | `command=end_session` | 回 Idle，**保留 WS 连接** |
| `system` | `command=ping` | 只刷新超时计时（保活） |
| `system` | `command=reboot` | 重启 |

二进制音频帧（v3）：

```
type(u8)=0 | reserved(u8)=0 | payload_size(u16, 大端) | opus payload
```

### 2.5 设备状态机与缓冲

| 状态 | 说明 |
|---|---|
| `starting / activating` | 启动、激活（OTA 检查） |
| `idle` | 待机，唤醒词监听 |
| `connecting` | 正在打开音频通道 |
| `listening` | 上行音频 + 屏幕显示 |
| `speaking` | 仅此状态才把下行音频推进解码队列 |

关键缓冲与超时：

- 解码队列 `MAX_DECODE_PACKETS_IN_QUEUE = 14400 / 60 = 240` 帧 ≈ **14.4 秒**；`OnIncomingAudio` 用 `PushPacketToDecodeQueue(packet)`（默认 `wait=false`），**队满即丢弃**并累加 `dropped_decode_packets_`。网关侧 `app.py` 注释写的“40 帧（2.4 秒）”是早期固件的值，当前代码以 240 帧为准；网关仍按 0.99 倍实时节流推送。
- 通道空闲超时：`Protocol::IsTimeout()` = **120 秒**无任何入包即判超时；网关每 50 秒发一次 `system ping` 刷新。
- 播放中收到 `end_session` 或 `tts stop(interrupt)` 都清解码队列，避免“该停不停”。

### 2.6 交互按键

| 按键 | 行为 |
|---|---|
| BOOT（GPIO48）单 click | `ToggleChatState()`：Idle→开始对话 / Speaking→打断 / Listening→停止 |
| CAM（GPIO46）单 click | 结束当前对话 → 摄像头预览 / 拍照分析（摄像头已禁用则无实际动作） |
| CAM 长按 | 显示/隐藏设置页；预览中则切换前后镜头 |
| 音量 + / −（PCA9557 IO3/IO4） | 音量 ±10，范围 0~100；设置页可见时交给设置页处理 |
| 电量 | 0% 持续 5 秒 → PCA9557 IO5 拉高 50ms 关机 |

### 2.7 设备端已知约束

1. **无 GPS**：设备不定位，网关 `.env` 的 `AGENT_DEVICE_LOCATION` 留空，位置只能来自用户口述。
2. 上行固定 16 kHz 单声道；下行 24 kHz。二者不一致会告警“可能产生失真”。
3. 喇叭音量、麦克风增益均为设备本地行为，网关无法读取设备音量。
4. 设备不具备 ASR/TTS 能力，全部依赖网关。

---

## 3. 语音网关规格（`server/`，:8000）

### 3.1 模块结构

| 文件 | 职责 |
|---|---|
| `app.py` | FastAPI 应用、OTA、WebSocket 会话 `DeviceSession`、VAD/抢话、TTS 合成与下发、收尾 |
| `config.py` | 全部配置项（`.env` → `Config`） |
| `xiaozhi_protocol.py` | 小智 JSON 消息与二进制帧打包/解包（v1/v2/v3） |
| `audio/opus_codec.py` | 16k 解码器、24k 流式编码器（60ms 定长 + 尾帧补静音） |
| `telecom/asr.py` | 星辰实时 ASR 会话（推流、收尾、错误码） |
| `telecom/tts.py` | 星辰流式 TTS 客户端（全进程单连接、串行、重试） |
| `telecom/auth.py` | `teleai-cloud-auth-v1` 签名 / bearer 鉴权 |
| `telecom/ws_util.py` | websockets 12/13 参数兼容、URL 与签名 path 拆分 |
| `agent/__init__.py` | 智能体路由：`AGENT_MODE=llm` 走在线模型，`http` 走滴滴 |
| `agent/llm.py` | OpenAI 兼容流式对话（带会话上下文） |
| `agent/didi.py` | 滴滴 `/v1/chat-messages` 客户端 + 播放文本清洗 |
| `prompts/didi_agent.md` | `AGENT_MODE=llm` 时的系统提示词 |

### 3.2 HTTP / WebSocket 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET/POST | `/xiaozhi/ota/`、`/xiaozhi/ota` | 返回 `websocket{url,token,version}` 与 `server_time` |
| WS | `/xiaozhi/v1/`、`/xiaozhi/v1` | 设备音频通道 |
| — | 首条消息必须是 `hello`，10 秒超时 | 否则抛错断开 |

设备标识取 `device-id` 请求头；为空时回退 `hello.client_id`。

### 3.3 配置项（`server/.env`）

| 键 | 当前值/默认 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8000` | 监听 |
| `PUBLIC_WS_URL` | `wss://dialect.icyes.net/xiaozhi/v1/` | 下发给设备的 OTA 地址 |
| `WS_TOKEN` | 空 | 非空时设备需带 Bearer |
| `PROTOCOL_VERSION` | `3` | 二进制帧格式 |
| `TELECOM_APP_ID` | `a05c46…`（已配置） | 星辰 AppID |
| `TELECOM_APP_KEY` | `sk-r3A8…`（已配置） | 星辰密钥 |
| `TELECOM_REGION` | `QG` | 签名 region |
| `TELECOM_ASR_PATH` | 完整 wss URL | ASR 端点（允许填完整 URL） |
| `TELECOM_TTS_PATH` | 完整 wss URL | TTS 端点 |
| `TELECOM_AUTH_MODE` | `bearer` | `bearer` 时 TTS 只发 `req_id+text`，且不读握手包 |
| `TELECOM_TTS_VOICE` | `cixingnan` | 音色（sign 模式才发送） |
| `TELECOM_TTS_SAMPLE_RATE` | `24000` | 合成与下发采样率 |
| `TELECOM_TTS_SPEECH_RATE` / `TELECOM_TTS_VOLUME` | `1.0` / `50` | 语速、音量（sign 模式） |
| `TELECOM_AUTH_TTL` | `300` | 签名有效期 |
| `TELECOM_TTS_MIN_INTERVAL` | `0.0` | 两次合成最小间隔 |
| `AGENT_MODE` | `http` | `llm`=在线模型，`http`=滴滴 |
| `AGENT_URL` | `http://127.0.0.1:8100/v1/chat-messages` | 滴滴接口 |
| `AGENT_TIMEOUT` | `90` | 滴滴超时（LLM+多次 MCP） |
| `AGENT_ENV` | `prod` | sandbox 只回北京样例数据，联调必须 prod |
| `AGENT_AUTO` | `0` | 0=先报价让用户选 |
| `AGENT_DRY_RUN` | `0` | 0=真实下单 |
| `AGENT_YES` | `0` | 0=必须确认才发单/取消 |
| `AGENT_DEVICE_LOCATION` / `AGENT_CITY` | 空 | 设备无定位，交给对话追问 |
| `CHAT_BASE_URL` / `CHAT_MODEL` | `https://api.tokenplus.cn/v1` / `deepseek/deepseek-v4.1-flash-1214` | `AGENT_MODE=llm` 时使用 |
| `CHAT_EXTRA_BODY` | `{"reasoning_effort":"none"}` | 关闭推理输出，避免 `content` 为空 |
| `CHAT_HISTORY_TURNS` | `6` | 在线模型保留轮数 |
| `TELECOM_MOCK` / `AGENT_MOCK` | `0` / `0` | 本地联调开关 |

### 3.4 会话与轮次模型

`DeviceSession` 每个 WS 连接一个实例，核心状态：

| 字段 | 语义 |
|---|---|
| `session_id` | 网关侧会话 id（uuid4 hex），同时用作滴滴侧的 key |
| `turn_id` | 轮次编号。用户每开口一次/每次 `listen start` 自增；旧轮次的回复全部作废 |
| `_playback_id` | 播报代号，打断时自增，正在合成的段落立即退出 |
| `listening` / `speaking` / `ended` | 通道状态 |
| `last_activity` | 最后一次有效活动（ASR 出字、智能体回复、播报结束、检测到人声） |
| `_vad_*` | 服务端 VAD 状态（是否在说、最后有声时间、本句峰值、是否已收尾） |
| `pending_replies` | 正在生成的回复数 |
| `_device_lag` | 设备播放落后下发的那一截（收尾前要等它播完） |
| `conversation_done` | 智能体标记订单已结束（`awaiting_input=false`），播完最后一句就回待机 |

### 3.5 上行处理

1. 二进制 → `unpack_audio(v3)` → Opus 解码为 16k/16bit 单声道 PCM。
2. ASR 未就绪时缓存到 `pending_pcm`（上限 10 秒），会话建立后一次性补推。
3. 交付 `TelecomAsrSession.push_pcm()`。
4. 同时做能量 VAD（`_track_speech`）。

**服务端 VAD 参数**

| 参数 | 值 | 作用 |
|---|---|---|
| `VAD_RMS_THRESHOLD` | 600 | 判“有人声” |
| `VAD_HANGOVER_SECONDS` | 0.4 | 停顿多久算断开一句 |
| `VAD_SILENCE_SECONDS` | 2.0 | 静音满 2 秒才考虑收尾（1.2 秒会把长句从中间切断） |
| `VAD_ECHO_GUARD_SECONDS` | 0.6 | 播报刚结束的残余回声不参与判断 |

静音满 2 秒时，只有 `asr.has_unemitted()` 为真（星辰还没给终稿）才主动发 `rec_status=2` 收尾；星辰已给终稿就保持会话，避免重建造成约 5.9 秒空窗。

### 3.6 文本处理

| 规则 | 参数/代码 |
|---|---|
| 唤醒词静默忽略 | `WAKE_WORDS`（小美同学/小美/小智…） |
| 退出词直接回“好的，再见。” | `EXIT_WORDS`（退出/再见/exit/Excite…） |
| 单字残句丢弃 | `len(core) <= 1` 且不在 `{是,好,对,行,要}` |
| 相邻终稿合并 | 间隔 ≤ `MERGE_GAP_SECONDS=1.2` 且同一 `turn_id` |
| 合并窗口 | 追问态 `0.2s`，其余 `0.45s` |
| 短指令免等 | `_looks_like_short_command()`：去标点后 ≤ `SHORT_COMMAND_CHARS=12` 且含 `BARGE_IN_KEYWORDS` → `delay=0` 且跳过“等静音”循环（“取消吧，到现在车还不来”实测省掉最多 4.4 秒） |
| 说话中不急着发 | 若最近 `0.35s` 内麦克风仍有声，最长再等 `4.0s` |
| 设备屏显 | 每次识别结果都回 `stt` 给设备 |

### 3.7 下行 TTS 链路

生产/消费解耦为两个协程 + 两个队列：

```
tts_queue[(turn, text)] ──_tts_loop──▶ _synthesize() ──▶ frame_queue[("text"/"audio"/"end")] ──_send_loop──▶ ws
```

**合成参数与容错**

| 项 | 值 |
|---|---|
| 文字切分 | 句末 `。！？!?；;` 立即切；无标点累计 80 字在逗号处切 |
| 合并送合成 | 累计 ≥ `TTS_MERGE_CHARS=60` 字送一次，减少星辰限流 |
| 首包超时 | `12s + 字数/20`，上限 `20s` |
| 包间隔超时 | `8s`（实测星辰偶发卡 5 秒） |
| 连接重试 | 最多 6 次，退避 `0.4*2^n` 上限 `3s`；`1002/10503` 与连接失败/超时都重试 |
| 并发 | 星辰同一 AppKey 只允许一条连接 → 全进程共享并串行（`shared_client()`） |
| 文本上限 | 500 字截断 |

**音频后处理**

| 处理 | 参数 | 目的 |
|---|---|---|
| 去爆音 | `_DeClicker`，阶跃门限 `0.25×32768`，斜坡 `3ms` | 抹平星辰段内拼接的“啪” |
| 首尾淡变 | `FADE_MS=8` | 消除段接缝爆音 |
| 掐头 | `_first_loud`（门限 200，留 20ms 余量） | 去掉星辰自带的开头静音 |
| 去尾 | `_last_loud`（留 60ms 尾音）+ 保留 600ms 尾部延迟判断 | 去掉段末静音，避免两段之间 0.4 秒空档 |
| 预缓冲 | `PREBUFFER_FRAMES=15`（≈0.9s），最长等 `2.0s`；短句合成完立即开播 | 抵消合成慢于实时 |
| 推送节奏 | `AUDIO_PACE_FACTOR=0.99`，60ms/帧 | 既不撑满解码队列也能吸收抖动 |
| 队列上限 | `FRAME_QUEUE_MAX=300`（≈18 秒） | 吸收合成忽快忽慢 |
| 开播等待 | `SPEAK_START_TIMEOUT=15.0` | 首包慢时不能误判“已播完” |

### 3.8 打断（三种触发，全部以“真实发生”为前提）

| 触发 | 判据 | 动作 |
|---|---|---|
| 能量抢话 | 播报中连续 `5` 帧（300ms）RMS ≥ `BARGE_IN_RMS=650` | `_barge_in()`：`turn_id++`、`_playback_id++`、取消回复任务、清队列、发 `tts stop(interrupt)`、关闭当前 TTS 连接丢弃残留 |
| ASR 中间结果 | 播报中收到 `res_status=2` 文本，且最近 `2.5s` 内有声 | 同上 |
| ASR 终稿 | 播报中收到终稿；若距最近有声 > `2.5s` 且不含指令词 → 视为迟到残句**忽略**；含指令词（`选/确认/发单/取消/订单/车型/…`）则打断 | 忽略或打断 |
| 设备本地打断 | 设备发 `abort` | 作废本轮回复，但**不设粘滞 abort 标志**（设备停播后仍停在聆听态） |

设计要点：只有真的在播报时才关 TTS 连接；正常多轮复用同一条连接（星辰新建连接约一半概率被 `1002` 拒绝）。

### 3.9 收尾与保活

| 机制 | 参数 | 行为 |
|---|---|---|
| 播完判定 | 队列空 + 无待回复 + 非合成中 + 已开始下发 | 先等 `0.8s` 排空，发 `tts stop` |
| 订单完成收尾 | `conversation_done`（智能体 `awaiting_input=false`） | 再等 `1.0s` → `end_session` |
| 空闲收尾 | 上限 `IDLE_END_SECONDS=20s`；追问态 `IDLE_END_AWAITING_SECONDS=90s` | 发 `end_session`，**不断开 WS** |
| 收尾前等设备播完 | `_device_lag`，最多 `5s` | 避免最后一句被截断 |
| 保活 | 每 `50s` 发 `system ping` | 刷新设备 120 秒超时 |
| ASR 自愈 | 巡检每 1 秒；`_asr_retry_at` 到点重建；建连重试 6 次 | 星辰 `4003` 掐断后立即重建 |

### 3.10 关键日志（测试脚本依赖）

| 日志 | 含义 |
|---|---|
| `设备已连接: device=… version=3` | WS + hello 完成 |
| `设备开始聆听：mode=realtime` | 收到 `listen start` |
| `星辰 ASR 会话已建立` | 识别通道就绪（此时才适合开口） |
| `检测到说话（RMS …），进入第 N 轮` | 服务端 VAD 判定用户开口 |
| `本句识别结果（第 N 轮）：…` | 送进智能体的最终文本 |
| `开始播报：<完整文本>` | 每个 TTS 片段的全部文字 |
| `播报进度：本段已播 X 秒（N 帧）` | 每 25 帧（1.5 秒）一条，代表**已下发**进度 |
| `TTS 片段 N 字 / 音频 X.XXs / 合成耗时 Y.YYs / 合成快于实时 / 已发 N 帧 / 丢弃 N 帧 / 播报期峰值 RMS` | 片段统计 |
| `检测到用户抢话，立即停止播报` | 能量抢话 |
| `播报中收到 …迟到终稿，忽略` | 残句过滤 |
| `进入下一个节点，丢弃上一节点未播完的回复` | 轮次切换 |
| `本单流程结束，让设备回待机（保留连接）` | 订单完成收尾 |
| `空闲 Ns（上限 Ns），结束本次对话让设备回待机` | 空闲收尾 |

### 3.11 故障处理一览

| 故障 | 表现 | 代码对策 |
|---|---|---|
| 星辰 ASR 握手 `1002` | 建连失败 | 重试 6 次；仍失败由巡检每 2 秒重建 |
| 星辰 ASR `4003` 推理资源不足 | 通道被掐断 | `_on_asr_end` 立刻重建，断线期音频缓存补推 |
| 星辰 TTS 连接不稳定 | 半段没声音 | 6 次换连接重试 + 退避 |
| 星辰 TTS 首包慢/卡顿 | 播报缺句 | 按字数放宽首包超时 + 8 秒包间隔 |
| 设备解码队列满 | 少字/断续 | 0.99 倍节流 + 18 秒队列缓冲 |
| 迟到残句 | 播报刚开口就被打断 | 2.5 秒安静窗口 + 指令词白名单 |
| 智能体 400（没听懂） | 回复“抱歉，我没听清，请再说一次。” | `agent/didi.py: RETRY_REPLY` |
| 滴滴会话过期（404） | — | 自动新建会话重发一次 |

---

## 4. 打车智能体规格（`C:\Users\admin\Trae\Didi`，:8100）

### 4.1 模块结构

| 文件 | 职责 |
|---|---|
| `didi_taxi/server.py` | FastAPI：Dify 风格对话接口、会话表、`awaiting_input` 判定 |
| `didi_taxi/engine.py` | 确定性流程编排器（7 步叫车 / 查询 / 取消）、车型选择、确认 |
| `didi_taxi/intent.py` | 意图解析入口（全部交给 LLM） |
| `didi_taxi/llm.py` | 8 组提示词 + JSON 调用与容错 |
| `didi_taxi/didi_service.py` | MCP 工具薄封装 + 返回文本解析 |
| `didi_taxi/mcp_client.py` | 极简 MCP Streamable HTTP 客户端（只实现 initialize / tools/call） |
| `didi_taxi/location.py` | 定位（设备坐标 / 固定坐标 / Windows / IP） |
| `didi_taxi/models.py` | `Intent / Place / ProductOption / Estimate / OrderResult` |

### 4.2 HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{"status":"ok"}` |
| POST | `/v1/chat-messages` | Dify 风格；`response_mode=blocking\|streaming` |
| GET | `/v1/conversations/{id}` | 查询会话/订单状态（扩展接口） |
| GET | `/v1/conversations/{id}/events` | SSE 订单状态推送（1 秒轮询内存事件） |

请求体：

```json
{"query":"打车到苏州站","inputs":{"env":"prod","auto":false,"dry_run":false,"yes":false},
 "response_mode":"blocking","conversation_id":"conv_xxx 或空","user":"3c:dc:75:fd:44:a4"}
```

`inputs` 支持：`env`、`auto`、`dry_run`、`yes`、`city`、`device_location`、`origin`、`destination`、`product`、`order_id`、`caller_phone`、`timeout`、`interval`、`no_push`。

响应（blocking）：

```json
{"event":"message","task_id":"…","message_id":"…","conversation_id":"conv_…","mode":"chat",
 "answer":"…给用户朗读的文本…",
 "metadata":{"usage":{…},"didi":{"awaiting_input":true,"stage":"awaiting_input",
            "order_id":null,"status":null,"last_message":null,"env":"prod"}}}
```

| `metadata.didi.stage` | 含义 |
|---|---|
| `awaiting_input` | 流程停在追问（等起点/目的地/车型/确认） |
| `ordered` | 已下单且订单仍在进行中（继续聆听“查询/取消”） |
| `completed` | 订单已终结（取消/完成/支付），或本来就没有订单 |

`awaiting_input` 直接决定网关两条重要行为：合并窗口收紧到 0.2 秒、空闲收尾上限放宽到 90 秒。

鉴权：`DIDI_SERVER_API_KEY` 非空时要求 `Authorization: Bearer <key>`；当前为空（不鉴权）。
会话 TTL：`2 小时`无活动即回收。

### 4.3 叫车流程（`Engine._ride`，7 步）

| 步 | 动作 | 关键点 |
|---|---|---|
| 0 | 确认目的地 | 缺目的地 → LLM 追问；用户终止 → `status=aborted` |
| 1 | 起点 | 有口述起点 → `maps_textsearch` 搜索；无 → 定位（设备坐标 → Windows → IP）；系统定位会先让用户确认 |
| 2 | 终点 | `maps_textsearch`，以起点为 `location` 就近搜索 |
| 3 | 估价 | `taxi_estimate`，播报“车型：约 N 元（品类代码）” |
| 4 | 选车型 | `auto`/有偏好 → LLM 直接选；交互 → 先 `_quick_pick` 命中名称则跳过 LLM，否则 LLM `choose_product` |
| 5 | 确认 | 播报 起点/终点/车型/预估流程ID，LLM `interpret_confirmation` 判 yes/no/追问 |
| 6 | 下单 | `taxi_create_order(product_category, estimate_trace_id, caller_phone?)` |
| 7 | 追踪 | `wait>0` 轮询；交互模式开后台监控推送（司机接单/车牌/ETA） |

`dry_run=true` 时在第 5 步前返回 `status=dry_run`。

### 4.4 查询 / 取消

- 查询：`order_id` 取自 inputs → 意图 → `state.last_order_id`；无则查“当前未完成订单”。原文交给 `interpret_order_update` 解释成一句话。
- 取消：`DIDI_SKIP_CANCEL_CONFIRM=1` 时**跳过二次确认**直接取消；否则先 `_confirm("cancel_order")`（`yes=false` 时必经）。发单确认只受 `--yes` / `AGENT_YES` 影响，两者互不影响。成功后清理 `last_order_id` 并停监控。

### 4.5 LLM 调用点（全部输出严格 JSON，`temperature=0` 语义）

| 方法 | 用途 | max_tokens |
|---|---|---|
| `parse_intent` | 话 → `action/origin/destination/city/product_preference/order_id/missing/clarification` | 900 |
| `interpret_origin_reply` | 定位确认：accept/replace/cancel/clarify | 500 |
| `interpret_destination_reply` | 提取目的地 / 终止判定 | 500 |
| `interpret_origin_text` | 提取出发地 | 500 |
| `interpret_city_reply` | 定城市或从地址取城市 | 500 |
| `choose_product` | 只说偏好 → 列表内 `category` | 500 |
| `interpret_confirmation` | true/false/null（不猜） | 500 |
| `interpret_order_update` | 订单原文 → status/司机/车牌/ETA/推送语 | 500 |

LLM 配置：`DIDI_LLM_API_KEY`、`DIDI_LLM_BASE_URL=https://api.tokenplus.cn/v1`、`DIDI_LLM_MODEL=deepseek/deepseek-v4.1-flash-1214`（推理型：`max_tokens` 必须给足，只取 `content`）。

### 4.6 MCP 工具映射

| 工具 | 参数 | 用途 |
|---|---|---|
| `maps_textsearch` | `keywords`, `city`(可为“全国”), `location?` | 地名 → 坐标 |
| `maps_regeocode` | `location="lng,lat"` | 反向地理编码（体验版可能不支持） |
| `taxi_estimate` | `from_lng/from_lat/from_name/to_lng/to_lat/to_name` | 车型与价格 + `预估流程ID` |
| `taxi_create_order` | `product_category`, `estimate_trace_id`, `caller_car_phone?` | 下单 |
| `taxi_query_order` | `order_id?` | 查状态 |
| `taxi_cancel_order` | `order_id`, `reason?` | 取消 |

MCP 客户端刻意**不对 `tools/call` 重试**——下单重试会产生重复订单。协议版本 `2025-06-18`，支持 SSE 与 JSON 两种响应。

### 4.7 结果解析规则

| 解析 | 规则 |
|---|---|
| 地名 | 按 `display_name/name/address` 取值，按“完全相等 100 / 包含 60 / 被包含 50 / 地址含关键词 20 / 城市匹配 15”打分排序 |
| 估价 | 逐行匹配 `序号. 车型：约 N 元`，抓 `品类代码`、`券后约`、`预估流程ID`；失败则尝试 JSON |
| 订单号 | `"order_id"` → `订单号` → 24+ 位十六进制 |
| 订单状态 | `"order_status"` → `状态：…` → 关键词表（匹配司机/司机已接单/接驾中/行程中/已完成/已取消/已支付） |

### 4.8 关键语音适配规则

| 规则 | 代码 | 原因 |
|---|---|---|
| 订单进行中继续聆听 | `_order_active()`（“已取消/已完成/已支付…”以及 `cancel/closed/completed/finished/ended/expired` 等英文状态才关单） | 下单后用户还要说“取消订单”；MCP 取消成功实测回 `status=cancelled`，只认中文会让会话一直等到空闲上限 |
| 跨城回退校验地名 | `_name_matches()`：首字必须在候选内，且命中字数 ≥ `max(2, 长度/2+1)` | 否则“东沙湖邻里中心”会匹配到“北京通州站”，异地真下单 |
| 车型快选 | `_quick_pick()`：别名命中优先；再按字符重合（≥2 字且比例 ≥0.5）兜底 | “精品特价”→“惊喜特价”，省一次 LLM 往返 |
| 否认词让路 | `_NEGATIVE_HINTS`（不要/不用/换一个/取消…） | 否定表达交回 LLM |
| 答句清洗 | `_clean_place_reply()` 去“不对/我说的是/从/去”等前后缀 | 提高地名命中率 |
| 价格朗读 | `_price()`：有券价则“N 元，券后约 M 元” | 与用户听到的报价一致 |

### 4.9 智能体配置（`Didi/.env`）

| 键 | 当前值 | 说明 |
|---|---|---|
| `DIDI_LLM_API_KEY` | `sk-tqct…`（已配置） | 未配置时建会话直接 500 |
| `DIDI_LLM_BASE_URL` | `https://api.tokenplus.cn/v1` | OpenAI 兼容 |
| `DIDI_LLM_MODEL` | `deepseek/deepseek-v4.1-flash-1214` | 推理型，只取 `content` |
| `DIDI_SERVER_PORT` | `8100` | 避开网关 8000 |
| `DIDI_CITY` | `深圳` | 默认城市兜底；优先级低于意图里的 `city`（实测苏州场景由 LLM 从“苏州站”取出 `苏州`） |
| `DIDI_MCP_URL` / `DIDI_PROD_MCP_URL` | 未显式配置 | 未配置时从 Trae 的 `mcp.json` 自动发现 `didi-mcp` / `didi-mcp-sandbox` |
| `DIDI_SERVER_API_KEY` | 空 | 非空时要求 Bearer 鉴权 |
| `DIDI_HTTP_TIMEOUT` | `30` | MCP/HTTP 超时 |
| `DIDI_FIXED_LOCATION` | 未配置 | 服务器侧固定坐标（`server_location=true` 时才用） |
| `DIDI_CALLER_PHONE` / `DIDI_DEFAULT_PRODUCT` | 未配置 | 叫车手机号 / 默认车型偏好 |
| `DIDI_SKIP_CANCEL_CONFIRM` | `1` | 取消订单跳过二次确认（只影响取消；发单确认仍受 `AGENT_YES` 控制） |

### 4.10 智能体日志

`[会话创建] 0.04s`、`[分段] 意图解析 1.56s`、`[分段] 建立流程`、`[分段] 首轮推进`、`[轮次] 总 1.93s 阶段=awaiting_input`、`[LLM] parse_intent 1.47s 输入1223字`、`[MCP] taxi_estimate 0.06s`。网关侧 `agent/didi.py` 另记 `滴滴智能体: 阶段=… 待输入=… 订单=… 状态=…`。

---

## 5. 三端契约要点（改动时必须同步）

1. **采样率**：设备 hello 声明上行 16k；下行码率由服务端 hello 决定（当前 24k）。改 `TELECOM_TTS_SAMPLE_RATE` 必须同步设备输出采样率，否则设备会告警重采样。
2. **帧长**：固定 60ms（设备 `OPUS_FRAME_DURATION_MS`、网关 `DEVICE_FRAME_MS`、编码器三处必须一致）。
3. **`awaiting_input` 语义**：网关用它决定合并窗口与空闲上限；滴滴改判据会直接影响语音体验。
4. **`answer` 必须可直接朗读**：滴滴返回的终端流程日志由网关 `_clean()` 清洗（去掉 `[1/7]`、`- ` 开头行、坐标括号、`（品类代码 …）`，把 `N. 特惠快车 约 18 元` 改成 `特惠快车，18 元`）。新增输出格式要确认清洗规则仍生效。
5. **`tts stop(reason=interrupt)`**：设备据此清解码队列；网关少发这个 reason 会出现“该停不停”。
6. **会话重建**：`end_session` 只让设备回待机、不断连接；网关同时 `agent_reset()`，保证下次唤醒是全新对话。

---

## 6. 测试与工具

| 工具 | 用途 |
|---|---|
| `tools/device_scenario_test.py` | 真机剧本：唤醒 → 叫车 → 报价中途插话选最便宜 → 确认发单 → 取消 → 二次确认；电脑扬声器统一 55% 音量，按网关日志“播报进度”决定插话时机 |
| `tools/pc_audio_probe.py` | 电脑侧音频闭环：合成→播放→录音→查断点与爆音 |
| `tools/fake_device_probe.py` | 假设备按真协议连网关，解码下行 Opus 检查连续性/爆音/缺口 |
| `tools/probe_didi_flow.py` | 直接打 8100，跑业务流程 |
| `tools/capture_serial.py` | 抓设备串口日志 |
| `server/tools/device_sim.py` | 设备协议仿真器（麦克风/星辰合成/正弦波/回环） |
| `server/tools/check_telecom.py` | 星辰 ASR/TTS 连通性自检 |
| `server/tools/check_voice_loop.py` | 文本→TTS→ASR 闭环自检（不需麦克风） |
| `server/tools/check_llm.py` | 在线模型连通性与首包延迟 |

剧本测试的判定依据（不猜）：

- 唤醒成功：日志出现 `设备已连接` / `设备开始聆听` / `本句识别结果…小美`；
- 开口时机：`星辰 ASR 会话已建立` 之后；
- 插话时机：`播报进度：本段已播 X 秒` 达阈值（报价 3.0s、确认 2.5s），且 LLM 从**播报文本**里判出 ≥3 个车型或已含起点/终点/车型；
- 识别正确性：`本句识别结果（第 N 轮）` 是否含关键词。

---

## 7. 已知限制与待办

1. **55% 音量下长地名识别不稳**：`帮我叫个车，从苏州园区东沙湖邻里中心到苏州站` 会被切成 `帮我叫个车，从苏州园区。` + `中心到州站。`；`从东沙湖邻里中心出发` 连续两次失败；`打车到苏州站` 稳定。当前剧本改用短句分步说。
2. **电脑麦克风无法转录设备喇叭**：播报段录音 RMS ≈ 0.003，离线识别全空（同一音频不经喇叭可识别），因此“麦克风→ASR→LLM”不能用于判定播报内容，测试改用网关真实播出进度。
3. **AEC 的边界**：设备侧 AEC 只消除“本机扬声器播出又绕回麦克风”的那一路分量，判据是“与本机播放参考信号相关”，不是“像不像扬声器声”。因此设备播报时用户插话仍可能被部分削弱。
4. **合成速度**：星辰约 0.94~1.17 倍实时，靠预缓冲与 0.99 节流吸收；超长句仍有断风险。
5. **网关 `app.py` 注释与固件不一致**：注释写“解码队列 40 帧（2.4 秒）”，当前固件为 240 帧（14.4 秒）。节流策略仍有效，但注释应更新。
6. **测试订单**：`4U0GiUwTm1cHR` 已取消；`8T02N5yp3MRN22`、`K106GZT0geesSS` 待确认是否清理。
7. **代码仓库**：设备侧与网关/智能体两侧均未建立 git；是否提交待定。

---

## 附录 A：典型消息样例

设备 hello：

```json
{"type":"hello","version":3,"features":{"mcp":true},"transport":"websocket",
 "audio_params":{"format":"opus","sample_rate":16000,"channels":1,"frame_duration":60}}
```

网关下发开始播报 / 逐句 / 结束：

```json
{"type":"tts","state":"start","session_id":"a1b2…"}
{"type":"tts","state":"sentence_start","text":"惊喜特价，29 元","session_id":"a1b2…"}
{"type":"tts","state":"stop","session_id":"a1b2…","reason":"interrupt"}
```

滴滴请求 / 响应（节选）：

```json
{"query":"选惊喜特价","conversation_id":"conv_9f…","user":"3c:dc:75:fd:44:a4","response_mode":"blocking"}
```

```json
{"answer":"确认发单？\n  起点：东沙湖邻里中心\n  终点：苏州站\n  车型：惊喜特价",
 "metadata":{"didi":{"awaiting_input":true,"stage":"awaiting_input","order_id":null,"status":null}}}
```

## 附录 B：一次真实轮次的耗时（`Didi\didi.log` 实测）

```
[会话创建] 0.04s
[LLM] parse_intent 1.47s 输入1223字
[分段] 意图解析 1.56s
[MCP] maps_textsearch 0.05s
[分段] 首轮推进 0.37s
[轮次] 总 1.93s 阶段=awaiting_input
[MCP] maps_textsearch 0.06s
[MCP] taxi_estimate 0.06s
[轮次] 总 0.12s 阶段=awaiting_input
[LLM] choose_product 0.42s 输入2290字
[轮次] 总 0.42s 阶段=completed
[LLM] interpret_confirmation 4.29s 输入2429字
[MCP] taxi_create_order 0.19s
[轮次] 总 5.31s 阶段=ordered
```

结论：单轮主要耗时在 LLM（首次意图解析约 1.5 秒、确认判定 0.8~4.3 秒），MCP 调用均在 0.2 秒内。

---

## 8. 订单在途阶段（等司机）：保活、主动播报与插话

`stage=ordered` 只表示“对话流程对象（`flow`）已销毁”，**不是业务结束**。从下单到上车可能有几分钟到十几分钟，这期间要能主动播报司机信息、能随时被用户打断、且会话不能断。

### 8.1 已具备的底座

| 能力 | 实现位置 | 现状 |
|---|---|---|
| 订单状态轮询 | `engine._start_monitor` / `_monitor_loop` | 已有，默认 10 秒一次，上限 30 分钟 |
| 状态转口语 | `engine._monitor_tick` → `llm.interpret_order_update` | 已有，按 `pushed_status` 去重 |
| 事件出口 | `server._create_conversation.emit`：`flow is None` 时写入 `conversation.events` | 已有 |
| SSE 订阅 | `GET /v1/conversations/{id}/events`（1 秒轮询） | 已有，**网关从未订阅** |
| 通道心跳 | `DeviceSession._keepalive`：每 50 秒 `system/ping` | 已有，刷新设备 120 秒超时 |
| 抢占播报 | `_barge_in` + `BARGE_IN_KEYWORDS` | 已有 |

**缺口**：事件没人取；取到也没有“用户不说话时主动播”的入口；会话 20/90 秒就收尾。

### 8.2 状态机

```
ASK（正常对话）
   └─ stage=ordered ──► ORDER_WAIT（会话保留、麦克风常开、无播报）
                          ├─ 收到司机事件 ──► ORDER_ANNOUNCE（主动播报）──► ORDER_WAIT
                          ├─ 用户说话 ─────► 正常链路（可打断播报）──► ORDER_WAIT
                          └─ 终结状态 ─────► 播最后一句 ──► END（回待机）
```

进入 `ORDER_WAIT` 的判据：`agent_last_state(session).get("stage") == "ordered"`。

### 8.3 保活规格

| 机制 | 参数 | 说明 |
|---|---|---|
| 通道心跳 | 50 秒 `system/ping` | 沿用现有，不改 |
| 空闲上限 | `IDLE_END_ORDER_SECONDS = 900` | **新增**：订单在途时用这一档，替代 20/90 秒 |
| 空闲判据 | 以 `stage == "ordered"` 为准 | 等司机时用户可能几分钟不说话，不能拿 `last_activity` 判定 |
| SSE 重连 | 退避 1 / 2 / 5 / 10 秒 | 滴滴重启或网络抖动后自动恢复 |
| 无事件提醒 | 8 分钟无新事件播一次“司机还没接单，要继续等吗” | 避免用户以为系统死了 |
| 硬上限 | 15 分钟 | engine 监控上限 30 分钟，取小；到时播“这单我先不盯着了”再收尾 |

**关键约束**：`_end_session()` 里有 `agent_reset(session_id)`，会丢掉网关到 `conversation_id` 的映射。`ORDER_WAIT` 期间**绝不能调用** `_end_session`，否则订单监控和后续取消都会失去上下文。只有终结状态才调用。

### 8.4 推送订阅规格

- 端点：`GET http://127.0.0.1:8100/v1/conversations/{id}/events`
- 载荷：`{"event":"didi_status","answer":"司机已接单，车牌苏E…","order_id":…,"status":…,"created_at":…}`
- **已知缺陷**：SSE 从 `index=0` 开始回放，新订阅者会把历史事件全部重播一遍。两层修：
  1. 滴滴侧支持 `?since=<created_at>`，订阅时只取之后的事件；
  2. 网关侧再按 `(created_at, answer)` 去重，兜住重连。
- 每个设备会话最多 1 条订阅，`end_session` 时取消。

### 8.5 主动播报门控（不能打断用户）

事件到达后，必须**同时**满足才开口；任一不满足就排队，最多等 30 秒，超时降级为只记日志（不播）：

| 条件 | 阈值 | 理由 |
|---|---|---|
| 不在播报 | `not self.speaking` | 避免叠音 |
| 无待回复 | `self.pending_replies == 0` | 避免插到用户问题中间 |
| 用户没在说话 | `now - self._last_loud_at >= 0.6` | 别在用户开口时抢话 |
| VAD 没在判人声 | `not self._vad_speaking` | 同上，用状态机而不是瞬时能量 |
| 队列空闲 | `tts_queue.empty() and frame_queue.empty()` | 避免和正常回复抢 TTS 单连接 |

播报文本沿用智能体产出（`interpret_order_update` 的口语结果），网关只做 `_clean()` 清洗，并补一条：**去掉 emoji 与项目符号**（现有 `_clean` 漏掉了 `💡`、`🌟`）。

### 8.6 插话规格（用户打断司机信息）

司机信息一条约 6~10 秒，用户说“取消订单”必须**1 秒内停播**。沿用现有双判据，只扩展词表：

| 判据 | 参数 | 说明 |
|---|---|---|
| 能量 | 连续 5 帧 RMS ≥ 650 | 现行值，实测人声峰值 784~5325、回声残留 263 |
| 指令词 | 取消 / 订单 / 不用了 / 不要了 / 退单 / 司机 / 还有多久 / 到哪了 | 播报中命中即打断，不等终稿 |
| 打断后 | 停 TTS → 丢弃剩余帧 → 等终稿 → 正常送智能体 | 复用 `_barge_in` |

### 8.7 验收用例

| # | 场景 | 期望 |
|---|---|---|
| 1 | 下单后司机接单 | 设备播“司机已接单，车牌…，预计X分钟到”，且只播一次 |
| 2 | 播报中用户说“取消订单” | 1 秒内停播，2 秒内播“订单已取消” |
| 3 | 用户 3 分钟不说话 | 会话不断（无 `end_session`），日志每 50 秒一条 ping |
| 4 | SSE 断开后恢复 | 不重复播同一句 |
| 5 | 司机到达/行程结束 | 播最后一句 → `end_session` → 设备回待机 |
| 6 | 等 15 分钟无动静 | 播提示 → 收尾回待机，不无限占用麦克风 |

### 8.8 代码落点

| 文件 | 改动 |
|---|---|
| `server/app.py` | 新增 `_order_watch_loop()`（SSE 订阅 + 去重 + 重连）、`_announce()`（播报门控）、`IDLE_END_ORDER_SECONDS`；`_idle_watchdog` 增加 ordered 档；`_end_session` 增加“在途时拒绝收尾”的保护 |
| `server/agent/didi.py` | 新增 `subscribe_events(conversation_id, since)` 异步生成器（httpx stream） |
| `Didi/didi_taxi/server.py` | `/events` 支持 `?since=`，避免回放历史 |
| `Didi/didi_taxi/engine.py` | 无需改动（监控已存在；仅需对齐 `wait` 默认 1800 与网关 900 的关系） |
