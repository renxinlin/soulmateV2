# 18. K11C（RK3566）AEC 落地设计方案

> 目标：把当前仅用于仿真的 `LoopbackAec` 替换为 K11C（KICKPI-K11C，RK3566）上可用的真实 AEC，且同一套代码可部署到 RK3588 及未来 RK3576/RK3562，不改动引擎与上层管线。
>
> 文末附录按多轮迭代评审规范记录收敛过程。

## 1. 目标与硬件约束

**关键硬件事实（决定方案取舍）**：

| 项 | K11C / RK3566 | RK3588 | 影响 |
|---|---|---|---|
| CPU | 4×A55 1.8GHz | 4×A76 2.4G + 4×A55 | AEC3 纯 CPU 在 A55 上吃紧，A76 轻松 |
| NPU | RKNN 1 TOPS | RKNN 6 TOPS | 神经 AEC 小模型可行，大模型仅 3588 |
| 板载音频 | 内置 codec：1 路差分模拟麦（MIC1_INP/INN）+ 喇叭 PA（SPKN/SPKP），**无硬件 AEC** | 同类（依赖板型） | AEC 必须软实现或外挂模组 |
| 麦阵扩展 | 30Pin 引出 I2S1（4×SDI）/PDM（4×SDI）可接 ES7210 等 4 麦 ADC | 同 | 多麦/USB 麦阵模组是备选路径 |
| 内存 | 2/4GB | 8/16GB | AEC3 内存占用无忧 |
| 系统 | Debian 11/12、Ubuntu 20.04、Armbian、Android 13 | 同 | 统一按 Linux ALSA 设计，Android 走 AAudio 桥 |

## 2. 总体架构

引擎侧零改动：`AecBackend` 协议（process/reset、10ms 帧、16k、float32）保持不变。新增三层：

```mermaid
flowchart LR
    subgraph DEV [设备适配层 DeviceAudioIO]
        MIC[麦克风采集<br/>ALSA/PulseAudio 16k或48k] --> RES[重采样→16k<br/>speex_resampler]
        TTS[TTS 播放 PCM tap<br/>应用层直采] --> REFQ[参考信号队列<br/>延迟对齐 offset]
    end
    subgraph BWD [AEC 后端层 可插拔]
        SEL[后端选择器<br/>按 SoC/配置/运行探测] --> S1[SpeexAecBackend<br/>CPU 轻量]
        SEL --> S2[WebrtcAec3Backend<br/>CPU 高质量]
        SEL --> S3[RknnAecBackend<br/>NPU 神经 AEC]
        SEL --> S4[PassThroughAecBackend<br/>外挂模组已带AEC]
    end
    RES --> BWD
    REFQ --> BWD
    BWD --> ENG[VoiceInputEngine<br/>AecBackend 协议不变<br/>echo_active 门控/声纹隔离照旧]
```

**设计原则**：

- **引擎契约不动**：`clean` 长度等于 mic 长度、`echo_active` 布尔语义（回声风险期压制 VAD 与声纹证据）、异常时引擎已有的降级路径（AEC 抛错→用原始音频+metrics 计数）继续生效。
- **参考信号是第一优先级**：AEC 效果 80% 取决于 ref 的质量与对齐，方案围绕它设计（见 §3）。
- **后端可插拔 + 运行时探测**：SoC 能力不同只是后端选择不同，接口统一。

## 3. 参考信号（ref）获取方案

三个候选，按优先级：

| 方案 | 原理 | 优点 | 缺点 | 结论 |
|---|---|---|---|---|
| **A. 应用层 TTS tap（推荐）** | TTS 合成出的 PCM 在写入播放设备**之前**复制一份进 ref 队列 | 无需内核/驱动改动；ref 与 TTS 内容严格同源；跨 Debian/Ubuntu/Android 全兼容 | 需要校准播放链路延迟（codec+PA 缓冲） | **主方案**。本项目 TTS 播放本就由自身程序控制（MeloTTS/AEC bridge），tap 点天然存在 |
| B. snd-aloop 虚拟声卡 | 播放路由到 aloop，loopback 同时进真实设备和 ref 采集 | 应用无关，任何播放源都有 ref | 需要 root 改 ALSA 路由；引入一跳缓冲增加延迟与漂移；Android 不可用 | 备选（第三方 APK 播放 TTS 时） |
| C. 硬件回采 | 外置 ADC 采集喇叭功放后的模拟信号 | ref 含功放失真，最真实 | K11C 板上无此硬件，需改硬件 | 不采用（违背"不改硬件"约束） |

**延迟对齐**：ref 队列与 mic 之间存在固定播放链路延迟（约 20~100ms：ALSA period 缓冲 + codec DAC + PA）。校准方法：TTS 播放一个带通脉冲，对 mic 与 ref 做互相关求峰 → 得到 `alignment_offset` 样本数，写入配置；AEC 内部自适应滤波器（Speex 100ms 尾部、AEC3 自动延迟估计）覆盖残余漂移。**对齐误差 <5ms 时 ERLE 才能达标**，这是联调的第一验收项。

## 4. 算法后端选型（RK3566 为基准）

| 后端 | 原理 | RK3566 实时性（10ms 帧预算 10ms） | 质量 | 依赖 | 定位 |
|---|---|---|---|---|---|
| `SpeexAecBackend` | 频域 NLMS+NLP，Neon 优化 | ~1-2ms/帧 ✅ | 中：稳态 ERLE 15~25dB，双讲一般 | libspeexdsp | **RK3566 默认档** |
| `WebrtcAec3Backend` | webrtc-audio-processing AEC3（含延迟估计、双讲检测） | ~8-18ms/帧 ⚠️ 单核勉强、四核可扛但挤占 ASR/TSE | 优：双讲/变延迟鲁棒 | webrtc-audio-processing | **RK3588 默认档**；3566 上作为实验档 |
| `RknnAecBackend` | 神经 AEC（DTLN 级小模型 INT8，有状态 GRU 由包装层维护） | NPU ~2-5ms/帧 ✅ | 优：非线性回声/喇叭失真场景最好 | rknn-toolkit2 转模型 + librknnrt | RK3566/RK3588 增强档；**模型级 RNN 算子支持需选型验证，作为验证项而非承诺项** |
| `PassThroughAecBackend` | 外挂 USB 麦阵模组（自带硬件 AEC），本后端只回传 echo_active 估计 | ~0 | 取决于模组 | USB（K11C 有 USB3.0） | 产品化备选：模组贵但省 CPU、效果确定性高 |

`echo_active` 的产生在各后端内部实现，统一口径：**AEC 后残余回声与 mic 强相关的帧返回 True**（与 `LoopbackAec` 的相关门限逻辑同构），保证引擎的 barge-in、声纹隔离、`echo_hold_until` 行为不因换后端而改变语义。

## 5. 兼容性与部署矩阵

**SoC 检测**：读 `/proc/device-tree/compatible`（`rockchip,rk3566` / `rockchip,rk3588`），叠加配置覆盖（`RVI_AEC_BACKEND=speex|aec3|rknn|passthrough`），检测结果仅作默认值——**配置显式指定时永远以配置为准**，避免探测失败导致不可控。

| 部署目标 | 默认后端 | 降级链 |
|---|---|---|
| K11C / RK3566 | speex | speex → （ref 缺失）引擎半双工抑制 |
| RK3588 | aec3 | aec3 → speex → 半双工 |
| RK3566/RK3588 + 验证通过 | rknn | rknn → speex/aec3 → 半双工 |
| 任意 + USB 麦阵模组 | passthrough | 模组 → 按上表 |

**跨芯片兼容点**：

1. rknn-toolkit2 的 `target_platform` 支持 rk3566/rk3568/rk3588 同一代 NPU 架构，`librknnrt.so` 运行时统一——同一份模型工程按芯片各转一版（模型文件不跨芯片复用，转模型脚本统一维护）；
2. 音频采集走 ALSA `plughw` + 显式重采样（板载 codec 48k → 引擎 16k），不假设设备采样率；
3. Android 13 固件如需支持，AEC 后端为纯 so 库 + JNI，音频 IO 换 AAudio tap，引擎层无感；
4. 多后端共享同一份 `AecConfig`（帧长、echo 门限、对齐 offset、尾部长度），换后端只换算法核。

## 6. 性能预算（RK3566 每秒音频的处理占用）

| 组件 | speex 档 | aec3 档 |
|---|---|---|
| AEC 本体 | ~0.1-0.2 核 | ~0.8-1.8 核 |
| 重采样 48k→16k | <0.05 核 | 同 |
| 剩余给 VAD/diar/ASR/TSE（异步） | ~3.7 核 | ~2-2.9 核 |

结论：RK3566 上默认 speex 档可保证引擎 `process_chunk` 的实时性余量；若实测 AEC 质量（双讲、喇叭失真）不达标，先上 rknn 档（NPU 解放 CPU），最后才考虑 3566 跑 aec3。

## 7. 验证方案（可测指标）

1. **ERLE**（回声抑制量）：稳态播放 TTS、近端静音，目标 ≥18dB（speex）/ ≥25dB（aec3/rknn）；
2. **双讲 barge-in**：TTS 播放中插话，验证 `BargeInCandidateEvent` 触发率与误触发率（对比 `LoopbackAec` 基线场景）；
3. **对齐漂移**：连续 30min 播放+采集，检测 ref/mic 互相关峰漂移 <2ms；
4. **echo_active 语义回归**：跑现有 `test_engine_integration` 用例 + 回声期声纹证据隔离检查（`echo_suppressed_frames` 计数）；
5. **实时性**：`process_chunk` 的 `max_chunk_seconds` 在 3566 上 < `process_ms`，长时间无累积漂移；
6. **温升**：1h 满负载，确认未触发 thermal throttling 影响 AEC 实时性。

## 8. 实施步骤

1. `DeviceAudioIO` + TTS tap + 互相关对齐工具（含校准脚本）；
2. `SpeexAecBackend`（先行打通全链路）；
3. `WebrtcAec3Backend`（RK3588 主档）；
4. `RknnAecBackend` 选型验证（RNN 算子支持→定模型）；
5. SoC 探测 + 配置分层 + 降级链；
6. K11C 实机联调（对齐校准→ERLE→双讲→长跑）。

---

## 附录：迭代评审记录

**第 1 轮（初稿自评）**

- 删除项：①"PulseAudio/PipeWire module-loopback 方案"——与 A 方案重叠且 Android 不可用，纯冗余；②神经 AEC 的具体网络结构对比表——在 RNN 算子支持验证前写细节属过度设计，收敛为"选型验证项"。
- 增强项：①补充 `echo_active` 语义统一口径（换后端不得改变引擎门控行为）——这是兼容性的核心契约，初稿缺失；②SoC 探测改为"配置显式指定优先于探测"，消除探测失败导致不可控的架构隐患。
- 完美度判定：未达标（延迟对齐的可检验指标缺失）。

**第 2 轮（修订）**

- 增强项：§3 补充对齐校准方法（互相关脉冲）与 <5ms 阈值；§7 补齐 6 项可测验收指标；§5 明确 rknn 模型不跨芯片复用、按芯片转版。
- 删除项：无新增。
- 完美度判定：未达标（预算表缺"剩余 CPU 给管线其他环节"的视角）。

**第 3 轮（收敛）**

- 增强项：§6 增加剩余算力视角，明确 3566 默认档选择的量化依据。
- 完美度判定：**达标**。检验标准逐项确认——①无架构级缺陷（引擎协议零改动、降级链闭环、ref 三方案有取舍依据）；②指标可测（§7 六项均可仪器化）；③场景行为全覆盖（ref 有/无、双讲、长跑漂移、温升、跨 SoC）；④无过度设计（未为多麦阵列 DOA、Android 深度适配等当前不存在的需求做防御）；⑤无落地硬伤（rknn RNN 支持明确标为验证项而非承诺）。
