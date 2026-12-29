# MeloTTS 面向对象接口与 AEC 集成设计

> 状态更新（2026-12-29）：本设计已由 `docs/15-consolidated-voice-input-overlap-tts-aec-design.md` 整合并**已落地实现**；如有冲突以 `docs/15` 为准。本文保留为设计过程留档。


- 日期：2026-12-28
- 状态：已被 `docs/15` 整合取代（历史设计稿；`src/rvi/tts/` 可选包实现已落地）
- 关联文档：`docs/11-overlap-pipeline-without-arbiter.md`（无 Arbiter 主流程）、`docs/13-multispeaker-overlap-tse-bss-per-speaker-asr-design.md`（多说话人逐人 ASR）

## 1. 目标与约束

1. 引入 **MeloTTS** 作为本地 TTS 后端，但不要把 MeloTTS 耦合进语音输入引擎核心。
2. TTS 采用面向对象接口设计：合成后端、播放设备、回声参考、会话状态机、打断/取消分层的 Protocol/ABC；后续可替换其他 TTS 实现。
3. 与现有 AEC 优雅结合：
   - 引擎现有 AEC 契约保持不变：`AecBackend.process(mic, ref, tts_active, sample_rate) -> AecResult`（`src/rvi/backends/base.py:24-33`）。
   - AEC 的 `ref` 必须是**与实际播放对齐的真实回放 PCM**，不是合成器尚未播放的音频或文本推算的伪参考。
   - 播放状态变化必须真实反映到 `tts_active`，保证引擎的半双工降级与 `echo_tail_ms` 尾音门控仍正确工作（`src/rvi/core/engine.py:234-260`、`180-189`）。
4. 不实现具体播放设备依赖、不自动联网下载 MeloTTS 权重；模型路径/许可证/采样率必须在实现阶段核实并记录。

## 2. 总体架构

```text
对话/LLM 文本
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ TtsSession（会话/状态机/队列/取消/打断）                      │
│  speak(TtsRequest) -> TtsHandle                              │
│  interrupt(reason) / wait() / close()                        │
└───────────────┬──────────────────────────────┬───────────────┘
                │ 调用                          │ 状态/参考查询
                ▼                              ▼
┌──────────────────────────┐        ┌──────────────────────────┐
│ TtsBackend（Protocol）    │        │ EchoReferenceBuffer       │
│ MeloTtsBackend 为适配器   │        │ 实际播放 PCM 环形参考      │
│ 输出 AudioChunk 流        │        └────────────▲─────────────┘
└───────────────┬──────────┘                     │ 实际播放回调
                │ AudioChunk（重采样/音量/格式统一）│
                ▼                                 │
┌──────────────────────────┐        ┌─────────────┴─────────────┐
│ PlaybackSink（Protocol）  │───────►│ PlaybackReferenceTap       │
│ 设备/宿主播放队列          │        │ 按采样时钟写入已播放 PCM    │
└──────────────────────────┘        └─────────────┬─────────────┘
                                                  │ read_aligned(chunk_start, n)
                                                  ▼
MIC 16 kHz ──► VoiceInputEngine.process_chunk(mic_chunk, ref_chunk, tts_active)
```

关键原则：**TTS 合成数据流与 AEC 参考数据流解耦**；AEC 只读取“实际离开播放队列/已播放”的 PCM taps。

## 3. 数据契约与面向对象接口

以下接口放在新包 `src/rvi/tts/`（实现阶段创建）；类型尽量保持 `numpy.float32`、16 kHz 单声道与项目其余部分一致。

### 3.1 基础值对象

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator, Mapping, Optional, Protocol, Tuple
import numpy as np


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int = 16000
    channels: int = 1
    sample_dtype: str = "float32"


@dataclass(frozen=True)
class TtsVoice:
    voice_id: str
    language: str = ""
    display_name: str = ""
    sample_rate: int = 16000


@dataclass(frozen=True)
class TtsRequest:
    text: str
    language: str = "ZH"
    voice_id: str = ""
    speed: float = 1.0
    volume: float = 1.0
    sample_rate: int = 16000       # 目标播放/引擎采样率
    stream: bool = True
    request_id: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioChunk:
    samples: np.ndarray            # 1-D float32，单声道
    sample_rate: int
    seq: int = 0
    is_final: bool = False
    # 合成文本/时间映射可选，便于上层做字幕/打断定位
    text_span: Tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class TtsAudio:
    samples: np.ndarray            # 完整合成结果（非流式 synthesize 使用）
    sample_rate: int
    duration_ms: int = 0
```

### 3.2 `TtsBackend`：纯合成后端接口

```python
class TtsBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def output_format(self) -> AudioFormat: ...

    @property
    def supports_streaming(self) -> bool: ...

    def load(self, config: "TtsConfig") -> None: ...
    def warmup(self) -> None: ...
    def list_voices(self) -> Tuple[TtsVoice, ...]: ...
    def synthesize(
        self, request: TtsRequest, cancel: Optional["CancelToken"] = None
    ) -> TtsAudio: ...
    def stream(
        self, request: TtsRequest, cancel: Optional["CancelToken"] = None
    ) -> Iterator[AudioChunk]: ...
    def close(self) -> None: ...
```

设计约定：

- `TtsBackend` 只关心“文本 -> PCM”；不直接写音频设备，不依赖 `VoiceInputEngine`。
- 所有异常统一包装为 `TtsBackendError`/`TtsUnavailableError`；`cancel` 被置位时应尽快结束迭代并抛出或返回取消状态，由 `TtsSession` 统一处理状态。
- `supports_streaming` 必须如实声明。**MeloTTS 当前是否提供原生流式 API 需在实现阶段核实**；若没有，`MeloTtsBackend` 可先实现 `synthesize()`，由 `TtsSession` 负责按 `tts_chunk_ms` 切分成 `AudioChunk`（`supports_streaming=False` 或 `chunked` 能力，不冒充原生流式）。
- 适配器负责把 MeloTTS 实际输出采样率/声道转换为 `TtsRequest.sample_rate` 的 float32 单声道；重采样器与模型调用分离，便于测试。

### 3.3 `CancelToken` / `TtsHandle`

```python
class CancelToken:
    def cancel(self) -> None: ...
    @property
    def cancelled(self) -> bool: ...
    def raise_if_cancelled(self) -> None: ...


class TtsHandle:
    @property
    def request_id(self) -> str: ...
    @property
    def done(self) -> bool: ...
    def cancel(self) -> None: ...
    def wait(self, timeout: Optional[float] = None) -> bool: ...
```

### 3.4 `PlaybackSink` 与 `PlaybackReferenceTap`：播放/回声参考接口

```python
class PlaybackSink(Protocol):
    @property
    def format(self) -> AudioFormat: ...
    @property
    def is_playing(self) -> bool: ...

    def open(self, fmt: AudioFormat) -> None: ...
    def start(self) -> None: ...
    def write(self, chunk: AudioChunk) -> None: ...   # 非阻塞/有界队列
    def stop(self, fade_out_ms: int = 0) -> None: ...  # 真实停止播放
    def close(self) -> None: ...
    def set_played_callback(
        self, callback: Callable[[int, np.ndarray], None]
    ) -> None: ...  # callback(start_sample, actually_played_pcm)


class PlaybackReferenceTap(Protocol):
    """由播放设备回调写入实际播放样本。"""
    def on_played(self, start_sample: int, samples: np.ndarray) -> None: ...
    def reset(self) -> None: ...
```

`PlaybackReferenceTap` 的推荐实现是 `EchoReferenceBuffer`：

- 按全局采样时钟保存有界环形 PCM（容量至少覆盖 `echo_tail_ms` + 最大播放延迟 + 抖动余量）；
- `on_played(start_sample, samples)` 写入**最终播放形式**的 PCM（经过音量、格式转换、设备缓冲后的实际输出）；
- `read_aligned(chunk_start_sample, n_samples) -> Optional[np.ndarray]`：按当前 MIC chunk 的采样区间取对齐参考。若区间尚未播放或参考缺失，返回 `None`，让引擎自动走无参考半双工门控，**不得用静音伪造成有效参考**；
- 支持 `ref_delay_samples`/`echo_latency_ms` 校准，补偿播放设备输出延迟与声学路径延迟；
- 线程安全：`on_played` 在音频回调线程，`read_aligned` 在主循环线程，采用无阻塞锁或单生产者/单消费者环形缓冲；内容拷贝后返回，不暴露内部可变数组。

### 3.5 `TtsSession`：状态机与宿主集成接口

```python
class TtsState(str, Enum):
    IDLE = "idle"
    LOADING = "loading"
    SYNTHESIZING = "synthesizing"
    PLAYING = "playing"
    STOPPING = "stopping"
    ERROR = "error"
    CLOSED = "closed"


@dataclass(frozen=True)
class TtsEvent:
    kind: str                  # started | playback_started | finished | interrupted | error
    request_id: str
    at_sample: int = 0
    detail: str = ""


class TtsSession:
    def __init__(
        self,
        backend: TtsBackend,
        sink: PlaybackSink,
        *,
        config: "TtsConfig",
        reference_buffer: Optional[EchoReferenceBuffer] = None,
        on_event: Optional[Callable[[TtsEvent], None]] = None,
    ) -> None: ...

    @property
    def state(self) -> TtsState: ...
    @property
    def is_tts_active(self) -> bool: ...       # 实际播放/正在输出音频时为 True
    @property
    def reference_buffer(self) -> EchoReferenceBuffer: ...

    def speak(
        self, request: TtsRequest, *, interrupt_current: bool = True
    ) -> TtsHandle: ...
    def interrupt(self, reason: str = "barge_in") -> None: ...
    def wait(self, timeout: Optional[float] = None) -> bool: ...
    def close(self) -> None: ...

    # 供主循环/适配器读取 AEC 参考
    def reference_for_chunk(
        self, chunk_start_sample: int, n_samples: int
    ) -> Optional[np.ndarray]: ...
```

`TtsSession` 的职责边界：

- 管理请求队列、合成线程/取消 token、播放队列、背压与状态转换；
- 不操作麦克风/VAD，不直接调用引擎内部方法；
- 对外暴露 `is_tts_active` 与 `reference_for_chunk()`，宿主在每 20 ms 主循环中传给引擎；
- 状态转换必须原子化，避免“UI 认为已停止但设备仍出声”或反之。

### 3.6 引擎侧集成示例（宿主循环）

不改变 `VoiceInputEngine.process_chunk` 的现有签名（`src/rvi/core/engine.py:191`）：

```python
# 宿主主循环（示意）
tts = TtsSession(MeloTtsBackend(...), PlaybackSink(...), config=tts_cfg)

while capturing:
    mic_chunk = capture.read_chunk()                 # 320 samples @16k
    chunk_start = next_sample
    ref_chunk = tts.reference_for_chunk(chunk_start, mic_chunk.size)
    events = engine.process_chunk(
        mic_chunk,
        ref=ref_chunk,
        tts_active=tts.is_tts_active,
    )
    for event in events:
        if event.type == "barge_in.candidate":
            tts.interrupt("barge_in")
        elif event.type == "turn.final":
            # 对话/LLM 生成回复后调用 tts.speak(...)
            ...
```

可选封装 `TtsAecBridge`（实现阶段再决定是否提供）：

```python
class TtsAecBridge:
    """把 TtsSession 的参考/播放状态适配为 AEC 引擎的 ref/tts_active。"""
    def attach(self, session: TtsSession) -> None: ...
    def snapshot_for_chunk(
        self, chunk_start_sample: int, n_samples: int
    ) -> Tuple[Optional[np.ndarray], bool]: ...
```

`TtsAecBridge` 只做时间对齐、延迟补偿、缺参考时的 fail-safe 映射，不承担合成或重采样职责。

## 4. MeloTTS 适配器设计（下一阶段实现）

`src/rvi/tts/melotts_backend.py` 实现 `MeloTtsBackend(TtsBackend)`：

- **懒加载**：构造时不导入 `melo`/不加载权重，首次 `load()`/`warmup()`/`synthesize()` 时才加载；未安装/模型缺失抛出 `TtsUnavailableError`，不影响文本链路和其他后端。
- **模型路径**：遵循项目离线约定，支持配置 `tts_model_dir` / `RVI_MODELS_DIR` 下预留目录（例如 `models/tts/melotts`，实现阶段确认目录结构）；不自动联网下载模型，缺失时给出明确下载/路径提示。
- **语言/发音人**：通过 `list_voices()` 暴露 `TtsVoice`；`language`/`voice_id` 映射到 MeloTTS 的 speaker/语言配置，映射表需在实现阶段用真实模型核实。
- **速度/音量/采样率**：速度和音量优先由适配器/会话层处理；`output_format` 返回实际采样率；重采样到 `TtsRequest.sample_rate`（默认 16k）由统一 `Resampler` 完成，避免 MeloTTS 采样率（需实测，通常非 16k）泄漏到 AEC/引擎。
- **流式策略**：
  - 若 MeloTTS 支持增量输出，`stream()` 原生透传；
  - 否则 `stream()` 先调用 `synthesize()` 再把完整 PCM 按 `tts_chunk_ms` 切片，`supports_streaming=False`，在设计/日志中明确不是低延迟原生流式。
- **线程安全**：MeloTTS 模型实例可能不适合并发合成；`MeloTtsBackend` 默认串行化推理（内部锁或单工作线程），`TtsSession` 不并发调用同一 backend 实例。
- **模型/许可证**：引入前确认 MeloTTS 代码许可证、模型权重许可证、下载来源与 CPU/GPU 运行要求，并在实现文档中留档。

## 5. AEC 优雅结合的关键细节

### 5.1 参考信号必须来自“实际播放”

错误做法：

- 把 MeloTTS `synthesize()` 生成但尚未播放的整段 PCM 直接作为 `ref`；
- 用未经过音量/重采样/设备缓冲的合成 PCM 作为 `ref`；
- 在 TTS 刚被 `interrupt()` 时就立即把 `tts_active` 置 `False`，但设备队列里仍有声音。

正确链路：

```text
TtsBackend 输出
  -> Resampler/Normalizer/Volume
  -> PlaybackSink 队列
  -> 设备实际消费样本（playback callback）
  -> PlaybackReferenceTap.on_played(start_sample, played_pcm)
  -> EchoReferenceBuffer
  -> reference_for_chunk(mic_chunk_start, n_samples)
  -> engine.process_chunk(mic, ref, tts_active)
```

### 5.2 采样时钟与时间对齐

- 音频播放设备与麦克风采样时钟可能有偏差/固定延迟。参考缓冲按 `start_sample` 索引，`ref_delay_samples = aec_ref_delay_ms * sample_rate // 1000` 可由配置校准。
- 若输出设备为 48 kHz、引擎为 16 kHz：保存 48 kHz 实际播放样本并按同一全局时钟下采样到 16 kHz 参考；不能按“块序号”简单对齐，必须按样本时间戳映射。
- 设备输出延迟未知时，设计为保守模式：使用已知写入位置 - 已知设备缓冲延迟估计参考，并标记 `reference_quality="estimated"`；无法提供对齐参考时返回 `None`，由引擎半双工门控兜底。
- TTS 停止后的回声尾音：引擎已有 `echo_tail_ms`（默认 200 ms）门控；`TtsSession` 必须真实反映停止时刻（设备确认停止）后，宿主再调用引擎的 `tts_active=False`/下一次 `process_chunk` 传 `False`，避免提前释放门控。

### 5.3 打断（barge-in）流程

```text
engine.process_chunk(..., tts_active=True)
  -> barge_in.candidate
       │
       ▼
宿主策略（可配置；默认立即打断）
  tts.interrupt("barge_in")
       ├─ CancelToken.cancel()（停止合成/队列填充）
       ├─ PlaybackSink.stop(fade_out_ms=...)：停止设备播放（可短淡出）
       ├─ 等待设备确认停止
       └─ state -> IDLE，is_tts_active -> False
            │
            ▼
engine 检测到 TTS 停止：应用 echo_tail_ms 尾门控（Floor 已按 docs/14 删除）
```

- `interrupt()` 必须幂等；在 `LOADING`/`SYNTHESIZING` 阶段即可取消，不产生“幽灵播放”。
- 正在播放时重复 `speak(interrupt_current=True)` 的处理策略：默认打断旧请求、丢弃旧队列；可配置 `tts_interrupt_on_new_speak=False` 改为排队（需明确上层语义，避免多个回复叠加）。
- 打断与近端说话重叠时，引擎侧仍依靠 AEC 输出的 `echo_active` 判断真假 barge-in；TTS 不自行判定打断。

### 5.4 无参考与降级策略

- 未提供 `PlaybackSink`/tap，或 `reference_for_chunk()` 返回 `None` 且 `tts_active=True`：沿用引擎现有半双工门控（整帧抑制），不产生假的 AEC 参考；宿主应记录降级指标/日志。
- MeloTTS 加载失败或合成失败：`TtsSession` 进入 `ERROR`/返回错误事件，确保 `tts_active=False`（不会卡在播放态），语音输入链路继续工作。
- 播放设备故障/欠载：丢弃失败 chunk、清理队列并回到 `IDLE`，触发 `TtsEvent(kind="error")`；不阻塞主麦克风采集线程。

## 6. 配置设计（`TtsConfig`，与 `EngineConfig` 分离）

建议放在 `src/rvi/tts/config.py` 或 `EngineConfig` 外的独立 `TtsConfig`，由宿主显式注入，避免语音输入引擎依赖 TTS 依赖：

| 字段 | 建议默认 | 说明 |
|---|---|---|
| `enabled` | `False` | TTS 总开关；默认不影响现有语音输入链路 |
| `backend` | `"melotts"` | 后端标识，工厂按名称创建 |
| `model_dir` | `""` | MeloTTS 本地模型目录/`RVI_MODELS_DIR` 约定 |
| `device` | `"cpu"` | MeloTTS 推理设备（`cpu`/`cuda:0` 等） |
| `language` | `"ZH"` | 默认语言 |
| `voice_id` | `""` | 默认发音人，空则由后端选默认 |
| `speed` | `1.0` | 语速（>0） |
| `volume` | `1.0` | 音量（0..1 或按后端约定校验） |
| `sample_rate` | `16000` | 输出/播放目标采样率；AEC 参考与引擎一致 |
| `chunk_ms` | `20` | 会话切分/播放块大小（需与主循环块对齐考虑） |
| `playback_queue_ms` | 待定 | 播放队列上限，防延迟堆积 |
| `interrupt_on_new_speak` | `True` | 新回复是否打断当前播放 |
| `fade_out_ms` | 待定（如 5–20 ms） | 打断/停止淡出，避免爆音；实现阶段测 |
| `aec_ref_delay_ms` | `0` | 参考延迟校准值，需真机标定 |
| `reference_ring_ms` | 建议覆盖 `echo_tail_ms + 2×chunk + 输出延迟余量` | 参考环形缓冲容量 |

## 7. 测试与验证计划（实现阶段）

### 7.1 确定性单元/契约测试（不依赖真实 MeloTTS）

- **接口/值对象**：`TtsRequest`/`AudioChunk`/`TtsVoice` 校验（空文本、非法 speed/volume/sample_rate、单声道/finite）。
- **假后端**：`FakeTtsBackend` 输出已知 PCM；验证 `synthesize`/`stream`、取消 token、异常包装。
- **假播放设备**：`FakePlaybackSink` 按虚拟时钟消费 chunk，回调实际播放 PCM；验证 `PlaybackReferenceTap` 按 `start_sample` 精确对齐、缺失区间返回 `None`、环形淘汰不串位。
- **状态机**：`IDLE -> LOADING -> SYNTHESIZING -> PLAYING -> IDLE`、`interrupt()` 在加载/合成/播放各阶段的行为、重复 interrupt/close 幂等、错误恢复、新 `speak()` 默认打断语义。
- **AEC 集成**：使用现有 `LoopbackAec`/仿真引擎验证：TTS 播放期参考对齐；纯回声被消除；近端打断产生 `barge_in.candidate`；停止后 `echo_tail_ms` 生效；缺参考自动半双工；设备延迟补偿后的残差变化。
- **重采样/格式**：非 16k 输入（如 24k/44.1k/48k 模拟）到 16k 的长度/时延/无爆音校验（使用确定性正弦信号）。

### 7.2 真实 MeloTTS 阶段（实现后）

- 权重加载/离线路径/许可证检查、CPU/GPU 首包与整体时延、中文/多语言发音质量抽检；
- 真实播放设备回环参考对齐、真机 ERLE/双讲/误打断率，仍按 `docs/06` 第 8 节门禁执行，**不得用 fake/仿真结果替代真机结论**；
- 与 LLM/对话侧联调：回复文本 → TTS 播放 → 打断/停止 → 语音识别链路闭环。

## 8. 待确认项

1. MeloTTS 当前版本 API 是否支持原生流式合成，以及实际输出采样率、语言/发音人列表；
2. 真实播放设备接口（sounddevice/ALSA/宿主回调）与能否获取实际消费 PCM 和输出缓冲延迟；
3. 模型权重目录、下载脚本集成、许可证确认；
4. 播放延迟校准流程与 `fade_out_ms`/队列上限默认值；
5. 是否需要 `TtsAecBridge` 独立封装，还是由宿主主循环直接调用 `TtsSession.reference_for_chunk()`。
