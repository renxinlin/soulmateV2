# 去除 Floor 能力与业务侧触发 TTS 的 AEC 集成设计

> 状态更新（2026-12-29）：本设计已由 `docs/15-consolidated-voice-input-overlap-tts-aec-design.md` 整合并**已落地实现**；如有冲突以 `docs/15` 为准。本文保留为设计过程留档。


- 日期：2026-12-28
- 状态：已被 `docs/15` 整合取代（历史设计稿；去除 Floor 与业务侧 TTS/AEC 实现已落地）
- 关联文档：
  - `docs/11-overlap-pipeline-without-arbiter.md`
  - `docs/12-melotts-tts-interfaces-and-aec-integration-design.md`
  - `docs/13-multispeaker-overlap-tse-bss-per-speaker-asr-design.md`
- 取代关系：本文取代 `docs/11`、`docs/12`、`docs/13` 中所有关于 Floor 窗口刷新、多段 Floor 决策、`trigger_dialogue`/`floor_reason` 的设计；TTS 接口主体仍参考 `docs/12`，但“何时调用 TTS”明确移到业务侧。

## 1. 目标与边界

### 1.1 需求

1. **彻底去除 Floor（轮次/发言权）能力**：语音输入模块不再维护唤醒词、语气词过滤、连续对话窗口、当前对话对象、是否触发对话等状态。
2. **本模块只做语音输入**：
   - 输入：麦克风 PCM、可选的播放回声参考 `ref`、播放状态 `tts_active`。
   - 输出：语音开始、barge-in 候选、 utterances 的最终转写与说话人分段、丢弃事件。
   - 不决定是否唤醒、是否回复、由谁回复、是否打断对话、是否调用 TTS。
3. **MeloTTS 调用与语音输入引擎解耦**：
   - 语音输入引擎不导入 MeloTTS/TTS 模块、不创建 `TtsSession`、不在 `turn.final` 后自动合成或播放。
   - 由业务模块（对话编排/机器人业务层）在需要时触发 MeloTTS 合成与播放。
4. **业务触发 TTS 时仍必须与 AEC 正确结合**：
   - 语音输入模块继续通过既有 `process_chunk(mic, ref, tts_active)` / AEC 后台契约消费“实际播放 PCM 参考 + 播放状态”。
   - 业务侧触发播放时，通过业务/TTS 集成层提供真实回放参考与准确的 `tts_active`，而不是让引擎直接依赖 TTS。

### 1.2 非目标

- 不实现 MeloTTS 适配器、播放设备、音频设备回调。
- 不定义业务侧的唤醒词/对话策略/LLM 回复/打断策略实现。
- 不修改 AEC/VAD/ASR/TSE/BSS 的模型算法。
- 不承诺真实 MeloTTS 或真机 AEC 的精度/时延；真实 GPU/真机门禁仍按 `docs/06` 执行，不能用仿真或 mock 结果替代。

### 1.3 模块职责边界

| 模块 | 职责 | 明确不负责 |
|---|---|---|
| 语音输入核心 `rvi` | AEC → VAD/端点 → Diarization/声纹 → TSE/BSS → ASR → 可选 LLM 转写纠错 → 说话人分段事件 | Floor、唤醒判定、对话状态、TTS 合成/播放、回复决策 |
| 业务模块（本仓库外或宿主侧） | 消费语音事件；唤醒/对话/轮次策略；决定回复与打断；触发 TTS | 麦克风采集/AEC 参考对齐内部实现（通过契约对接） |
| TTS 集成层（MeloTTS/Session/Playback） | 文本合成 PCM、播放队列、取消/打断、输出实际播放回调 | 决定何时回复；直接操作语音输入引擎内部状态 |
| AEC 参考桥（业务侧） | 保存实际播放 PCM 参考与播放期状态，向主循环提供按采样对齐的快照 | 合成、AEC 算法、Floor 状态 |

## 2. 去除 Floor 能力设计

### 2.1 现状与删除范围

当前 Floor 实现与耦合点：

| 位置 | 现状 | 处理 |
|---|---|---|
| `src/rvi/core/floor.py` | `FloorManager` 维护 `_current_speaker/_last_active_sample`，实现唤醒词/语气词/连续对话窗口/换人规则 | **删除整个模块** |
| `src/rvi/core/engine.py` | `self.floor = floor or FloorManager.from_config(cfg)`；`set_tts_active()` 与 `process_chunk()` TTS 结束边沿调用 `floor.refresh()`；`_finalize_utterance()` 调用 `floor.decide()` 并写入事件 | 移除 floor 属性、构造参数、refresh 调用、decide 调用 |
| `src/rvi/config.py` | `wake_words`、`backchannels`、`active_dialog_window_ms`、`require_wake_word_for_new_speaker` 及 `active_dialog_window_samples`、相关校验 | 删除 Floor 专用配置与属性；`echo_tail_ms` 保留（AEC 回声尾音门控需要） |
| `src/rvi/types.py` | `TurnFinalEvent.trigger_dialogue`、`TurnFinalEvent.floor_reason` | 删除；不再在核心事件中表达“是否触发对话” |
| `src/rvi/__init__.py`、`src/rvi/core/__init__.py` | 导出 `FloorManager`/`FloorDecision` | 删除导出 |
| LLM 纠错词表 | `_correction_glossary` 自动合并 `llm_glossary` 与 `wake_words` | 不再隐式合并；领域词/唤醒词由业务通过 `llm_glossary` 或 `CorrectionContext.glossary` 显式提供 |
| 测试/脚本/文档 | 大量断言 `trigger_dialogue`/`floor_reason`、场景名 `single_speaker_floor` | 迁移为事件输出/segments 断言；业务侧 Floor 行为在业务测试中覆盖 |

### 2.2 去除后的核心输出契约

语音输入引擎对每个通过最短时长、有效音频、ASR 非空校验的 utterance **必定输出一次 `TurnFinalEvent`**，不因没有唤醒词、语气词或换人而被抑制。是否丢弃、是否进入对话由业务层决定。

`TurnFinalEvent`（结合 `docs/11` 的无 Arbiter 设计）保留输入侧字段，删除 Floor 字段：

| 字段 | 说明 |
|---|---|
| `type` | `"turn.final"` |
| `utt_id` 与起止样本字段 | utterance 时间边界 |
| `speaker_id` / `identity_confidence` / `speaker_slot` / `track_id` | 说话人归属元数据 |
| `overlap` / `overlap_ratio` | 重叠检测结果 |
| `source` / `route_reason` / `degraded` | 输入/分离路由结果（非对话触发原因） |
| `text` / `language` / `emotion` / `events` | ASR（及可选 LLM 转写纠错）结果 |
| `revision` | 固定为 1（`docs/11`） |
| `segments` | 权威说话人分段；每段包含 `speaker_id/text/confidence/source/fallback/route_reason` 等输入侧元数据 |
| ~~`trigger_dialogue`~~ | **删除** |
| ~~`floor_reason`~~ | **删除** |

`SpeakerSegment` 不包含任何 Floor 字段。`docs/13` 中“逐段调用 FloorManager、设置 `trigger_dialogue`”的设计取消；多说话人结果全部作为输入分段输出，由业务决定哪些分段进入回复流程。

`BargeInCandidateEvent` 保留为**声学观测事件**：它表示 AEC/VAD 在 TTS 播放期间检测到可能的近端语音，仅供业务/宿主决定是否调用 TTS 打断；它不是对话轮次决策，不自动触发任何 TTS 操作。是否保留事件名为后续兼容项见第 8 节。

### 2.3 引擎内部行为变化

- 删除 `VoiceInputEngine.__init__(..., floor=...)` 参数与 `self.floor`。
- `_finalize_utterance()` 不再调用 `floor.decide()`，固定生成含 `segments` 的 `TurnFinalEvent`，并照常更新输入侧统计与 LLM recent context。
- `set_tts_active()` / `process_chunk()` 在播放状态下降沿只做 AEC 相关处理：
  ```text
  prev_tts and not tts:
      echo_hold_until = max(echo_hold_until, at_sample + echo_tail_samples)
      # 不再调用 floor.refresh()
  ```
- `process_chunk()` 不读取任何 Floor 配置，也不判断文本是否为唤醒词/语气词。
- `VoiceInputEngine` 仍保留 `process_chunk(mic, ref, tts_active)`、`set_tts_active()` 作为 AEC 输入接口；它们只影响 AEC/回声门控，不再影响对话状态。

### 2.4 业务侧接手 Floor

业务模块消费 `SpeechStartedEvent`、`TurnFinalEvent`、`BargeInCandidateEvent`、`UtteranceDiscardedEvent` 后自行实现：

- 唤醒词/语气词/反馈词过滤；
- 当前对话对象、连续对话窗口、是否切换说话人；
- 多说话人时选择一个或多个分段进入回复；
- 何时清空对话状态、何时回复、何时忽略。

核心模块不提供 `FloorManager` 兼容壳，也不保留已删除配置字段的“静默忽略”语义；这是明确的事件/配置契约变更，需要同步更新仓库内脚本、测试、文档和外部宿主。若外部宿主短期需要旧字段，可在业务适配层根据历史策略重建，不进入语音输入核心。

## 3. MeloTTS 解耦与业务触发设计

### 3.1 总体数据流

```text
┌────────────────────────────── 业务模块（宿主侧） ──────────────────────────────┐
│ 消费语音输入事件（turn.final / barge_in.candidate ...）                      │
│ 业务策略：唤醒/对话/回复/打断决策                                              │
│ 需要回复时调用：tts.speak(TtsRequest)  ──► MeloTTS 合成 ──► PlaybackSink 播放  │
│                                                    │                              │
│                                                    ▼ 实际播放回调                │
│                                         PlaybackReferenceTap                     │
│                                                    │ 写入实际播放 PCM/播放状态    │
│                                                    ▼                              │
│                                         AecReferenceBridge（业务侧）              │
│                                                    │ snapshot(chunk_start, n)     │
└────────────────────────────────────────────────────┼──────────────────────────────┘
                                                     ▼
主循环：mic = capture.read_chunk()
        snap = bridge.snapshot_for_chunk(engine.next_sample, mic.size)
        events = engine.process_chunk(mic, ref=snap.ref, tts_active=snap.tts_active)
```

核心原则：

1. **调用方向单向且解耦**：`MeloTTS` 只被业务模块调用；`VoiceInputEngine` 只消费 `mic/ref/tts_active`，不知道 TTS 后端、请求文本或会话状态。
2. **播放与合成不阻塞采集主循环**：业务触发 TTS 使用 TTS 自身线程/队列和异步句柄（`docs/12` 的 `TtsHandle`/`TtsSession`）；主循环只做参考快照与 `process_chunk`。
3. **AEC 参考来自实际播放**：不使用合成后尚未播放的 PCM 作为参考，不使用静音伪造参考；缺失时按无参考半双工降级。

### 3.2 依赖与包边界规则

- `src/rvi/core/`、`src/rvi/config.py`、`src/rvi/local_runtime.py` 不得导入 `rvi.tts`、`melotts` 或任何播放库。
- 建议 MeloTTS 面向对象接口放在可选集成包 `src/rvi/tts/`（见 `docs/12`），仅供业务/宿主导入；若部署上业务与语音输入分仓库/分进程，可直接把该包或等价实现放在业务侧，不需要修改语音输入引擎。
- TTS 集成包不得导入 `VoiceInputEngine`、不得回调引擎内部方法；它只暴露播放参考/状态快照，由主循环注入引擎参数。
- `EngineConfig` 不包含任何 TTS/MeloTTS 字段（无 `model_dir/voice/tts_enabled` 等）；TTS 配置由业务侧 `TtsConfig` 管理。
- `turn.final` 事件中不包含“请播报/回复文本/TTS 请求”等指令；引擎只输出转写结果。

### 3.3 业务触发调用时序

```text
1. 主循环持续：engine.process_chunk(mic, ref, tts_active)
2. 引擎产生 turn.final（语音输入结果，不做唤醒/回复判断）
3. 业务模块异步消费事件：
     - 按业务策略判断是否需要回复/唤醒；
     - 生成回复文本；
     - 调用 tts.speak(TtsRequest(text=..., voice=...))，获得 TtsHandle；
     （此步骤不在引擎线程/process_chunk 内执行）
4. TTS 会话在后台合成并写入 PlaybackSink，设备实际播放；
5. 播放回调把实际播放 PCM 按全局样本时钟写入参考缓冲，并维护播放时钟；
6. 主循环每次取麦克风 chunk 前，以 engine.next_sample 为 chunk_start
   从业务侧 bridge 取 [chunk_start, chunk_start+n) 的对齐参考与 tts_active；
7. engine.process_chunk(..., ref=snap.ref, tts_active=snap.tts_active)
   —— AEC 后端按现有契约处理；引擎不感知 TTS 请求生命周期。
```

业务触发 TTS 的频率/队列/打断策略都在业务与 TTS 层；语音输入引擎只保证在收到正确 `ref/tts_active` 时完成回声抑制与输入事件输出。

## 4. 业务触发 TTS 时的 AEC 结合契约

### 4.1 既有 AEC 契约不变

- `AecBackend.process(mic, ref, tts_active, sample_rate) -> AecResult` 保持不变（`src/rvi/backends/base.py:25-33`）。
- `VoiceInputEngine.process_chunk(mic, ref=None, tts_active=None)` 保持不变，`ref` 必须与 `mic` 等长、1-D、finite；`tts_active` 可由参数或 `set_tts_active()` 提供。
- 引擎不新增 AEC/TTS 强依赖；业务侧只负责按样本时间提供 `ref` 与准确状态。

### 4.2 业务侧参考快照（建议数据契约）

业务/AEC 桥向主循环暴露只读快照（不进入核心依赖）：

```python
@dataclass(frozen=True)
class PlaybackAecSnapshot:
    ref: Optional[np.ndarray]      # 与下一块 mic 等长、16k 单声道、按样本对齐
    tts_active: bool               # 声学路径中是否可能仍有 TTS 播放（含设备缓冲）
    reference_quality: str = "missing"  # aligned | estimated | missing（供业务日志/门禁）
    playback_epoch: int = 0        # 本次播放代号，用于丢弃迟到回调
```

主循环使用的核心输入仍只是 `snap.ref` 与 `snap.tts_active`；`reference_quality/playback_epoch` 由业务层记录与校验，不改变引擎接口。

### 4.3 参考信号规则

1. **来源真实**：仅从实际播放设备回调/已消费播放队列得到 PCM，经音量、格式转换、设备缓冲后的最终播放形式；不使用 MeloTTS 合成但尚未播放的整段音频。
2. **按样本对齐**：参考缓冲按全局采样时间戳索引；`ref_delay_samples` 可由业务配置校准，覆盖设备输出延迟与声学路径延迟。MIC 48k/输出重采样到引擎 16k 时按样本时间映射，不能按块序号简单对齐。
3. **长度一致**：`ref` 与 `mic` 等长；区间缺失、尚未播放、回调丢失或播放已停止且无尾音时返回 `None`，**不得用全零数组冒充有效参考**。
4. **容量**：参考环形缓冲至少覆盖 `echo_tail_ms + 最大播放队列/设备缓冲延迟 + 抖动余量 + chunk`。
5. **代数隔离**：每次新播放有 `playback_epoch`；旧请求/旧设备的晚到回调若 epoch 过期必须丢弃，避免打断后被迟到参考污染 AEC。

### 4.4 `tts_active` 状态规则

- `tts_active=True`：从设备可能开始输出第一帧 PCM（含已入设备缓冲）到设备确认停止/排空为止；合成阶段尚未播放时由业务按实际播放状态决定，不应因为 `speak()` 已调用就提前置 True，也不应在设备仍出声时提前置 False。
- 播放中途欠载/短暂队列为空但设备缓冲可能仍有残余时，保持 True 直到确认无声；若确实无参考可提供，由引擎走无参考半双工兜底。
- `tts_active` 由 True 变 False：
  - 引擎设置 `echo_hold_until = max(echo_hold_until, chunk_start + echo_tail_samples)`；
  - 不再刷新 Floor 状态（Floor 已删除）。
- 播放触发在 `process_chunk` 之外发生时，宿主下一次 `process_chunk` 必须以参数传入最新状态；`set_tts_active()` 仅作为同一 AEC 状态输入的便捷接口，不能承载对话/Floor 语义。
- MeloTTS 合成失败或播放启动前取消：若从未实际播放，不需要制造 `tts_active=True`；若已播放，必须按设备确认停止的时序置 False 并保留尾音门控。

### 4.5 线程与时序

| 线程/执行者 | 动作 |
|---|---|
| 采集主循环 | 读取 mic；调用 `bridge.snapshot_for_chunk(engine.next_sample, n)`；调用 `engine.process_chunk()`；分发事件给业务 |
| 业务/对话线程 | 消费事件、执行 Floor/回复策略、调用 `tts.speak()`；不直接改引擎内部状态 |
| TTS 合成线程 | MeloTTS 推理、重采样/分块、写入有界播放队列 |
| 播放回调线程 | 设备消费 PCM 后调用 tap `on_played(start_sample, pcm)`，更新参考缓冲与播放状态 |

要求：参考缓冲与 `tts_active` 的发布/读取线程安全且不阻塞采集主循环；播放回调不得回调引擎；TTS 合成/播放不得在 `process_chunk()` 内同步执行。业务需要立即更新引擎状态时只通过下一次 `process_chunk` 参数或线程安全的 `set_tts_active()`。

### 4.6 打断/barge-in 与无参考降级

```text
engine.process_chunk(..., tts_active=True)
  -> AEC/VAD 发现可靠近端语音
  -> 输出 BargeInCandidateEvent（仅供参考，不改写对话状态）
  -> 业务决定是否打断
       -> 是：tts.interrupt(reason="barge_in")
            -> 取消合成/清空播放队列/设备停止（可淡出）
            -> 设备确认停止后 tts_active -> False
            -> 引擎在后续 chunk 应用 echo_tail_ms 尾音门控
       -> 否：业务忽略，继续播放
```

- 引擎不自行调用 `tts.interrupt()`，也不根据 `BargeInCandidateEvent` 做 Floor 决策。
- 无播放参考 tap、参考缺失、窗口对不齐或播放设备不支持实际消费回调时：`ref=None` + `tts_active=True` 触发引擎既有半双工整帧抑制；业务需记录降级指标/告警，这属于降级而非正常 AEC 结合。
- 播放设备故障/欠载：TTS 集成层负责清理队列与状态，最终向引擎提供 False；语音输入主链路继续运行，不阻塞采集。

### 4.7 失败与降级矩阵

| 场景 | TTS/业务侧 | 语音输入引擎 |
|---|---|---|
| MeloTTS 未安装/加载失败 | 业务收到错误，不启动播放 | 无感知，正常输出语音事件 |
| 合成成功但播放前取消 | `tts_active=False`、不产生参考 | 无回声门控，无需特殊处理 |
| 播放中打断 | 停止设备，确认后置 False | 已收到参考期间正常 AEC；下降沿启用尾音门控 |
| 参考回调缺失/延迟 | 快照返回 `ref=None`（不造假） | 半双工抑制；记录 AEC 降级指标（宿主/引擎既有路径） |
| 播放停止但迟到回调 | 按 `playback_epoch` 丢弃 | 不被迟到参考污染 |
| 多轮 TTS 连续播放 | 队列按业务配置串行/打断，epoch 更新 | 持续以真实状态/参考运行 |

## 5. 接口与配置变更汇总

### 5.1 `EngineConfig`

- 删除：`wake_words`、`backchannels`、`active_dialog_window_ms`、`require_wake_word_for_new_speaker` 及 `active_dialog_window_samples` 属性、对应校验。
- 保留：`echo_tail_ms`（AEC 回声尾音门控）、`llm_correction_enabled`/`llm_glossary` 等转写纠错配置（LLM 纠错是 ASR 文本质量尾模块，不是 Floor）。
- 不新增任何 TTS/MeloTTS 配置项。

### 5.2 `VoiceInputEngine` API

| API | 变更后语义 |
|---|---|
| `__init__(..., floor=...)` | 删除 `floor` 参数 |
| `process_chunk(mic, ref=None, tts_active=None)` | 只做语音输入与 AEC；返回输入侧事件；不调用 Floor/TTS |
| `set_tts_active(active)` | 仅用于 AEC 播放状态同步；下降沿只设置 `echo_hold_until` |
| `TurnFinalEvent` | 删除 `trigger_dialogue`/`floor_reason`；保留 `segments` 等输入侧字段 |
| `BargeInCandidateEvent` | 保留为 advisory 事件，供业务决定是否打断 TTS |
| `FloorManager`/`FloorDecision` | 删除，不再导出 |

### 5.3 TTS 集成侧

- `docs/12` 中的 `TtsBackend`/`TtsSession`/`PlaybackSink`/`EchoReferenceBuffer` 等接口仍适用，但：
  - `speak()` 只能由业务模块调用；
  - `TtsSession`/`TtsAecBridge` 不导入 `VoiceInputEngine`；
  - `TtsAecBridge.snapshot_for_chunk()` 返回 `ref/tts_active`（可选 `reference_quality/playback_epoch`），由宿主主循环传给 `process_chunk`；
  - TTS 配置独立于 `EngineConfig`，默认不启用、缺失依赖不影响语音输入。

## 6. 实现阶段影响面（迁移清单）

1. 删除 `src/rvi/core/floor.py`，清理 `engine.py`、`__init__.py` 导出、`config.py` Floor 字段/派生属性/校验、`types.py` Floor 字段。
2. 清理 LLM 纠错中与 `wake_words` 的隐式合并；需要热词时由业务填 `llm_glossary` 或 `CorrectionContext.glossary`。
3. 更新 `scripts/simulate_demo.py`、`scripts/verify_llm_correction.py`、`scripts/e2e_latency_report.py`、`scripts/run_microphone.py` 中 Floor 断言/参数/输出；场景 `single_speaker_floor` 改为输入事件覆盖场景（名称实现阶段确定）。
4. 更新测试：删除 Floor 单元测试；引擎集成测试改为断言所有有效 utterance 均输出 `turn.final`/`segments`，不再断言 `trigger_dialogue/floor_reason`；业务 Floor 若需要保留测试，迁移到业务侧模块。
5. 更新文档：`docs/01`、`docs/04`、`docs/05`、`docs/06`、`docs/09`、`docs/11`、`docs/12`、`docs/13`、`README.md` 中 Floor/自动 TTS 描述，统一以本文为准。
6. 业务/宿主接入改造：
   - 业务消费 `turn.final.segments` 并自行实现唤醒/对话/回复策略；
   - 业务通过 `TtsSession.speak()` 触发 MeloTTS；
   - 主循环接入业务侧参考桥，按 `engine.next_sample` 对齐传入 `ref/tts_active`；
   - 删除宿主对 `turn.final.trigger_dialogue/floor_reason` 的依赖。

## 7. 验证计划（实现阶段执行）

### 7.1 解耦与接口契约测试（确定性，不依赖真实 MeloTTS/设备）

- **无 Floor**：`floor.py` 不存在且无导出；`EngineConfig` 不接受 Floor 字段；引擎构造不接受 `floor` 参数；唤醒词文本、语气词文本、连续多轮、换人说话均正常输出 `turn.final`（不抑制）。
- **无 TTS 耦合**：静态/导入测试确认 `rvi.core`、`rvi.config`、`rvi.local_runtime` 不导入 `rvi.tts`/MeloTTS/播放库；遍历引擎源码/行为确认 `turn.final` 不会触发合成或播放；初始化引擎不加载 TTS 依赖。
- **业务触发契约**：业务处理器接收 `turn.final` 后异步调用 fake TTS `speak()`，引擎在合成/播放期间继续处理麦克风 chunk，不阻塞、不丢事件。
- **事件契约**：`TurnFinalEvent` 无 `trigger_dialogue/floor_reason` 字段；`segments` 为多说话人权威结果；`BargeInCandidateEvent` 只产生观测事件，不调用 TTS。

### 7.2 AEC 结合契约测试（fake TTS/播放/工具）

- **真实播放参考**：fake 播放设备按虚拟时钟消费 PCM 并触发 tap；业务 bridge 按 `engine.next_sample` 取参考，验证引擎 AEC 收到等长、按样本对齐的实际播放 PCM；纯回声场景被抑制，TTS 播放期有参考时不做全帧半双工误杀。
- **状态时序**：`speak()` 后播放开始置 `tts_active=True`；打断/自然播放结束后设备确认停止才置 False；验证引擎下降沿在下一 chunk 设置 `echo_tail_ms` 尾音门控。
- **打断**：近端语音在播放期产生 `barge_in.candidate`；业务调用 `tts.interrupt()` 后设备停止、状态转 False、尾音门控生效；业务忽略打断时引擎继续正常处理回声。
- **降级**：无参考 tap / 参考区间缺失时 `ref=None` + `tts_active=True` 自动半双工；不得以全零参考通过测试；TTS 合成失败时引擎不受影响；迟到/旧 epoch 播放回调被业务桥丢弃。
- **重采样/延迟**：非 16k 播放下采样到 16k、固定延迟补偿后参考对齐残差符合预期（确定性正弦信号测试）。

### 7.3 回归与真实门禁

- 现有单说话人、重叠 TSE/BSS、声纹、LLM 纠错、VAD/端点、`wait_async/close` 回归；所有事件序列不再包含 Floor 字段。
- 真实 MeloTTS + 真实播放设备 + 真实麦克风 AEC 回环、ERLE/双讲/误打断/尾音门控数据仍按 `docs/06` 第 8 节执行并记录为 pending 直至真机完成；fake/仿真结果不得写成真机结论。

## 8. 待确认项

1. 外部宿主是否需要一份短期兼容适配层（把核心 `turn.final` 映射为旧 `trigger_dialogue/floor_reason` 字段），该适配层应放在业务侧还是独立升级包；
2. `BargeInCandidateEvent` 是否保持现名，还是后续更名为更中性的 `speech_during_playback`（本阶段建议保持现名并明确其 advisory 语义）；
3. TTS/MeloTTS 集成包的部署归属：保留可选 `src/rvi/tts/` 但禁止核心导入，还是直接拆分到业务仓库/独立包；
4. 业务侧 AEC 参考桥的 `reference_quality`/`playback_epoch` 是否需要作为引擎日志指标透传，还是仅由业务/宿主监控；
5. 参考延迟校准、播放队列上限、淡出参数在真实设备上的标定流程与默认值（需真机验证）。
