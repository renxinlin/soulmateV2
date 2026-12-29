# 语音输入 / 重叠分离 / TTS-AEC 综合设计

- 日期：2026-12-29
- 状态：**已落地实现**（核心/可选 TTS 包/测试/脚本/文档已按本文迁移；真实 GPU/真机/真实 LLM/真实 MeloTTS/5 源 BSS 等门禁仍为 pending，见 7.2）
- 说明：本文整合并取代 `docs/11`、`docs/12`、`docs/13`、`docs/14` 中的设计内容；如有冲突以本文为准。实现与验证记录见 7.4。

## 1. 目标与模块边界

本模块**只做语音输入**：

```text
mic + ref(可选) + tts_active
        │
        ▼
AEC → VAD/端点 → Diarization/声纹 → 重叠路由（已知声纹逐个 TSE + 残差 BSS / RAW）
    → 逐说话人 ASR → 可选 LLM 转写纠错 → 不可变语音输入事件
```

- **不负责**：Arbiter/结果修订、Floor/唤醒词/语气词/连续对话窗口、对话决策、回复生成、TTS 合成与播放触发。
- **输入契约不变**：`process_chunk(mic, ref=None, tts_active=None)`；`ref` 为实际播放回声参考，`tts_active` 为播放状态。
- **输出事件**：`speech.started`、`barge_in.candidate`（仅声学观测，advisory）、`turn.final`（含权威 `segments`）、`utterance.discarded`。
- 所有有效 utterance 都输出不可变 `turn.final`；是否唤醒、回复、打断 TTS 全部由业务模块决定。
- MeloTTS 与语音输入引擎完全解耦：由业务模块按需触发；触发播放时必须通过 AEC 参考契约接入引擎。

## 2. 去除 Arbiter 与不可变最终事件

### 2.1 删除内容

- 删除 `src/rvi/core/arbiter.py`、`ResultArbiter`、`_canonical`、`register_final()`、`build_revision()`。
- 删除 `TurnRevisionEvent` / `turn.revision`；结果不跨事件覆盖/修订，`revision` 固定为 1。
- 每个 utterance 使用局部 `OverlapUtteranceContext` 收集结果，收敛后一次输出 `turn.final` 并销毁，不保存历史 canonical，不是变相 Arbiter。

### 2.2 收敛与超时

- TSE/BSS/ASR 在输出 `turn.final` 前收敛；`overlap_join_timeout_ms` 控制总等待上限，达上限以已有结果输出，标记 `degraded=True`、`route_reason="overlap_join_timeout"`，写入 `uncovered_speakers`/`missing_branches`。
- 超时后晚到结果不生成 revision，直接丢弃并计 `late_branch_results_dropped`。
- `turn.final` 字段：utterance 起止时间、`speaker_id/text/language/emotion/events` 兼容字段、`overlap/overlap_ratio`、`source`、`route_reason`、`degraded`、`segments`、`uncovered_speakers`、`missing_branches`、`revision=1`。
- `SpeakerSegment` 扩展：`speaker_id/text/confidence/source(raw|tse|bss)/segment_id/fallback/route_reason/language/emotion/events/start_sample/end_sample`。
- `UtteranceDiscardedEvent` 原因补充：`all_branches_failed`、`overlap_join_timeout`，保留 `too_short/missing_audio/empty_transcript/asr_error`。

## 3. 去除 Floor 能力

- 删除 `src/rvi/core/floor.py`、`FloorManager`/`FloorDecision` 及相关导出、`VoiceInputEngine` 的 `floor` 构造参数与所有 `floor.refresh()`/`floor.decide()` 调用。
- 删除 `EngineConfig` 中的 `wake_words`、`backchannels`、`active_dialog_window_ms`、`require_wake_word_for_new_speaker` 及派生属性/校验；保留 `echo_tail_ms`（AEC 尾音门控）。
- 删除 `TurnFinalEvent.trigger_dialogue/floor_reason` 及 `TurnRevisionEvent` 中的同名字段；`SpeakerSegment` 不含 Floor 字段。
- LLM 纠错词表不再自动合并 `wake_words`；业务通过 `llm_glossary` 或 `CorrectionContext.glossary` 显式提供领域词/唤醒词。
- `set_tts_active()`/`process_chunk()` 的播放下降沿只做 AEC 处理：设置 `echo_hold_until = max(echo_hold_until, chunk_start + echo_tail_samples)`，不再刷新 Floor。
- 唤醒、语气词过滤、当前对话对象、连续对话窗口、多说话人选择回复等全部由业务模块消费事件后自行实现；核心不保留兼容壳。

## 4. 重叠语音：已知声纹逐个 TSE → 残差 BSS → 全部 ASR

### 4.1 活跃说话人与声纹确认

- 从 Diarization/Track 构建 `ActiveSpeakerSet`，保留活跃时长 ≥ `speaker_min_active_ms` 的槽位，受 `max_speakers`/`overlap_max_speakers` 限制。
- `SpeakerRef`：`key/slot/speaker_id/track_id/voiceprint_confirmed/cue/identity_confidence/active_ms/prob_sum/is_dominant`。
- 只有通过声纹识别（`identity_min_score` + `identity_min_margin`）确认的已知说话人设 `voiceprint_confirmed=True`，才允许进入 TSE。
- 已知说话人的 cue 优先取 `registry.cue_for(speaker_id, query=track.embedding)`，无注册 cue 时仅可用该确认身份的 track embedding。
- 未知/未确认说话人不进入 TSE；已知但无有效 cue 标记 `tse_skipped_no_cue`，保留在残差中由 BSS 兜底。
- 稳定排序：`is_dominant` 优先，再按 `(identity_confidence, active_ms, prob_sum, slot)` 稳定排序。

### 4.2 TSE 阶段：已知声纹逐个执行

- 保留 `TseBackend.extract(audio, target_cue, sample_rate) -> np.ndarray`；扩展 `TseTargetResult(speaker_key, audio, score, cancel_gain, error)` 与可选 `TseCapability(max_targets, supports_batch, supports_quality_score)`。
- 对已知且有效 cue 的说话人**逐个**调用 TSE（一次一个目标，默认串行），受 `tse_max_targets` 与 `tse_target_timeout_ms` 约束。
- 每个输出独立校验：1-D、与混合 `clean_audio` 等长、finite、非全零、RMS/质量阈值；失败/低质量/超时目标不参与残差消除。
- 每个有效 TSE 输出独立提交 ASR；ASR 可在后续 TSE 执行期间按并发限制异步运行。
- 单个 TSE 目标失败不影响其他目标、残差构建和 BSS 阶段。

### 4.3 去除已提取目标与残差构建

- 残差公式：`residual = clean_audio - Σ(g_i × tse_audio_i)`，按稳定顺序逐个消除。
- 只有通过校验、`error is None` 且 `score >= tse_residual_min_score` 的 TSE 输出才参与消除；否则记入 `skipped_keys` 并保留在残差中。
- 增益 `g_i`：优先使用后端 `cancel_gain`；未提供时默认 `1.0`，或 `residual_gain_mode="ls"` 时用最小二乘估计并裁剪到保守范围 `residual_cancel_gain_min/max`（默认上限不超过 1.0，避免过消除）。
- 对齐：TSE 输出必须与 `clean_audio` 同一采样时间轴且等长；无法对齐/不等长不参与消除（但有效 TSE 结果仍可 ASR）。
- 残差结果校验：1-D、finite、长度一致；`rms >= residual_min_rms` 且有效语音时长 ≥ `residual_min_ms` 才 `valid=True`；不足则跳过 BSS，计 `bss_skipped_residual_empty`。
- 设计认可纯波形消除可能存在 TSE 泄漏/欠消除/过消除风险，需用真实模型数据标定质量门槛和增益；残差中残留已知说话人由 BSS 声纹归属/去重兜底。

### 4.4 BSS 阶段：只处理残差

- 保留 `BssBackend.separate(audio, sample_rate, max_sources) -> List[BssSource]`；扩展 `BssCapability(max_sources, supports_streaming)` 与 `BssSource(audio, confidence, source_id, 可选质量/activity/embedding)`。
- BSS 输入固定为 `residual`，不得处理原始混合音频（无有效 TSE 时 `residual == clean_audio`，此时等价于处理原混合）。
- 请求源数：`min(bss_max_sources, capability.max_sources, max(1, overlap_max_speakers - covered_known_speakers))`，实际以后端能力为准。
- 残差为空/有效语音不足时不调用 BSS。
- 当前本地 `MossFormer2LocalRunner` 默认 `num_spks=2`，因此本地最多 2 个 BSS source；5 个未知说话人全分离必须升级 ≥5 源模型/runner 并声明能力，不能只改配置假装支持。
- BSS source 做声纹归属、去重与已知回填：
  - 命中未知身份 → `unknown_bss_i`（稳定序号）；
  - 命中已由 TSE 覆盖且 TSE ASR 非空的已知说话人 → 仍执行 ASR，但视为残差泄漏/重复候选，不新增 segment，计 `bss_known_leakage`；
  - 命中 TSE 失败/无 cue/输出被门控/ASR 失败或空的已知说话人 → 作为该说话人的兜底 segment（`source="bss"`, `fallback=True`），计 `bss_recovered_known`；
  - 多个 source 命中同一 speaker → 保留 confidence/quality 最高者，其余计 `bss_duplicate_speakers`。
- **所有有效 TSE 输出与所有有效 BSS source 均分别进行 ASR**；去重只影响最终 segments，不跳过 ASR（能量/时长门控不通过的 source 除外）。
- RAW 兜底：仅当没有任何有效 TSE 输出且没有任何有效 BSS source 时，对原始 `clean_audio` 做一次 ASR，`source="raw"`、`fallback=True`、`degraded=True`。

### 4.5 ASR、纠错与输出

- `AsrBackend.transcribe()` 接口不变；引擎侧 `AsrExecutor` 管理并发、超时、取消和异常隔离。
- 默认 `asr_max_concurrency=1`（FunASR 非线程安全）；可注入独立实例池提高并发。
- 每个 ASR 任务独立失败/超时/空文本隔离；空文本可先尝试同说话人备选候选，仍失败加入 `asr_failed_speakers`。
- TSE/BSS 结果文本非空时按现有流程执行可选 LLM 纠错；本模块不做 Floor 判定。
- `segments` 排序稳定：说话人槽位升序、`unknown_bss` 后置、同人优先级 `tse > bss > raw`；收敛后更新 recent context。

### 4.6 5 人重叠能力边界

- K 个已知且有 cue 说话人：逐个 TSE 可覆盖 K 人；残差 BSS 最多覆盖剩余内容中本后端能力允许的源数。
- 5 个未知说话人：TSE 不处理，残差 BSS 当前最多 2 源 → 最多 2 个 BSS segments，其余进入 `uncovered_speakers`、`degraded=True`，不得伪造完整覆盖。
- 5 个已知且有 cue 且 TSE 全部成功：5 个 TSE 分别 ASR；若残差为空/低于门限则跳过 BSS。
- TSE 部分失败：失败目标不消除，留在残差由 BSS/声纹归属尝试回填；未覆盖者显式标记。
- 能力不足或后端不可用：输出 `missing_branches`、`uncovered_speakers`、`degraded=True`，不阻塞主循环。

### 4.7 编排、线程与配置

- 阶段顺序固定：**声纹确认 → 已知逐个 TSE → 残差构建 → 残差 BSS → 收敛输出**；BSS 不得提前处理原混合。
- `SeparationScheduler`（线程池/有界队列）调度 TSE、残差构建和残差 BSS；`AsrExecutor` 管理 ASR；主循环 `process_chunk()` 不阻塞等待慢任务。
- `wait_async(timeout)` 等待/返回可输出事件；`close(wait_async=True)` 取消或等待在途任务并清理上下文；队列满记录分支丢弃，不阻塞主循环。
- 关键配置：`tse_enabled/bss_enabled`（独立阶段开关）、`tse_max_targets`、`tse_target_timeout_ms`、`overlap_join_timeout_ms`、`overlap_max_speakers`、`speaker_min_active_ms`、`bss_max_sources`、`source_min_rms/source_min_ms`、`tse_residual_min_score`、`residual_gain_mode`、`residual_cancel_gain_min/max`、`residual_min_rms/residual_min_ms`、`asr_max_concurrency`、`asr_task_timeout_ms`。
- 关键指标：TSE 请求/成功/失败/无 cue、TSE 输出进入 ASR、残差消除/跳过/能量比/残差为空、BSS jobs/输入为残差/source 数/失败/重复/泄漏/已知回填、ASR TSE/BSS 请求/失败/空文本/超时、overlap 超时/晚到丢弃/覆盖率/uncovered/raw fallback。

## 5. MeloTTS 面向对象接口与 AEC 集成

### 5.1 解耦原则

- **调用方是业务模块**：业务消费 `turn.final` 后按自身策略决定回复，并调用 MeloTTS；`VoiceInputEngine` 不导入 `rvi.tts`/`melotts`/播放库，不创建 TTS 会话，不在 `turn.final` 后自动合成或播放。
- `EngineConfig` 不包含任何 TTS/MeloTTS 配置；`TtsConfig` 属于业务/TTS 侧。
- 可选 `src/rvi/tts/` 集成包仅供业务/宿主导入；不得导入 `VoiceInputEngine` 或回调引擎内部方法；部署上可拆分到业务仓库/独立包。
- `turn.final` 不含“请播报/回复/TTS 请求”指令；`barge_in.candidate` 只供业务决定是否 `tts.interrupt()`，引擎不主动打断 TTS。
- TTS 合成/播放不阻塞采集主循环；主循环只做参考快照和 `process_chunk()`。

### 5.2 OO 接口（已落地于 `src/rvi/tts/`）

```python
# 值对象
AudioFormat(sample_rate=16000, channels=1, sample_dtype="float32")
TtsVoice(voice_id, language="", display_name="", sample_rate=16000)
TtsRequest(text, language="ZH", voice_id="", speed=1.0, volume=1.0,
           sample_rate=16000, stream=True, request_id="", extra={})
AudioChunk(samples, sample_rate, seq=0, is_final=False, text_span=(0, 0))
TtsAudio(samples, sample_rate, duration_ms=0)

# 合成后端
class TtsBackend(Protocol):
    name: str
    output_format -> AudioFormat
    supports_streaming: bool
    def load(config): ...
    def warmup(): ...
    def list_voices() -> tuple[TtsVoice, ...]: ...
    def synthesize(request, cancel=None) -> TtsAudio: ...
    def stream(request, cancel=None) -> Iterator[AudioChunk]: ...
    def close(): ...

# 取消/句柄
CancelToken: cancel(), cancelled, raise_if_cancelled()
TtsHandle: request_id, done, cancel(), wait(timeout=None) -> bool

# 播放与参考
class PlaybackSink(Protocol):
    format -> AudioFormat
    is_playing: bool
    open(fmt), start(), write(chunk), stop(fade_out_ms=0), close()
    set_played_callback(cb(start_sample, actually_played_pcm))

class PlaybackReferenceTap(Protocol):
    on_played(start_sample, samples), reset()

class EchoReferenceBuffer:
    # 按全局采样时钟保存有界实际播放 PCM；on_played 写入，read_aligned 读取
    on_played(start_sample, samples)
    read_aligned(chunk_start_sample, n_samples) -> Optional[np.ndarray]

# 会话状态机
TtsState: idle | loading | synthesizing | playing | stopping | error | closed
TtsEvent(kind, request_id, at_sample=0, detail="")
class TtsSession:
    state -> TtsState
    is_tts_active: bool
    reference_buffer -> EchoReferenceBuffer
    speak(request, interrupt_current=True) -> TtsHandle
    interrupt(reason="barge_in")
    wait(timeout=None) -> bool
    close()
    reference_for_chunk(chunk_start_sample, n_samples) -> Optional[np.ndarray]
```

- `TtsBackend` 只负责文本到 PCM；异常包装为 `TtsBackendError`/`TtsUnavailableError`；`supports_streaming` 必须如实声明，不冒充原生流式。
- MeloTTS 适配器 `MeloTtsBackend`：懒加载、不自动联网下载、支持本地模型目录/`RVI_MODELS_DIR`；输出重采样/音量/格式统一到 `TtsRequest.sample_rate`（引擎 16 kHz 单声道 float32）；推理默认串行化；模型路径、采样率、流式 API、许可证在实现阶段核实，缺失依赖不影响语音输入链路。
- 业务侧参考桥（建议 `PlaybackAecSnapshot`）向主循环提供：
  ```python
  PlaybackAecSnapshot(
      ref: Optional[np.ndarray],      # 与下一块 mic 等长、16k 单声道、样本对齐
      tts_active: bool,
      reference_quality: "aligned" | "estimated" | "missing" = "missing",
      playback_epoch: int = 0,
  )
  ```
  核心仍只消费 `ref` 与 `tts_active`；`reference_quality/playback_epoch` 供业务日志与门禁。

### 5.3 业务触发 TTS 与 AEC 结合时序

```text
主循环：engine.process_chunk(mic, ref, tts_active)
  → 引擎输出 turn.final（只做语音输入结果）
  → 业务模块异步消费事件：判断唤醒/对话/回复 → 调用 tts.speak(request)
  → MeloTTS 后台合成 → PlaybackSink 实际播放
  → 播放回调 PlaybackReferenceTap.on_played(start_sample, actual_pcm)
  → 业务侧 EchoReferenceBuffer/AecReferenceBridge 保存实际播放 PCM 与状态
  → 主循环下一 chunk：
       snap = bridge.snapshot_for_chunk(engine.next_sample, mic.size)
       engine.process_chunk(mic, ref=snap.ref, tts_active=snap.tts_active)
  → AEC 按现有契约处理
```

AEC 契约（保持不变）：

- `AecBackend.process(mic, ref, tts_active, sample_rate) -> AecResult`。
- `ref` 必须是**实际离开播放队列/设备消费后的真实回放 PCM**，不是尚未播放的合成音频，不能用全零数组伪造；缺失/未对齐时传 `None`，配合 `tts_active=True` 走引擎既有半双工整帧抑制。
- 参考按全局采样时间戳对齐并支持 `ref_delay_samples` 延迟补偿；非 16k 输出按样本时间下采样到 16k；参考环形缓冲至少覆盖 `echo_tail_ms + 最大播放队列/设备缓冲延迟 + 抖动余量 + chunk`。
- `tts_active=True` 覆盖从设备可能输出第一帧（含设备缓冲）到设备确认停止/排空为止；合成失败或播放前取消不提前置 True；播放中打断/设备停止确认后才置 False。
- `tts_active` 下降沿引擎只设置 `echo_tail_ms` 尾音门控（不刷新 Floor）。
- 每次播放带 `playback_epoch`，旧请求/旧设备的晚到回调必须丢弃，避免污染 AEC。
- 线程安全：播放回调只写参考缓冲；主循环只读取快照；TTS 合成/播放/打断在业务/TTS 线程，不回调引擎内部；`barge_in.candidate` 由业务决定是否调用 `tts.interrupt()`，设备确认停止后置 False 并应用尾音门控。
- 失败降级：MeloTTS 不可用/合成失败/播放故障不影响语音输入；无参考走半双工降级并记录业务/宿主指标；不得把降级伪装成正常 AEC。

## 6. 配置、事件与迁移摘要

- `EngineConfig` 删除 Floor 字段、TTS 字段不存在；保留 AEC 相关 `echo_tail_ms` 与 ASR/LLM 纠错配置；新增重叠/残差/ASR 并发配置见 4.7。
- 删除 `ResultArbiter`/`TurnRevisionEvent`/`FloorManager` 导出；`TurnFinalEvent` 删除 `trigger_dialogue/floor_reason`，以 `segments` 为权威。
- `BargeInCandidateEvent` 保留为 advisory 声学事件。
- 实现迁移（已完成）：`src/rvi/core/engine.py` 改为无 Arbiter/无 Floor + 分阶段 TSE 残差 BSS；`src/rvi/core/overlap.py`/`executors.py` 新增；`arbiter.py`/`floor.py` 删除；`types.py`/`config.py`/`metrics.py`/`__init__.py` 同步清理；`src/rvi/tts/` 可选包新增；`scripts/simulate_demo.py`、`verify_llm_correction.py`、`verify_multi_voiceprint.py`、`benchmark_stream.py`、`verify_local_models.py`、`e2e_latency_report.py`、`run_microphone.py`、`tests/` 迁移断言。
- 文档同步：`docs/01/04/05/06/09/11/12/13/14` 与 `README.md` 中的旧 Arbiter/Floor/自动 TTS/同时并行 TSE+BSS 描述更新以本文为准。
- 宿主迁移：删除 `turn.revision`、`trigger_dialogue/floor_reason` 依赖；业务实现唤醒/对话/回复策略；业务调用 `TtsSession.speak()`；主循环接入业务侧 AEC 参考桥。

## 7. 验证计划与待确认项

### 7.1 确定性契约测试（已实现并通过）

- **无 Arbiter/无 revision**：不调用 canonical/revision；`turn.final` 不可被晚到结果修改，晚到只增加丢弃指标。（`tests/test_core_components.py`、`tests/test_engine_integration.py`、`tests/test_overlap_pipeline_contract.py`）
- **无 Floor**：`floor.py`/导出/配置/事件字段均不存在；唤醒词、语气词、换人、连续多轮均正常输出 `turn.final`；业务侧可自行实现策略。（`tests/test_core_components.py`/`test_config_and_audio.py`/`test_engine_integration.py` 及导入隔离断言）
- **TSE→残差 BSS 顺序**：overlap 声纹确认已知说话人后逐个调用 TSE；所有有效 TSE 输出完成后才构建残差；BSS 输入等于残差而非原混合；TSE 失败/无 cue/低质量不参与消除；残差为空/不足跳过 BSS；所有有效 TSE/BSS 结果均触发 ASR。（`tests/test_overlap_pipeline_contract.py`）
- **已知/未知与去重**：已知走 TSE，未知不进 TSE；已知无 cue 留残差；BSS 泄漏命中已覆盖已知默认去重，TSE ASR 失败时允许 BSS 回填。（`tests/test_overlap_pipeline_contract.py`、`tests/test_engine_integration.py`）
- **能力边界**：2/3/5 人 fake 测试；当前本地 2 源 BSS 不伪造 5 人覆盖，显式 `uncovered_speakers`/`degraded`；fake BSS `max_sources=5` 时可覆盖。（`tests/test_overlap_pipeline_contract.py`）
- **TTS 解耦与 AEC**：静态/导入测试确认 `rvi.core`/`rvi.config`/`rvi.local_runtime` 不导入 TTS/MeloTTS；`turn.final` 不触发 TTS；业务异步 `speak()` 期间引擎不阻塞；fake 播放 tap 验证真实播放参考对齐、状态时序、打断、尾音门控、无参考半双工、旧 epoch 回调丢弃、TTS 失败不影响语音输入。（`tests/test_tts_package.py`）
- **回归**：单说话人、声纹、VAD/端点、LLM 纠错、`wait_async/close`、TTS 回声/近端打断场景。（全量 `pytest` 204 passed, 4 skipped）

### 7.2 真实模型/真机门禁

- 真实 TSE 残差消除标定（`cancel_gain`/`residual_gain_mode`/`residual_min_rms`/`residual_min_ms`/`tse_residual_min_score`），记录欠消除/过消除对残差 BSS 的影响。
- 真实 2 源 BSS + TSE + SenseVoice CPU smoke 与 5 人离线 fake 编排验证；5 人真实覆盖需升级支持 ≥5 源的 BSS 模型/runner 与 GPU 资源。
- 真实 MeloTTS + 真实播放设备 + 真机麦克风验证 AEC 回环、ERLE/双讲/误打断/尾音门控；MeloTTS 许可证/模型路径/原生流式/真实采样率在实现阶段确认。
- GPU/真机发布门禁（WER/CER、时延、显存、8 小时稳定性等）按 `docs/06` 第 8 节执行并保持 pending；fake/仿真结果不得替代真机结论。

### 7.3 待确认项与实现决策

1. TSE 残差消除默认 `residual_gain_mode="unit"`（优先用后端 `cancel_gain`，否则固定 1.0）；`"ls"` 最小二乘模式已实现并裁剪到 `residual_cancel_gain_min/max`（默认 0~1.0）。真实模型数据标定仍 pending（7.2）。
2. 已完成目标在 TSE 阶段结束后即可异步进入 ASR（`AsrExecutor` 管理并发/超时/取消），但逻辑顺序仍为全部 TSE 完成 → 构建残差 → 残差 BSS → 收敛输出；默认 `asr_max_concurrency=1`。
3. 默认超时值：`tse_target_timeout_ms=30000`、`overlap_join_timeout_ms=30000`、`asr_task_timeout_ms=30000`；真实硬件标定 pending。CPU 4 核真实模型场景脚本使用 120000/180000/60000 覆盖并在 `engine_config` 记录，不代表真机默认。
4. 多 segment 顶层兼容取值：单 segment 时顶层字段取该 segment；多 segment 时 `source="mixed"`、`route_reason` 取组合（`overlap_tse_residual_bss` / `overlap_tse` / `overlap_residual_bss` / `raw_fallback`；join 超时为 `overlap_join_timeout`），顶层 `speaker_id/text` 等取排序后首个主 segment。
5. 不提供旧 `turn.revision` / Floor 字段兼容壳；外部宿主需按 6 节迁移说明直接消费不可变 `turn.final.segments`。
6. `MeloTtsBackend` 如实声明 `supports_streaming=False`（推理串行、懒加载）；真实 MeloTTS 模型路径/采样率/流式 API/许可证与真实设备消费回调仍 pending。
7. TTS 集成包已落在 `src/rvi/tts/` 可选包（核心/`config.py`/`local_runtime.py` 不导入）；`PlaybackAecSnapshot.reference_quality/playback_epoch` 供业务日志/门禁，未透传为引擎指标。

### 7.4 落地实现与验证记录（2026-12-29）

- 代码：删除 `src/rvi/core/arbiter.py`、`src/rvi/core/floor.py`；新增 `src/rvi/core/overlap.py`、`src/rvi/core/executors.py`、`src/rvi/tts/` 可选包（types/config/audio/reference/session/aec_bridge/melotts_backend）；`engine.py`/`types.py`/`config.py`/`metrics.py`/`backends/*` 迁移；修复 `TtsHandle.cancel()` 幂等。
- 测试：`python3 -m compileall -q src scripts tests` 通过；`python3 -m pytest` **204 passed, 4 skipped**（208 收集项），其中新增 `tests/test_overlap_pipeline_contract.py` 24 用例、`tests/test_tts_package.py` 25 用例，迁移 engine/llm/config/core/conftest 用例。
- 脚本/产物：`simulate_demo.py` 8 场景/21 事件通过；`benchmark_stream.py` 5 case、`bss_nonblocking_verified=true`、`max_main_rtf_mean=0.0139`；`verify_llm_correction.py` 4/4；`verify_multi_voiceprint.py` 5/5；`verify_local_models.py` CPU smoke 8/8；`e2e_latency_report.py` 6/6（CPU 真实权重，超时覆盖见 7.3-3；`overlap_enrolled_tse` 走 `overlap_tse_residual_bss` 2 段 `spk1 tse + unknown_bss_2 bss`、`bss_known_leakage=2`、`coverage_ratio=1.0`；`overlap_unknown_bss_async` 走 `overlap_residual_bss` 2 段 BSS、`coverage_ratio=1.0`；详细数据见 `docs/08` 与 `artifacts/e2e_latency_report.json`）。
- 文档：`README`、`docs/01`～`docs/15`（含 docs/11～14 取代声明）已同步；真实门禁（7.2、`docs/06` 第 8 节）保持 pending，未用 CPU/fake/mock 结果替代。
