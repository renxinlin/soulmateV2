# 机器人单麦语音输入模块：需求与设计文档

- 文档版本：v2.0（2026-12-29，按 `docs/15` 整合设计重构）
- 日期：2026-12-29
- 项目目录：`/data/robot_voice_input`
- 状态：设计基线已冻结，v2 重构实现与验证已完成（真实 GPU/真机/LLM 门禁仍 pending）

> 说明：v1.0（2026-12-21）中的 Arbiter/`turn.revision`、FloorManager、并行 TSE+BSS、`RAW_DEGRADED` 主路与自动 TTS 均已被 `docs/15-consolidated-voice-input-overlap-tts-aec-design.md` 取代；本文已同步为 v2 实现基线，历史设计见 `docs/05` 与 `docs/11`～`docs/14`。

## 1. 背景与目标

面向陪伴型机器人的单麦克风实时多说话人对话前端。系统从麦克风音频与 TTS 回放参考出发，只输出**语音输入事件**（语音开始、打断候选、不可变最终转写与逐说话人分段、丢弃原因），供上层业务/对话管理、LLM 与 TTS 使用。

### 1.1 产品目标

- 单麦克风、16 kHz、单声道、16-bit 等效浮点输入（宿主负责从硬件采样率重采样）；
- 1～4 名活跃说话人，轮替对话为主，允许短时重叠；重叠时优先分离尽可能多的说话人并逐人转写；
- 说话人可以是已注册用户，也可以是未注册的临时说话人；
- 支持机器人自身播放 TTS 时的回声控制与用户打断（barge-in）观测；
- 每个 utterance 输出一次**不可变** `turn.final`，以 `segments` 为权威结果；不维护跨事件 canonical，不发送 `turn.revision`；
- 唤醒词、语气词、连续对话窗口、当前对话对象、是否回复等全部由业务侧消费事件后实现；语音输入核心不包含 Floor。

### 1.2 非目标（本期不做）

- 不做 3 人及以上长时间同时说话的可靠逐字转写；已知说话人逐个 TSE + 残差 BSS + 显式覆盖/降级报告作为能力边界（当前本地 2 源 BSS 最多覆盖 2 路残差，5 人全分离需升级 ≥5 源模型/runner）；
- 不做原生流式 SenseVoice 中间字幕（`partial` 旁路作为后续里程碑，不影响端点后最终结果）；
- 不实现对话策略、唤醒/回复决策、TTS 合成/播放触发；可选 `src/rvi/tts/` 包仅供业务/宿主导入，核心不依赖 MeloTTS；
- 不在没有 GPU 的当前环境里声称完成真实模型精度/时延验收；真实模型以适配层 + 发布前 GPU 实测门槛管理；
- 不做声纹防伪（anti-spoofing）、远场阵列波束形成和硬件驱动适配。

## 2. 术语与模型定位

| 术语 | 说明 |
|---|---|
| AEC | Acoustic Echo Cancellation，声学回声消除；需要 TTS 实际播放的参考信号 |
| VAD | Voice Activity Detection，语音活动检测；提供帧级语音概率与端点信息 |
| Diarization | 说话人日志，输出“谁在何时说话”的匿名槽位；不分离音频 |
| TSE | Target Speaker Extraction，目标说话人提取；需要目标说话人线索，WeSep Online BSRNN 属于此类 |
| BSS | Blind Source Separation，盲源分离；MossFormer2 仅处理 TSE 后的残差 |
| Track | 会话内稳定的说话人轨迹，对应一个匿名槽位和可选的注册身份 |
| Overlap | 同一时刻至少两个说话人槽位活跃 |
| 残差（Residual） | `clean_audio - Σ(g_i × tse_audio_i)`，仅由有效 TSE 输出消除构建；BSS 的唯一输入 |
| Segment | `SpeakerSegment`，逐说话人/分支的最终文本与元数据；`turn.final.segments` 为权威内容 |
| Coverage | 已覆盖活跃说话人 / 检测到活跃说话人；未覆盖者写入 `uncovered_speakers` 并标记 `degraded` |

模型/组件定位：

| 组件 | 角色 | 说明与约束 |
|---|---|---|
| AEC（仿真版 + 可替换接口） | 前端回声消除与回声风险标记 | `AecBackend.process(mic, ref, tts_active, sample_rate)` 契约不变；有参考消除回声，无参考且 TTS 播放时半双工门控 |
| `funasr/fsmn-vad` | 流式 VAD | 真实适配器按 200 ms 分块调用 FunASR，内部排队输出 10 ms 帧标签；接口可替换 |
| `EnergyVadBackend` | CPU 仿真 VAD | 用于无模型环境测试端点、打断、回声门控 |
| `nvidia/Nemotron-3-Diarization` | 流式说话人日志 | 最多 8 个按到达顺序编号的匿名槽位，每帧 10 ms 活动概率；流式模式 0.32/0.64/1.04 s 输入缓冲延迟 |
| `wesep` Online BSRNN | 目标说话人提取（TSE） | 需要 speaker cue；仅对声纹确认的已知说话人逐个执行；上游为 research preview |
| `MossFormer2` BSS | 盲源分离 | 仅对 TSE 后残差执行，覆盖未知/未确认/TSE 失败说话人；2 源整段模型，CPU 慢，生产需 GPU 异步运行 |
| 外挂声纹提取 + 注册库 | 身份映射 | 仿真用谱特征后端；真实部署可接 WeSpeaker/ERes2Net ONNX；声纹模板本地 0600 存储；支持同一说话人多模板 |
| `SenseVoiceSmall` | 分段级最终 ASR | 非自回归、低延迟、带情感/事件标签；仅在端点确认后的 utterance/分支上运行 |
| `rvi.tts`（可选业务包） | MeloTTS 适配 + AEC 参考桥 | 不属于语音输入核心；业务消费 `turn.final` 后按策略调用 `TtsSession.speak()`，通过 `ref/tts_active` 接入 AEC |

## 3. 功能需求

优先级：P0 = MVP 必须；P1 = 应实现并测试；P2 = 后续/真实部署补强。

### FR-01 音频输入与时间轴（P0）

- 输入：单声道 `float32`，采样率 16 kHz；每个 process chunk 长度为 `frame_ms` 的整数倍。
- 所有模块共享以采样点为单位、从 0 单调递增的时间轴；禁止用墙钟时间对齐模型输出。
- 核心持有有界环形缓冲（默认 30 s），支持按 `[start_sample, end_sample)` 读取，用于预录、端点后取整段和异步证据提取。
- 音频长度或维度非法时抛出明确异常，不静默截断。

### FR-02 AEC 与回声门控（P0）

- AEC 位于 VAD 与 diarization 之前。
- 每 chunk 可提供与麦克风对齐的 TTS 回放参考 `ref_chunk`；宿主通过 `tts_active` 告知当前是否正在播放。
- 输出 `clean`、`echo_active`、`echo_probability`、`erle_db`。
- 若 `tts_active=True` 且没有参考信号：AEC 标记回声风险，引擎强制抑制该段 VAD 语音判定（半双工降级），不把机器人自身声音送去识别。
- TTS 停止后保留 `echo_tail_ms`（默认 200 ms）的回声尾音门控；`tts_active` 下降沿只做 AEC 尾音处理（不再刷新任何 Floor 状态）。
- 回声门控只抑制 VAD 判定，不阻止真实近端语音在 AEC 有效时打断机器人。

### FR-03 VAD 与端点判定（P0）

- VAD 后端接口：逐 10 ms 帧输入，返回 `None`（处理延迟）或 `VadFrame(start_sample, end_sample, is_speech, probability)`；`flush()` 返回剩余排队帧。
- 端点状态机：
  - 语音开始：从环形缓冲回看 `pre_roll_ms`（默认 300 ms）创建 utterance，发出 `speech.started`；
  - 语音持续：更新 `last_speech_end`；
  - 静音累计达到 `end_silence_ms`（默认 500 ms）：结束 utterance，尾部附加 `post_roll_ms`（默认 100 ms）；
  - 有效语音短于 `min_speech_ms`（默认 200 ms）：丢弃并发出 `utterance.discarded(reason="too_short")`；
  - 连续语音达到 `max_utterance_ms`（默认 12 s）：强制切分；下一段不再重复预录重叠区。
- 配置必须满足 `end_silence_ms >= diar_chunk_ms + process_ms`，保证端点确认时 diarization 已覆盖到语音结束位置；否则启动时报错。
- 真实适配器 `FsmnVadBackend`：每 200 ms 调用 FunASR `fsmn-vad` 的 `generate(input, cache, is_final, chunk_size)`，显式 `dynamic_silence=False`，解析 `[[beg,end]]`、`[[beg,-1]]`、`[[-1,end]]`、`[]` 四类事件。

### FR-04 流式 Diarization 与 Track 管理（P0）

- 引擎将干净音频按 `diar_chunk_ms`（默认 320 ms）切块送入 diarization 后端；后端返回 0 个或多个 `DiarizationResult`，每个结果包含起始采样点、帧 hop（默认 160）、`[T, S]` 概率矩阵。
- 维护 `diar_history[frame_start] = probs`，用于 utterance 级重叠率与主导说话人统计。
- 槽位阈值 `diar_active_threshold`（默认 0.5）；每个槽位创建稳定的 `SpeakerTrack`：
  - `track_id`、`slot`、`unknown_id`（如 `unknown_1`）、首次/最近出现时间；
  - 累积 embedding、干净语音时长、已解析 `speaker_id` 与身份分数。
- 身份解析：声纹 evidence 与注册库比较，只有 `score >= identity_min_score` 且 `margin >= identity_min_margin` 才绑定注册身份；否则保留 `unknown_k`。
- 已解析身份后，新 evidence 若满足阈值可更新；不满足时保持原身份，避免单帧抖动造成身份翻转。

### FR-05 声纹注册与识别（P0）

- 显式注册 API：`registry.enroll(speaker_id, audio, echo_active=False, overlap=False)`；同一 `speaker_id` 可多次注册多条声纹模板：`VoiceProfile.embeddings` 逐条保留归一化模板，`embedding` 仍为按登记次数（`count`）加权的聚合质心，以兼容旧调用方。
- 多说话人：不同 `speaker_id` 各自维护模板列表；注册脚本 `scripts/enroll_speaker.py` 支持同一说话人重复传入 `--wav` 注册多条模板。
- 质量门控：时长 >= `voiceprint_min_enroll_ms`（默认 1.5 s）、RMS 不低于下限、`echo_active=False`、`overlap=False`；否则抛出 `EnrollmentRejected` 并说明原因。
- 识别：对每个说话人取其模板与查询向量的最大余弦，再计算 top-1 与 top-2 margin 双阈值；空库或未命中返回 `matched=False`。
- TSE cue 选择：`registry.cue_for(speaker_id, query)` 在查询向量有效且维度一致时返回与该查询最相近的已注册模板，否则回退首个模板。
- 注册库支持内存和 JSON 文件持久化；当前保存 schema 为 `version: 2`，加载向后兼容 `version: 1`；保存文件权限强制 `0600`，支持删除、列出、加载与按 count 加权合并且模板列表拼接。
- 引擎只在“单槽位活跃且非回声风险”的连续至少 `voiceprint_evidence_ms`（默认 600 ms）音频上提取 evidence；不使用重叠音频、纯回声帧或 TSE/BSS 输出更新注册库。

### FR-06 重叠检测与路由（P0，按 `docs/15` 重构）

- 对 finalized utterance，用 `[speech_start, speech_end)` 的 diarization 历史计算：
  - `overlap_ratio = 活跃槽位数 >= 2 的帧数 / 总帧数`；
  - `overlap_ms = 重叠帧数 × hop_ms`；
  - `overlap = overlap_ratio >= overlap_ratio_threshold(0.15) 且 overlap_ms >= min_overlap_ms(160)`；
  - `dominant_slot = 帧内各槽位概率和最大者`。
- 活跃说话人集合：`ActiveSpeakerSet` / `SpeakerRef`，保留活跃时长 ≥ `speaker_min_active_ms` 的槽位，受 `max_speakers`/`overlap_max_speakers` 限制；只有通过声纹识别确认的已知说话人 `voiceprint_confirmed=True` 才允许进入 TSE。
- 非重叠 → `raw` 单说话人路径（ASR 原始 AEC 输出）。
- 重叠固定流程：
  1. 声纹确认已知说话人（`SpeakerRef` 稳定排序：dominant 优先，再按 `(identity_confidence, active_ms, prob_sum, slot)`）；
  2. 对已知且有效 cue 的说话人逐个执行 TSE（一次一个目标；已知但无 cue 记 `tse_skipped_no_cue`，保留在残差中）；未知/未确认不进入 TSE；
  3. 每个有效 TSE 输出独立提交 ASR，并按 `cancel_gain`/`residual_gain_mode` 从混合中消除构建残差；
  4. 残差有效才执行 BSS；残差为空/有效语音不足跳过 BSS（`bss_skipped_residual_empty`）；
  5. 所有有效 TSE 输出与所有有效 BSS source 均分别 ASR；BSS source 做声纹归属、去重与已知回填；
  6. 仅当没有任何有效 TSE 输出且没有任何有效 BSS source 时，对原始 `clean_audio` 做一次 RAW 兜底（`source="raw"`、`fallback=True`、`degraded=True`）。
- 引擎侧不再存在“TSE 与 BSS 对同一原始混合并行提交”的路径。

### FR-07 在线 TSE（P1，逐个目标）

- 接口：`tse.extract(audio, target_cue, sample_rate) -> np.ndarray`；扩展 `TseTargetResult` / `TseCapability(max_targets, supports_batch, supports_quality_score)`。
- 对每个已知且有效 cue 的目标逐个调用（默认串行），受 `tse_max_targets` 与 `tse_target_timeout_ms` 约束。
- 每个输出独立校验：1-D、与混合 `clean_audio` 等长、finite、非全零、RMS/质量阈值；失败/低质量/超时目标不参与残差消除（但失败不中断其他目标/残差/BSS）。
- 单个 TSE 目标失败计数（`tse_target_failures`/`tse_quality_rejected` 等），保留在残差中由 BSS/声纹归属尝试回填；未覆盖者显式标记。
- 多参考匹配：`register_reference(audio, speaker_id, embedding)` 可对同一 `speaker_id` 重复注册多条参考音频，runner 在全部参考中按 cue 余弦选最佳参考；低于 `tse_min_cue_similarity=0.50` 时 fail-closed 抛 `BackendUnavailableError`；本地 CAM++ 样本实测同人跨音频 0.667、异人 0.067，上线前需真机校准。
- 参考音频持久化：`artifacts/voiceprint_refs/<safe_speaker>__<sha1(speaker_id)[:10]>__<idx:03d>.wav`（0600，原子写），index 0 兼容旧布局 `<safe_speaker>.wav`。

### FR-08 残差构建与 BSS（P1）

- 残差公式：`residual = clean_audio - Σ(g_i × tse_audio_i)`，按稳定顺序逐个消除；只有 `error is None` 且 `score >= tse_residual_min_score` 的有效 TSE 输出参与。
- 增益 `g_i`：优先使用后端 `cancel_gain`；未提供时默认 `1.0`；`residual_gain_mode="ls"` 时用最小二乘估计并裁剪到 `[residual_cancel_gain_min, residual_cancel_gain_max]`（默认 `[0,1]`，避免过消除）。
- 残差校验：1-D、finite、长度一致；`rms >= residual_min_rms` 且有效语音时长 ≥ `residual_min_ms` 才 `valid=True`；否则跳过 BSS。
- BSS 接口：`bss.separate(audio, sample_rate, max_sources) -> list[BssSource]`；扩展 `BssCapability(max_sources, supports_streaming)` 与 `BssSource(audio, confidence, source_id, quality, activity_ms, embedding)`。
- BSS 输入固定为 `residual`（`bss_input_is_residual` 计数），不得处理原始混合音频；请求源数 `min(bss_max_sources, capability.max_sources, max(1, overlap_max_speakers - covered_known_speakers))`；残差为空/不足时跳过（`bss_skipped_residual_empty`）。
- 本地 `MossFormer2LocalRunner` 默认 `num_spks=2`，因此本地最多 2 个 BSS source；5 个未知说话人全分离必须升级 ≥5 源模型/runner，不得只改配置假装支持；能力边界写入 `uncovered_speakers`/`missing_branches`/`degraded`。
- BSS source 声纹归属/去重/已知回填：
  - 命中未知身份 → `unknown_bss_i`（稳定序号）；
  - 命中已由 TSE 覆盖且 TSE ASR 非空的已知说话人 → 仍执行 ASR，但不新增 segment，计 `bss_known_leakage`；
  - 命中 TSE 失败/无 cue/输出被门控/ASR 失败或空的已知说话人 → 作为该说话人兜底 segment（`source="bss"`, `fallback=True`），计 `bss_recovered_known`；
  - 多个 source 命中同一 speaker → 保留 confidence/quality 最高者，其余计 `bss_duplicate_speakers`。
- 所有有效 TSE 输出与所有有效 BSS source 均分别 ASR；去重只影响最终 segments，不跳过 ASR（能量/时长门控不通过的 source 除外）。
- 调度：`SeparationScheduler`（线程池/有界队列）+ `AsrExecutor` 管理并发；主循环 `process_chunk()` 不阻塞等待慢任务；队列满记录分支丢弃（`branch_dropped_jobs`），不阻塞主循环。
- `bss_async=False` 仅用于离线/测试（在引擎线程内联执行）。

### FR-09 ASR（P0）

- 接口：`asr.transcribe(audio, start_sample, end_sample, sample_rate) -> AsrResult`。
- 引擎对单说话人路径调用一次 ASR；对重叠路径的每个有效 TSE/BSS 分支分别调用 ASR；仅当无任何有效分离候选时对原混合做一次 RAW 兜底。
- 引擎侧 `AsrExecutor` 管理并发（默认 `asr_max_concurrency=1`，FunASR 非线程安全）、单任务超时（`asr_task_timeout_ms`）、取消与异常隔离；失败/空文本/超时分别计数（`asr_failures`/`asr_empty_transcripts`/`asr_timeouts`）。
- 单说话人空文本发出 `utterance.discarded(reason="empty_transcript")` 或 `asr_error`；重叠路径无任何 segment 发出 `all_branches_failed` 或 `overlap_join_timeout`，不伪造结果。
- 真实适配器 `SenseVoiceAsrBackend`：懒加载 FunASR `AutoModel(model="iic/SenseVoiceSmall", ...)`；把原始 tag 文本经 `rich_transcription_postprocess` 清洗，同时解析语言、情感、事件标签。
- 真实依赖缺失时抛出 `BackendUnavailableError`，包含安装与配置提示。
- 分段级最终结果为本期唯一 ASR 路径；中间 `partial` 不在主链路内。

### FR-10 不可变最终事件与收敛（P0，替代 v1 FR-10）

- 删除 `ResultArbiter`、`_canonical`、`turn.revision` 与跨事件修订；每个 utterance 使用局部解收敛上下文，收敛后输出一次不可变 `turn.final` 并销毁，不保存历史 canonical。
- TSE/BSS/ASR 在输出 `turn.final` 前收敛；`overlap_join_timeout_ms` 控制总等待上限，达上限以已有结果输出（无结果则发 `utterance.discarded(reason="overlap_join_timeout")`），标记 `degraded=True`、`route_reason="overlap_join_timeout"`，写入 `uncovered_speakers`/`missing_branches`。
- 超时后晚到结果不生成 revision，直接丢弃并计 `late_branch_results_dropped`；已输出的 `turn.final` 不可被后续分支修改。
- `turn.final` 字段至少包含：
  `utt_id, start_sample, end_sample, speech_start_sample, speech_end_sample, speaker_id, identity_confidence, speaker_slot, track_id, overlap, overlap_ratio, source, text, language, emotion, events, revision=1, degraded, route_reason, segments, uncovered_speakers, missing_branches`。
- `SpeakerSegment` 字段：`speaker_id/text/confidence/source(raw|tse|bss)/segment_id/fallback/route_reason/language/emotion/events/start_sample/end_sample`；`segments` 排序稳定：说话人槽位升序、`unknown_bss` 后置、同人优先级 `tse > bss > raw`。
- 重叠 `turn.final` 顶层兼容字段：单 segment 时取该 segment 的 `source/route_reason/speaker_id/text/...`；多 segment 时 `source="mixed"`，`route_reason` 为 `overlap_tse_residual_bss`/`overlap_tse`/`overlap_residual_bss`/`raw_fallback`，`speaker_id/text/...` 取排序后的主 segment；`join_timeout` 时为 `overlap_join_timeout`。
- `UtteranceDiscardedEvent` 原因：`too_short` / `missing_audio` / `empty_transcript` / `asr_error` / `all_branches_failed` / `overlap_join_timeout`。

### FR-11 去除 Floor 能力（P0，替代 v1 FR-11）

- 核心已删除 `src/rvi/core/floor.py`、`FloorManager`/`FloorDecision`、`VoiceInputEngine(..., floor=...)`、`floor.refresh()`/`floor.decide()`。
- `EngineConfig` 已删除 `wake_words`、`backchannels`、`active_dialog_window_ms`、`require_wake_word_for_new_speaker` 及派生属性/校验；保留 `echo_tail_ms`（AEC）。
- `TurnFinalEvent` 不含 `trigger_dialogue`/`floor_reason`；`SpeakerSegment` 不含 Floor 字段。
- LLM 纠错词表不再自动合并 `wake_words`；领域词/唤醒词由业务通过 `llm_glossary` 或 `CorrectionContext.glossary` 显式提供。
- 唤醒、语气词过滤、当前对话对象、连续对话窗口、多说话人选择回复等全部由业务模块消费事件后自行实现；核心不保留兼容壳。

### FR-12 打断（Barge-in，P1）

- 当 `tts_active=True` 且非回声风险的 VAD 语音开始时，立即发出 `barge_in.candidate`（每个 utterance 最多一次）；随后仍走正常端点、路由与 ASR。
- `barge_in.candidate` 仅为 advisory 声学观测；是否调用 TTS `interrupt()` 由业务决定，引擎不主动打断 TTS。
- 真实近端语音打断依赖 AEC 提供有效参考；无参考时按半双工策略不产生候选。

### FR-13 降级、背压与异常处理（P1）

- 降级顺序：关闭 BSS → 关闭 TSE 时所有重叠走残差 BSS（`residual == clean_audio`）→ 残差无效/空跳过 BSS → 无任何有效分离候选时 RAW 兜底（`degraded=True`）→ 无参考且 TTS 播放时半双工 VAD 抑制。
- TSE/BSS/ASR 单分支异常/超时均被捕获并计数，不使 `process_chunk` 崩溃、不阻塞其他分支；队列满丢任务计数 `branch_dropped_jobs`/`bss_dropped_jobs`；`overlap_join_timeout` 与晚到丢弃按 FR-10 处理。
- 事件中明确标记 `degraded`、`overlap`、`source`、`route_reason`、`segments`、`uncovered_speakers`、`missing_branches`；能力不足时显式报告未覆盖说话人。

### FR-14 可观测性与指标（P1）

- `Metrics` 线程安全，至少记录：
  - 基础：`chunks_processed, audio_seconds, utterances_finalized, utterances_discarded, overlap_utterances, raw_routes, tse_routes, tse_errors, bss_dropped_jobs, bss_failed_jobs, barge_in_candidates, echo_suppressed_frames, voiceprint_evidences, identities_resolved, identities_unknown, asr_errors, process_seconds, max_chunk_seconds`；
  - TSE/残差/BSS：`tse_targets_requested/succeeded, tse_target_failures, tse_targets_skipped_no_cue, tse_outputs_submitted_to_asr, tse_residual_targets_subtracted, tse_residual_cancel_skipped, tse_quality_rejected, residual_rms, residual_energy_ratio, residual_empty, bss_jobs, bss_input_is_residual, bss_sources_returned, bss_source_failures, bss_skipped_residual_empty, bss_duplicate_speakers, bss_known_leakage, bss_recovered_known, bss_routes`；
  - ASR/收敛：`asr_requests, asr_requests_tse, asr_requests_bss, asr_requests_raw, asr_failures, asr_empty_transcripts, asr_timeouts, asr_concurrency_blocked_ms, overlap_branch_timeouts, late_branch_results_dropped, overlap_segments_emitted, raw_fallbacks, overlap_speakers_detected, overlap_speakers_known, overlap_speakers_covered, uncovered_speakers, coverage_ratio, branch_dropped_jobs, source_gated`；
  - LLM 纠错：`llm_correction_requests/changed/errors/seconds`。
- `snapshot()` 附带 `rtf = process_seconds / audio_seconds`（若音频时长 > 0）。
- 结构化事件可 JSON 序列化（`event.to_dict()`），demo 输出 JSONL 作为运行留档。

### FR-15 隐私与本地数据（P1）

- 核心不落盘原始音频；仅注册库显式持久化 embedding 模板。
- 模板文件权限 0600，写入采用临时文件 + `os.replace` 原子替换；支持按 `speaker_id` 删除。
- 文档要求生产环境对模板做加密/密钥管理并告知用户声纹属生物特征。核心不采集硬件 ID 或云端上传。

### FR-16 仿真、回放与可测试性（P0）

- 所有重模型通过 Protocol 注入；无 GPU/模型环境使用：
  - `EnergyVadBackend`、`LoopbackAec`、`ScriptedDiarizationBackend`、`SpectralVoiceprintBackend` + `VoiceprintRegistry`、`SpectralTseBackend` / `SpectralBssBackend`、`ScriptedAsrBackend`。
- 仿真后端仅验证编排、状态机、路由与降级，不代表真实模型准确率。
- 提供 CLI demo 与 benchmark 脚本，输出 `artifacts/demo_events.jsonl`、`artifacts/benchmark.json`；真实权重 CPU smoke 与端到端场景脚本输出到 `artifacts/local_models_verification.json`、`artifacts/e2e_latency_report.json`。

### FR-17 可选 TTS 包与 AEC 参考桥（P1，业务侧）

- `src/rvi/tts/` 为可选集成包（值对象 `TtsRequest/TtsAudio/AudioChunk/TtsVoice/TtsState/TtsEvent`、`CancelToken/TtsHandle`、`TtsBackend/PlaybackSink/PlaybackReferenceTap` Protocol、`TtsConfig`、`MeloTtsBackend`、`TtsSession`、`EchoReferenceBuffer`、`TtsAecBridge`、`PlaybackAecSnapshot`、`create_tts_backend/create_tts_session`）。
- `rvi`/`rvi.core`/`rvi.config`/`rvi.local_runtime` 不得导入 `rvi.tts`/`melo`；`EngineConfig` 不包含 TTS 字段；核心在 `turn.final` 后不自动合成/播放。
- `TtsBackend` 只负责文本→PCM；MeloTTS 懒加载、不自动联网下载、缺失依赖不影响语音输入；`supports_streaming` 如实声明（MeloTTS 本地适配为 `False`）。
- `TtsSession` 状态机（`idle/loading/synthesizing/playing/stopping/error/closed`）：`speak()` 异步排队/合成/播放，`interrupt()` 取消队列与当前播放，`is_tts_active` 只在设备可能输出第一帧到设备确认停止/排空期间为 True；旧 `playback_epoch` 回调丢弃。
- `EchoReferenceBuffer` 按全局采样时钟保存有界实际播放 PCM（`on_played`/`read_aligned`），支持 `ref_delay_samples` 与容量淘汰；`TtsAecBridge.snapshot_for_chunk(chunk_start, n)` 输出 `PlaybackAecSnapshot(ref, tts_active, reference_quality, playback_epoch)` 供宿主传给 `engine.process_chunk(mic, ref=snap.ref, tts_active=snap.tts_active)`。
- 业务触发时序：主循环 `process_chunk` → 引擎输出 `turn.final` → 业务异步消费事件 → 判断是否回复 → `tts.speak(request)` → 后台合成/播放 → 播放回调写入参考缓冲 → 下一 chunk 通过 snapshot 提供参考；TTS 失败/不可用不影响语音输入。

## 4. 非功能需求

| 编号 | 需求 | 验收方式 |
|---|---|---|
| NFR-01 | 实时性：仿真主链路在 4 核 CPU 上 RTF < 1.0；TSE/BSS/ASR 分支不得阻塞 `process_chunk` | benchmark 脚本 + 慢 BSS 测试 + 契约测试 |
| NFR-02 | 有界内存：音频环形缓冲、diar history、分支队列、结果队列均有上限 | 单元测试 + 代码审查 |
| NFR-03 | 确定性：相同输入/配置下测试结果稳定，无随机性 | 全量 pytest 多次运行 |
| NFR-04 | 可替换：任一后端不满足协议或替换实现不影响引擎其余逻辑 | 合约测试 + 仿真/真实适配器分离 |
| NFR-05 | 真实模型发布门槛：GPU 真机上完成延迟/准确率标定后才可发布 | 见 `docs/06-model-integration-and-deployment.md`，本环境标记 pending |
| NFR-06 | 代码质量：核心模块类型标注完整，单元 + 集成测试覆盖全部 P0 需求 | pytest + 需求追踪表 |
| NFR-07 | 过程可追溯：需求→可行性→TODO→实现→测试→报告全链路留档 | `docs/` 与 `artifacts/` |

## 5. 总体架构

```text
                    ┌──────────── TTS 实际播放 PCM（业务侧参考桥 / 可选 rvi.tts）────────────┐
                    │                                                                        │
MIC 16 kHz ──► AudioRingBuffer ──► AEC + 残余回声/回声状态 ──► clean ──┐                       │
                    │                                            │      │                       │
                    │                          ┌─────────────────┴──┐   │                       │
                    │                          ▼                    ▼   │                       │
                    │                    FSMN-VAD / EnergyVad   Diarization                    │
                    │                          │                    │                           │
                    │                          ▼                    ▼                           │
                    │                 端点状态机 ──► ActiveSpeakerSet / 声纹确认                  │
                    │                          │                    │                           │
                    │                          │         ┌──────────┴──────────┐                │
                    │                          │         ▼                     ▼                │
                    │                          │   已知说话人逐个 TSE    （未知/无 cue）            │
                    │                          │         │                     │                │
                    │                          │         ▼                     │                │
                    │                          │    残差构建 residual ◄────────┘                │
                    │                          │         │                                     │
                    │                          │         ▼                                     │
                    │                          │   残差 BSS（可跳过）                              │
                    │                          │         │                                     │
                    │                          ▼         ▼                                     │
                    │                  AsrExecutor: 所有有效 TSE/BSS 分支分别 ASR                │
                    │                  （仅无任何有效分离候选时 RAW 兜底）                         │
                    │                          │                                             │
                    └──────────────────────────▼─────────────────────────────────────────────┘
                                     可选 LLM 纠错 → 局部收敛 → 不可变 turn.final（segments 权威）
                                     事件：speech.started / barge_in.candidate / utterance.discarded / turn.final
```

流式节拍：

1. **帧级 10 ms**：环形缓冲、AEC 结果、VAD 帧；端点状态机。
2. **Chunk 级 20 ms 输入 / 320 ms Diar**：diar 分块；Track 更新；声纹 evidence 提取。
3. **异步级**：端点确认后，重叠 utterance 提交分离调度（声纹确认 → 逐个 TSE → 残差构建 → 残差 BSS → 分支 ASR）；主循环继续处理输入。
4. **收敛级**：`wait_async`/后续 `process_chunk` 消费分支结果，在 `overlap_join_timeout_ms` 内收敛为一次不可变 `turn.final`（或丢弃事件）；晚到结果丢弃计数。

## 6. 核心数据契约

### 6.1 配置 `EngineConfig` 关键默认值

| 字段 | 默认 | 含义 |
|---|---:|---|
| `sample_rate` / `frame_ms` / `process_ms` | 16000 / 10 / 20 | 音频与处理节拍 |
| `pre_roll_ms` / `post_roll_ms` | 300 / 100 | 端点前后缓冲 |
| `end_silence_ms` / `min_speech_ms` / `max_utterance_ms` | 500 / 200 / 12000 | 端点与切分 |
| `diar_chunk_ms` / `diar_frame_ms` | 320 / 10 | Diar 分块与帧 hop |
| `diar_active_threshold` / `max_speakers` | 0.5 / 8 | 槽位活跃阈值与上限 |
| `overlap_ratio_threshold` / `min_overlap_ms` | 0.15 / 160 | 重叠判定 |
| `voiceprint_evidence_ms` / `voiceprint_min_enroll_ms` | 600 / 1500 | 声纹证据/注册最小时长 |
| `identity_min_score` / `identity_min_margin` | 0.70 / 0.08 | 身份匹配双阈值 |
| `tse_min_cue_similarity` | 0.50 | TSE 参考匹配最低余弦（低于则拒绝） |
| `ring_seconds` / `diar_history_s` | 30 / 60 | 有界历史 |
| `echo_tail_ms` | 200 | TTS 结束后的回声尾部门控 |
| `tse_enabled` / `bss_enabled` / `bss_async` | True / True / True | 阶段开关与异步 BSS |
| `tse_max_targets` / `tse_target_timeout_ms` | 8 / 30000 | TSE 目标上限与单目标超时 |
| `overlap_join_timeout_ms` / `overlap_max_speakers` | 30000 / 8 | 重叠收敛总超时与最大说话人数 |
| `speaker_min_active_ms` | 100 | 活跃说话人最小时长 |
| `bss_queue_size` / `bss_max_sources` | 8 / 2 | 分支队列与 BSS 请求源上限 |
| `source_min_rms` / `source_min_ms` | 1e-4 / 50 | 分支能量/时长门控 |
| `tse_residual_min_score` | 0.5 | 参与残差消除的最低 TSE score |
| `residual_gain_mode` / `residual_cancel_gain_min/max` | unit / 0.0 / 1.0 | 残差增益策略与保守范围 |
| `residual_min_rms` / `residual_min_ms` | 1e-3 / 100 | 残差有效门限 |
| `asr_max_concurrency` / `asr_task_timeout_ms` | 1 / 30000 | ASR 并发与单任务超时 |
| `rtf_avg_log_enabled` | False | 是否打印 FunASR 进度条/rtf_avg 日志（默认关闭） |

配置校验：`sample_rate` 固定 16000 Hz；帧长整除 chunk；`diar_chunk_ms` 为 `diar_frame_ms` 整数倍；`end_silence_ms >= diar_chunk_ms + process_ms`；各阈值在 `(0,1]`；`overlap_max_speakers <= max_speakers`；`residual_cancel_gain_min <= max <= 1`；`residual_gain_mode in ("unit","ls")`；`ring_seconds` 足以覆盖 `max_utterance_ms + end_silence_ms + pre_roll_ms + 2*diar_chunk_ms`。v1 的 Floor 字段已不存在，传入将抛 `TypeError`。

### 6.2 后端协议摘要

```python
class AecBackend(Protocol):
    def process(self, mic, ref, tts_active, sample_rate) -> AecResult: ...
    def reset(self) -> None: ...

class VadBackend(Protocol):
    def process_frame(self, frame, start_sample, end_sample, echo_risk) -> VadFrame | None: ...
    def flush(self) -> list[VadFrame]: ...
    def reset(self) -> None: ...

class DiarizationBackend(Protocol):
    def process_chunk(self, audio, start_sample, is_final=False) -> list[DiarizationResult]: ...
    def flush(self) -> list[DiarizationResult]: ...
    def reset(self) -> None: ...

class VoiceprintBackend(Protocol):
    def extract(self, audio, sample_rate=16000) -> np.ndarray: ...

class TseBackend(Protocol):
    def extract(self, audio, target_cue, sample_rate=16000) -> np.ndarray: ...
    # 可选 capability -> TseCapability

class BssBackend(Protocol):
    def separate(self, audio, sample_rate=16000, max_sources=2) -> list[BssSource]: ...
    # 可选 capability -> BssCapability

class AsrBackend(Protocol):
    def transcribe(self, audio, start_sample, end_sample, sample_rate=16000) -> AsrResult: ...
```

### 6.3 事件摘要

- `speech.started {utt_id, start_sample, tts_active}`
- `barge_in.candidate {utt_id, at_sample, tts_active}`
- `utterance.discarded {utt_id, start_sample, end_sample, reason}`（`too_short` / `missing_audio` / `empty_transcript` / `asr_error` / `all_branches_failed` / `overlap_join_timeout`）
- `turn.final {utt_id, start_sample, end_sample, speech_start_sample, speech_end_sample, speaker_id, identity_confidence, speaker_slot, track_id, overlap, overlap_ratio, source, text, language, emotion, events, revision=1, degraded, route_reason, segments, uncovered_speakers, missing_branches}`
- 不再存在 `turn.revision` / `TurnRevisionEvent`。

## 7. 引擎处理流程（算法级）

```text
process_chunk(mic, ref, tts_active):
  prev_tts = state.tts_active
  if prev_tts and not tts_active:                 # TTS 刚停止：保留尾音门控（无 Floor）
      state.echo_hold_until = max(state.echo_hold_until, chunk_start + echo_tail)
  state.tts_active = tts_active
  if tts_active and ref is None:                  # 无参考信号：半双工全帧门控
      state.echo_hold_until = max(state.echo_hold_until, chunk_end)
  aec = AEC(mic, ref, tts_active)                 # 有 ref 时采信 aec.echo_active
  for each 10ms frame:
      push clean/raw to ring buffers
      echo_risk[frame_start] = aec.echo_active or frame_start < echo_hold_until
      vf = VAD.process_frame(frame, frame_start, frame_end, echo_risk)
      if vf: handle_vad(vf)
  append clean audio to diar buffer; emit full diar chunks -> handle_diar_results
  drain overlap results / dropped-job events
  update metrics; return events
```

单说话人端点确认：

```text
summary = diar_summary(speech_start, last_speech_end)
if single_speaker and track has no cue and duration >= evidence_ms: 补提 evidence
asr_result = ASR(clean)
text = optional LLM correction
emit TurnFinalEvent(overlap=False, source="raw", revision=1, degraded=False,
                    route_reason="single_speaker", segments=(segment,))
```

重叠端点确认（固定流程）：

```text
active = build_active_speakers(diar_summary)       # 过滤 active_ms，限制 overlap_max_speakers
if tse_enabled:
    for ref in stable_order(active.known_with_valid_cue)[:tse_max_targets]:
        out = call_with_timeout(tse.extract(clean, cue), tse_target_timeout)
        validate(out) -> valid TSE targets; each valid submit ASR
residual = ResidualBuilder.build(clean, valid_tse_outputs)  # unit/ls gain, min_score
if residual.valid and bss_enabled:
    sources = bss.separate(residual, sr, max_sources=...)
    attribute each source (voiceprint/known/unknown) -> BSS ASR tasks
# 所有有效 TSE/BSS 分支 ASR 收敛；若没有任何有效 TSE/BSS 候选 -> RAW 兜底一次
emit TurnFinalEvent(segments=stable_sorted(...), revision=1, degraded=...)
# 超时晚到：丢弃并计 late_branch_results_dropped；不生成 revision
```

## 8. 测试与验收策略

测试层次：

1. **单元**：配置校验、环形缓冲、AEC、VAD（含 FSMN 适配器事件解析）、声纹库、Track、`ResidualBuilder`、`ActiveSpeakerSet`、`call_with_timeout`、`AsrExecutor`、`SeparationScheduler`、真实适配器合约（注入 fake 模型）。
2. **集成（仿真/合约后端）**：
   - 单说话人、声纹确认、端点、长切分；
   - 已知重叠逐个 TSE → 残差 BSS → 所有分支 ASR，残差为空跳过 BSS；
   - 未知重叠残差 BSS、BSS 已知泄漏去重/已知回填、能力边界（5 未知默认 2 源 degraded / fake 5 源全覆盖）；
   - TSE 超时/失败 + BSS 回填 + 晚到丢弃；`overlap_join_timeout` 丢弃；
   - TTS 回声/打断/半双工；LLM 纠错；`wait_async/close`；
   - 导入隔离：核心/config/local_runtime 不导入 TTS/MeloTTS；`rvi.tts` 不导入 melo；
   - 可选 TTS 包：值对象、会话状态机、参考缓冲、AEC 快照桥、MeloTTS 适配器（fake factory）、取消/中断/旧 epoch。
3. **系统脚本**：`scripts/simulate_demo.py` 全链路 JSONL 输出；`scripts/benchmark_stream.py` 统计 RTF 与计数器；`scripts/verify_llm_correction.py`、`scripts/verify_multi_voiceprint.py` 契约验证。
4. **CPU 真实权重 smoke**：`scripts/verify_local_models.py`、`scripts/e2e_latency_report.py`（仅参考，不替代 GPU/真机门禁）。
5. **真实模型门禁（本环境 pending）**：GPU 上逐一替换真实后端，按 `docs/06-model-integration-and-deployment.md` 的指标验收。

## 9. 关键设计决策与理由

1. **只做语音输入**：不维护 canonical、不发送 revision、不做 Floor/TTS 触发；每个 utterance 一次不可变 `turn.final`，`segments` 权威，简化宿主契约并避免重复触发对话。
2. **已知逐个 TSE → 残差 BSS**：避免 TSE 与 BSS 对同一混合重复分离和重复转写；未知说话人和 TSE 失败目标统一由残差 BSS 兜底；所有有效分离分支仍分别 ASR，去重只影响最终 segment。
3. **BSS 永不阻塞主循环**：分支调度/ASR 均在 executor 中执行；主循环只做采集/端点/证据与结果回收；收敛超时后丢弃晚到结果并计数，不改变已输出事件。
4. **能力边界显式化**：BSS 源数受后端能力限制（本地 MossFormer2 默认 2 源），覆盖不足写入 `uncovered_speakers`/`missing_branches`/`degraded`，不伪造 5 人覆盖。
5. **`end_silence_ms >= diar_chunk_ms + process_ms` 硬约束**：确保端点确认时 diar 已覆盖语音尾部，避免尾帧缺失导致重叠漏判。
6. **SenseVoice 仅做分段最终 ASR**：发挥非自回归整段推理优势；需要 partial 时旁路真正的流式模型，不让主链路依赖伪流式。
7. **回声风险由引擎统一裁决**：有参考信号时采信 AEC 的 `echo_active`；无参考且 TTS 播放时执行半双工全帧门控；TTS 停止后保留 `echo_tail_ms` 尾部门控。VAD 后端保留原始语音判定，由引擎统一屏蔽并累计 `echo_suppressed_frames`。
8. **TTS 与核心解耦**：MeloTTS/播放触发是业务侧职责；核心只消费 `ref/tts_active`，`rvi.tts` 为可选包，禁止核心反向依赖。
9. **真实重模型通过适配器隔离**：没有 GPU 的环境也能完整验证状态机与并发边界；真实模型的可运行性由懒加载适配器与发布门禁负责。

## 10. 风险与待验证项（摘要）

- 真实模型精度/延迟未在当前无 GPU 环境验证，必须完成 GPU 实测才能发布。
- WeSep 当前为研究预览，Online BSRNN 的导出、批处理与时延需专项攻关。
- 单麦对未知多人持续重叠存在物理上限；本地 2 源 BSS 无法覆盖 5 个未知说话人，需升级 ≥5 源模型/runner 并显式报告能力边界。
- 纯波形残差消除可能存在 TSE 泄漏/欠消除/过消除；需用真实模型数据标定 `cancel_gain`/`residual_gain_mode`/`residual_min_rms`/`residual_min_ms`/`tse_residual_min_score` 与质量门槛。
- 声纹在短语音/远场/重叠下不可靠；阈值必须用真机数据校准。
- 真实 AEC 需要宿主提供采样对齐的回放参考与回声尾音约束；无参考时只能半双工；MeloTTS 真实模型/设备/许可证/采样率需在业务部署阶段验证。
- 真实 LLM 服务端纠错质量/时延/并发/数据出站未验证，当前仅 loopback mock 契约验证。

## 11. TODO 总览

详见 `docs/03-todo-checklist.md`。里程碑：

- M0 环境探测与可行性验证；
- M1 项目骨架、配置、类型、音频时间轴；
- M2 仿真后端与真实适配器；
- M3 核心 Track / Registry（Floor/Arbiter 已于 M12 删除）；
- M4 引擎主链路 + 异步 BSS（M12 迁移为 TSE→残差 BSS→逐分支 ASR）；
- M5 自动化测试与缺陷修复；
- M6 Demo / Benchmark / 验证报告 / 交付归档；
- M7～M11 本地模型、端到端延时、LLM 纠错、多声纹、rtf_avg 日志开关；
- M12（2026-12-29）按 `docs/15` 综合重构：去除 Arbiter/Floor/revision、TSE→残差 BSS、可选 TTS 包与 AEC 桥、契约测试与文档/脚本迁移。
