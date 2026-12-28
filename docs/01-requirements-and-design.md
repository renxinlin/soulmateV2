# 机器人单麦语音输入模块：需求与设计文档

- 文档版本：v1.0
- 日期：2026-12-21
- 项目目录：`/data/robot_voice_input`
- 状态：设计基线已冻结，进入实现与验证

## 1. 背景与目标

面向陪伴型机器人的单麦克风实时多说话人对话前端。系统从麦克风音频与 TTS 回放参考出发，输出“带说话人归属、重叠标记和对话触发决策”的转写事件，供上层对话管理、LLM 与 TTS 使用。

### 1.1 产品目标

在以下边界内实现可实时运行的语音输入模块：

- 单麦克风、16 kHz、单声道、16-bit 等效浮点输入（宿主负责从硬件采样率重采样）；
- 1～4 名活跃说话人，轮替对话为主，允许短时 2 人重叠；
- 说话人可以是已注册用户，也可以是未注册的临时说话人；
- 支持机器人自身播放 TTS 时的回声控制与用户打断（barge-in）；
- 输出稳定、可去重的 `turn.final` 与异步 `turn.revision` 事件，不重复触发对话回复。

### 1.2 非目标（本期不做）

- 不做 3 人及以上长时间同时说话的可靠逐字转写；
- 不做原生流式 SenseVoice 中间字幕（`partial` 旁路作为后续里程碑，不影响端点后最终结果）；
- 不实现 LLM、TTS 或具体对话策略，只输出触发信号与元数据；
- 不在没有 GPU 的当前环境里声称完成真实模型精度/时延验收；真实模型以适配层 + 发布前 GPU 实测门槛管理；
- 不做声纹防伪（anti-spoofing）、远场阵列波束形成和硬件驱动适配。

## 2. 术语与模型定位

| 术语 | 说明 |
|---|---|
| AEC | Acoustic Echo Cancellation，声学回声消除；需要 TTS 实际播放的参考信号 |
| VAD | Voice Activity Detection，语音活动检测；提供帧级语音概率与端点信息 |
| Diarization | 说话人日志，输出“谁在何时说话”的匿名槽位；不分离音频 |
| TSE | Target Speaker Extraction，目标说话人提取；需要目标说话人线索，WeSep Online BSRNN 属于此类 |
| BSS | Blind Source Separation，盲源分离；MossFormer2 作为未知重叠的异步兜底 |
| Track | 会话内稳定的说话人轨迹，对应一个匿名槽位和可选的注册身份 |
| Overlap | 同一时刻至少两个说话人槽位活跃 |
| Canonical transcript | 某个 utterance 当前唯一进入对话逻辑的转写 |
| Revision | 异步 BSS 晚到后对 canonical transcript 的修订，不重复触发回复 |

模型/组件定位：

| 组件 | 角色 | 说明与约束 |
|---|---|---|
| AEC（参考实现的仿真版 + 可替换接口） | 前端回声消除与回声风险标记 | 有参考信号时消除回声；无参考信号且 TTS 播放时退化为半双工门控 |
| `funasr/fsmn-vad` | 流式 VAD | 真实适配器按 200 ms 分块调用 FunASR，内部排队输出 10 ms 帧标签；接口可替换 |
| `EnergyVadBackend` | CPU 仿真 VAD | 用于无模型环境测试端点、打断、回声门控 |
| `nvidia/Nemotron-3-Diarization` | 流式说话人日志 | 最多 8 个按到达顺序编号的匿名槽位，每帧 10 ms 活动概率；流式模式 0.32/0.64/1.04 s 输入缓冲延迟 |
| `wesep` Online BSRNN | 目标说话人提取（TSE） | 需要 speaker cue；只在检测到重叠且目标线索可用时启用；官方仓库当前标注为 research preview，生产化需自行验证/固化 |
| `MossFormer2` BSS | 盲分离兜底 | 公开权重以整段/非因果、2 说话人为主，只在未知重叠时异步运行，不阻塞主链路 |
| 外挂声纹提取 + 注册库 | 身份映射 | 仿真用谱特征后端；真实部署可接 WeSpeaker/ERes2Net ONNX（Runner 注入）；声纹模板本地存储、权限 0600 |
| `SenseVoiceSmall` | 分段级最终 ASR | 非自回归、低延迟、带情感/事件标签；不是原生流式，只在端点确认后的 utterance 上运行 |
| 结果仲裁 / FloorManager | 去重、修订、对话触发 | 只让一个 canonical 结果触发对话；修订事件永不触发新回复 |

## 3. 功能需求

优先级：P0 = MVP 必须；P1 = 应实现并测试；P2 = 后续/真实部署补强。

### FR-01 音频输入与时间轴（P0）

- 输入：单声道 `float32`，采样率 16 kHz；每个 process chunk 长度为 `frame_ms` 的整数倍。
- 所有模块共享以采样点为单位、从 0 单调递增的时间轴；禁止用墙钟时间对齐模型输出。
- 核心持有有界环形缓冲（默认 30 s），支持按 `[start_sample, end_sample)` 读取，用于预錄、端点后取整段和异步证据提取。
- 音频长度或维度非法时抛出明确异常，不静默截断。

### FR-02 AEC 与回声门控（P0）

- AEC 位于 VAD 与 diarization 之前。
- 每 chunk 可提供与麦克风对齐的 TTS 回放参考 `ref_chunk`；宿主通过 `tts_active` 告知当前是否正在播放。
- 输出 `clean`、`echo_active`、`echo_probability`、`erle_db`。
- 若 `tts_active=True` 且没有参考信号：AEC 标记回声风险，引擎强制抑制该段 VAD 语音判定（半双工降级），不把机器人自身声音送去识别。
- TTS 停止后保留 `echo_tail_ms`（默认 200 ms）的回声尾音门控。
- 回声门控只抑制 VAD 判定，不阻止真实近端语音在 AEC 有效时打断机器人。

### FR-03 VAD 与端点判定（P0）

- VAD 后端接口：逐 10 ms 帧输入，返回 `None`（处理延迟）或 `VadFrame(start_sample, end_sample, is_speech, probability)`；`flush()` 返回剩余排队帧。
- 端点状态机：
  - 语音开始：从环形缓冲回看 `pre_roll_ms`（默认 300 ms）创建 utterance，发出 `speech.started`；
  - 语音持续：更新 `last_speech_end`；
  - 静音累计达到 `end_silence_ms`（默认 500 ms）：结束 utterance，尾部附加 `post_roll_ms`（默认 100 ms）；
  - 有效语音短于 `min_speech_ms`（默认 200 ms）：丢弃并发出 `utterance.discarded(reason="too_short")`；
  - 连续语音达到 `max_utterance_ms`（默认 12 s）：强制切分；下一段不再重复预錄重叠区。
- 配置必须满足 `end_silence_ms >= diar_chunk_ms + process_ms`，保证端点确认时 diarization 已覆盖到语音结束位置；否则启动时报错。
- 真实适配器 `FsmnVadBackend`：每 200 ms 调用 FunASR `fsmn-vad` 的 `generate(input, cache, is_final, chunk_size)`，解析 `[[beg,end]]`、`[[beg,-1]]`、`[[-1,end]]`、`[]` 四类事件，标签按帧时间戳排队输出。

### FR-04 流式 Diarization 与 Track 管理（P0）

- 引擎将干净音频按 `diar_chunk_ms`（默认 320 ms）切块送入 diarization 后端；后端返回 0 个或多个 `DiarizationResult`，每个结果包含起始采样点、帧 hop（默认 160）、`[T, S]` 概率矩阵。
- 维护 `diar_history[frame_start] = probs`，用于 utterance 级重叠率与主导说话人统计。
- 槽位阈值 `diar_active_threshold`（默认 0.5）；每个槽位创建稳定的 `SpeakerTrack`：
  - `track_id`、`slot`、`unknown_id`（如 `unknown_1`）、首次/最近出现时间；
  - 累积 embedding、干净语音时长、已解析 `speaker_id` 与身份分数。
- 身份解析：声纹 evidence 与注册库比较，只有 `score >= identity_min_score` 且 `margin >= identity_min_margin` 才绑定注册身份；否则保留 `unknown_k`。
- 已解析身份后，新 evidence 若满足阈值可更新；不满足时保持原身份，避免单帧抖动造成身份翻转。

### FR-05 声纹注册与识别（P0）

- 显式注册 API：`registry.enroll(speaker_id, audio, echo_active=False, overlap=False)`；同一 `speaker_id` 可多次注册多条声纹模板：`VoiceProfile.embeddings` 逐条保留归一化模板，`embedding` 仍为按登记次数（`count`）加权的聚合质心，以兼容旧调用方；每次成功注册权重为 1。
- 多说话人：不同 `speaker_id` 各自维护模板列表；注册脚本 `scripts/enroll_speaker.py` 支持同一说话人重复传入 `--wav` 注册多条模板，多次调用可为多个说话人注册。
- 质量门控：时长 >= `voiceprint_min_enroll_ms`（默认 1.5 s）、RMS 不低于下限、`echo_active=False`、`overlap=False`；否则抛出 `EnrollmentRejected` 并说明原因。
- 识别：对每个说话人取其模板与查询向量的最大余弦，再计算 top-1 与 top-2 margin 双阈值；空库或未命中返回 `matched=False`。
- TSE cue 选择：`registry.cue_for(speaker_id, query)` 在查询向量有效且维度一致时返回与该查询最相近的已注册模板，否则回退首个模板（用于多模板说话人的目标线索选择）。
- 注册库支持内存和 JSON 文件持久化；当前保存 schema 为 `version: 2`（每个 profile 含 `embedding` 聚合质心、`embeddings` 模板列表与 `count`），加载向后兼容 `version: 1`（按单模板处理）；保存文件权限强制 `0600`，支持删除、列出、加载与按 count 加权合并且模板列表拼接。
- 引擎只在“单槽位活跃且非回声风险”的连续至少 `voiceprint_evidence_ms`（默认 600 ms）音频上提取 evidence；不使用重叠音频、纯回声帧或 TSE/BSS 输出更新注册库。

### FR-06 重叠检测与路由（P0）

- 对 finalized utterance，用 `[speech_start, speech_end)` 的 diarization 历史计算：
  - `overlap_ratio = 活跃槽位数 >= 2 的帧数 / 总帧数`；
  - `overlap_ms = 重叠帧数 × hop_ms`；
  - `overlap = overlap_ratio >= overlap_ratio_threshold(0.15) 且 overlap_ms >= min_overlap_ms(160)`；
  - `dominant_slot = 帧内各槽位概率和最大者`。
- 路由规则（互斥）：
  1. **RAW**：非重叠 → 原始 AEC 输出送 ASR；
  2. **TSE**：重叠 + `tse_enabled` + 存在目标线索 → 目标线索 = 已注册说话人按当前 track embedding 选出的最佳模板（`registry.cue_for(speaker_id, query=track.embedding)`，若启用）否则 track 累积 embedding → TSE 输出送 ASR；
  3. **RAW_DEGRADED + 异步 BSS**：重叠但没有目标线索、TSE 关闭、或 TSE 执行失败 → 主路用原始音频给主导说话人做快速转写（`degraded=True`），同时若 BSS 可用则提交异步任务；
  4. BSS 不可用或关闭时，第 3 条仅保留 `degraded=True` 的快速结果。
- 若 utterance 无重叠但尚无 track cue 且语音时长足够，可从该整段干净单人语音补提一次 evidence，再进入路由。

### FR-07 在线 TSE（P1）

- 接口：`tse.extract(audio, target_cue, sample_rate) -> np.ndarray`。
- 仅当目标 cue 非空且范数有效时调用；输出长度必须与输入一致。
- TSE 抛异常时不得中断主流程：回退 RAW_DEGRADED，并提交 BSS（若可用），计数 `tse_errors`。
- 多参考匹配：`register_reference(audio, speaker_id, embedding)` 可对同一 `speaker_id` 重复注册多条参考音频，runner 在全部参考中按 cue 余弦选最佳参考；余弦低于 `min_cue_similarity` 时 fail-closed 抛 `BackendUnavailableError` 由引擎回退 BSS。`EngineConfig.tse_min_cue_similarity` 默认 0.50（本地 CAM++ 样本实测同人跨音频 0.667、异人 0.067；上线前需按目标设备校准）。
- 参考音频持久化：`artifacts/voiceprint_refs/<safe_speaker>__<sha1(speaker_id)[:10]>__<idx:03d>.wav`（0600，原子写），index 0 兼容旧布局 `<safe_speaker>.wav`；`resolve_reference_paths` 按模板顺序解析，`run_microphone.py` 启动时按注册库每个模板逐一注册 TSE 参考。
- 真实部署提供 `WesepOnlineBsrnnBackend(runner=...)`：校验 cue/音频规格并调用外部导出的流式推理 runner；未配置 runner 时抛出 `BackendUnavailableError`。仓库当前为研究预览，不承诺开箱生产可用。

### FR-08 异步 BSS 与修订（P1）

- 接口：`bss.separate(audio, sample_rate, max_sources=2) -> list[BssSource]`。
- 异步队列：有界队列（默认 8），后台单工作线程；队列满时丢弃新任务并计数 `bss_dropped_jobs`，绝不阻塞主线程。
- 工作线程对每个分离源：提取声纹 → 识别注册身份（未命中标记 `unknown_bss_i`）→ 用相同时间范围调用 ASR → 生成 `SpeakerSegment` 列表。
- 引擎线程消费结果，通过 `ResultArbiter.build_revision` 生成 `turn.revision`：
  - 若所有 segment 与 canonical 完全等价 → 抑制并计数 `bss_revisions_suppressed`；
  - 否则更新 canonical slot（修订号 +1），发出 `turn.revision`，`trigger_dialogue=False`、`source="bss"`。
- BSS 失败被捕获并计数 `bss_failed_jobs`，不影响主流程。
- `bss_async=False` 时在引擎线程内联执行，仅用于离线/测试。

### FR-09 ASR（P0）

- 接口：`asr.transcribe(audio, start_sample, end_sample, sample_rate) -> AsrResult`。
- 引擎只对 finalized utterance 调用一次主 ASR；空文本发出 `utterance.discarded(reason="empty_transcript")`。
- 真实适配器 `SenseVoiceAsrBackend`：懒加载 FunASR `AutoModel(model="iic/SenseVoiceSmall", ...)`；把原始 tag 文本经 `rich_transcription_postprocess` 清洗，同时解析语言、情感、事件标签。
- 真实依赖缺失时抛出 `BackendUnavailableError`，包含安装与配置提示。
- 分段级最终结果为本期唯一 ASR 路径；中间 `partial` 不在主链路内。

### FR-10 结果仲裁与 Canonical 存储（P0）

- `ResultArbiter` 维护 `canonical: dict[utt_id, TurnFinalEvent]`。
- `turn.final` 字段至少包含：
  `utt_id, start_sample, end_sample, speech_start_sample, speech_end_sample, speaker_id, identity_confidence, speaker_slot, track_id, overlap, overlap_ratio, source, text, language, emotion, events, revision, degraded, trigger_dialogue, floor_reason, route_reason, segments`。
- `turn.revision` 字段：`utt_id, revision, revision_of, start_sample, end_sample, source="bss", text, segments, overlap=True, trigger_dialogue=False, floor_reason="revision_only"`。
- BSS 修订不会再次发出 `turn.final`，也不会再次触发对话。

### FR-11 轮次 / Floor 策略（P1）

- `FloorManager` 以说话人键（注册 `speaker_id` 或稳定 `unknown_id`）维护当前对话对象。
- 决策顺序：
  1. 文本为空 → 不触发；
  2. 包含任一唤醒词（默认“小伴”）→ 触发，`wake_word`，成为当前对话对象；
  3. 规范化文本属于语气词/反馈词集合（嗯、哦、对、好的、哈哈等）→ 不触发，`backchannel`；
  4. 当前对话对象在 `active_dialog_window_ms`（默认 20 s）内且同一说话人键 → 触发，`active_dialog`；
  5. 当前对话对象窗口内但换了说话人且无唤醒词 → 不触发，`other_speaker`；
  6. 无当前对象且未要求新说话人必须唤醒词 → 触发 `first_turn`；否则不触发 `no_wake_word`。
- 机器人 TTS 从播放转为停止时刷新当前对象计时窗口（`refresh`），保证回复后的下一轮仍属于连续对话。
- `turn.revision` 永远不经过 Floor 触发回复。

### FR-12 打断（Barge-in，P1）

- 当 `tts_active=True` 且非回声风险的 VAD 语音开始时，立即发出 `barge_in.candidate`（每个 utterance 最多一次）；随后仍走正常端点、路由与 ASR。
- 真实近端语音打断依赖 AEC 提供有效参考；无参考时按半双工策略不产生候选。

### FR-13 降级、背压与异常处理（P1）

- 降级顺序：关闭 BSS → 重叠无 TSE 线索时 RAW_DEGRADED → 无参考且 TTS 播放时半双工 VAD 抑制。
- BSS 队列满：丢新任务并计数；TSE/ASR/BSS 异常均被捕获并计数，不使 `process_chunk` 崩溃。
- 事件中明确标记 `degraded`、`overlap`、`source`、`route_reason`，供上层决定是否追问或等待修订。

### FR-14 可观测性与指标（P1）

- `Metrics` 线程安全，至少记录：
  `chunks_processed, audio_seconds, utterances_finalized, utterances_discarded, overlap_utterances, raw_routes, tse_routes, tse_errors, bss_deferred_jobs, bss_revisions_emitted, bss_revisions_suppressed, bss_dropped_jobs, bss_failed_jobs, barge_in_candidates, echo_suppressed_frames, voiceprint_evidences, identities_resolved, identities_unknown, asr_errors, process_seconds, max_chunk_seconds`。
- `snapshot()` 附带 `rtf = process_seconds / audio_seconds`（若音频时长 > 0）。
- 结构化事件可 JSON 序列化（`event.to_dict()`），demo 输出 JSONL 作为运行留档。

### FR-15 隐私与本地数据（P1）

- 核心不落盘原始音频；仅注册库显式持久化 embedding 模板。
- 模板文件权限 0600，写入采用临时文件 + `os.replace` 原子替换；支持按 `speaker_id` 删除。
- 文档要求生产环境对模板做加密/密钥管理并告知用户声纹属生物特征。核心不采集硬件 ID 或云端上传。

### FR-16 仿真、回放与可测试性（P0）

- 所有重模型通过 Protocol 注入；无 GPU/模型环境使用：
  - `EnergyVadBackend`；
  - `LoopbackAec`；
  - `ScriptedDiarizationBackend`（脚本化活动区间 → 匿名槽位）；
  - `SpectralVoiceprintBackend` + `VoiceprintRegistry`（合成音色 → 可区分谱 embedding）；
  - `SpectralTseBackend` / `SpectralBssBackend`；
  - `ScriptedAsrBackend`（按音频主音色 + 脚本区间返回文本/情感/事件）。
- 仿真后端仅验证编排、状态机、路由与降级，不代表真实模型准确率。
- 提供 CLI demo 与 benchmark 脚本，输出 `artifacts/demo_events.jsonl`、`artifacts/benchmark.json`。

## 4. 非功能需求

| 编号 | 需求 | 验收方式 |
|---|---|---|
| NFR-01 | 实时性：仿真主链路在 4 核 CPU 上 RTF < 1.0；BSS 异步任务不得阻塞 `process_chunk` | benchmark 脚本 + 慢 BSS 测试 |
| NFR-02 | 有界内存：音频环形缓冲、diar history、BSS 队列、结果队列均有上限 | 单元测试 + 代码审查 |
| NFR-03 | 确定性：相同输入/配置下测试结果稳定，无随机性 | 全量 pytest 多次运行 |
| NFR-04 | 可替换：任一后端不满足协议或替换实现不影响引擎其余逻辑 | 合约测试 + 仿真/真实适配器分离 |
| NFR-05 | 真实模型发布门槛：GPU 真机上完成延迟/准确率标定后才可发布 | 见 `docs/06-model-integration-and-deployment.md`，本环境标记 pending |
| NFR-06 | 代码质量：核心模块类型标注完整，单元 + 集成测试覆盖全部 P0 需求 | pytest + 需求追踪表 |
| NFR-07 | 过程可追溯：需求→可行性→TODO→实现→测试→报告全链路留档 | `docs/` 与 `artifacts/` |

## 5. 总体架构

```text
                    ┌──────────── TTS 实际播放 PCM（回环参考）────────────┐
                    │                                                     │
MIC 16 kHz ──► AudioRingBuffer ──► AEC + 残余回声/回声状态 ──► clean ──┐  │
                    │                                            │      │  │
                    │                          ┌─────────────────┴──┐   │  │
                    │                          ▼                    ▼   │  │
                    │                    FSMN-VAD / EnergyVad   Diarization│
                    │                          │                    │   │  │
                    │                          ▼                    ▼   │  │
                    │                 端点状态机/turn ──► 路由 ◄── Track/声纹
                    │                          │           │           │
                    │                          │           ├─ RAW ─────┼─► ASR
                    │                          │           ├─ TSE ◄─ cue┤     │
                    │                          │           └─ BSS 异步──┼─► 修订
                    │                          ▼                       │     ▼
                    └──────────────► ResultArbiter + FloorManager ◄────┘  canonical
                                              │
                                              ▼
                           speech.started / barge_in.candidate / turn.final / turn.revision
```

流式节拍：

1. **帧级 10 ms**：环形缓冲、AEC 结果、VAD 帧；端点状态机。
2. **Chunk 级 20 ms 输入 / 320 ms Diar**：diar 分块；Track 更新；声纹 evidence 提取。
3. **Turn 级（端点）**：计算重叠率与主导槽位 → 选路 → ASR → Floor → `turn.final`。
4. **异步级**：BSS 队列 → 分离/声纹/ASR → `ResultArbiter` → `turn.revision`。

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
| `tse_min_cue_similarity` | 0.50 | TSE 参考匹配最低余弦（低于则拒绝并回退） |
| `ring_seconds` / `diar_history_s` | 30 / 60 | 有界历史 |
| `echo_tail_ms` | 200 | TTS 结束后的回声尾部门控 |
| `bss_queue_size` / `bss_max_sources` | 8 / 2 | 异步 BSS 队列与源上限 |
| `wake_words` / `backchannels` | (“小伴”,) / 常见语气词 | Floor 规则 |
| `active_dialog_window_ms` | 20000 | 连续对话窗口 |
| `rtf_avg_log_enabled` | False | 是否打印 FunASR tqdm 进度条/rtf_avg 日志（默认关闭） |

配置校验：`sample_rate` 固定 16000 Hz；帧长整除 chunk；`diar_chunk_ms` 为 `diar_frame_ms` 整数倍；`end_silence_ms >= diar_chunk_ms + process_ms`；各阈值在 `(0,1]`；`ring_seconds` 足以覆盖 `max_utterance_ms + end_silence_ms + pre_roll_ms + 2*diar_chunk_ms`。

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

class BssBackend(Protocol):
    def separate(self, audio, sample_rate=16000, max_sources=2) -> list[BssSource]: ...

class AsrBackend(Protocol):
    def transcribe(self, audio, start_sample, end_sample, sample_rate=16000) -> AsrResult: ...
```

### 6.3 事件摘要

- `speech.started {utt_id, start_sample, tts_active}`
- `barge_in.candidate {utt_id, at_sample, tts_active}`
- `utterance.discarded {utt_id, reason}`
- `turn.final {utt_id, start_sample, end_sample, speech_start_sample, speech_end_sample, speaker_id, identity_confidence, speaker_slot, track_id, overlap, overlap_ratio, source, text, language, emotion, events, revision=1, degraded, trigger_dialogue, floor_reason, route_reason, segments}`
- `turn.revision {utt_id, revision, revision_of, start_sample, end_sample, source="bss", text, segments, overlap=True, trigger_dialogue=False, floor_reason="revision_only"}`

## 7. 引擎处理流程（算法级）

```text
process_chunk(mic, ref, tts_active):
  prev_tts = state.tts_active
  if prev_tts and not tts_active:                     # TTS 刚停止：保留尾音门控
      state.echo_hold_until = max(state.echo_hold_until, chunk_start + echo_tail)
      floor.refresh(chunk_start)
  state.tts_active = tts_active
  if tts_active and ref is None:                      # 无参考信号：半双工全帧门控
      state.echo_hold_until = max(state.echo_hold_until, chunk_end)
  aec = AEC(mic, ref, tts_active)                     # 有 ref 时采信 aec.echo_active
  for each 10ms frame:
      push clean/raw to ring buffers
      echo_risk[frame_start] = aec.echo_active or frame_start < echo_hold_until
      vf = VAD.process_frame(frame, frame_start, frame_end, echo_risk)
      if vf: handle_vad(vf)
  append clean audio to diar buffer; emit full diar chunks -> handle_diar_results
  drain async BSS results -> arbiter -> events
  update metrics; return events
```

`handle_vad(vf)` 中有效语音 = `vf.is_speech and not echo_risk[vf.start_sample]`；VAD 后端仍上报原始语音判定（不回写回声门控），由引擎统一屏蔽并将被屏蔽的语音帧计入 `echo_suppressed_frames`。端点确认时：

```text
summary = diar_summary(speech_start, last_speech_end)
if single_speaker and track has no cue and duration >= evidence_ms: 补提 evidence
cue = registry.cue_for(tracks.canonical, query=track.embedding) or track.embedding
route = RAW if not overlap
        TSE if overlap and tse_enabled and cue
        RAW_DEGRADED (+ enqueue BSS) otherwise
asr_result = ASR(route.audio)
trigger, reason = floor.decide(asr_result.text, track.label, at_sample=end)
event = TurnFinalEvent(..., trigger_dialogue=trigger, ...)
arbiter.register_final(event); emit(event)
```

## 8. 测试与验收策略

测试层次：

1. **单元**：配置校验、环形缓冲、AEC、VAD（含 FSMN 适配器事件解析）、声纹库、Track/Floor、仲裁、真实适配器合约（注入 fake 模型）。
2. **集成（仿真后端）**：
   - 单说话人 + 唤醒词 + 连续对话；
   - 已知目标重叠 → TSE 路由；
   - 未知重叠无 cue → RAW_DEGRADED + 异步 BSS 修订，且主链路不等待；
   - TSE 失败回退 BSS；
   - TTS 回声-only 不产生转写；
   - TTS 播放中近端打断产生 `barge_in.candidate` 并正确识别；
   - 无参考信号半双工门控；
   - 长语音强制切分。
3. **系统脚本**：`scripts/simulate_demo.py` 全链路 JSONL 输出；`scripts/benchmark_stream.py` 统计 RTF 与计数器。
4. **真实模型门禁（本环境 pending）**：GPU 上逐一替换真实后端，按 `docs/06-model-integration-and-deployment.md` 的指标验收。

## 9. 关键设计决策与理由

1. **Diarization / TSE / BSS 路由化，不并跑三套**：避免算力浪费与重复转写；TSE 依赖 cue，BSS 仅在未知重叠兜底。
2. **BSS 永远异步**：公开 MossFormer2 的高质量推理不是低延迟流式，放入主链路会直接破坏对话实时性。
3. **`end_silence_ms >= diar_chunk_ms + process_ms` 硬约束**：确保端点确认时 diar 已覆盖语音尾部，避免尾帧缺失导致重叠漏判。
4. **SenseVoice 仅做分段最终 ASR**：发挥非自回归整段推理优势；需要 partial 时旁路真正的流式模型，不让主链路依赖伪流式。
5. **回声风险由引擎统一裁决**：有参考信号时采信 AEC 的 `echo_active`；无参考且 TTS 播放时执行半双工全帧门控；TTS 停止后保留 `echo_tail_ms` 尾部门控。VAD 后端保留原始语音判定，由引擎统一屏蔽并累计 `echo_suppressed_frames`，避免双层抑制导致观测指标失真。
6. **身份不覆盖、修订不触发**：Track 身份只在高置信 evidence 下更新；BSS 修订只修正记录，不重复触发回复。
7. **真实重模型通过适配器隔离**：没有 GPU 的环境也能完整验证状态机与并发边界；真实模型的可运行性由懒加载适配器与发布门禁负责。

## 10. 风险与待验证项（摘要）

- 真实模型精度/延迟未在当前无 GPU 环境验证，必须完成 GPU 实测才能发布。
- WeSep 当前为研究预览，Online BSRNN 的导出、批处理与时延需专项攻关。
- 单麦对未知多人持续重叠存在物理上限，BSS 只能异步补救。
- 声纹在短语音/远场/重叠下不可靠；阈值必须用真机数据校准。
- 真实 AEC 需要宿主提供采样对齐的回放参考与回声尾音约束；无参考时只能半双工。

## 11. TODO 总览

详见 `docs/03-todo-checklist.md`。里程碑：

- M0 环境探测与可行性验证；
- M1 项目骨架、配置、类型、音频时间轴；
- M2 仿真后端与真实适配器；
- M3 核心 Track / Registry / Floor / Arbiter；
- M4 引擎主链路 + 异步 BSS；
- M5 自动化测试与缺陷修复；
- M6 Demo / Benchmark / 验证报告 / 交付归档。
