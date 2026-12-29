# 多说话人重叠语音设计：已知声纹逐个 TSE + 残差 BSS、逐说话人 ASR

> 状态更新（2026-12-29）：本设计已由 `docs/15-consolidated-voice-input-overlap-tts-aec-design.md` 整合并**已落地实现**；如有冲突以 `docs/15` 为准。本文保留为设计过程留档。


- 日期：2026-12-29
- 状态：已被 `docs/15` 整合取代（历史设计稿；实现已落地）
- 关联文档：`docs/11-overlap-pipeline-without-arbiter.md`（主流程/事件契约/去除 Arbiter）、`docs/12-melotts-tts-interfaces-and-aec-integration-design.md`（TTS/AEC 接口）、`docs/14-remove-floor-and-business-triggered-tts-aec-design.md`（去除 Floor、业务侧触发 TTS）
- 取代关系：本文取代此前“TSE 与 BSS 对同一混合音频同时并行执行”“对未知 track embedding 也直接 TSE”“多段 Floor 决策”的设计。

## 1. 需求与目标

目标是在单麦 16 kHz 输入下，对多说话人重叠语音做到：

1. **先声纹分层已知/未知**：overlap utterance 先基于声纹识别确认哪些说话人是已知说话人（注册身份命中）。
2. **已知声纹逐个 TSE**：仅对已知说话人逐个执行 TSE 目标提取；未知说话人不进入 TSE。
3. **去除已提取目标后残差 BSS**：所有有效 TSE 输出从混合音频中消除后，仅对剩余残差执行 BSS，用来覆盖未知说话人、无 cue 的已知说话人、TSE 失败/低质量目标。
4. **所有分离结果均 ASR**：每个有效 TSE 输出与每个有效 BSS source 分别执行 ASR；只有没有任何有效分离候选时才做一次 RAW 兜底。
5. **逐说话人 segments**：每个可归属的说话人/分离源输出一个 `SpeakerSegment`，带说话人、来源（tse/bss/raw）、置信度、路线信息和文本元数据。
6. **无 Arbiter、无 revision**：结果按 utterance 收敛成一次不可变 `turn.final`；不依赖 `ResultArbiter`（见 `docs/11`）。
7. **面向 5 人同时说话等多人重叠场景**：明确检测覆盖、能力上限和未覆盖说话人；能力不足时必须显式降级，不能伪造“5 人全部识别”。

非目标（本轮设计不实现）：具体新 BSS/TSE 权重选型与下载、新增 GPU 运行时、对话管理、MeloTTS 合成实现、Floor 能力（已由 `docs/14` 移除）。

## 2. 现状与差距（代码锚点）

| 位置 | 当前行为 | 与目标的差距 |
|---|---|---|
| `engine.py:556-588` | `_diar_summary()` 统计 overlap 帧并取 `dominant_slot = argmax(prob_sum)` | 只输出一个主导槽位，没有 `ActiveSpeakerSet` 列表与已知/未知分层 |
| `engine.py:731-775` | 仅 `overlap` 尝试单目标 TSE；成功后不提交 BSS | 无法先逐个 TSE 已知声纹，再对残差做 BSS |
| `engine.py:925-988` | `_run_bss_job()` 单线程顺序遍历 BSS source；每个 source 直接 ASR；无 ASR 前门控 | BSS 直接对完整混合音频运行，重复处理已 TSE 目标；单 source ASR 异常会中止整个任务 |
| `mossformer2_runner.py:29,48` | 本地 MossFormer2 默认 `num_spks=2`；`bss_max_sources` 默认 2 | 残差中未知说话人超过 2 个时仍需模型/runner 能力升级 |
| `types.py:80-84` | `SpeakerSegment` 仅 `speaker_id/text/confidence/source` | 缺少逐段路线/回退/时间/语言/情感/事件等元数据 |
| `engine.py:693-706` | cue 只取主导 track 的 `registry.cue_for` 或 track embedding | 没有对所有声纹确认的已知说话人逐个生成 TSE 目标 |
| `floor.py`、`engine.py` Floor 调用 | 单说话人 Floor 状态机 | 按 `docs/14` 删除；语音输入模块只输出分段结果 |

## 3. 后端能力模型与协议扩展

保留现有最小 Protocol 兼容性，新增可选能力声明；旧后端未实现能力方法时按保守默认值工作。

### 3.1 TSE 能力

```python
@dataclass(frozen=True)
class TseCapability:
    max_targets: int = 1             # 单 utterance 可处理目标上限；默认逐个调用 extract()
    supports_batch: bool = False
    supports_quality_score: bool = False


@dataclass(frozen=True)
class TseTargetResult:
    speaker_key: str                  # 对应 SpeakerRef.key
    audio: np.ndarray
    score: float = 1.0
    cancel_gain: Optional[float] = None  # 可选：残差消除增益；None 由 ResidualBuilder 决定
    error: Optional[str] = None


class TseBackend(Protocol):
    # 保留现有单目标接口，所有旧实现继续可用
    def extract(
        self,
        audio: np.ndarray,
        target_cue: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray: ...

    # 可选能力：引擎检测后端是否实现；未实现则逐个调用 extract()
    # def extract_targets(...) -> list[TseTargetResult]: ...
    # def capability(self) -> TseCapability: ...
```

TSE 阶段策略：

- **只处理已知说话人**：`ActiveSpeakerSet.speakers` 中 `voiceprint_confirmed=True` 且存在有效 cue（`registry.cue_for` 或与该已确认身份绑定的 track embedding）的说话人才进入 TSE 目标列表。
- **逐个执行**：按稳定顺序（dominant 优先，然后 `(identity_confidence, active_ms, prob_sum, slot)` 降序/升序稳定排序）逐个调用 `extract()`；本轮不以多目标并发/批量为主语义。
- **逐个校验**：每个目标输出必须 1-D、与混合 `clean_audio` 等长、finite、非全零、RMS/质量阈值通过；失败/无效不参与残差消除。
- **逐个 ASR**：有效 TSE 输出校验后立即进入 ASR 队列；ASR 可在后续 TSE 目标执行期间异步运行（受并发限制），但逻辑上属于该 utterance 的 TSE 结果。
- **已知但无有效 cue**：标记 `tse_skipped_no_cue`，不调用 TSE，也不从混合音频中消除；保留在残差中，由残差 BSS 尝试覆盖并通过声纹归属回该已知 `speaker_id`。
- 单个已知目标 TSE 失败/超时不影响其他已知目标、残差构建与 BSS 阶段。

### 3.2 BSS 能力

```python
@dataclass(frozen=True)
class BssCapability:
    max_sources: int = 2             # 本后端单次最多输出的有效源数
    supports_streaming: bool = False


@dataclass(frozen=True)
class BssSource:
    audio: np.ndarray
    confidence: float = 1.0
    source_id: str = ""              # 可选：bss-0, bss-1 ...
    # 可选扩展字段：activity / quality / embedding，均可选
```

BSS 阶段策略：

- **输入是残差**：BSS 只接收 `ResidualBuilder` 输出的 `residual`（`clean_audio - Σ有效 TSE 输出`）；不存在有效 TSE 时残差等于 `clean_audio`，BSS 才等价于处理原始混合音频。
- **残差有效性门控**：残差必须 finite、长度一致、RMS ≥ `residual_min_rms`、有效语音时长 ≥ `residual_min_ms`；不满足时跳过 BSS（`bss_skipped_residual_empty`），不构造空 source。
- **请求源数**：`requested = min(bss_max_sources, bss.capability().max_sources, remaining_budget)`，其中 `remaining_budget = max(1, overlap_max_speakers - covered_known_speakers)`；实际仍以 BSS 后端能力和残差实际内容为准。
- 本地 `MossFormer2LocalRunner` 默认 `num_spks=2` 时，`effective_bss_sources <= 2`；要实现 5 个未知说话人全分离，必须升级支持 ≥5 输出的 BSS 模型/runner，并声明 `BssCapability.max_sources`，不能仅把配置 `bss_max_sources` 改大假装支持。
- `BssSource.source_id` 缺失时按索引生成稳定 ID（`unknown_bss_1` 等由归属后分配）。
- **所有有效 BSS source 均执行 ASR**；后续声纹归属/去重只决定最终写入 `segments` 的候选，不跳过 ASR（音质/能量门控不通过的 source 除外）。

### 3.3 ASR 执行能力

`AsrBackend.transcribe()` 接口保持不变；引擎侧新增 `AsrExecutor` 封装并发策略：

- 真实 FunASR `AutoModel` 不保证线程安全，默认 `asr_max_concurrency=1`（队列串行执行），避免同实例并发；
- 宿主/实现可注入多个独立 `AsrBackend` 实例池（或声明线程安全）以提高多人并行转写并发；
- **TSE 输出与 BSS source 都作为独立 ASR 任务提交**：每个任务携带 `speaker_key/source/start_sample/end_sample` 与取消 token；
- 每个 ASR 任务带超时/取消；单个任务失败隔离，不终止整个 utterance（见第 6 节）。

## 4. 活跃说话人集合（ActiveSpeakerSet）与声纹已知判定

### 4.1 数据模型

```python
@dataclass(frozen=True)
class SpeakerRef:
    key: str                         # 稳定 key：speaker_id 或 slot:<n> 或 unknown:<n>
    slot: Optional[int] = None       # diarization 槽位
    speaker_id: Optional[str] = None # 声纹注册身份（若已确认）
    track_id: Optional[str] = None
    voiceprint_confirmed: bool = False  # 是否通过声纹确认（只有 True 可进入 TSE）
    cue: Optional[np.ndarray] = None    # TSE 目标 cue（注册库/cue_for 或该身份的 track embedding）
    identity_confidence: float = 0.0
    active_ms: int = 0               # utterance 内活跃时长
    prob_sum: float = 0.0            # diar 概率累积（用于排序）
    is_dominant: bool = False
```

### 4.2 从 Diarization 与声纹识别构建集合

对 `_diar_history` 中落在 `[speech_start, speech_end)` 的每帧概率矩阵 `probs[T, S]`：

1. 对每个槽位 `s` 统计 `probs[:, s] >= diar_active_threshold` 的帧数/持续时间；
2. 保留活跃时长 ≥ `speaker_min_active_ms`（新增配置，建议按 `diar_frame_ms` 的整数倍）的槽位，按 `max_speakers`/`overlap_max_speakers` 截断；
3. 结合 `TrackManager`/声纹注册库确认身份：
   - 通过 `VoiceprintBackend` 提取 embedding 并 `registry.identify()`，或 track 已解析出 `speaker_id`；满足 `identity_min_score` 与 `identity_min_margin` → `voiceprint_confirmed=True`、`speaker_id=...`；
   - 为已知说话人构造 TSE cue：优先 `registry.cue_for(speaker_id, query=track.embedding)`，无注册 cue 时仅允许该已确认身份的 track embedding 作为 cue；
   - 未命中/未知槽位 → `voiceprint_confirmed=False`、`key=f"slot:{slot}"`、`speaker_id=None`，**不进入 TSE**；即使有 track embedding 也不作为本轮 TSE 目标，仅留在残差中由 BSS 处理；
4. 排序：按 `is_dominant` 优先，再按 `(identity_confidence, active_ms, prob_sum, slot)` 稳定排序，保证输出/调用顺序确定；
5. 输出 `ActiveSpeakerSet(speakers=..., known=..., unknown=..., dominant=..., total_detected=...)`。

注意：diar 可能把多人合并/漏检；`ActiveSpeakerSet` 只是“检测到的说话人”，不能保证物理人数完全准确；覆盖统计以检测集合和实际产出的 segments 为准，未知源用 `unknown_bss_*` 标明。

## 5. Overlap 分阶段编排与残差构建

### 5.1 残差构建接口与规则

```python
@dataclass(frozen=True)
class ResidualBuildResult:
    residual: np.ndarray
    canceled_keys: tuple[str, ...]       # 已从混合中消除的已知 speaker_key
    skipped_keys: tuple[str, ...]        # 未消除（失败/低质量/无 cue/未对齐）的 speaker_key
    rms: float
    valid: bool                          # 残差是否值得进入 BSS
    reason: str                          # ok | empty | too_short | invalid | no_tse
```

建议用 `ResidualBuilder` 封装（仅内部流程组件，不是仲裁器）：

- 输入：`clean_audio`、本次有效 `TseTargetResult` 列表（只包括通过校验且可用的已知目标）。
- 对每个有效 TSE 输出按稳定顺序消除：
  `residual = residual - g_i * tse_audio_i`
  其中 `g_i` 优先取后端提供的 `cancel_gain`；未提供时默认 `1.0`（后端输出与混合幅度一致时），或在配置 `residual_gain_mode="ls"` 时用最小二乘估计
  `g_i = clip(<x, y_i> / <y_i, y_i>, residual_cancel_gain_min, residual_cancel_gain_max)`（保守边界，默认上限不超过 1.0，避免过消除）。
- 进入消除的条件：TSE 输出通过第 3.1 节校验、`error is None`、`score >= tse_residual_min_score`；否则记入 `skipped_keys`，保留在残差中。
- 对齐要求：TSE 输出必须与 `clean_audio` 同一采样时间轴且等长；不等长/无法对齐的目标不参与消除（仅其 TSE 结果仍可 ASR），避免错位消除误伤其他说话人。
- 残差校验：结果 1-D、finite、长度一致；`rms >= residual_min_rms` 且有效语音时长 ≥ `residual_min_ms` 时 `valid=True`；否则 `valid=False`，跳过 BSS。
- 残差 `valid=False` / 空：记 `bss_skipped_residual_empty`，不调用 BSS；TSE 结果仍正常 ASR/输出。
- 过消除风险：TSE 输出可能包含其他说话人泄漏，纯波形消除不能保证数学完美；通过质量门控、保守增益上限、残差能量指标与真实模型验证控制。残差中残留的已知目标由 BSS source 声纹归属/去重兜底，不得重复生成 segment。

### 5.2 编排伪代码

```text
finalize_utterance(utt):
  plan = build_active_speakers(utterance_audio, diar_history, tracks, registry)
  if not overlap:
      run_raw_asr(clean_audio)
      return single_segment_final

  context = OverlapUtteranceContext(utt, plan, deadline=now + overlap_join_timeout_ms)

  # 1) 已知声纹逐个 TSE（严格顺序：一次一个目标）
  known_targets = [ref for ref in plan.speakers
                   if ref.voiceprint_confirmed and ref.cue is not None]
  if cfg.tse_enabled and tse is not None:
      for ref in known_targets[:cfg.tse_max_targets]:
          result = extract_tse_one(clean_audio, ref.cue)    # 逐个调用
          validate_tse_result(result)
          context.tse_results[ref.key] = result
          if result.valid:
              submit_asr(result.audio, speaker=ref, source="tse")
  else:
      mark_tse_skipped(context, reason="tse_disabled_or_unavailable")

  # 2) 构建残差：clean_audio - Σ(有效 TSE 输出)
  residual_result = ResidualBuilder.build(
      clean_audio,
      accepted_results=context.valid_tse_results,
      min_score=cfg.tse_residual_min_score,
      gain_mode=cfg.residual_gain_mode,
  )
  context.residual = residual_result.residual
  context.residual_valid = residual_result.valid

  # 3) 仅对残差执行 BSS
  if cfg.bss_enabled and bss is not None and residual_result.valid:
      sources = bss.separate(residual_result.residual,
                            max_sources=min(cfg.bss_max_sources,
                                            bss.capability().max_sources,
                                            remaining_budget(context)))
      for source in sources:
          validate_bss_source(source)
          attribute_speaker(source, registry, context)
          submit_asr(source.audio, speaker=attributed, source="bss")

  # 4) 无任何有效分离候选才 raw 兜底
  if not context.has_any_valid_separation_candidate:
      submit_asr(clean_audio, source="raw", fallback=True, degraded=True)

  # 5) 等待 TSE/BSS/ASR 收敛（受 deadline 限制）
  wait_for(context, deadline)
  # 6) 归属/去重/路线选择/纠错/事件收敛（见第 6 节）
  emit_turn_final(context)
```

关键规则：

- **阶段顺序固定**：TSE 逐个提取并校验 → 构建残差 → 残差 BSS；BSS 不得在 TSE 阶段尚未完成前对原混合音频启动。
- **不因 TSE 成功而全局跳过 BSS**：只有“残差为空/有效语音不足”才跳过 BSS；残差中可能存在未知说话人或 TSE 失败目标。
- **TSE 失败/无 cue 不消除**：这些目标保留在残差，由 BSS 尝试分离；BSS source 若被声纹归属到该已知 `speaker_id`，可作为该目标的兜底 segment。
- **RAW fallback**：不在 overlap 下为每个未覆盖说话人重复跑同一混合音频的 ASR；只有当没有任何有效 TSE 输出且没有任何有效 BSS source 时，才做一次 utterance 级 raw ASR，`degraded=True`、`fallback=True`。
- 队列满/后端不可用只记录 `missing_branches`，不影响已完成的 TSE 结果或残差 BSS 继续产出。

## 6. 逐人 ASR、说话人归属与输出

### 6.1 候选生成与校验

每个阶段产出统一候选：

```python
@dataclass(frozen=True)
class RouteCandidate:
    speaker_key: str               # 目标/归属说话人 key
    speaker_id: str                # 展示/输出 ID（含 unknown_bss_i）
    audio: np.ndarray              # 1-D float32 分离后音频
    source: str                    # "tse" | "bss" | "raw"
    route_reason: str
    confidence: float = 0.0
    fallback: bool = False
    start_sample: int = 0
    end_sample: int = 0
    quality: float = 0.0
```

ASR 前门控（新增配置，避免静音/无效源浪费 ASR）：

- 数组必须 1-D、非空、长度与 utterance 时间轴/采样一致、全部 finite；
- `rms >= source_min_rms`（建议默认沿用 `voiceprint_min_rms` 或独立配置）且有效语音时长 `>= source_min_ms`；
- 可选：对 source 再做轻量 VAD/能量活动检测；不满足的候选不进入 ASR，计入 `source_gated`。
- 门控只影响该 source 是否 ASR，不改变 TSE 已参与残差消除的事实；若 BSS source 被门控，不影响其他 source。

### 6.2 BSS 残差 source 的说话人归属与去重

对每个有效 BSS source（在残差上分离）：

1. 若存在 `voiceprint` 与 `registry`，提取 embedding 并 `registry.identify(embedding)`；
2. 匹配成功且 `ident.score >= identity_min_score` 且 margin 满足阈值 → `speaker_id` 归属；
3. 可选与 `ActiveSpeakerSet`/diar 槽位 embedding 做二次比对，提升多源归属；
4. **已由 TSE 覆盖的已知说话人**：
   - BSS source 仍按流程执行 ASR（“所有结果 ASR”）；
   - 若对应已知说话人的 TSE 结果有效且 ASR 文本非空：该 BSS source 视为残差泄漏/重复候选，默认不生成第二个 segment，计入 `bss_known_leakage`；
   - 若对应已知说话人 TSE 失败、无 cue 未提取、TSE 输出被门控或 TSE ASR 失败/空文本：允许该 BSS source 作为该已知说话人的兜底 segment（`source="bss"`, `fallback=True`），并计 `bss_recovered_known`；
5. 未匹配 → `speaker_id = f"unknown_bss_{i+1}"`（稳定序号，避免同名冲突）；
6. 多个 BSS source 命中同一 `speaker_id`：保留 confidence/quality 最高的候选为主候选，其余标记为重复候选并计入 `bss_duplicate_speakers`（不覆盖已选段）；无法归属的 source 仍可作为 unknown 候选，避免丢失。

### 6.3 逐说话人路线选择（确定性，无 Arbiter）

对 `ActiveSpeakerSet` 中每个说话人及未归属的 BSS source，按固定优先级选择主候选：

| 条件 | 选用 | 标记 |
|---|---|---|
| 已知说话人且 TSE 目标输出有效、ASR 文本非空 | `source="tse"` | `fallback=False` |
| 已知说话人 TSE 不可用/失败/无 cue/质量不通过，且残差 BSS 归属候选有效 | `source="bss"` | `fallback=True`（若 TSE 本应可用），`route_reason="bss_residual_recovery"` |
| 仅有 BSS 未知源（不在 active set） | `source="bss"`，`speaker_id=unknown_bss_*` | `fallback=False` |
| BSS source 命中已覆盖已知说话人且 TSE ASR 非空 | 按重复/泄漏处理，不新增 segment | `bss_known_leakage` |
| 所有候选质量不通过/失败，且没有任何有效 segment | `source="raw"` 单段 | `fallback=True, degraded=True` |
| 检测到但无任何路线产生有效音频 | 不生成 segment，加入 `uncovered_speakers` | — |

说明：

- TSE 对声纹确认的已知说话人默认优先于 BSS（残差已尽量消除该目标）；同一 utterance 内不修改已选结果；所有候选在 utterance 局部上下文中选择后一次输出。
- 若被选候选 ASR 失败/空文本，先尝试同说话人的备选候选（如残差 BSS 归属备选），仍失败则加入 `asr_failed_speakers`，不中断其他说话人。
- 若 TSE 输出因质量门控未参与残差消除、且 TSE ASR 失败，残差中仍保留该目标，BSS 归属候选可回填。

### 6.4 ASR 调度、纠错与输出

- 每个有效 TSE 输出和每个有效 BSS source 各自构建 ASR 任务，提交到 `AsrExecutor`：
  - 任务携带 `speaker_key/source/start_sample/end_sample` 与取消 token；
  - 输出 `AsrResult(text, language, emotion, events)`；
  - 每个任务独立异常捕获，失败仅标记该说话人；超时/取消同样隔离。
- 解析文本：
  - `text.strip()` 为空 → 不生成 segment（记 `empty_transcript` 计数；若该 speaker 有 BSS 备选候选则先尝试备选）；
  - 非空 → 执行现有 `_correct_transcript()`（LLM 纠错可用时，携带 `speaker_id/language/context/glossary`）。
- 本模块不做 Floor/对话触发判定（见 `docs/14`）：所有有效 segments 直接输出，由业务层决定唤醒/回复/过滤。
- Recent context 更新：在本次 `turn.final` 收敛后，按稳定顺序把选中的非空文本（去重、受 `llm_context_turns` 限制）加入 recent context；不在分支中间插入，避免顺序抖动。
- 最终输出 `turn.final`：`segments` 按稳定顺序（`speaker_slot` 升序、`unknown_bss` 后置、`source` 优先级 `tse>bss>raw`）排列；`degraded` 标记失败/超时/覆盖不足；无任何 segment 时输出 `UtteranceDiscardedEvent(reason="all_branches_failed")` 或 `overlap_join_timeout`（见 `docs/11`）。

## 7. 5 人同时说话的行为示例

假设 5 个说话人同时说话，diar 检测到 5 个活跃槽位（`max_speakers=8` 足够）；BSS 本地当前能力 2 源：

| 场景 | 已知声纹 TSE 阶段 | 残差与 BSS 阶段 | 最终 segments | 覆盖说明 |
|---|---|---|---|---|
| 5 人均已注册且有 cue，TSE 后端逐个可处理 5 目标 | 按稳定顺序逐个 TSE，5 个有效输出均 ASR；全部参与残差消除 | 残差接近空/低于 `residual_min_rms`，跳过 BSS（或残差仍有能量时 BSS 仅做泄漏/未知处理并去重） | 5 个 TSE segments | 可覆盖 5 人；需 TSE 顺序/ASR 吞吐与 GPU 实测 |
| 5 人中部分已注册（K 人有声纹+cue），其余未知/无 cue | 只对 K 个已知说话人逐个 TSE；K 个有效输出 ASR 并消除 | 残差含 5-K 个未知/未提取语音；残差 BSS 最多 2 源，归属后形成 unknown/已知回填 | K 个 TSE + 最多 2 个 BSS segments | 覆盖 `K + min(2, 未覆盖数)`；其余加入 `uncovered_speakers` |
| 5 人均未注册/无声纹确认 | 无 TSE 目标（`voiceprint_confirmed=False`） | `residual == clean_audio`；BSS 最多 2 源 | 最多 2 个 BSS segments（`unknown_bss_*` 或归属） | **默认本地 2 源 BSS 无法覆盖 5 人**；要覆盖 5 个未知说话人必须升级支持 ≥5 源的 BSS 模型/runner |
| 5 人中已知 TSE 部分失败 | 成功目标 ASR 并消除；失败目标不消除、保留残差 | 残差 BSS 可能把失败已知目标/未知说话人分离出来，声纹归属回填 | 成功 TSE segments + BSS 候选中去重后的 segments | 覆盖取决于残差 BSS 源数/质量；未覆盖者列入 `uncovered_speakers`，`degraded=True` |
| TSE 与 BSS 均失败/超时或残差无效 | TSE 失败 | BSS 失败/跳过 | 1 个 RAW 兜底 segment（混合音频），`degraded=True` | 只能得到混合转写，不代表 5 人独立识别 |

结论：**“5 人同时说话每个人都能 ASR”在当前本地 2 源 MossFormer2 上不能仅靠配置打开**。设计提供三条路径：

1. 已知/已注册说话人：通过声纹确认后逐个 TSE 覆盖，并受 `tse_max_targets`/逐个时延限制；
2. 未知/任意多人：残差 BSS 需要多源能力升级（模型支持 `num_spks >= N` 或多次残差分离策略），并声明到 `BssCapability.max_sources`；在此之前必须显式输出 `uncovered_speakers` 和 `degraded=True`，不得声称完整覆盖；
3. 残差消除质量决定 BSS 面向“剩余问题”的难度；TSE 失败/未消除的目标仍留在残差中，由 BSS+声纹归属兜底。

## 8. 配置建议（设计）

| 字段 | 建议默认 | 说明 |
|---|---|---|
| `max_speakers` | 8（现有） | diarization 槽位上限 |
| `overlap_max_speakers`（新增） | ≤ `max_speakers` | 单 utterance 处理的活跃说话人上限 |
| `tse_enabled` / `bss_enabled` | 现有（True/True） | 独立阶段开关；overlap 下按 TSE→残差 BSS 顺序执行 |
| `tse_max_targets`（新增） | 受后端能力/时延约束 | 单 utterance 最多 TSE 目标数（逐个调用，不含未知） |
| `tse_target_timeout_ms`（新增） | 待性能标定 | 单个已知目标 TSE 超时；超时目标不参与残差消除 |
| `bss_max_sources` | 2（现有） | 残差 BSS 请求源数上限；受 BSS 后端 `capability().max_sources` 约束，实际取较小者 |
| `overlap_join_timeout_ms`（新增） | 待硬件校准 | 全阶段收敛等待上限；超时输出可用结果并标记 degraded |
| `asr_max_concurrency`（新增） | 1 | 逐人 ASR 并发；真实 FunASR 默认串行，避免线程安全问题 |
| `speaker_min_active_ms`（新增） | 建议 ≥ `diar_chunk_ms` 的倍数 | 判定活跃说话人的最短活跃时长 |
| `source_min_rms` / `source_min_ms`（新增） | 待声学标定 | TSE/BSS source 进 ASR 前能量/时长门控 |
| `tse_residual_min_score`（新增） | 待模型标定 | TSE 输出参与残差消除的质量分门槛；低于门槛只 ASR 不消除 |
| `residual_gain_mode`（新增） | `"unit"`（可选 `"ls"`） | 残差消除增益来源：后端 `cancel_gain`/1.0，或最小二乘校准 |
| `residual_cancel_gain_min` / `max`（新增） | 保守边界，如 `[0.0, 1.0]` | `residual_gain_mode="ls"` 时裁剪增益，避免过消除；需真实数据标定 |
| `residual_min_rms` / `residual_min_ms`（新增） | 待声学标定 | 残差有效语音门控；不足则跳过 BSS |
| `speaker_route_prefer_tse` | True | 已知说话人 TSE/BSS 均有效时的确定性优先级（false 可按质量分数） |
| `asr_task_timeout_ms`（新增） | 待性能标定 | 单说话人 ASR 超时隔离 |

## 9. 指标与可观测性

新增/调整指标：

- 覆盖率：`overlap_speakers_detected`、`overlap_speakers_known`、`overlap_speakers_covered`、`uncovered_speakers`、`coverage_ratio`；
- TSE：`tse_targets_requested`、`tse_targets_succeeded`、`tse_target_failures`、`tse_targets_skipped_no_cue`、`tse_outputs_submitted_to_asr`；
- 残差：`tse_residual_targets_subtracted`、`tse_residual_cancel_skipped`、`residual_energy_ratio`、`residual_rms`、`residual_empty`、`bss_skipped_residual_empty`；
- BSS：`bss_jobs`、`bss_input_is_residual`、`bss_sources_returned`、`bss_source_failures`、`bss_duplicate_speakers`、`bss_known_leakage`、`bss_recovered_known`；
- ASR：`asr_requests`、`asr_requests_tse`、`asr_requests_bss`、`asr_failures`、`asr_empty_transcripts`、`asr_timeouts`、`asr_concurrency_blocked_ms`；
- 收敛：`overlap_branch_timeouts`、`late_branch_results_dropped`、`overlap_segments_emitted`、`raw_fallbacks`；
- 删除 Arbiter 相关指标：`bss_revisions_emitted`、`bss_revisions_suppressed`、`bss_deferred_jobs`（或迁移为分支指标）。

## 10. 失败/降级矩阵

| 情况 | 处理 | 事件/标记 |
|---|---|---|
| 非 overlap | 单路 raw ASR | 现有 `turn.final` 行为 |
| overlap，无声纹确认已知说话人 | 跳过 TSE；`residual == clean_audio`；残差 BSS 正常运行 | 无 TSE 目标，不阻塞 BSS |
| overlap，已知说话人无有效 cue | 该目标不 TSE、不消除，保留残差 | `tse_skipped_no_cue`，BSS 可归属回填 |
| overlap，TSE 部分目标失败/超时 | 成功目标 ASR 并参与残差消除；失败目标不消除，留在残差；BSS 继续 | `tse_target_failures`；覆盖缺失时 `degraded=True` |
| overlap，残差为空/有效语音不足 | 跳过 BSS，不构造空 source | `bss_skipped_residual_empty` |
| overlap，BSS 失败/队列满 | 已完成 TSE 结果继续 ASR/输出；未知/未覆盖列入 uncovered | `missing_branches=("bss",)`、`bss_source_failures` |
| overlap，TSE 与 BSS 均无有效候选/均失败 | 单次 raw ASR 兜底 | `source="raw"`, `fallback=True`, `degraded=True` |
| BSS source 命中已覆盖已知说话人 | 仍执行 ASR；默认去重不新增 segment；TSE ASR 失败时作为兜底 | `bss_known_leakage` / `bss_recovered_known` |
| 部分说话人无候选/质量门控失败 | 其他说话人正常输出，缺失说话人列出 | `uncovered_speakers`、`degraded=True` |
| 单 ASR 任务异常/超时/空文本 | 隔离该任务，不影响其他说话人；尝试同说话人备选路线 | `asr_failures`/`asr_timeouts`/跳过该 segment |
| 阶段超时后晚到 | 不生成 revision；丢弃并计数 | `late_branch_results_dropped` |
| 所有分支都失败/空结果 | 输出丢弃事件 | `UtteranceDiscardedEvent(reason="all_branches_failed")` |

## 11. 测试与验证计划（实现阶段）

### 11.1 确定性契约/集成测试（fake 后端）

1. **单说话人**：非 overlap → raw ASR 1 次，`segments` 长度 1，无 TSE/BSS 任务。
2. **已知 2 人重叠且均有 cue**：声纹确认 2 人 → TSE 逐个调用 2 次（记录调用顺序）；2 个有效输出均触发 ASR；残差构建按 `cancel_gain` 消除 2 人；若残差有效则 BSS 输入等于残差而非原混合，BSS source 也触发 ASR；最终 2+ segments，去重后按策略输出；不出现 `turn.revision`。
3. **已知 + 未知混合**：1 个已注册 + 1 个未知，TSE 只调用已知 1 次并消除；残差 BSS 处理剩余；BSS 归属未知/已知回填的 `source/fallback` 正确。
4. **纯未知重叠**：无声纹确认目标 → TSE 调用 0 次；`residual == clean_audio`；BSS 输入为原混合；覆盖按 BSS 能力输出。
5. **已知无 cue**：已知说话人不调用 TSE、不消除；残差 BSS 可产出并归属回该 `speaker_id`（fallback）。
6. **TSE 失败目标留在残差**：fake TSE 对某目标失败/输出低质量 → 不参与残差消除；BSS 在该残差上可分离出该目标；声纹归属后不重复生成 TSE segment。
7. **残差为空跳过 BSS**：fake TSE 输出完全匹配混合目标 → 残差低于 `residual_min_rms` → BSS 调用 0 次，`bss_skipped_residual_empty`。
8. **BSS 泄漏/重复去重**：残差 BSS source 归属到已由 TSE 覆盖的 speaker → 仍完成 ASR，但最终只保留 TSE segment，计数 `bss_known_leakage`；TSE ASR 为空/失败时该 BSS 可回填。
9. **5 人重叠（5 个已知 cue/fake TSE 支持 5 目标）**：逐个 TSE 5 次 + ASR 5 次；残差若空则跳过 BSS；若残差有效 BSS 2 源重复候选被去重/记录。
10. **5 人未知（fake BSS 仅 2 源）**：TSE 0 次；残差 BSS 2 个 source；2 个 segments + 3 个 `uncovered_speakers` + `degraded=True`，验证不伪造 5 人覆盖。
11. **BSS 多源升级模拟**：fake BSS `capability().max_sources=5` → 残差 5 个 source 均归属/ASR，覆盖 5 人。
12. **归属冲突**：两个 BSS source 匹配同一 speaker → 只保留最高 confidence 主候选，另一个按策略记为重复/未知，不产生重复 speaker segment。
13. **失败矩阵**：TSE 目标失败、TSE 超时、残差无效、BSS source 异常、ASR 异常/超时/空文本、队列满、join 超时、晚到结果丢弃；断言其他说话人结果不受影响。
14. **事件/序列化**：`turn.final.segments` 字段、顺序、JSON 序列化、`uncovered_speakers`/`missing_branches`/`degraded`；`TurnRevisionEvent` 不存在；无 Floor 字段。
15. **并发/安全**：`asr_max_concurrency=1` 串行、>1 并发、取消/关闭时任务清理无泄漏；TSE 逐个执行期间 BSS 不得提前启动。

### 11.2 真实模型/性能验证（实现后）

- **真实 TSE 残差消除标定**：使用真实 TSE 输出验证 `cancel_gain`/`residual_gain_mode`/`tse_residual_min_score` 与残差能量比，记录过消除/欠消除对残差 BSS 的影响；
- **真实 2 源 BSS + TSE + SenseVoice**：2 人重叠 CPU smoke，记录每路 SI-SDR/文本/时延、TSE 消除后残差 BSS 覆盖情况；
- **5 人重叠**：先在 fake/离线多源数据上验证编排；真实 5 人需要：
  1. 升级/确认支持 ≥5 源的 BSS 模型与 GPU 资源；
  2. 多目标逐个 TSE 或更多已注册 cue 覆盖；
  3. 实测 ASR 并发吞吐、`overlap_join_timeout_ms`、GPU 显存/延迟；
- 上述真实模型结果只写入验证报告；GPU/真机发布门禁（WER/CER、时延、显存、8 小时稳定性）仍按 `docs/06` 第 8 节执行，未测项保持 pending，不得用 fake 测试替代。

## 12. 实施阶段划分与风险

1. **阶段 A（接口/契约）**：扩展 `SpeakerSegment`/能力 Protocol/配置字段/事件序列化；实现 `ActiveSpeakerSet`、声纹已知判定、`ResidualBuilder` 与 fake 测试骨架。
2. **阶段 B（无 Arbiter 流程）**：按 `docs/11` 移除 `arbiter.py`、改为“已知声纹逐个 TSE → 残差 BSS”分阶段调度与 utterance 局部收敛，迁移现有测试/脚本。
3. **阶段 C（逐人 ASR/归属/并发）**：实现 `AsrExecutor`、TSE/BSS 独立 ASR、BSS 残差 source 归属/门控/去重/已知回填、指标与 Fail-safe。
4. **阶段 D（真实模型升级/验证）**：接入能声明多源能力的 BSS/多目标 TSE；标定残差消除参数；GPU 性能与真机门禁验证。

主要风险：

- **模型能力风险**：当前本地 MossFormer2 只有 2 源，残差中未知说话人超过 2 个无法覆盖；需明确模型升级/授权/显存成本；
- **残差消除质量风险**：纯波形减法依赖 TSE 输出对齐与幅度/增益，TSE 泄漏或增益失配可能欠消除/过消除，需真实样本标定与保守边界；
- **TSE 逐个时延风险**：已知说话人逐个 TSE 增加串行时延（5 人需 5 次），可能影响 utterance 收敛与 `overlap_join_timeout_ms`，需 GPU/并发实测与超时策略；
- **ASR 线程安全/吞吐风险**：FunASR 非线程安全，逐人 ASR 会增加总计算量，CPU 上可能不可实时，需 GPU/并行实例化或调度上限；
- **TSE 多人质量风险**：单目标 TSE 在 5 人高度重叠下分离质量、串扰与时延未验证；
- **事件兼容风险**：删除 `ResultArbiter`/`TurnRevisionEvent` 是破坏性契约变更，需同步宿主与全部脚本/测试；
- **归属/重复风险**：残差 BSS 源与 TSE 目标可能同源重复，需确定性去重策略与指标验证，避免重复触发业务回复。
