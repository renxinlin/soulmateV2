# 重叠语音处理流程重构设计：移除 Arbiter，已知声纹逐人 TSE + 残差 BSS 协同

> 状态更新（2026-12-29）：本设计已由 `docs/15-consolidated-voice-input-overlap-tts-aec-design.md` 整合并**已落地实现**；如有冲突以 `docs/15` 为准。本文保留为设计过程留档。


- 日期：2026-12-29
- 状态：已被 `docs/15` 整合取代（历史设计稿；实现已落地）
- 关联文档：`docs/13-multispeaker-overlap-tse-bss-per-speaker-asr-design.md`（多说话人分离与逐人 ASR 算法细节）、`docs/12-melotts-tts-interfaces-and-aec-integration-design.md`（TTS/AEC 接口设计）、`docs/14-remove-floor-and-business-triggered-tts-aec-design.md`（去除 Floor、业务侧触发 TTS）
- 取代关系：`docs/11`/`docs/13` 中此前“TSE 与 BSS 对同一混合音频同时并行提交”的描述由本文取代；Floor 相关字段与流程以 `docs/14` 为准（本文已同步去除）。

## 1. 需求与范围

本轮设计要解决的核心问题：

1. **移除 `ResultArbiter`（仲裁器）模块**，不再维护全局 canonical 转写，不再发送 `turn.revision`。
2. **重叠语音采用“已知声纹逐个 TSE → 去除已提取目标 → 剩余残差 BSS”的分阶段协同**：
   - 存在重叠时，先基于声纹确认哪些说话人是已知说话人；
   - 只对已知说话人逐个执行 TSE；
   - 将所有有效 TSE 提取结果从混合音频中去除，得到残差；
   - 仅对残差执行 BSS，覆盖未知说话人及 TSE 失败/无法提取的剩余语音；
   - 所有有效 TSE 输出与 BSS source 均分别进行 ASR。
3. 为多说话人重叠语音提供稳定的 utterance 局部编排边界：TSE、残差 BSS、raw 回退都产出不可变的说话人分段，最终按 utterance 收敛输出。
4. 本文定义新的主流程、事件契约、线程模型和迁移影响；逐人音频归属、残差构建、ASR 调度细节见 `docs/13`。

不在本文范围：MeloTTS 合成与播放接口（见 `docs/12`）、LLM 纠错语义调整、具体模型权重下载与精度验收。

## 2. 现状与问题

当前实现的关键路径：

| 位置 | 现状 |
|---|---|
| `src/rvi/core/arbiter.py` | `ResultArbiter` 保存 `_canonical: Dict[utt_id, TurnFinalEvent]`，`register_final()` 写入，`build_revision()` 根据 BSS segments 生成 `TurnRevisionEvent` 并覆盖 canonical |
| `src/rvi/core/engine.py:731-775` | 仅当 `overlap=True` 时尝试单个 TSE 目标；**TSE 成功后不会调用 BSS**；只有 `tse_ok=False` 的 `raw_degraded` 分支才 `_submit_bss()` |
| `src/rvi/core/engine.py:925-988` | `_run_bss_job()` 在单线程中顺序处理 source，对每个 source 调用 ASR；只对 `raw_degraded` 提交的 BSS 任务生效 |
| `src/rvi/core/engine.py:990-1018` | `_drain_bss_results()` 依赖 canonical 存在才构建 revision；主路 ASR 失败时 BSS 结果被丢弃 |
| `src/rvi/types.py:178-195` | 对外存在 `TurnRevisionEvent`，宿主必须消费/合并 `turn.final` 与 `turn.revision` 两个版本 |

存在的问题：

- TSE 只处理一个主导目标，没有基于声纹把“已知说话人”和“未知说话人”分层；TSE 成功即跳过 BSS，无法覆盖非目标说话人或 TSE 漏分/分离质量不足的情况；5 人同时说话时只输出主导目标。
- BSS 直接处理完整混合音频，既会重复分离 TSE 已提取的已知说话人，也无法利用 TSE 已提取结果缩小剩余问题。
- BSS 仅作为延迟兜底，结果依赖 `ResultArbiter` 修订 canonical；两套状态机使事件顺序、重入和去重复杂。
- BSS 是单线程串行、每个 source 一次 ASR，吞吐受限；主路 ASR 失败会导致已经执行完 ASR 的 BSS 结果无 canonical 可修订而被丢弃。
- `ResultArbiter` 的全局可变 canonical 将“流程编排”和“结果覆盖”耦合在一起，不符合“TSE 逐个覆盖已知说话人 + 残差 BSS 覆盖剩余说话人、逐人输出”的目标。

## 3. 设计决策

### D1：删除 Arbiter 与 revision 语义

- 删除 `src/rvi/core/arbiter.py` 及 `ResultArbiter` 的所有引用。
- 不再存在跨事件的 `_canonical` 可变存储；不再发送 `TurnRevisionEvent` / `turn.revision`。
- 每次 utterance 的转写结果以**不可变事件**输出一次；输出后不允许被后续分支改写。
- 结果合并只在 utterance 局部上下文中完成，不跨 utterance 持久化，不提供“覆盖/修订”API。

### D2：重叠 utterance 分阶段协同：已知声纹逐个 TSE → 残差 BSS

当 `overlap=True` 时，按以下固定阶段执行（不再把 TSE 与 BSS 并行提交到同一混合音频）：

1. **构建活跃说话人集合并做声纹确认**
   - 从 Diarization/Track 得到活跃槽位，结合声纹注册库识别已知说话人。
   - 只有声纹身份确认（`identity_min_score`/`identity_min_margin` 通过）的说话人进入“已知说话人集合”，才允许使用 TSE。
   - 未知/未匹配说话人不进入 TSE；若已知说话人缺少有效 TSE cue，则标记 `tse_skipped_no_cue`，保留在残差中等待 BSS。
2. **已知说话人逐个 TSE**
   - 对已知说话人按稳定顺序逐个调用 TSE（默认串行、一次一个目标），不使用多目标并发作为本轮默认语义。
   - 每个 TSE 输出独立校验（1-D、长度与混合音频一致、finite、非全零、RMS/质量阈值）。
   - 有效 TSE 输出立即提交 ASR；失败/无效目标不参与后续残差消除，保留在残差中。
3. **去除已经提取出的目标，构建残差**
   - 对通过质量与对齐校验的 TSE 输出，按统一采样时间轴和增益补偿从 `clean_audio` 中逐个消除：
     `residual = clean_audio - Σ(cancel_gain_i × tse_output_i)`
   - TSE 失败、质量门控不通过、长度/时间轴不一致或缺少可靠增益参数的目标**不参与消除**，继续保留在残差中，让 BSS 有机会兜底。
   - 若消除后残差有效语音能量不足（`residual_min_rms`/`residual_min_ms` 不满足），判定残差为空，跳过 BSS。
4. **仅对残差执行 BSS**
   - BSS 的输入是消除已知 TSE 目标后的 `residual`，而不是原始混合音频；无有效 TSE 输出时 `residual == clean_audio`，BSS 即对原混合音频工作。
   - 对 BSS source 做声纹归属/去重：命中已由 TSE 覆盖的已知说话人视为残差泄漏（默认去重，不重复生成 segment；若 TSE ASR 失败/空文本可用其回填）；未命中为 `unknown_bss_*`。
   - 残差为空/有效语音不足时跳过 BSS（`bss_skipped_residual_empty`），不产生空 source。
5. **所有结果分别 ASR**
   - 每个有效 TSE 输出、每个有效 BSS source 分别构建 ASR 任务（受 `AsrExecutor` 并发/超时/门控约束）。
   - 只有没有任何有效分离候选（无有效 TSE 且 BSS 不可用/失败/无有效 source）时，才对原始 `clean_audio` 做一次 RAW 兜底 ASR，标记 `degraded=True`、`fallback=True`。

配置开关语义调整为独立能力开关，而不是互斥路由开关：

- `tse_enabled=False`：跳过 TSE 阶段，`residual = clean_audio`，BSS/raw 仍按规则运行。
- `bss_enabled=False`：跳过残差 BSS 阶段，只输出 TSE 结果；无法覆盖的未知/未提取语音记入 `uncovered_speakers`（若没有任何有效分离候选则 RAW 兜底）。
- 两者都不可用或都失败：重叠 utterance 回退为 RAW_DEGRADED（`degraded=True`）。
- **不存在“TSE 成功即跳过 BSS”的全局跳过**；BSS 是否执行由“残差是否存在有效语音”决定，而不是由 TSE 是否成功决定。

### D3：utterance 局部结果收集，而不是全局仲裁

每个 utterance 创建局部 `OverlapUtteranceContext`（临时对象，随 utterance 生命周期销毁）：

```text
OverlapUtteranceContext
├── utt_id / start_sample / end_sample / speech_start / speech_end
├── active_speakers: tuple[SpeakerRef, ...]   # 槽位、speaker_id、声纹确认、cue、活跃度
├── known_tse_targets: tuple[SpeakerRef, ...] # 声纹确认且有有效 cue 的已知目标
├── tse_results: dict[speaker_key, TseTargetResult]
├── residual: Optional[np.ndarray]            # clean_audio - Σ valid TSE outputs
├── residual_valid: bool
├── bss_sources: tuple[RouteCandidate, ...]
├── branch_results: dict[segment_key, BranchResult]
├── deadline_sample/time
└── status: pending | collecting | finalized | timed_out
```

- 各阶段只写自己的结果字段，不修改其他阶段结果。
- 该上下文不保存历史 utterance，不暴露 `canonical_of()` 或 `build_revision()`，不是变相的 Arbiter。
- 最终收敛后在 utterance 结束时一次输出，随后销毁上下文。

### D4：阶段等待策略与超时

为了保持“无 revision、输出不可变”，overlap 各阶段必须在输出 `turn.final` 前收敛：

- 每个 TSE 目标受 `tse_target_timeout_ms` 约束；单个目标超时/失败不阻塞其他已知目标。若 TSE 阶段未完成，未完成目标不参与残差消除（保留在残差中），已完成的合法输出仍可进入 ASR 与残差消除。
- `overlap_join_timeout_ms`（新增配置）控制整个 utterance 从 TSE 到残差 BSS/ASR 的收敛上限；达到上限后以当前可用结果输出，标记 `degraded=True`、`route_reason="overlap_join_timeout"`，并在 `uncovered_speakers`/`missing_branches` 中显式说明缺失部分。
- 只有 TSE 阶段结束（成功/失败/超时收敛）后才构建残差并启动 BSS；TSE 阶段没有产生可用结果的已知目标不会被当作已消除目标。
- 超时后到达的晚到结果**不再生成 revision**，丢弃并增加指标 `late_branch_results_dropped`；已经用于残差构建的 TSE 输出视为已固定，不再允许 BSS/后续分支修改。
- `overlap_join_timeout_ms` 的初值需要按目标硬件实测校准；CPU 环境下真实 BSS 当前可能远慢于实时，不能据此承诺固定时延，GPU/真机门禁仍按 `docs/06` 执行。

## 4. 新处理流程

```text
process_chunk(mic, ref, tts_active)
        │
        ▼
 AEC → VAD 端点 → 当前 utterance 结束 (_finalize_utterance)
        │
        ├── 非 overlap
        │      └── raw ASR → 可选 LLM 纠错 → turn.final (segments=[raw])
        │
        └── overlap
               ├── 1) 构建 active_speakers；基于声纹确认 known / unknown
               ├── 2) 对 known 且有效 cue 的目标按稳定顺序逐个 TSE
               │       └─ 有效 TSE 输出校验 → 提交 ASR
               ├── 3) 构建残差：clean_audio - Σ(有效 TSE 输出)
               │       └─ TSE 失败/无 cue/质量不通过目标不消除，留在残差
               ├── 4) 残差有效时仅对 residual 执行 BSS
               │       └─ source 校验/声纹归属/去重 → 提交 ASR
               ├── 5) 无任何有效分离候选时：对 clean_audio 做一次 RAW 兜底 ASR
               └── 6) 一次输出不可变 turn.final：
                      segments = [TSE 目标, 残差 BSS 来源, RAW 兜底...]
                      degraded = 任一分支失败/超时/覆盖不足
```

与旧流程的关键差异：

1. TSE 与 BSS 不再对同一混合音频并行执行；BSS 的输入是去除有效 TSE 已知目标后的残差。
2. TSE 只处理声纹确认的已知说话人，未知说话人不由 TSE 消耗资源；未知/失败/无 cue 的目标留给残差 BSS。
3. 所有有效 TSE 输出与 BSS source 都分别进入 ASR；不是只对 BSS 或只对主路 ASR。
4. BSS 结果不再等待 canonical 后修改它，而是先在 utterance 内完成残差分离、说话人归属与 ASR，再参与同一次收敛。
5. 主路 ASR 失败不再直接导致 BSS 结果失去归属：BSS 源若成功识别说话人，仍可在收敛中成为该 utterance 的 segments；若所有分支都失败才输出丢弃事件。
6. 一个 utterance 可能有多个 `segments`，每个 segment 对应一个说话人/路线；不再有 `revision`。

## 5. 事件契约变更

### 5.1 `TurnFinalEvent`（保留事件名，语义改为不可变最终结果）

`TurnFinalEvent` 仍为每个 utterance 一次，但 `segments` 成为权威内容；Floor 字段按 `docs/14` 删除：

| 字段 | 设计语义 |
|---|---|
| `type` | `"turn.final"` |
| `utt_id` | utterance 唯一 ID |
| `start_sample` / `end_sample` / `speech_start_sample` / `speech_end_sample` | 时间边界 |
| `speaker_id` / `text` / `language` / `emotion` / `events` | 兼容字段：单说话人时与唯一 segment 一致；多说话人时取主/主导 segment，消费方应优先遍历 `segments` |
| `segments` | `Tuple[SpeakerSegment, ...]`，每个说话人/路线一条；按稳定顺序排序 |
| `source` | 单说话人保持 `raw/tse`；多说话人可为 `"mixed"`（或按主 segment 保留，需在实现阶段定稿） |
| `overlap` / `overlap_ratio` | 与现有一致 |
| `revision` | 固定为 1（不再递增）；下游应停止依赖 revision 修订语义 |
| `degraded` | 任一路线失败、超时或覆盖不足 |
| `route_reason` | 收敛后的输入路由原因；逐路线原因写入 segment |
| `uncovered_speakers` (新增建议) | 无法产出 ASR 的已检测说话人槽位/标签（含 TSE 失败且 BSS 未覆盖的已知说话人） |
| `missing_branches` (新增建议) | 例如 `("bss",)` 或 `("tse",)`，表示超时/失败/跳过的分支 |
| ~~`trigger_dialogue` / `floor_reason`~~ | 按 `docs/14` 删除，不属于语音输入模块 |

`SpeakerSegment` 扩展建议（向后兼容地增加可选字段）：

```python
@dataclass(frozen=True)
class SpeakerSegment:
    speaker_id: str
    text: str
    confidence: float = 0.0
    source: str = ""                    # raw | tse | bss
    segment_id: str = ""                # utt_id + speaker + route 的稳定 ID
    fallback: bool = False              # 是否由兜底路线产生
    route_reason: str = ""
    language: str = ""
    emotion: str = ""
    events: Tuple[str, ...] = ()
    start_sample: int = 0
    end_sample: int = 0
```

### 5.2 删除 `TurnRevisionEvent`

- 删除 `TurnRevisionEvent` 定义与导出的使用点；脚本/测试/文档中对 `turn.revision` 的断言迁移到 `turn.final.segments` 与 `source`/`fallback` 字段。
- 若外部消费方需要兼容旧版本，可在适配层把多段 `turn.final` 映射为旧 `turn.final` + `turn.revision`；仓库内部不再生成 revision。

### 5.3 `UtteranceDiscardedEvent`

新增原因建议：

- `all_branches_failed`：所有分支都失败；
- `overlap_join_timeout` 且没有任何有效 segment：记录丢弃或空结果原因；
- 已有的 `too_short`、`missing_audio`、`empty_transcript`、`asr_error` 保留。

## 6. 线程模型与生命周期

当前 `_bss_worker` 是单线程，且只有一个 BSS 队列。重构后建议引入有界任务调度层（不新增“仲裁”模块）：

| 组件 | 职责 |
|---|---|
| `SeparationScheduler`（可基于 `ThreadPoolExecutor`） | 调度 TSE 逐目标任务、残差构建任务与残差 BSS 任务，限制并发、超时、取消/关闭；TSE 阶段先于 BSS 阶段 |
| `AsrExecutor` | 管理 TSE/BSS 结果 ASR 并发；真实 SenseVoice/FunASR 默认并发 1，支持注入线程安全独立实例池时提高并发（配置 `asr_max_concurrency`） |
| `OverlapUtteranceContext` | 单 utterance 结果收集、TSE 目标/残差/BSS 状态、等待条件、deadline |
| 主循环线程 `process_chunk` | 不阻塞等待慢 TSE/BSS；只负责提交/推进阶段、收集已完成/超时结果并在收敛时发出事件 |

生命周期规则：

- `wait_async(timeout)`：等待所有尚未完成的 overlap 任务，返回已完成的可输出事件；超时返回已有事件并保留任务状态。
- `close(wait_async=True)`：停止接受新任务，等待/取消在途任务，flush VAD/diar，销毁 utterance 上下文；关闭后不再允许 `process_chunk`/`set_tts_active`。
- 队列满：`bss_queue_size`/scheduler 队列满时拒绝新任务并计入 `branch_dropped_jobs`；该 utterance 仍可由已完成 TSE/raw 收敛，`degraded=True`、`missing_branches` 记录缺失分支。
- 任务回调只写局部 context；不得从 worker 线程直接调用 `_drain_bss_results()` 或修改全局 canonical。
- 残差构建在 utterance 局部上下文中完成；BSS worker 只接收不可变的残差拷贝，不得回写或继续修改 TSE 输出。

## 7. 配置与指标调整（设计）

### 7.1 配置建议

| 配置 | 建议默认/含义 |
|---|---|
| `tse_enabled` / `bss_enabled` | 保留；独立控制 TSE/残差 BSS 阶段是否参与，不再互斥 |
| `max_speakers` | 保留上限（当前 1..8），是活跃说话人集合容量上限 |
| `bss_max_sources` | 保留；实际受 BSS backend capability 约束 |
| `asr_max_concurrency`（新增） | 逐人 ASR 最大并发；默认 1（兼容非线程安全 FunASR） |
| `overlap_join_timeout_ms`（新增） | overlap 全阶段收敛等待上限；需目标硬件校准，设计阶段不写死为性能承诺 |
| `tse_target_timeout_ms`（新增） | 单个已知说话人 TSE 目标超时；超时目标不参与残差消除 |
| `overlap_max_speakers`（新增） | 单 utterance 最多处理的活跃说话人数；默认不大于 `max_speakers` |
| `residual_min_rms` / `residual_min_ms`（新增） | 判定残差是否包含有效语音；不足则跳过 BSS |
| `residual_cancel_gain_min/max`（新增） | 残差消除增益校准边界，具体默认值在 `docs/13` 细化并经声学标定 |
| `bss_queue_size` | 保留，作为调度队列背压上限 |

旧的 `bss_async` 概念保留为调度模式（异步执行 vs 测试内联），但不能改变“TSE 逐个 → 残差 BSS”的阶段语义。

### 7.2 指标

保留/调整：

- `tse_routes`、`bss_routes` 可以同一次 overlap utterance 同时增加（BSS 对应残差 source）；
- `raw_routes` 只在非重叠或 fallback 时增加；
- 删除 `bss_revisions_emitted`、`bss_revisions_suppressed`、`bss_deferred_jobs`（或改名为 `bss_branch_jobs`）；
- 新增 `overlap_utterances` 下的 `overlap_branch_timeouts`、`late_branch_results_dropped`、`uncovered_speakers`、`overlap_segments_emitted`、`asr_requests`、`asr_failures`、`tse_target_failures`、`bss_source_failures`；
- 新增残差阶段指标：`tse_residual_targets_subtracted`、`tse_residual_cancel_skipped`、`residual_rms`、`bss_skipped_residual_empty`、`bss_known_leakage`、`bss_duplicate_speakers`。

## 8. 兼容性与影响面

重构实现时必须同步修改：

1. `src/rvi/core/arbiter.py` 删除；`engine.py` 移除 `ResultArbiter` 的创建、`register_final`、`canonical_of`、`build_revision` 调用；调整 overlap 路由为“声纹已知集合 → 逐个 TSE → 残差 → BSS”。
2. `src/rvi/types.py` 删除/停止导出 `TurnRevisionEvent`；按 `docs/14` 删除 Floor 字段；扩展 `SpeakerSegment`/`TurnFinalEvent`（保留序列化兼容）。
3. 新增/调整内部组件：`ActiveSpeakerSet`/`TseTargetResult`/`ResidualBuilder`（或内部残差构建函数）/`AsrExecutor`；`bss_job` 携带残差音频及已被 TSE 覆盖的 known speaker 信息。
4. `scripts/`、`tests/`：所有断言 `turn.revision`、`bss_revisions_*`、canonical 的用例迁移为 `turn.final.segments`/`source`/`fallback` 断言；`simulate_demo.py`、`e2e_latency_report.py`、`verify_local_models.py` 需要更新输出事件示例与 TSE/BSS 调用顺序断言。
5. 文档：`docs/01`、`docs/04`、`docs/06`、`README.md` 中的事件摘要和“异步 BSS revision”描述同步更新。
6. 对外宿主：不再需要监听 `turn.revision`；若需要兼容旧宿主，提供单向下游适配器，不在引擎内部保留 Arbiter。

## 9. 验证计划（实现阶段执行）

设计阶段先冻结契约，实现后最低验证项：

- **阶段顺序契约测试**：overlap 且声纹确认已知说话人时，TSE 按稳定顺序逐个调用；所有有效 TSE 输出完成后才构建残差并调用 BSS；BSS 收到的音频是残差而非原始混合；所有有效 TSE 与 BSS source 均触发 ASR；只发一个 `turn.final`，不出现 `turn.revision`。
- **残差构建测试**：fake TSE 输出与真实混合音频构造已知目标，验证按 `cancel_gain` 消除后 BSS 输入等于预期残差；TSE 失败/低质量/长度不一致不参与消除；残差为空时跳过 BSS。
- **已知/未知分层测试**：已知说话人走 TSE；未知说话人不进入 TSE，仅残差 BSS；已知但无 cue 进入残差路径；BSS 命中已由 TSE 覆盖的已知说话人时按去重/泄漏处理，不重复产出 segment。
- **失败矩阵**：TSE 部分失败（失败目标留在残差，BSS 可回填）、BSS 失败（TSE 结果仍输出）、两者失败（RAW 兜底）、队列满、ASR 并发异常/超时、`overlap_join_timeout` 晚到结果丢弃；均能输出稳定事件且不阻塞主循环。
- **无 Arbiter 测试**：未调用 canonical/revision API；输出后的 `TurnFinalEvent` 不可被后续晚到分支修改；晚到结果只增加丢弃指标。
- **多说话人集成**：2、3、5 个活跃说话人的确定性 fake 后端测试，验证 segments 数量、TSE 消除数量、残差 BSS source 数、说话人归属、覆盖与未覆盖标记（真实模型验证见 `docs/13`）。
- **现有功能回归**：单说话人、TTS 回声打断、长期运行关闭/`wait_async` 语义、LLM 纠错、声纹库不变。
- **真实模型阶段**：`verify_local_models.py`、`e2e_latency_report.py` 与新多说话人验证脚本重跑；GPU/真机门禁仍按 `docs/06` 记录，不以 CPU smoke 替代。

## 10. 待确认项

1. 残差消除采用固定增益、后端 `cancel_gain` 还是最小二乘校准（`docs/13` 给出候选方案与保守边界），需用真实 TSE 输出和声学数据标定；
2. TSE 逐个执行时是否在等待其余 TSE 目标期间提前提交已完成目标的 ASR（逻辑顺序仍为 TSE 阶段完成后 BSS），需结合 ASR 并发/时延目标确认；
3. `overlap_join_timeout_ms` / `tse_target_timeout_ms` 的目标值及超时策略（是否允许后续增加不可变 `speaker.segment` 事件用于低延迟消费）；
4. 多说话人时顶层 `TurnFinalEvent.speaker_id/text/source` 的兼容取值（主说话人 vs `"mixed"`）；
5. 残差质量门控阈值（`residual_min_rms`/`residual_min_ms`）与过消除风险的保守策略，需真实模型与真机数据验证；
6. 外部宿主是否要求旧 `turn.revision` 适配层，以及需要保留多久。
