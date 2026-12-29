# 端到端场景延时验证报告（End-to-End Scenario Latency Report）

- 日期：2026-12-29（按 `docs/15` 综合重构后的无 Arbiter/Floor、TSE→残差 BSS→逐分支 ASR 流程重跑；2026-12-24 首版仅作历史对比）
- 范围：在**当前 4 核 CPU 环境**用项目本地真实权重（FSMN-VAD / Nemotron-3-Diarization / CAM++ 声纹 / WeSep TSE / MossFormer2 BSS / SenseVoice ASR）对 `VoiceInputEngine` 做端到端说话场景实测，统计新流程下的路由、`turn.final` 不可变 `segments`、延时、计算耗时与收敛指标。
- 复现命令：

```bash
cd /data/robot_voice_input
python3 scripts/e2e_latency_report.py
python3 scripts/e2e_latency_report.py --only single_short
```

- 产物：`artifacts/e2e_latency_report.json`（`generated_at=2026-12-29T09:43:58.891504+00:00`，`passed=true`；含 `engine_config`、各场景 metrics/summary/耗时/峰值 RSS、聚合统计）。
- **重要边界（不得省略）**：本文全部数据为 **CPU 本地真实权重实测**（含每个场景子进程冷启动时的首次模型加载），**不是 GPU/真机发布门禁验收**。CPU 上真实 MossFormer2 BSS 对 6 s 音频约需 40–113 s，脚本在 `_engine_config()` 中显式设置 CPU 收敛超时覆盖：`overlap_join_timeout_ms=180000`、`tse_target_timeout_ms=120000`、`asr_task_timeout_ms=60000`，并在报告 `engine_config` 中如实记录；`EngineConfig` 真机默认仍为 30000/30000/30000。`docs/06` 第 8 节 GPU/真机门禁、真实 TSE 残差消除标定、5 源真实 BSS、真实 MeloTTS 设备回环仍为 pending；不得用本文数值宣称门禁通过或以 CPU 结果替代真机 P95。

## 1. 结论摘要

1. **6 个说话场景全部通过场景断言**（`passed=true`，共 7 个 `turn.final`、1 个 `barge_in.candidate`、无 `turn.revision`）：
   - `single_short`、`multi_turn`、`overlap_enrolled_tse`（TSE→残差 BSS 两轮）、`overlap_unknown_bss_async`（残差 BSS 异步收敛）、`tts_echo_barge_in`、`silence_short_noise`。
2. **新流程路由与权威 `segments` 在真实权重下成立**：
   - 已注册目标重叠：声纹确认 `spk1` → TSE 提取 `spk1` → 去除 TSE 构建残差（`residual_rms=0.1271`、`residual_energy_ratio=1.0728`）→ 仅残差 BSS（`bss_input_is_residual=2`、`bss_sources_returned=4`）→ `spk1` 与 BSS 结果分别 ASR；最终单事件 `turn.final`：`source="mixed"`、`route_reason="overlap_tse_residual_bss"`、2 段 segments（`spk1:tse` + `unknown_bss_2:bss`），`bss_known_leakage=2`（BSS 泄漏命中已覆盖 `spk1` 已去重不新增 segment）、`bss_duplicate_speakers=0`、`coverage_ratio=1.0`、`uncovered_speakers=[]`、`degraded=false`、`revision=1`。
   - 未知重叠：`tse_targets_requested=0`，残差 BSS 1 job 返回 2 源，**最终只输出一次 `turn.final`**（`phase="wait_async"`，`source="mixed"`、`route_reason="overlap_residual_bss"`、2 段 `unknown_bss_1/2` bss），`overlap_segments_emitted=2`、`coverage_ratio=1.0`、`late_branch_results_dropped=0`；无 revision/覆盖修订。
3. **端点音频延迟（用户停止说话 → `turn.final` 发出所在音频位置）**：热/流式场景 **1078–1485 ms**；重叠场景因等待 `wait_async` 收敛，`endpoint_audio_latency_ms` 为 2400–11024.8 ms（含等待收敛期间音频时间推进），**收敛等待/计算**为 34.2–112.8 s。该值**未含 ASR/BSS 计算**（重叠场景的收敛等待单独计入 `finalize_call_ms`/`projected_e2e_ms`）：
   - 预热后单说话人第 2 轮：音频延迟 1078 ms + ASR 终结计算 457 ms = **预计端到端 1535 ms**（接近/超过 1.5 s 门禁）；冷启动首轮 1385+2300=3685 ms（含 ASR 首载）；`tts_echo_barge_in` 冷启动 1485+2306=3790 ms。
4. **重叠场景 CPU 收敛代价高**：
   - `overlap_enrolled_tse`：两轮均 `wait_async` 阶段输出；第 2 轮端点音频延迟 2410 ms + 收敛/计算 112800 ms = 115210 ms（第 1 轮 11024.8+112800=123824.7 ms）；流式 46.1 s + 异步等待 113.4 s + close 0.6 s，峰值 RSS 4510 MB。
   - `overlap_unknown_bss_async`：流式 8.4 s，`turn.final` 于流式结束后 `wait_async` 阶段发出；端点音频延迟 2400 ms + 收敛等待/计算 34164 ms = 36564 ms；异步等待 34.3 s，峰值 RSS 3792 MB；主链路未被 BSS 阻塞（流式处理完成时 BSS 仍在后台）。
5. **打断延迟**：TTS 播放时近端说话 → `barge_in.candidate` 帧偏移 300 ms、事件发出所在 chunk 末尾 **500 ms**（投影 504.8 ms），**超过** `docs/06` 的 ≤300 ms 建议门禁；真机/GPU 门禁保持 pending。
6. **回声与误触发**：TTS 纯回声前缀被 AEC 抑制（`echo_suppressed_frames=22`），近端说话才触发 `barge_in.candidate` 与 `turn.final`；2 s 静音 + 150 ms 短促语音 + 2.4 s 静音**零 `turn.final`、零 `utterance.discarded`**、零 ASR/路由误触发。

## 2. 计时口径与定义

`scripts/e2e_latency_report.py` 把构造好的麦克风流按 20 ms chunk 依次送入 `engine.process_chunk`，记录每个事件的发出 chunk 末尾音频位置、`process_chunk` 的墙钟耗时、等待/关闭阶段墙钟与 `engine.metrics.snapshot()`。

| 指标 | 定义 |
|---|---|
| `endpoint_audio_latency_ms` | 真实语音结束样本 → `turn.final` 发出所在 chunk 末尾（或收敛阶段对应的音频位置）的音频时间差；包含 VAD 端控确认、适配器出队、引擎 `end_silence_ms` / `post_roll_ms`、20 ms chunk 量化 |
| `vad_end_error_ms` | 事件内 `speech_end_sample` 相对真实语音结束的偏差（正=偏晚） |
| `finalize_call_ms` | 发出 `turn.final` 的流式 `process_chunk` 调用耗时（含 diar 尾块/路由/ASR）；`wait_async` 阶段输出的重叠场景为收敛等待/计算墙钟（含 TSE/残差 BSS/逐分支 ASR，冷启动含模型首次加载） |
| `projected_e2e_ms` | `endpoint_audio_latency_ms + finalize_call_ms`；假设 chunk 按实时节奏送入且主链路无积压（是否跟得上见 `main_rtf`） |
| `speech_started_audio_ms` | 真实语音开始 → `speech.started` 发出所在 chunk 末尾的音频时间差 |
| `barge_in_audio_ms` | 真实近端说话开始 → `barge_in.candidate` 发出所在 chunk 末尾的音频时间差 |
| `detected_at_offset_ms` | `barge_in.candidate.at_sample` 相对真实近端说话开始的帧偏移（不含出队延迟） |
| `main_rtf` | `process_chunk` 累计计算时间（`metrics.process_seconds`） / 音频时长；**含每个场景子进程的首次模型加载** |
| `rtf_excluding_chunks_over_500ms` | 剔除 >500 ms 块（首次模型加载、终结/收敛计算尖峰）后的累计计算时间 / 音频时长，仅用于观察稳定段主链路负载，不是门禁指标 |

测试环境：Python 3.12.16，Linux x86_64，4 CPU，无 GPU；torch 2.16.0+cpu、funasr 1.4.30、transformers 5.27.1、onnxruntime 1.31.1、numpy 2.5.4、soundfile 0.14.0。引擎配置：`EngineConfig()` 默认字段（`frame_ms=10`、`process_ms=20`、`pre_roll_ms=300`、`post_roll_ms=100`、`end_silence_ms=500`、`min_speech_ms=200`、`diar_chunk_ms=320`、`voiceprint_evidence_ms=600`、`identity_min_score=0.70`、`tse_enabled=True`、`bss_enabled=True`、`bss_async=True`、`bss_max_sources=2`、`residual_gain_mode="unit"`、`residual_min_rms=1e-3`、`residual_min_ms=100`、`tse_residual_min_score=0.5`、`asr_max_concurrency=1`、`echo_tail_ms=200`），并显式覆盖 CPU 实测收敛超时：`overlap_join_timeout_ms=180000`、`tse_target_timeout_ms=120000`、`asr_task_timeout_ms=60000`（报告 `engine_config` 如实记录）。所有模型权重来自项目 `models/`，无仿真替代。

## 3. 各说话场景端到端结果

场景音频由 `models/samples/` 真实样例拼接（`speaker1_a` 3.715 s、`speaker1_b` 4.907 s、`speaker2_a` 5.312 s），每个场景独立子进程、独立 `VoiceInputEngine`。`speaker1_a` 注册为 `spk1` 并注册 TSE 参考（未知重叠场景除外）。

| 场景 | 音频/真实语音段 | 路由/结果 | 端点音频延迟 | 收敛/终结计算 | 预计端到端 | 说明 |
|---|---|---:|---:|---:|---:|---|
| `single_short` 单人短句（冷启动） | 6.12 s；[0, 3.715 s] | `raw/single_speaker`，`spk1`，1 段 raw | 1385 ms | 2300 ms（含 ASR 首载） | 3685 ms | 文本与本地 smoke 一致；`speech.started` 音频延迟 400 ms；`vad_end_error_ms=684.8` |
| `multi_turn` 同人两轮 · 第 1 轮（冷） | 13.04 s；[0, 3.715 s] + [5.715, 10.622 s] | `raw/single_speaker`，`spk1` | 1385 ms | 2306 ms（含 ASR 首载） | 3690 ms | 两轮均 `spk1`，无重叠；共 2 个不可变 `turn.final` |
| `multi_turn` 同人两轮 · 第 2 轮（热） | 同上 | `raw/single_speaker`，`spk1` | 1078 ms | **457 ms** | **1535 ms** | 预热后 ASR 终结计算；`vad_end_error_ms=378.1` |
| `overlap_enrolled_tse` 已注册目标重叠 · 第 1 轮（冷） | 17.24 s；两轮各 6.215 s（3.715 s 单人 + 2.5 s 重叠 + 2.4 s 静音间隔） | `mixed/overlap_tse_residual_bss`，2 段：`spk1:tse` + `unknown_bss_2:bss`，overlap=0.22 | 11024.8 ms | 112800 ms（`wait_async` 收敛） | 123824.7 ms | TSE 成功 2/2，残差 BSS 2 job，`bss_known_leakage=2`，`coverage_ratio=1.0`，`degraded=false` |
| `overlap_enrolled_tse` · 第 2 轮（热） | 同上 | 同上，overlap=0.24，spk1 conf=0.7494 | 2410 ms | 112800 ms（`wait_async` 收敛） | 115210 ms | 两轮均 `phase=wait_async`；CPU 真实 BSS 单轮约 50 s + TSE/ASR，需 GPU 门禁 |
| `overlap_unknown_bss_async` 未知重叠（冷） | 5.60 s；[0, 3.2 s] 全重叠 + 2.4 s 尾静音 | `mixed/overlap_residual_bss`，2 段 `unknown_bss_1/2`，overlap=0.744 | 2400 ms | 34164 ms（`wait_async` 收敛） | 36564 ms | TSE 请求 0；残差 BSS 1 job（等价原混合，`residual_energy_ratio=1.0`）返回 2 源，分别 ASR，最终单事件 2 段；流式结束后异步等待 34.5 s，`coverage_ratio=1.0` |
| `tts_echo_barge_in` TTS 回声+近端打断（冷） | 8.62 s；TTS 0–3.1 s，近端说话 [2.5, 6.215 s] | `raw/single_speaker`，`spk1`；`echo_suppressed_frames=22` | 1485 ms | 2306 ms（含 ASR 首载） | 3790 ms | `barge_in.candidate` 音频延迟 **500 ms**（帧偏移 300 ms + 200 ms 出队），投影 504.8 ms；纯回声前缀无事件 |
| `silence_short_noise` 静音+短促语音（冷） | 4.56 s；2 s 静音 + 150 ms 语音 + 2.4 s 静音 | 无 `turn.final` | — | — | — | 0 `turn.final`、0 `utterance.discarded`、0 ASR/路由误触发 |

关键文本与身份（全部由真实权重产生）：

- 单人/两轮：`也不容易，也是呃五出六进，也经历了很多。`、`🎼充满了营养的一个一个大的作品，使得我们能够也跟着成长。`，speaker=`spk1`（identity_confidence=0.7659）。
- 已注册目标重叠（TSE 分支 + 残差 BSS 分支）：`spk1:tse = 🎼也不容易，也是呃五出六进，也经历了很多，充满了营养这个大的作品。`（第 2 轮“…充满了营养一个大的作品。”，conf=0.7494）；`unknown_bss_2:bss = 嗯其实我觉得人是一个多重。`（第 2 轮“嗯其实我觉得人是一个多。”，confidence=0）；顶层 `speaker_id=spk1`、`text` 取排序后首个 segment（`spk1:tse`）。
- 未知重叠：最终单事件 2 段：`unknown_bss_1 = 也不容易，也是呃五出六进已经。`、`unknown_bss_2 = 其实我觉得人是一个多重的。`（未知说话人无法注册匹配，confidence=0）；顶层 `speaker_id=unknown_bss_1`。
- TTS 近端打断：`也不容易，也是呃五出六进，也经历了很多。`，speaker=`spk1`（identity_confidence=0.7342，受回声/近端混合影响略低于干净场景）。

## 4. 新流程分离与收敛指标（来自报告 `pipeline_metrics`）

| 场景 | TSE 请求/成功/无 cue/失败 | 残差消除/跳过 | 残差 RMS / 能量比 / 空 | BSS jobs / 残差输入 / 返回源 / 失败 | BSS 泄漏/重复/回填 | ASR 请求（TSE/BSS/RAW） | overlap 超时/晚到丢弃 | 覆盖率 / uncovered |
|---|---|---|---|---|---|---|---|---|
| `single_short` | 0/0/0/0 | 0/0 | 0 / 0 / 0 | 0/0/0/0 | 0/0/0 | 1（0/0/1） | 0/0 | 0 / 0 |
| `multi_turn` | 0/0/0/0 | 0/0 | 0 / 0 / 0 | 0/0/0/0 | 0/0/0 | 2（0/0/2） | 0/0 | 0 / 0 |
| `overlap_enrolled_tse` | 2/2/0/0 | 2/0 | 0.1271 / 1.0728 / 0 | 2/2/4/0 | 2/0/0 | 6（2/4/0） | 0/0 | 1.0 / 0 |
| `overlap_unknown_bss_async` | 0/0/0/0 | 0/0 | 0.1573 / 1.0 / 0 | 1/1/2/0 | 0/0/0 | 2（0/2/0） | 0/0 | 1.0 / 0 |
| `tts_echo_barge_in` | 0/0/0/0 | 0/0 | 0 / 0 / 0 | 0/0/0/0 | 0/0/0 | 1（0/0/1） | 0/0 | 0 / 0 |
| `silence_short_noise` | 0/0/0/0 | 0/0 | 0 / 0 / 0 | 0/0/0/0 | 0/0/0 | 0 | 0/0 | 0 / 0 |

- `overlap_enrolled_tse` 的 `bss_known_leakage=2` 说明残差中仍残留已知 `spk1` 能量被 BSS 归属到已知说话人；按新契约该 BSS 结果仍执行 ASR（计入 `asr_requests_bss=4`）但不新增 segment，`overlap_segments_emitted=4`（2 轮×2 段）。这正是真实 TSE 残差欠消除/泄漏的实测信号，说明 `residual_gain_mode`/`tse_residual_min_score`/`residual_min_rms` 仍需真实数据标定（`docs/15` 7.2）。
- 所有场景 `overlap_branch_timeouts=0`、`late_branch_results_dropped=0`、`raw_fallbacks=0`、`branch_dropped_jobs=0`、`asr_failures=0`、`asr_empty_transcripts=0`；`silence_short_noise` 无任何 ASR 请求。

## 5. 主链路计算负载与实时性观察

| 场景 | 音频 | main_rtf（含冷加载） | 剔>500ms 块 RTF | chunk P50 / P95 / max | stream_wall | wait_async | close | 峰值 RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_short` | 6.12 s | 1.906 | 0.518 | 0.07 / 108.93 / 5139.12 ms | 11.67 s | 0.34 s | 0.34 s | 2896 MB |
| `multi_turn` | 13.04 s | 1.374 | 0.726 | 0.07 / 143.29 / 5205.14 ms | 17.93 s | 0.57 s | 0.57 s | 2971 MB |
| `overlap_enrolled_tse` | 17.24 s | 2.673 | 0.380 | 0.10 / 131.18 / 6310.35 ms | 46.08 s | 113.36 s | 0.56 s | 4510 MB |
| `overlap_unknown_bss_async` | 5.60 s | 1.501 | 0.401 | 0.07 / 91.89 / 4702.92 ms | 8.41 s | 34.33 s | 0.17 s | 3792 MB |
| `tts_echo_barge_in` | 8.62 s | 1.437 | 0.512 | 0.11 / 104.72 / 4718.31 ms | 12.39 s | 0.39 s | 0.39 s | 2915 MB |
| `silence_short_noise` | 4.56 s | 1.644 | 0.391 | 0.06 / 93.19 / 4751.92 ms | 7.50 s | 0.13 s | 0.13 s | 1072 MB |

观察：

- `max` ≈ 4.7–6.3 s 来自首个 VAD 请求触发的 FunASR/torch 首次加载或 ASR/TSE 首次加载；随后 `0.3 s` 附近一次约 0.9–1.1 s 的块来自 Nemotron diar 首次加载；终结块中的 ASR/TSE 首次加载/收敛等待另计。**这些是冷启动一次性成本**，上线需按 `docs/06` 第 7 节预热。
- 剔除 >500 ms 加载/终结尖峰后，稳定段主链路 RTF 为 0.38–0.73（<1），但 **chunk P95 约 92–143 ms**，远高于 20 ms 处理节拍：主因是每 320 ms 触发一次的 Nemotron diar 推理在 CPU 上同步占用约 90–140 ms。即平均吞吐可接近实时，但同步 diar 尖峰会导致主循环抖动/积压，真机需 GPU 或异步化解耦。
- 重叠场景 `wait_async` 阶段（113.4 s / 34.3 s）主线程已完成流式处理；`turn.final` 只在收敛后以单个不可变事件发出，**新流程不再输出 `turn.revision`**。CPU 上真实 TSE/BSS 远慢于实时，必须 GPU 与预热后复测；`overlap_enrolled_tse` 与 `overlap_unknown_bss_async` 均依赖脚本的 CPU 收敛超时覆盖，否则 `EngineConfig` 默认 30 s 会触发 `overlap_join_timeout`（实测证实，见 `docs/05` P10）。

## 6. 延时构成与门禁对照

### 6.1 端点延时构成（用户停止说话 → `turn.final`）

以 `multi_turn` 第 2 轮（热）为例：

- 真实语音结束 10.622 s；VAD `speech_end_sample` = 11.0 s（**+378 ms** 估计偏晚，命中 800 ms 静音窗内的模型处理）；
- 引擎 `end_sample` = 11.1 s（+100 ms post-roll）；
- 事件发出 chunk 末尾 = 11.7 s → 相对真实结束 **+1078 ms**；
- 终结计算 457 ms（ASR 热推理）→ 预计端到端 **1535 ms**。

整体 7 个 turn 的 `vad_end_error_ms` 为 378–785 ms、流式 `turn.final` 的 `endpoint_audio_latency_ms` 为 1078–1485 ms（重叠场景因等待收敛，事件在 `wait_async` 发出，对应 2410–11024.8 ms）。该音频段已占满 1.5 s 门禁的 72–99%，叠加预热后最小 ASR 开销（457 ms）后预计约 1.53 s，**在 CPU/当前参数下无法满足 ≤1.5 s**；若要在目标硬件达标，需要压缩 VAD 端点确认/出队与引擎 end_silence 的叠加（或按真机数据校准阈值），并保证 ASR 预热与低延迟。

### 6.2 与 `docs/06` 第 8 节端到端门禁对照（均为 CPU 参考，不改变 pending 状态）

| `docs/06` 门禁项 | 建议阈值 | 本次 CPU 实测 | 结论 / 状态 |
|---|---|---|---|
| 用户停止说话 → `turn.final` P95 | ≤ 1.5 s（含 500 ms 端点静音、100 ms post-roll、diar 与 ASR） | 预热单说话人 1.535 s（音频 1.078 + ASR 0.457）；冷启动首轮 3.69–3.79 s；重叠收敛 115–124 s（`wait_async`，依赖 CPU 180 s 超时覆盖） | **CPU 实测已接近/超过阈值，不能宣称通过；GPU/真机门禁仍 pending** |
| 近端打断 → `barge_in.candidate` P95 | ≤ 300 ms（含 VAD 200 ms 分块延迟） | 500 ms（帧偏移 300 ms + 200 ms 出队），投影 504.8 ms | **CPU 超阈值；待真机/优化** |
| BSS 异步任务 P95 完成时间 | ≤ 3.0 s（≤12 s 音频）；主链路零阻塞 | 未知重叠收敛 34.2 s（5.6 s 音频，含模型加载）；已知重叠收敛 112.8 s（含 TSE+残差 BSS+ASR）；主链路未阻塞 | **CPU 远未达标；需 GPU + 预热后复测；门禁 pending** |
| 8 小时稳定性 | 无崩溃、内存增长 ≤5% | 未执行（仅短场景，峰值 RSS 1.1–4.5 GB） | pending |
| 真机 AEC / 声纹阈值 / 真实 TSE 残差标定 / GPU 精度时延 | 见 `docs/06` 8.1 表 | 未执行 | pending |

> 本次验证的价值在于：用**真实本地权重**在新流程（无 Arbiter/Floor、TSE→残差 BSS→逐分支 ASR、单次不可变 `turn.final`）下跑通全部 6 个场景，并暴露了 CPU 上的真实延迟瓶颈、`bss_known_leakage` 残差泄漏信号与默认 30 s 收敛超时不足；**不构成发布批准**。

## 7. 历史对比（2026-12-24 首版，旧流程）

- 2026-12-24 首版在旧 RAW/TSE/BSS-revision 流程下同样 6/6 通过，但使用 `turn.revision` 异步修订、`trigger_dialogue/floor_reason` 与旧默认 30 s 超时；相关断言与产物已被 2026-12-29 重跑替换。
- 首版曾发现并修复缺陷 D-08（FunASR 1.4.30 默认 `dynamic_silence=True` 叠加引擎 `end_silence_ms=500` 导致端点延迟约 2.59 s）；修复后单场景 1385 ms，本次新流程仍保持该修复（`single_short` 1385 ms、`multi_turn` 第 2 轮 1078 ms）。
- 旧版重叠路由 `tse/overlap_tse_registry`（同步终结 7.1 s）与未知重叠 `raw_degraded + turn.revision`（异步 41.7 s）已按 `docs/15` 被 `mixed/overlap_tse_residual_bss` 与 `mixed/overlap_residual_bss` 单事件不可变输出取代；旧数值仅作历史参考。

## 8. 限制与后续动作

1. 本文全部是 CPU（4 核）+ 短样例（3–17 s）结果；P50/P95 不具统计意义，不能作为发布验收。
2. 每个场景为独立子进程冷启动，终结/收敛计算包含首次加载成本；多轮场景第 2 轮给出预热后的真实耗时段；线上必须按 `docs/06` 完成模型预热。
3. CPU 上 Nemotron diar 每 320 ms 块耗时 90–140 ms、真实 MossFormer2 BSS 对 5.6–6.2 s 音频约 34–50 s、TSE 对 6.2 s 音频需数秒；主链路同步/异步契约正确，但实时性需 GPU 与异步化设计。CPU 验证使用 `overlap_join_timeout_ms=180000`/`tse_target_timeout_ms=120000`/`asr_task_timeout_ms=60000`，真机需按硬件标定（默认 30000）。
4. 声纹阈值 `identity_min_score=0.70` 在样例上同人 full-slice cosine 约 0.667–0.766，仍按 `docs/07`/`docs/06` 待真机校准；本报告多轮与打断场景已出现 0.749–0.766 的匹配，但不足以替代 FAR/FRR 校准。
5. `overlap_enrolled_tse` 出现 `bss_known_leakage=2`（残差中仍有已知 `spk1` 泄漏），未计为重复 segment；真实 TSE 残差消除质量、增益模式与质量门槛需真实数据标定。
6. 后续：在目标 GPU/真机上用同一脚本（替换设备与预热流程并恢复真机超时配置）重测各场景 P50/P95、更新 `docs/06` 第 8 节记录表；验证 5 源真实 BSS、真实 MeloTTS + 播放设备 AEC 回环；针对端点/打断延迟评估 VAD 出队与引擎 `end_silence_ms` 叠加优化。

## 9. 产物与复现

- 脚本：`scripts/e2e_latency_report.py`（`--only` 支持 6 个场景；`_engine_config()` 显式 CPU 超时覆盖并在报告 `engine_config` 记录）
- 结果：`artifacts/e2e_latency_report.json`（`generated_at=2026-12-29T09:43:58.891504+00:00`，`passed=true`）
  - `results.<scenario>.metrics`：`events`（含 timing 字段）、`turns`（含权威 `segments`）、`pipeline_metrics`、`speech_started`、`barge_in`、`chunk_compute_ms`、`slowest_chunks`、`stream_wall_s`/`wait_async_wall_s`/`close_wall_s`、`main_rtf`；
  - `aggregate`：`turn_count=7`、`turn_endpoint_audio_latency_ms` 1078.1–11024.8、`turn_finalize_call_ms` 456.9–112800.0、`turn_projected_e2e_ms` 1534.9–123824.7、`barge_in_audio_ms=500.0`、`barge_in_projected_ms=504.8`、`main_rtf_max=2.6725`。
- 相关测试：`tests/test_funasr_vad.py`（含 `dynamic_silence` 断言）、`tests/test_overlap_pipeline_contract.py`、`tests/test_engine_integration.py`；全量 pytest 结果见 `docs/04` 与 `docs/05` P10。
- 边界声明：CPU 真实权重实测，不代表 GPU/真机时延、准确率或发布门禁验收；新流程契约测试与 fake 5 源覆盖不能替代真实 5 源 BSS/真机门禁。
