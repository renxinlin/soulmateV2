# 端到端场景延时验证报告（End-to-End Scenario Latency Report）

- 日期：2026-12-24
- 范围：在**当前 4 核 CPU 环境**用项目本地真实权重（VAD / Diarization / 声纹 / TSE / BSS / ASR）对 `VoiceInputEngine` 做端到端说话场景实测，统计每类说话场景的端到端延时、计算耗时与路由结果。
- 复现命令：

```bash
cd /data/robot_voice_input
python3 scripts/e2e_latency_report.py
python3 scripts/e2e_latency_report.py --only single_short
```

- 产物：`artifacts/e2e_latency_report.json`（环境版本、配置、各场景 metrics/summary/耗时/峰值 RSS、聚合统计）。
- **重要边界（不得省略）**：本文全部数据为 **CPU 本地真实权重实测**（含每个场景子进程冷启动时的首次模型加载），**不是 GPU/真机发布门禁验收**。`docs/06` 第 8 节的 GPU/真机门禁仍为 pending；不得用本文数值宣称门禁通过或以 CPU 结果替代真机 P95。

## 1. 结论摘要

1. **6 个说话场景全部通过场景断言**（`passed=true`，共 7 个 `turn.final`、1 个 `barge_in.candidate`、1 个异步 `turn.revision`）：
   - 单人短句、同一说话人两轮对话、已注册目标重叠（TSE）、未知说话人重叠（RAW_DEGRADED + 异步 BSS）、TTS 回声下近端打断、静音+短促语音不误触发。
2. **端点音频延迟（用户停止说话 → `turn.final` 发出所在音频位置）为 1078–1485 ms**（7 个 turn 的 min/max），已接近 `docs/06` 的 1.5 s 门禁，但该值还**未含 ASR 计算**：
   - 端点音频延迟构成：FSMN-VAD 固定 800 ms 结束确认（实际 VAD `speech_end` 相对真实语音结束偏晚 378–785 ms）+ 适配器 200 ms 出队延迟 + 引擎 `end_silence_ms=500` + `post_roll_ms=100` + 20 ms chunk 量化；
   - 预热后的单说话人第 2 轮：音频延迟 1078 ms + ASR 终结计算 477 ms = **预计端到端 1555 ms**；冷启动首轮因 ASR 首次加载，终结计算约 3.5 s（预计端到端约 4.87–5.09 s）。
3. **重叠路由场景的 CPU 终结计算代价高**：
   - 已注册目标重叠（TSE）：预热后第 2 轮终结计算（TSE+ASR）**5632 ms**，预计端到端 **7101 ms**；冷启动第 1 轮 12472 ms；
   - 未知重叠（异步 BSS）：主路 `turn.final` 在音频延迟 1300 ms 后发出（冷启动终结计算 6065 ms），随后异步 BSS 分源修订在 `turn.final` 后 **41.7 s** 完成（含 BSS 模型首次加载与 3.3 s 混合音频 CPU 推理），预计修订总延时 **49.1 s**；主链路未被 BSS 阻塞；
   - CPU 上 TSE 是同步终结路径、BSS 是后台线程但推理远慢于实时，生产必须依赖目标 GPU 并复核门禁。
4. **打断延迟**：TTS 播放时近端说话 → `barge_in.candidate` 检测帧偏移 300 ms、事件发出所在 chunk 末尾 **500 ms**（投影 507 ms，含 VAD 200 ms 分块与出队延迟），**超过** `docs/06` 的 ≤ 300 ms 建议门禁；真机/GPU 门禁保持 pending。
5. **回声与误触发**：TTS 纯回声前缀被 AEC 抑制（`echo_suppressed_frames=22`），近端说话才触发 `barge_in.candidate` 与 `turn.final`；2 s 静音 + 150 ms 短促语音 + 2.4 s 静音**零 `turn.final`**、零 ASR/路由误触发。
6. **修复缺陷 D-08**：FunASR 1.4.30 默认启用动态静音调度（短句静音阈值 2 s），叠加引擎自身 `end_silence_ms=500` 后，同场景端点音频延迟约 2.6 s。现于 `FsmnVadBackend` 显式传 `dynamic_silence=False`（固定模型配置 `max_end_silence_time=800 ms`），同场景端点音频延迟降至约 1.38 s（-1.2 s），并补测试断言。

## 2. 计时口径与定义

`scripts/e2e_latency_report.py` 把构造好的麦克风流按 20 ms chunk 依次送入 `engine.process_chunk`，记录每个事件的发出 chunk 末尾音频位置、`process_chunk` 的墙钟耗时、等待/关闭阶段墙钟与 `engine.metrics.snapshot()`。

| 指标 | 定义 |
|---|---|
| `endpoint_audio_latency_ms` | 真实语音结束样本 → `turn.final` 发出所在 chunk 末尾的音频时间差；包含 VAD 端控确认、适配器出队、引擎 `end_silence_ms` / `post_roll_ms`、20 ms chunk 量化 |
| `vad_end_error_ms` | 事件内 `speech_end_sample` 相对真实语音结束的偏差（正=偏晚） |
| `finalize_call_ms` | 发出 `turn.final` 的那次 `process_chunk` 调用计算耗时（含 diar 尾块、TSE 路由、ASR；冷启动轮次含模型首次加载） |
| `projected_e2e_ms` | `endpoint_audio_latency_ms + finalize_call_ms`；假设 20 ms chunk 按实时节奏送入且主链路无积压（是否跟得上见 `main_rtf` 与 chunk 耗时） |
| `speech_started_audio_ms` | 真实语音开始 → `speech.started` 发出所在 chunk 末尾的音频时间差 |
| `barge_in_audio_ms` | 真实近端说话开始 → `barge_in.candidate` 发出所在 chunk 末尾的音频时间差 |
| `detected_at_offset_ms` | `barge_in.candidate.at_sample` 相对真实近端说话开始的帧偏移（不含出队延迟） |
| `bss_revision_wait_after_final_ms` | `turn.final` 已发出后，后台 BSS 完成并发出 `turn.revision` 的墙钟等待 |
| `projected_bss_revision_ms` | `endpoint_audio_latency_ms + finalize_call_ms + bss_revision_wait_after_final_ms` |
| `rtf_excluding_chunks_over_500ms` | 剔除 >500 ms 的块（首次模型加载、终结计算尖峰）后的累计计算时间 / 音频时长，仅用于观察稳定段主链路负载，不是门禁指标 |
| `main_rtf` | `process_chunk` 累计计算时间（`metrics.process_seconds`） / 音频时长；**含每个场景子进程的首次模型加载** |

测试环境：Python 3.12.16，Linux x86_64，4 CPU，无 GPU；torch 2.16.0+cpu、funasr 1.4.30、transformers 5.27.1、onnxruntime 1.31.1。引擎默认配置（`EngineConfig()`）：`frame_ms=10`、`process_ms=20`、`pre_roll_ms=300`、`post_roll_ms=100`、`end_silence_ms=500`、`min_speech_ms=200`、`diar_chunk_ms=320`、`voiceprint_evidence_ms=600`、`identity_min_score=0.70`、`tse_enabled=True`、`bss_async=True`、`echo_tail_ms=200`。所有模型权重来自项目 `models/`（真实权重新增无、无仿真替代）。

## 3. 各说话场景端到端延时结果

场景音频由 `models/samples/` 真实样例拼接（`speaker1_a` 3.715 s、`speaker1_b` 4.907 s、`speaker2_a` 5.312 s），每个场景独立子进程、独立 `VoiceInputEngine`。`speaker1_a` 注册为 `spk1` 并注册 TSE 参考（未知重叠场景除外）。

| 场景 | 音频/真实语音段 | 路由/结果 | 端点音频延迟 | 终结计算 | 预计端到端 | 说明 |
|---|---|---:|---:|---:|---|
| `single_short` 单人短句（冷启动） | 6.12 s；[0, 3.715 s] | `raw/single_speaker`，`spk1` | 1385 ms | 3702 ms（含 ASR 首载） | 5086 ms | 文本与本地 smoke 一致；`speech.started` 音频延迟 400 ms |
| `multi_turn` 同人两轮 · 第 1 轮（冷） | 13.04 s；[0, 3.715 s] + [5.715, 10.622 s] | `raw/single_speaker`，`spk1` | 1385 ms | 3484 ms（含 ASR 首载） | 4869 ms | 两轮均 `spk1`，无重叠 |
| `multi_turn` 同人两轮 · 第 2 轮（热） | 同上 | `raw/single_speaker`，`spk1` | 1078 ms | **477 ms** | **1555 ms** | 预热后 ASR 终结计算；VAD 偏差 378 ms |
| `overlap_enrolled_tse` 已注册目标重叠 · 第 1 轮（冷） | 17.24 s；两轮各 6.215 s（3.715 s 单人 + 2.5 s 重叠 + 2.4 s 静音间隔） | `tse/overlap_tse_registry`，`spk1`，`overlap=0.22` | 1485 ms | 12472 ms（含 TSE/ASR 首载） | 13956 ms | 重叠路由成功，`tse_routes=1`；文本含目标说话人两段话 |
| `overlap_enrolled_tse` · 第 2 轮（热） | 同上 | `tse/overlap_tse_registry`，`spk1`，`overlap=0.24` | 1470 ms | **5632 ms**（TSE+ASR 热） | **7101 ms** | CPU 上 TSE 同步终结耗时大，需 GPU 门禁 |
| `overlap_unknown_bss_async` 未知重叠（冷） | 5.60 s；[0, 3.2 s] 全重叠 + 2.4 s 尾静音 | `raw_degraded/no_cue, degraded=true` → 异步 `turn.revision(source=bss)` | 1300 ms | 6065 ms（含 ASR 首载） | 7365 ms（主路）；BSS 修订 +41.7 s | `turn.final` 先出原始降级文本；BSS 分离两路并产出 `unknown_bss_1/2` 两段修订；预计修订总延时 **49.1 s** |
| `tts_echo_barge_in` TTS 回声+近端打断（冷） | 8.62 s；TTS 0–3.1 s，近端说话 [2.5, 6.215 s] | `raw/single_speaker`，`spk1`；`echo_suppressed_frames=22` | 1485 ms | 3500 ms（含 ASR 首载） | 4985 ms | `barge_in.candidate` 音频延迟 **500 ms**（帧偏移 300 ms + 200 ms 出队），投影 507 ms；纯回声前缀无事件 |
| `silence_short_noise` 静音+短促语音（冷） | 4.56 s；2 s 静音 + 150 ms 语音 + 2.4 s 静音 | 无 `turn.final` / `turn.revision` | — | — | — | VAD 未输出语音帧，`utterance.discarded=0`，无误触发 |

关键文本与身份（全部由真实权重产生）：

- 单人/两轮：`也不容易，也是呃五出六进，也经历了很多。`、`🎼充满了营养的一个一个大的作品，使得我们能够也跟着成长。`，speaker=`spk1`（identity_confidence=0.7659）。
- 已注册目标重叠（TSE 分离后 ASR）：`🎼也不容易，也是呃五出六进，也经历了很多，充满了营养。这个大的作品。`，speaker=`spk1`，degraded=false。
- 未知重叠原始主路（混合音频 ASR）：`其实我觉得人是一个多重的。`；异步 BSS 修订两段：`unknown_bss_1 = 也不容易，也是呃五出六进已经。`、`unknown_bss_2 = 其实我觉得人是一个多重的。`（未知说话人无法注册匹配，confidence=0）。
- TTS 近端打断：`也不容易，也是呃五出六进，也经历了很多。`，speaker=`spk1`（identity_confidence=0.7342，受回声/近端混合影响略低于干净场景）。

## 4. 主链路计算负载与实时性观察

| 场景 | 音频 | main_rtf（含冷加载尖峰） | 剔>500ms 块 RTF | chunk P50 / P95 / max | stream_wall | 峰值 RSS |
|---|---:|---:|---:|---:|---:|---:|
| `single_short` | 6.12 s | 2.698 | 0.636 | 0.10 / 149.05 / 7442.99 ms | 16.52 s | 2896 MB |
| `multi_turn` | 13.04 s | 1.782 | 0.837 | 0.14 / 168.44 / 7382.24 ms | 23.25 s | 2897 MB |
| `overlap_enrolled_tse` | 17.24 s | 2.496 | 0.733 | 0.14 / 177.95 / 12471.55 ms | 43.04 s | 3504 MB |
| `overlap_unknown_bss_async` | 5.60 s | 3.554 | 0.445 | 0.10 / 139.04 / 7458.91 ms | 19.91 s | 3733 MB |
| `tts_echo_barge_in` | 8.62 s | 2.134 | 0.639 | 0.17 / 163.57 / 7373.21 ms | 18.40 s | 2902 MB |
| `silence_short_noise` | 4.56 s | 2.520 | 0.537 | 0.10 / 129.56 / 7538.94 ms | 11.49 s | 1034 MB |

观察：

- `max` ≈ 7.4 s 来自第一个 VAD 请求触发的 FunASR/torch 首次加载（`max_chunk_seconds≈7.38–7.54 s`）；随后 `0.3 s` 附近一次约 1.5 s 的块来自 Nemotron diar 首次加载；终结块中的 ASR/TSE 首次加载分别约 3–9 s。**这些是冷启动一次性成本**，上线需按 `docs/06` 第 7 节预热。
- 剔除 >500 ms 加载/终结尖峰后，稳定段主链路 RTF 为 0.44–0.84（<1），但 **chunk P95 约 130–178 ms**，远高于 20 ms 处理节拍：主因是每 320 ms 触发一次的 Nemotron diar 推理在 CPU 上同步占用 100+ ms。即平均吞吐可接近实时，但同步 diar 尖峰会导致主循环抖动/积压，真机需 GPU 或异步化解耦。
- 未知重叠场景 `wait_async_wall=39.4 s` 期间主线程已完成流式处理；`turn.final` 早在音频 4.5 s 发出，证明 **BSS 不在主链路阻塞** 的契约在真实权重下仍成立（但 CPU 完成时间远超 ≤3 s 门禁，必须 GPU）。

## 5. 延时构成与门禁对照

### 5.1 端点延时构成（用户停止说话 → `turn.final`）

以 `multi_turn` 第 2 轮（热）为例：

- 真实语音结束 10.622 s；VAD `speech_end_sample` = 11.0 s（**+378 ms** 估计偏晚，命中 800 ms 静音窗内的模型处理）；
- 引擎 `end_sample` = 11.1 s（+100 ms post-roll）；
- 事件发出 chunk 末尾 = 11.7 s → 相对真实结束 **+1078 ms**；
- 终结计算 477 ms（ASR 热推理）→ 预计端到端 **1555 ms**。

整体 7 个 turn 的 `vad_end_error_ms` 为 378–785 ms、`endpoint_audio_latency_ms` 为 1078–1485 ms。该音频段已占满 1.5 s 门禁的 72–99%，叠加预热后最小 ASR 开销（477 ms）后预计约 1.56 s，**在 CPU/当前参数下无法满足 ≤1.5 s**；若要在目标硬件达标，需要压缩 VAD 端点确认/出队与引擎 end_silence 的叠加（或按真机数据校准阈值），并保证 ASR 预热与低延迟。

### 5.2 与 `docs/06` 第 8 节端到端门禁对照（均为 CPU 参考，不改变 pending 状态）

| `docs/06` 门禁项 | 建议阈值 | 本次 CPU 实测 | 结论 / 状态 |
|---|---|---|---|
| 用户停止说话 → `turn.final` P95 | ≤ 1.5 s（含 500 ms 端点静音、100 ms post-roll、diar 与 ASR） | 预热单说话人 1.555 s（音频 1.078 + ASR 0.477）；冷启动首轮 4.87–5.09 s；TSE 热 7.10 s；BSS 主路热不可得（冷 7.36 s） | **CPU 实测已接近/超过阈值，不能宣称通过；GPU/真机门禁仍 pending** |
| 近端打断 → `barge_in.candidate` P95 | ≤ 300 ms（含 VAD 200 ms 分块延迟） | 500 ms（帧偏移 300 ms + 200 ms 出队），投影 507 ms | **CPU 超阈值；待真机/优化** |
| BSS 异步任务 P95 完成时间 | ≤ 3.0 s（≤12 s 音频）；主链路零阻塞 | 41.7 s（3.3 s 音频，含首次加载），主链路未阻塞 | **CPU 远未达标；需 GPU + 预热后复测；门禁 pending** |
| 8 小时稳定性 | 无崩溃、内存增长 ≤5% | 未执行（仅短场景，峰值 RSS 2.9–3.7 GB） | pending |
| 真机 AEC / 声纹阈值 / GPU 精度时延 | 见 8.1 表 | 未执行 | pending |

> 本次验证的价值在于：用**真实本地权重**跑通了此前只在仿真中验证的端到端路由场景（TSE 注册 cue、未知重叠异步 BSS 修订、TTS 回声打断、多轮），并暴露了 CPU 上的真实延迟瓶颈与 D-08 缺陷；**不构成发布批准**。

## 6. 缺陷 D-08：FunASR 1.4.30 动态静音默认值导致端点延迟叠加

- **现象**：真实 FSMN-VAD 在短句（≤5 s）后默认使用动态静音调度 `DEFAULT_SILENCE_SCHEDULE`（短句阈值 2 s）；`FsmnVadBackend` 原调用 `model.generate(..., chunk_size=200)` 未传 `dynamic_silence`，FunASR `inference()` 中 `dynamic_silence = kwargs.get("dynamic_silence", kwargs.get("max_end_silence_time") is None)` 默认 True，使 VAD 结束确认叠加到约 2 s，再叠加引擎 `end_silence_ms=500`。
- **实测对比**（`speaker1_a` 3.715 s + 尾部静音）：
  - 修复前真实 engine：`turn.final` 在 chunk_end=6.3 s 发出，相对真实语音结束 **约 2.59 s** 音频延迟（`speech_end_sample` 已达 5.6 s）；
  - 修复后：`speech_end_sample` 4.4 s，`turn.final` 在 chunk_end=5.1 s 发出，**1385 ms** 音频延迟（含引擎 500 ms 端点静音与 post-roll），同场景减少约 1.2 s。
- **修复**：`src/rvi/backends/funasr_vad.py` 的 `_run_model` 显式传 `dynamic_silence=False`，保留模型 config 的固定 `max_end_silence_time=800 ms`，由 VAD 固定窗 + 引擎端点状态机决定切分；`tests/test_funasr_vad.py` 的 fake model 接收并断言 `dynamic_silence is False`。
- **说明**：此前 `docs/07` 与 `docs/06` 仅描述 200 ms 分块延迟，未提及 FunASR 动态静音默认值；本报告同时修正文档口径。修复只关闭动态调度，不改变 VAD 模型 weights/config。

## 7. 限制与后续动作

1. 本文全部是 CPU（4 核）+ 短样例（3–17 s）结果；P50/P95 不具统计意义，不能作为发布验收。
2. 每个场景为独立子进程冷启动，终结计算包含首次加载成本；多轮场景第 2 轮给出预热后的真实终结耗时；线上必须按 `docs/06` 完成模型预热。
3. CPU 上 Nemotron diar 每 320 ms 块耗时 100+ ms、TSE 对 6.2 s 音频需约 5 s、BSS 对 3.3 s 混合需约 40 s；主链路同步/异步契约正确，但实时性需 GPU 与异步化设计。
4. 声纹阈值 `identity_min_score=0.70` 在样例上同人 full-slice cosine 约 0.667–0.766，仍按 `docs/07`/`docs/06` 待真机校准；本报告多轮与打断场景已出现 0.749–0.766 的匹配，但不足以替代 FAR/FRR 校准。
5. 后续：在目标 GPU/真机上用同一脚本（替换设备与预热流程）重测各场景 P50/P95、更新 `docs/06` 第 8 节记录表；针对端点/打断延迟评估 VAD 出队与引擎 `end_silence_ms` 叠加优化。

## 8. 产物与复现

- 脚本：`scripts/e2e_latency_report.py`（`--only` 支持 6 个场景，`artifacts/e2e_latency_report.json` 可按场景增量运行）
- 结果：`artifacts/e2e_latency_report.json`
  - `results.<scenario>.metrics`：`events`（含 timing 字段）、`turns`、`bss_revision`、`speech_started`、`barge_in`、`chunk_compute_ms`、`slowest_chunks`、`pipeline_metrics`；
  - `aggregate`：`turn_endpoint_audio_latency_ms` 1078.1–1484.8、`turn_projected_e2e_ms` 1555.1–13956.3（含冷启动/TSE）、`barge_in_audio_ms=500.0`、`main_rtf_max=3.5543`（含冷加载）。
- 相关测试：`tests/test_funasr_vad.py`（含 `dynamic_silence` 断言）；全量 pytest 结果见 `docs/04` 与 `docs/05` P6。
- 边界声明：CPU 真实权重实测，不代表 GPU/真机时延、准确率或发布门禁验收。
