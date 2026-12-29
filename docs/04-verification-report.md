# 验证报告（Verification Report）

- 日期：2026-12-21（2026-12-24 增补本地模型 CPU smoke 与端到端场景；2026-12-26 增补 LLM 纠错/多声纹；2026-12-28 增补 FunASR `rtf_avg` 开关；**2026-12-29 增补无 Arbiter/Floor、TSE→残差 BSS、可选 TTS/AEC 综合重构验证**）
- 验证对象：`robot_voice_input` v0.1.0（`src/rvi`、`scripts/`、`tests/`、`docs/`）

> 2026-12-29 综合重构增补（按 `docs/15`，取代 `docs/11`～`docs/14`）：删除 `core/arbiter.py`/`core/floor.py` 与 `turn.revision`/`trigger_dialogue`/`floor_reason`/`wake_words` 等；`TurnFinalEvent.revision=1`、`segments` 权威不可变；实现固定流程「声纹确认已知说话人 → 已知且有效 cue 逐个 TSE → 去除有效 TSE 构建残差 → 仅残差 BSS → 所有有效 TSE/BSS 分别 ASR → 仅无任何有效分离候选时 RAW 兜底」及 BSS 归属/去重/已知回填/残差空跳过/`all_branches_failed`/`overlap_join_timeout`/晚到丢弃；新增 `core/overlap.py`、`core/executors.py` 与可选 `src/rvi/tts/`（核心/`config.py`/`local_runtime.py` 不导入 TTS/MeloTTS），`TtsHandle.cancel()` 幂等修复。新增 `tests/test_overlap_pipeline_contract.py`（24 用例）与 `tests/test_tts_package.py`（25 用例）；全量 `pytest` 现为 **204 passed, 4 skipped**（208 收集项），`compileall -q src scripts tests` 通过。脚本重跑：`simulate_demo.py` 8 场景/21 事件通过；`benchmark_stream.py` 5 case 通过（`max_main_rtf_mean=0.0139`、`bss_nonblocking_verified=true`）；`verify_llm_correction.py` 4/4；`verify_multi_voiceprint.py` 5/5；`verify_local_models.py` 8/8（CPU 真实权重，`artifacts/local_models_verification.json` 更新为 2026-12-29）；`e2e_latency_report.py` **6/6 场景通过**（新流程；CPU 4 核真实 MossFormer2 BSS 约 34–113 s，脚本显式覆盖 `overlap_join_timeout_ms=180000`/`tse_target_timeout_ms=120000`/`asr_task_timeout_ms=60000` 并在 `engine_config` 记录，非真机默认；`artifacts/e2e_latency_report.json` 更新为 2026-12-29T09:43:58Z）。**真实 GPU/真机、真实 TSE 残差消除标定、5 源真实 BSS、真实 LLM 服务端、真实 MeloTTS/设备 AEC 回环门禁仍为 pending，未用 CPU/fake/mock 结果替代。** 详见 `docs/15` 7.4、`docs/08`、`docs/05` P10。
> 2026-12-28 增补：FunASR `AutoModel` 的 tqdm 进度条/`rtf_avg` 日志改为由 `EngineConfig.rtf_avg_log_enabled`（默认 `False`）控制，`FsmnVadBackend`/`SenseVoiceAsrBackend` 透传 `disable_pbar=not rtf_avg_log_enabled`，`build_local_backends` 按配置接线，`scripts/run_microphone.py` 新增 `--rtf-avg-log/--no-rtf-avg-log` 与 `RVI_RTF_AVG_LOG`。当时全量 `pytest` 为 138 passed, 4 skipped；真实本地 FSMN-VAD/SenseVoice CPU smoke 实测默认关闭时输出 0 行 `rtf_avg`、开启时打印。
> 2026-12-26 多声纹增补：注册库支持同一说话人多条声纹模板（`VoiceProfile.embeddings`、JSON schema v2 并兼容 v1），引擎 TSE cue 通过 `registry.cue_for(speaker_id, query=track.embedding)` 选择最佳模板；`WesepOnnxRunner` 支持多参考注册、`match_reference` 返回最佳 `(speaker_id, score)`；默认参考余弦阈值调整为可配置的 `tse_min_cue_similarity=0.50`；`scripts/enroll_speaker.py` 支持重复 `--wav` 多模板注册，`run_microphone.py` 按模板逐条加载参考 WAV。新增 `tests/test_voiceprint_store.py`（5 用例）；`scripts/verify_multi_voiceprint.py` 5/5 通过（`artifacts/multi_voiceprint_verification.json`），详见 `docs/10`。**真实多说话人麦克风/GPU 阈值校准与发布门禁仍为 pending。**
> 2026-12-26 LLM 增补：在 ASR 后新增可选服务端 LLM 转写纠错尾模块（OpenAI 兼容 `/chat/completions`，不加载本地 LLM 权重），新增 4 个 prompt profile 与 `llm_*` 配置，支持逐分支纠错、失败回退与指标。新增 `tests/test_llm_correction.py` 27 用例；`scripts/verify_llm_correction.py` 通过本机 loopback mock 完成 4/4 项契约验证（`artifacts/llm_correction_verification.json`），**未调用真实 LLM，真实服务端验收 pending**，详见 `docs/09`。
> 2026-12-24 增补：全部模型权重已下载到项目 `models/`（2.15 GB / 31 文件），模型后端默认离线加载本地权重，并在当前 4 核 CPU 环境完成真实权重 smoke 验证（8/8 通过，`artifacts/local_models_verification.json`，详见 `docs/07`）；同一批本地权重完成端到端说话场景延时验证（首版 6/6，`docs/08`）并修复缺陷 D-08（FunASR 动态静音默认值导致端点延迟叠加）。本文件第 1～8 节保留 2026-12-21 至 2026-12-28 的历史验证记录，其中“未安装 torch/funasr/transformers、未下载任何真实模型权重”的描述已被 2026-12-24 环境更新取代；**真实模型 GPU/真机精度、时延、显存、真机 AEC 与发布门禁仍为 pending**，CPU smoke 与 CPU 端到端实测均不构成发布批准。
- 环境（2026-12-29）：Linux x86_64，Python 3.12.16，4 vCPU，无 GPU；torch 2.16.0+cpu、funasr 1.4.30、transformers 5.27.1、onnxruntime 1.31.1、numpy 2.5.4、soundfile 0.14.0；模型 31 文件/2.15 GB 位于 `models/`（gitignore）。
- 验证结论：
  1. **本环境可验证范围：通过。** 无 Arbiter/Floor/不可变最终事件、TSE→残差 BSS→逐分支 ASR、BSS 归属/去重/回填、能力边界与超时晚到、TTS 解耦/会话/AEC 参考桥、原有单/多说话人、声纹、VAD/端点、回声/打断/半双工、LLM 纠错、持久化与事件契约全部通过自动化测试（**204 passed, 4 skipped**）、仿真 demo（8 场景/21 事件）与 benchmark（仿真 main RTF ≤ 0.0139）；导入隔离与脚本断言同步通过。
  2. **真实模型效果与真机性能：未验证（发布阻断）。** 真实 TSE 残差消除标定、5 源真实 BSS、真实 MeloTTS/播放设备 AEC 回环、GPU/真机精度/时延/显存/8 小时稳定性、真实 LLM 服务端等均为 `docs/06` 第 8 节发布门禁（pending），本报告不以仿真/CPU smoke/mock 结果替代，也不构成发布批准。

## 1. 验证方法

| 层次 | 方法 | 说明 |
|---|---|---|
| 单元测试 | pytest + 注入 fake | 配置/环形缓冲/AEC/仿真 VAD/声纹库/Track/重叠/残差/执行器/指标/事件 JSON |
| 适配器合约测试 | 注入 fake model/processor/session | FSMN-VAD 事件解析、SenseVoice 标签解析与清洗、Nemotron 流式调度、WeSep/MossFormer2 runner 契约、ONNX 声纹契约 |
| 重叠流水线契约测试 | 注入 fake TSE/BSS/ASR/声纹 | 声纹确认、逐个 TSE、残差构建、仅残差 BSS、逐分支 ASR、RAW 兜底、归属/去重/回填、5 源能力边界、超时/晚到丢弃（`tests/test_overlap_pipeline_contract.py` 24 用例） |
| TTS 可选包契约测试 | fake backend/sink/tap | 导入隔离、值对象/配置、EchoReferenceBuffer、TtsSession 状态机/取消/打断/旧 epoch/close、TtsAecBridge、MeloTtsBackend fake factory（`tests/test_tts_package.py` 25 用例） |
| 集成测试 | 仿真后端驱动真实 `VoiceInputEngine` | 单/多说话人、TSE/残差 BSS 路由、失败回退、回声、打断、半双工、长切分、收尾、并发与背压、不可变事件 |
| 系统级 demo | `scripts/simulate_demo.py` | 生成 `artifacts/demo_events.jsonl` 与 `artifacts/demo_summary.json`，脚本内置断言 |
| 基准 | `scripts/benchmark_stream.py` | 5 个场景 × 3 次重复，输出 `artifacts/benchmark.json`；仅代表无 GPU 仿真后端 |
| 覆盖率 | `coverage run --source=src/rvi -m pytest` | 输出 `artifacts/coverage.txt` |
| 本地模型真实权重（CPU） | `scripts/verify_local_models.py` | 8 项 smoke 验证，子进程隔离 + 离线 env，输出 `artifacts/local_models_verification.json` |
| 端到端说话场景（CPU 真实权重） | `scripts/e2e_latency_report.py` | 6 个说话场景实测端到端延时/路由/权威 segments/计算负载，输出 `artifacts/e2e_latency_report.json`；仅 CPU 参考，不代表 GPU/真机 |
| LLM 转写纠错尾模块（mock 契约） | `scripts/verify_llm_correction.py` | 本机 loopback mock OpenAI 兼容服务验证 config → HTTP → 引擎尾部接入 → 失败回退，输出 `artifacts/llm_correction_verification.json`；**不调用真实 LLM** |
| 多声纹注册与 TSE 多参考（契约 + CPU smoke） | `scripts/verify_multi_voiceprint.py` | 存储/注册库/runner/引擎契约（确定性仿真）+ 项目本地真实 CAM++/WeSep ONNX CPU 样本语料 smoke，输出 `artifacts/multi_voiceprint_verification.json`；**不代表 GPU/真机门禁** |
| 真实模型门禁 | 未执行 | 无 GPU/真机；门槛见 `docs/06` 第 8 节 |

明确声明：仿真后端（`LoopbackAec`、`EnergyVadBackend`、`Spectral*`、`Scripted*`）只验证**编排与契约**，其分类/分离/识别分数不代表真实模型精度。`src/rvi/tts/` 中 `MeloTtsBackend` 只通过 fake factory/依赖注入验证，未加载真实 MeloTTS 权重。

## 2. 自动化测试执行记录

命令：`cd /data/robot_voice_input && python3 -m pytest`

| 阶段 | 结果 | 说明 |
|---|---|---|
| 2026-12-21 首次全量 | 4 failed, 91 passed | 详见 `docs/05-process-log.md` P2 与第 6 节缺陷清单 |
| 2026-12-21 修复后 | 95 passed in 1.51s（连续两次一致） | 仿真无随机源；语句覆盖率 95% |
| 2026-12-24 本地模型/真实适配器 | 97 passed, 4 skipped | 新增 `test_local_models.py`、离线路径与 D-07 断言（`docs/05` P5） |
| 2026-12-24 D-08 修复后 | 98 passed, 4 skipped in 10.00s | `FsmnVadBackend` 显式 `dynamic_silence=False`（`docs/05` P6） |
| 2026-12-26 LLM 尾模块 | 125 passed, 4 skipped（129 收集项） | 新增 `test_llm_correction.py` 27 用例（`docs/05` P7） |
| 2026-12-26 多声纹/TSE 多参考 | 137 passed, 4 skipped（141 收集项） | 新增 `test_voiceprint_store.py` 5 用例（`docs/05` P8） |
| 2026-12-28 FunASR rtf_avg 开关 | 138 passed, 4 skipped（142 收集项） | fake `AutoModel` 断言与配置默认断言（`docs/05` P9） |
| **2026-12-29 综合重构** | **204 passed, 4 skipped（208 收集项，8.69s）** | 新增 `test_overlap_pipeline_contract.py` 24 用例、`test_tts_package.py` 25 用例；迁移 engine/llm/config/core/conftest；`compileall -q src scripts tests` 通过（`docs/05` P10） |

测试文件与用例分布（2026-12-29）：

| 文件 | 用例数（含参数化） | 覆盖重点 |
|---|---:|---|
| `tests/test_config_and_audio.py` | 57 | 默认值/派生采样数、跨字段校验（含新重叠/残差/ASR 并发配置、删除 Floor 字段断言）、环形缓冲读写与淘汰、RMS |
| `tests/test_sim_and_signal_backends.py` | 8 | 合成音色/叠加、谱特征分类、仿真 TSE/BSS/Diar/ASR、LoopbackAec、EnergyVad |
| `tests/test_funasr_vad.py` | 6 | FSMN 四类事件、200 ms 分块延迟、flush 部分块/整块、cache 传递、reset/校验、缺依赖错误 |
| `tests/test_real_adapters.py` | 11 | SenseVoice 标签解析/清洗/回退、Nemotron 流式调度/speaker_cache/概率/flush、WeSep/MossFormer2/ONNX 契约、缺依赖错误 |
| `tests/test_core_components.py` | 11 | Metrics 线程安全、Registry 质量门控/双阈值/加权/多模板识别与 cue/JSON v2 与 v1 兼容/0600 原子持久化、Track、事件 JSON（无 Arbiter/Floor 导出断言） |
| `tests/test_engine_integration.py` | 24 | 新流程路由/不可变 `turn.final`、TSE registry/track cue、多模板最佳 cue、TSE 关闭/失败回退、未知重叠残差 BSS、回声/残余回声、打断、无参考半双工+尾门控、长切分、收尾/flush 异常、BSS 队列满/失败、空转写/ASR 异常/过短丢弃、生命周期与输入校验 |
| `tests/test_local_models.py` | 10 | 本地模型路径/环境覆盖/fail-closed、缺依赖错误、FunASR `disable_pbar`/`rtf_avg_log_enabled` 接线、WeSep 多参考匹配与后端转发、CAM++ fbank 特征、模型下载脚本校验 |
| `tests/test_llm_correction.py` | 27（含参数化） | prompt 加载/防注入、`llm_*` 配置校验、OpenAI 兼容客户端请求/解析/错误路径、loopback HTTP + 引擎 roundtrip、recent context、逐分支纠错、失败/空输出回退、启用配置缺 corrector 报错 |
| `tests/test_voiceprint_store.py` | 5 | 参考音频编号命名/碰撞规避/legacy 回退/0600 权限/重采样、`enroll_speaker.py` 重复 `--wav` 多模板持久化与失败回滚 |
| `tests/test_overlap_pipeline_contract.py` | 24 | 核心导入隔离、ResidualBuilder、`call_with_timeout`、AsrExecutor、SeparationScheduler、5 未知默认 2 源 degraded/coverage 0.4、fake 5 源 coverage 1.0、5 已知 TSE 残差空跳过 BSS、BSS 已知泄漏去重、TSE 超时+BSS 回填+晚到丢弃、`overlap_join_timeout` discard/late drop |
| `tests/test_tts_package.py` | 25 | TTS 包导入 melo 隔离、值对象/配置、EchoReferenceBuffer、TtsSession 状态机/取消/打断/旧 epoch/close、TtsAecBridge/PlaybackAecSnapshot、MeloTtsBackend fake factory、create_tts_backend/session、`TtsHandle.cancel()` 幂等 |
| **合计** | **208（204 passed, 4 skipped）** | |

覆盖率摘要（2026-12-29 重跑，详见 `artifacts/coverage.txt`）：

| 模块 | 覆盖率 | 说明 |
|---|---:|---|
| `config.py` / `metrics.py` / `tracks.py` / `vad.py` / `backends/base.py` / `__init__.py` / `tts/__init__.py` / `tts/aec_bridge.py` | 100% | 核心配置/规则/导出 |
| `types.py` / `sim.py` / `tts/types.py` | 97–99% | 事件序列化、ASR 清洗、仿真后端、TTS 值对象 |
| `executors.py` / `registry.py` / `tts/config.py` / `tts/audio.py` / `llm_corrector.py` / `aec.py` | 92–95% | 执行器/注册库/配置/纠错/校验分支 |
| `overlap.py` / `audio.py` / `funasr_vad.py` / `sensevoice.py` | 91–92% | 重叠/残差构建、缓冲、VAD/ASR 适配器 |
| `tts/reference.py` / `voiceprint_store.py` / `voiceprint_features.py` / `nemotron_diarization.py` / `wesep_tse.py` | 85–88% | 参考缓冲、存储、特征、真实模型懒加载分支 |
| `tts/session.py` / `mossformer2_bss.py` / `local_runtime.py` / `engine.py` | 78–80% | 未覆盖行集中在防御性异常/较少触发的取消/清理/真实本地加载分支 |
| `tts/melotts_backend.py` / `mossformer2_runner.py` | 66% / 32% | 真实 MeloTTS/本地 checkpoint 加载只在真实模型 smoke 中覆盖，不纳入本环境覆盖率 |
| `backends/_mossformer2/*` | 0% | vendored ClearerVoice-Studio 网络（Apache-2.0），仅在真实 BSS smoke 中执行 |
| **TOTAL** | **76%** | 含 vendored 网络与真实模型懒加载路径；核心编排模块 78–100% |

## 3. Demo 场景验证（`scripts/simulate_demo.py`）

运行命令：`python3 scripts/simulate_demo.py` → 8 个场景全部通过内置断言，输出 **21 条事件**到 `artifacts/demo_events.jsonl`，汇总到 `artifacts/demo_summary.json`（无 `turn.revision`，每 utterance 单个不可变 `turn.final`）。

| 场景 | 事件数 / 类型 | 关键验证点 |
|---|---|---|
| `single_speaker_turns` | 8（`speech.started`×4、`turn.final`×4） | 注册 alice 与未注册 bob 四轮语音输入：每轮不可变 `turn.final`，无 Floor 判定字段 |
| `overlap_tse_registry` | 2（`speech.started`×1、`turn.final`×1） | 已知注册目标重叠：声纹 cue → 逐个 TSE 提取 alice → 残差 BSS 分离未知说话人 → 分路 ASR；`overlap_segments_emitted=2`、`coverage_ratio=1.0` |
| `unknown_overlap_residual_bss` | 2（`speech.started`×1、`turn.final`×1） | 未知重叠无 cue：未知说话人不进 TSE（`tse_targets_requested=0`），残差（=clean）BSS 分离两路后一次收敛输出 `turn.final`（2 段、`bss_routes=2`、`coverage_ratio=1.0`） |
| `tse_failure_fallback_bss` | 2（`speech.started`×1、`turn.final`×1） | TSE 抛异常：`tse_target_failures=1`、失败目标不参与残差消除，残差 BSS 恢复已知 alice（`bss_recovered_known=1`）并输出 degraded `turn.final`（2 段、`coverage_ratio=1.0`） |
| `tts_echo_only` | 0 | 回环参考 + 纯回声被 AEC 消除，无语音事件、无转写 |
| `tts_near_end_barge_in` | 3（`speech.started`、`barge_in.candidate`、`turn.final`） | TTS 播放中近端语音：`barge_in.candidate`（advisory）→ 正常端点/ASR；是否打断由业务决定 |
| `no_reference_half_duplex_tail` | 2（`speech.started`、`turn.final`） | 无参考半双工：TTS 期全帧抑制 + 停止后 200 ms 回声尾部门控（`echo_suppressed_frames=110`），无打断候选，最终识别“小伴我在” |
| `short_noise_discarded` | 2（`speech.started`、`utterance.discarded`） | 短于 `min_speech_ms(200 ms)` 的语音 → `reason=too_short`，无 `turn.final` |

## 4. 仿真性能基准（`scripts/benchmark_stream.py`）

运行命令：`python3 scripts/benchmark_stream.py` → `artifacts/benchmark.json`（时间戳 2026-12-29T09:20:38Z）。同一场景重复 3 次；`main_rtf` 为逐 chunk `process_chunk` 外部计时之和 / 音频时长；`total_rtf` 额外包含 `wait_async + close`。

| 场景 | 音频 | chunks | main_rtf_mean | total_rtf_mean | wait_async_mean | chunk P50（均值） | chunk P95（均值） | chunk max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_speaker_10s` | 10.0 s | 500 | 0.0088 | 0.0089 | 0.0003 s | 0.11 ms | 0.37 ms | 9.02 ms |
| `overlap_tse_5s` | 5.0 s | 250 | 0.0072 | 0.0205 | 0.066 s | 0.10 ms | 0.41 ms | 2.52 ms |
| `unknown_overlap_bss_async_2p5s`（BSS 固定延迟 0.2 s） | 2.5 s | 125 | 0.0065 | 0.0968 | 0.226 s | 0.09 ms | 0.39 ms | 2.48 ms |
| `tts_echo_only_10s` | 10.0 s | 500 | 0.0072 | 0.0072 | 0.0002 s | 0.13 ms | 0.33 ms | 1.00 ms |
| `near_end_barge_in_3s` | 3.0 s | 150 | 0.0139 | 0.0151 | 0.0036 s | 0.13 ms | 0.39 ms | 44.28 ms |

汇总（`artifacts/benchmark.json.summary`）：

- `max_main_rtf_mean = 0.0139`，满足目标 RTF < 1.0 且满足优选目标 < 0.5；单 chunk 预算 20 ms，P95 约 0.3–0.4 ms（少数首次加载/GC/事件尖峰最大约 44 ms，属单次尖峰）。
- `bss_nonblocking_verified = true`：在 BSS 人为延迟 0.2 s 的场景中，主链路 main_rtf 仅 0.0065、`wait_async` 平均 0.226 s、total_rtf 0.097，证明慢 BSS 不阻塞主链路。
- `all_event_contracts_passed = true`；事件计数（含 `overlap_tse_5s` 2 个 `turn.final`、`unknown_overlap_bss_async_2p5s` 1 个 `turn.final`、`bss_routes=2`）符合新流程契约。
- 以上均为**无 GPU 仿真后端**结果，不得外推为真实模型 RTF；真实模型门禁见 `docs/06` 第 8 节。

## 5. 需求追踪矩阵

状态图例：
- **已验证（仿真/合约）**：本环境自动化测试 + demo/benchmark 覆盖；
- **部分验证（基础）**：本环境完成基础能力，生产加固待接入；
- **待门禁（GPU/真机）**：不得以本环境结果替代。

### 5.1 功能需求 FR-01～FR-17

| 需求 | 实现位置 | 验证证据 | 本环境状态 | 真实环境待验证 |
|---|---|---|---|---|
| FR-01 音频与时间轴 | `config.py`、`audio.py`、`engine.py` | `test_default_config_derived_values`、`test_config_rejects_invalid`、`test_ring_buffer_*`、`test_engine_input_validation_and_lifecycle` | 已验证（仿真/合约） | 音频驱动时钟对齐 |
| FR-02 AEC 与回声门控 | `backends/aec.py`、`engine.py`、`tts/aec_bridge.py` | `test_loopback_aec_paths`、`test_tts_echo_only_with_reference_produces_no_transcript`、`test_tts_echo_risk_suppresses_residual_speech_frames`、`test_no_reference_half_duplex_and_echo_tail_gate`、`test_tts_package.py` 快照/尾门控、demo `tts_echo_only`/`no_reference_half_duplex_tail` | 已验证（仿真/合约） | 真机 AEC ERLE/双讲/时钟对齐、真实 MeloTTS 播放设备回调 |
| FR-03 VAD 与端点 | `backends/vad.py`、`backends/funasr_vad.py`、`engine.py` | `test_energy_vad_behavior`、`test_fsmn_vad_*`（6）、`test_long_utterance_forced_split_no_pre_roll_duplication`、`test_short_utterance_discarded_too_short`、demo 短噪声丢弃 | 已验证（仿真/合约） | 真实 FSMN 端点精度/延迟 |
| FR-04 Diarization 与 Track | `backends/nemotron_diarization.py`、`core/tracks.py`、`engine.py` | `test_nemotron_*`（4）、`test_speaker_track_and_manager`、单/重叠集成场景 | 已验证（仿真/合约） | 真实 diar DER/槽位稳定性/流式滞后 |
| FR-05 声纹注册与识别 | `core/registry.py`、`voiceprint_store.py`、`backends/voiceprint_onnx.py`、`engine.py`、`scripts/enroll_speaker.py` | `test_registry_*`、`test_onnx_voiceprint_adapter_contract`、`test_voiceprint_store.py`（5）、`verify_multi_voiceprint.py` 5/5 | 已验证（仿真/合约 + CPU smoke） | 真实多说话人声纹 FAR/FRR/EER、`identity_min_score` 真机校准 |
| FR-06 重叠检测与路由 | `engine.py`、`core/overlap.py` | `test_overlap_pipeline_contract.py`（声纹确认/逐个 TSE/残差/仅残差 BSS/RAW 兜底/去重/能力边界/超时）、`test_engine_integration.py` 重叠用例、demo `overlap_tse_registry`/`unknown_overlap_residual_bss`、e2e `overlap_*` 2 场景 | 已验证（仿真/合约 + CPU 真实权重 smoke） | 真实 diar 重叠阈值调参、真实 TSE 残差标定 |
| FR-07 在线 TSE | `backends/wesep_tse.py`、`core/engine.py`、`core/executors.py`、`local_runtime.py` | `test_wesep_adapter_contract`、`test_wesep_runner_multi_voiceprint_reference_matching`、`test_wesep_backend_multi_reference_forwarding`、`test_overlap_pipeline_contract.py`（逐个 TSE/超时/失败隔离）、`verify_multi_voiceprint.py` 5/5、e2e `overlap_enrolled_tse` TSE 2/2 | 已验证（合约/仿真 + CPU smoke） | WeSep 研究预览导出、真实多参考 SDR/WER/RTF、`tse_min_cue_similarity` 真机校准 |
| FR-08 残差构建与 BSS | `core/overlap.py`、`backends/mossformer2_bss.py`、`engine.py` | `test_overlap_pipeline_contract.py`（ResidualBuilder/残差空跳过 BSS/BSS 泄漏去重/回填/5 源边界）、`test_engine_integration.py` 残差 BSS 用例、demo `tse_failure_fallback_bss`、benchmark 慢 BSS 非阻塞、e2e 残差输入/归属泄漏实测 | 已验证（仿真/合约 + CPU 真实权重 smoke） | 真实 TSE 波形残差消除质量/增益标定、5 源真实 BSS、分块一致性、延迟 |
| FR-09 ASR | `backends/sensevoice.py`、`core/executors.py`、`engine.py` | `test_parse_sensevoice_raw_tags`、`test_sensevoice_adapter_with_fake_model`、`test_sensevoice_fallback_postprocess_without_funasr`、`test_sensevoice_missing_dependency_is_unavailable`、`test_empty_transcript_discarded`、`test_asr_error_discarded_and_counted`、`AsrExecutor` 并发/超时/取消用例 | 已验证（合约/仿真） | SenseVoice CER/WER、GPU 时延、FunASR 并发实例方案 |
| FR-10 不可变最终事件与收敛 | `types.py`、`core/engine.py`、`core/overlap.py` | `test_overlap_pipeline_contract.py`（join 超时 discard/late drop）、`test_engine_integration.py`（无 revision、不可变 segments、all_branches_failed）、`test_core_components.py` 事件 JSON、demo 全场景单 `turn.final` | 已验证（仿真/合约） | 与上层业务联调 |
| FR-11 去除 Floor 能力 | `engine.py`、`config.py`、`__init__.py` | `test_config_and_audio.py`/`test_core_components.py` 无 Floor 字段/导出断言；`test_engine_integration.py` 多轮/换人均正常输出 `turn.final`；demo `single_speaker_turns` 无 wake/floor 字段 | 已验证（仿真/合约） | 业务侧唤醒/对话策略联调 |
| FR-12 打断 | `engine.py`、`tts/session.py`、`tts/aec_bridge.py` | `test_tts_near_end_barge_in_with_reference`、`test_tts_package.py` 打断/取消/旧 epoch、demo `tts_near_end_barge_in`、无参考场景确认不产生候选 | 已验证（仿真/合约） | 真机误打断率/打断延迟、真实 TTS 设备打断 |
| FR-13 降级/背压/异常 | `engine.py`、`core/executors.py`、`backends/*` | `test_overlap_pipeline_contract.py`（超时/晚到/队列）、`test_tse_failure_*`、`test_bss_queue_full_*`、`test_bss_failure_*`、`test_diarization_flush_error_*`、`test_engine_input_validation_and_lifecycle` | 已验证（仿真/合约） | 真机长时间稳定性与内存 |
| FR-14 可观测性 | `core/metrics.py`、`types.py`、`tts/session.py` | `test_metrics_required_fields_snapshot_and_reset`、`test_metrics_thread_safety`、`test_event_dict_serialization`、demo JSONL、benchmark/e2e 新指标（TSE/残差/BSS/ASR/覆盖/晚到） | 已验证（仿真/合约） | 接入实际监控系统 |
| FR-15 隐私 | `core/registry.py`、`voiceprint_store.py` | `test_registry_save_load_atomic_and_validation`（0600/原子替换/校验）、`test_voiceprint_store.py` 0600、`test_registry_weighted_merge_and_quality_gates` | 部分验证（基础） | 加密存储/KMS、访问审计与合规 |
| FR-16 仿真/回放 | `backends/sim.py`、`scripts/simulate_demo.py`、`scripts/benchmark_stream.py` | `test_sim_and_signal_backends.py`（8）、demo 8 场景、benchmark 5 场景 | 已验证（仿真） | 与真实后端交叉比对 |
| FR-17 可选 TTS 包与 AEC 参考桥 | `src/rvi/tts/*`、`scripts/run_microphone.py`（仅 LLM/核心参数） | `test_tts_package.py` 25 用例（导入隔离/会话/参考/桥/后端工厂/取消幂等）、`test_overlap_pipeline_contract.py` 核心不导入 TTS 断言 | 已验证（fake/合约） | 真实 MeloTTS 权重/许可证/流式能力、真实播放设备回调与 AEC 回环 |

### 5.2 非功能需求 NFR-01～NFR-07

| 需求 | 验证证据 | 本环境状态 | 说明 / 待验证 |
|---|---|---|---|
| NFR-01 实时性（仿真） | benchmark：`max_main_rtf_mean=0.0139 < 0.5`，单 chunk P95 ≈ 0.3–0.4 ms；慢 BSS 场景主链路 0.0065 | 已验证（仿真） | 真实模型 RTF/排队延迟为 GPU 门禁；CPU e2e 见 `docs/08` |
| NFR-02 有界内存 | 环形缓冲 30 s、diar 历史 60 s 裁剪、分支/结果队列有上限、参考缓冲有界；`test_ring_buffer_*`、`test_overlap_pipeline_contract.py` 队列、`test_tts_package.py` 参考缓冲 | 已验证（结构/单测） | 8 小时老化测试待真机 |
| NFR-03 确定性 | 多次运行 `pytest` 结果一致（204 passed, 4 skipped）；仿真无随机源；demo 输出固定 | 已验证（仿真） | — |
| NFR-04 可替换 | Protocol 注入 + fake 适配器合约测试 + 无依赖懒加载错误；TTS 可选包导入隔离 | 已验证（合约） | 真实模型接口稳定性 |
| NFR-05 真实模型门禁 | `docs/06` 第 8 节门禁表（全部 pending） | **未验证（发布阻断）** | 必须在目标 GPU/真机完成并留档 |
| NFR-06 测试覆盖 | 204 passed；语句覆盖率 76%（含 vendored 网络/真实加载路径，核心编排 78–100%，`artifacts/coverage.txt`）；本追踪矩阵 | 已验证 | 真实模型权重加载分支不纳入本环境覆盖 |
| NFR-07 过程留档 | `docs/01`～`15`、`artifacts/*`、`docs/05-process-log.md`、本报告 | 已验证 | 最终交付打包 |

### 5.3 LLM 转写纠错尾模块（FR-17 相关，2026-12-29 迁移）

| 能力 | 实现位置 | 验证证据 | 本环境状态 | 真实环境待验证 |
|---|---|---|---|---|
| ASR 后纠错尾模块 | `backends/llm_corrector.py`、`core/engine.py` | `test_engine_corrects_before_floor_and_passes_context_metadata`（已迁移为不可变 `turn.final`）、`test_configured_corrector_roundtrip_and_engine_integration`、`verify_llm_correction.py` engine_integration | 已验证（mock/合约） | 真实 LLM 服务端纠错收益/误改率 |
| 服务端配置与鉴权 | `config.py`、`scripts/run_microphone.py` | `test_llm_config_*`、`test_openai_corrector_builds_request_and_parses_response`、`verify_llm_correction.py` config_and_http | 已验证（模拟配置/loopback HTTP） | 目标网关配置、密钥管理、并发与限流 |
| Prompt profile 与防注入 | `prompts/*` | `test_prompt_*`、`test_build_user_message_*`、`verify_llm_correction.py` prompts | 已验证（合约） | 领域 prompt 调优与过度纠错评估 |
| 主路/BSS/TSE 分支一致性与降级 | `core/engine.py` | `test_engine_corrects_bss_segments_with_prior_context`（迁移为逐分支 segments）、`test_engine_falls_back_to_raw_text_on_correction_failure_or_empty`、`verify_llm_correction.py` failure_fallback | 已验证（仿真/mock） | 真实服务超时/失败注入与端到端时延预算 |
| 尾模块指标 | `core/metrics.py`、`core/engine.py` | `test_configured_corrector_roundtrip_and_engine_integration`、`verify_llm_correction.py` | 已验证（合约） | 监控告警接入 |

边界：上述“已验证（mock/合约）”仅证明配置、HTTP 协议与引擎接入行为，**不证明真实 LLM 纠错准确率、真实服务端 P95 时延或生产可用性**；真实 LLM 服务端门禁见 `docs/06` 第 8 节（pending）。

### 5.4 多声纹注册与 TSE 多参考匹配（2026-12-29 迁移）

| 能力 | 实现位置 | 验证证据 | 本环境状态 | 真实环境待验证 |
|---|---|---|---|---|
| 同说话人多模板注册/识别/cue | `types.py`、`core/registry.py`、`core/engine.py` | `test_registry_multi_template_identify_cue_and_v1_compat`、`test_tse_selects_best_template_from_multi_voiceprint_speaker`、`verify_multi_voiceprint.py` registry/engine/real_local_cpu | 已验证（仿真/合约 + CPU smoke） | 真机多声纹识别率与阈值 |
| 注册库 v2 持久化与 v1 兼容 | `core/registry.py` | `test_registry_save_load_atomic_and_validation`、`test_registry_multi_template_identify_cue_and_v1_compat`、`verify_multi_voiceprint.py` registry_contract | 已验证（合约） | 大数据量/加密存储 |
| 多参考音频存储与 legacy 兼容 | `voiceprint_store.py`、`scripts/enroll_speaker.py`、`scripts/run_microphone.py` | `tests/test_voiceprint_store.py`（5）、`verify_multi_voiceprint.py` store_contract | 已验证（合约 + 真实 CLI smoke） | 参考库规模上限与清理策略 |
| TSE 多参考注册与最佳匹配 | `backends/wesep_tse.py`、`config.py`、`local_runtime.py` | `test_wesep_runner_multi_voiceprint_reference_matching`、`test_wesep_backend_multi_reference_forwarding`、`verify_multi_voiceprint.py` tse_runner_contract/real_local_cpu | 已验证（合约 + CPU smoke） | 真机多参考 TSE SDR/WER/延迟 |

边界：`verify_multi_voiceprint.py` 的真实模型检查仅使用项目自带 `speaker1_a/b`、`speaker2_a` 样本在 CPU 上做 smoke（同人 cosine=0.667、异人 0.067、多参考 TSE SI-SDR +15.61 dB），**不代表真实多说话人麦克风场景、GPU 精度/时延或发布门禁**；`identity_min_score=0.70` 与 `tse_min_cue_similarity=0.50` 需在目标设备真实音频上校准。

### 5.5 端到端场景延时与真实权重 smoke（2026-12-29 重跑）

| 能力/场景 | 证据 | 结果 | 状态/边界 |
|---|---|---|---|
| 本地真实权重 smoke | `scripts/verify_local_models.py`、`artifacts/local_models_verification.json`（2026-12-29） | **8/8 通过**（VAD/ASR/声纹/AEC/TSE/Diar/BSS/全本地引擎；引擎输出 `revision=1` 新事件） | CPU smoke，不代表 GPU/真机门禁 |
| 6 场景端到端（新流程） | `scripts/e2e_latency_report.py`、`artifacts/e2e_latency_report.json`（2026-12-29T09:43:58Z） | **6/6 通过**：single_short 1385+2300=3685 ms；multi_turn 第 2 轮 1078+457=1535 ms；overlap_enrolled_tse `overlap_tse_residual_bss` 2 段/2 轮（`bss_known_leakage=2`、coverage=1.0）；overlap_unknown_bss_async `overlap_residual_bss` 2 段（coverage=1.0）；tts_echo_barge_in 打断 500 ms；silence_short_noise 0 误触发 | CPU 实测，收敛超时显式覆盖 180/120/60 s（非真机默认）；GPU/真机门禁 pending，详见 `docs/08` |

## 6. 缺陷与修复记录（摘要）

| 编号 | 发现阶段 | 现象 | 根因 | 处理 | 复验 |
|---|---|---|---|---|---|
| D-01 | 冒烟 | `place_voice` 长度/广播错误 | 采样点数误当 duration_ms 传入 `synth_voice` | 换算 `duration_ms` 并做采样数兜底对齐 | 冒烟与单测通过 |
| D-02 | 冒烟 | 所有 utterance `missing_audio` | `ring_samples` 误用毫秒换算，容量仅 30 ms | 改为 `ring_seconds * sample_rate` | 单测与集成通过 |
| D-03 | 冒烟 | `echo_suppressed_frames` 恒为 0 | EnergyVad 在 echo_risk 时直接返回 `is_speech=False`，上层无法计数 | VAD 上报原始判定（probability=0、不更新噪声底），引擎统一屏蔽计数 | 回声测试通过；文档同步 |
| D-04 | 首次 pytest | FSMN VAD 测试断言调用次数错误（1 次/2 次） | 40 帧=2 chunk；flush 在整除时额外 1 次 final 调用 | 修正测试期望并补充 cache/`is_final` 断言（实现正确） | 6 用例通过 |
| D-05 | 首次 pytest | SenseVoice 重复语言/情感标签进入 `events` | 解析分支仅首个标签匹配，后续落入通用事件分支 | 重复语言/情感标签统一忽略 | 解析测试通过 |
| D-06 | 首次 pytest | ScriptedAsr 声纹匹配条目被泛化条目压过 | 仅按时间重叠排序 | 优先级改为“声纹匹配 > 泛化”，再按重叠降序；修正测试切片 | 契约与集成通过 |
| D-07 | 本地模型验证 | `LoopbackAec` 完美抵消时 `erle_db=0.0` | 残差能量≈0 分支直接返回 0 | 残差≈0 且输入有效时返回 ERLE 上限（40 dB） | 单测与本地验证 AEC 通过 |
| D-08 | 端到端场景验证（CPU 真实权重） | 真实 FSMN-VAD 端点音频延迟约 2.59 s（远超 1.5 s 门禁） | FunASR 1.4.30 `inference()` 默认 `dynamic_silence=True` 叠加引擎 `end_silence_ms=500` | `FsmnVadBackend._run_model` 显式传 `dynamic_silence=False`，保留模型固定 `max_end_silence_time=800 ms`；fake 测试断言该参数 | 同场景端点音频延迟降至 1385 ms；pytest 通过；e2e 6/6 |
| D-09 | 多声纹需求分析 | 同一说话人重复注册仅加权合并成单一质心；TSE 参考仅单文件且默认余弦阈值 0.95 高于实测同人跨音频 0.667，跨音频注册 cue 会被拒绝 | 设计仅按“多说话人”而非“多模板/多参考”实现；TSE 默认阈值未按实测校准 | 注册库保存多模板并选最佳模板 cue；TSE 参考库多参考匹配；阈值改为可配置 `tse_min_cue_similarity=0.50`；CLI 支持重复 `--wav` | pytest 通过；`verify_multi_voiceprint.py` 5/5（跨音频 match 0.667、TSE +15.61 dB） |
| D-10 | 综合重构端到端重跑（CPU 真实权重） | 新流程重叠场景在 `EngineConfig` 默认 `overlap_join_timeout_ms=30000` 下必超时（真实 MossFormer2 BSS 对 6.2 s 音频约 50 s） | CPU 4 核实跑收敛时间远超默认 30 s 超时；属 CPU 硬件边界而非路由错误 | `scripts/e2e_latency_report.py` 显式使用 CPU 收敛超时覆盖（180000/120000/60000 ms）并在 `engine_config` 如实记录；默认配置不改；真实硬件标定仍 pending | 6/6 通过（`overlap_tse_residual_bss` / `overlap_residual_bss` 单事件多段、coverage 1.0）；`docs/08`、`docs/15` 记录 |
| D-11 | TTS 包单元测试 | 连续调用 `TtsHandle.cancel()` 会重复触发取消回调/状态变化 | `cancel()` 未对已取消/已完成状态短路 | `if self._done.is_set() or self._cancelled: return` 保证幂等；补测试断言 | `tests/test_tts_package.py` 25 通过 |

完整首轮失败清单与处理见 `docs/05-process-log.md` P1/P2；综合重构过程见 P10。

## 7. 残余风险与限制

1. **真实模型与真机门禁**：真实模型已在 CPU 完成 smoke 与端到端场景实测，但 GPU/真机精度、时延、显存、真机 AEC、8 小时稳定性仍未验证，必须按 `docs/06` 第 8 节门禁验收。
2. **真实 TSE 残差消除未标定**：默认 `residual_gain_mode="unit"`、`tse_residual_min_score=0.5`、`residual_min_rms=1e-3`、`residual_min_ms=100` 尚未用真实模型数据做欠消除/过消除标定；e2e 已观测到 `bss_known_leakage=2`（残差残留已知能量），需真实数据调参并评估残差 BSS 质量。
3. **5 源 BSS 能力边界**：当前本地 `MossFormer2LocalRunner` 默认 `num_spks=2`，5 个未知说话人真实覆盖需升级 ≥5 源模型/runner 并声明能力；fake 5 源契约测试已验证编排，不替代真实 5 源模型。
4. **WeSep Online BSRNN 研究预览**：上游无稳定生产推理接口，本项目以 runner 契约隔离；真实多参考 SDR/WER/RTF 与 `tse_min_cue_similarity` 真机校准 pending。
5. **ASR 并发与线程安全**：分支 ASR 经 `AsrExecutor` 管理，默认 `asr_max_concurrency=1`（FunASR 非线程安全）；真实 FunASR 模型上线前需独立实例池/互斥锁/独立进程方案并压测（`docs/06` 7.1）。
6. **单麦物理上限**：未知多人持续重叠时依赖残差 BSS，当前本地最多 2 源；未覆盖者显式 `uncovered_speakers`/`degraded`，不得伪造完整覆盖。
7. **声纹与隐私**：注册库多模板 JSON v2（兼容 v1），TSE 多参考；`identity_min_score=0.70` 与 `tse_min_cue_similarity=0.50` 仍需真机校准；文件 0600 已验证，生产加密/KMS、参考库规模上限/清理策略、访问审计与删除合规待接入。
8. **真实 AEC 与 TTS**：依赖宿主回环参考对齐；无参考时半双工会屏蔽打断。`src/rvi/tts/` 仅以 fake backend/sink/tap 验证契约，`MeloTtsBackend` 未加载真实 MeloTTS 权重（许可证/模型路径/原生流式/真实采样率/真实播放设备回调与参考延迟均 pending）。
9. **LLM 纠错未接真实服务端**：仅 loopback mock 验证配置/HTTP/引擎契约；真实服务端 P95 时延、并发能力、超时率、纠错收益/过度纠错率及文本出站合规未验证（`docs/09`、`docs/06` 第 8/11 节）。
10. **仿真性能不代表真机**：benchmark 的 RTF/延迟仅说明编排开销低；CPU e2e 暴露的端点/打断/重叠收敛延迟瓶颈不构成真机结论。

## 8. 验证结论与发布建议

- **本环境（无 GPU 仿真/合约）验证通过**：不可变 `turn.final`/`segments`、无 Arbiter/Floor/revision、TSE→残差 BSS→逐分支 ASR、BSS 归属/去重/回填、超时晚到/能力边界、TTS 可选包解耦/会话/AEC 桥、原有回声/打断/LLM 纠错/持久化/可观测性均有自动化测试与 demo/benchmark 证据（**204 passed, 4 skipped**）。
- **CPU 本地真实权重验证**：smoke 8/8 通过（`docs/07`，2026-12-29 更新）；端到端 6/6 场景通过（`docs/08`，新流程，`overlap_tse_residual_bss`/`overlap_residual_bss` 单事件权威 segments，CPU 收敛超时覆盖 180/120/60 s 已如实记录）；暴露的 CPU 延迟瓶颈（端点 1078–1485 ms/热 1535 ms、重叠收敛 34–113 s、打断 500 ms）与 `bss_known_leakage` 残差泄漏信号均不视为通过 GPU/真机门禁。
- **LLM 转写纠错尾模块**：代码/prompt/配置/引擎接入契约与失败回退已通过自动化测试与 loopback mock 验证（4/4，`artifacts/llm_correction_verification.json`）；**未调用真实 LLM，不代表真实纠错质量或时延**，真实服务端验收 pending。
- **多声纹注册与 TSE 多参考匹配**：`verify_multi_voiceprint.py` 5/5 通过（契约 + 本地真实 CAM++/WeSep ONNX CPU smoke）；真实多说话人麦克风/GPU 阈值校准 pending。
- **不建议直接发布**：在完成 `docs/06` 第 8 节 GPU/真机门禁（真实模型精度/时延/显存、真机 AEC、真实 TSE 残差标定、5 源真实 BSS、声纹阈值、ASR 并发方案、8 小时稳定性）、真实 MeloTTS 设备回环及真实 LLM 服务端验收并留存实测记录前，NFR-05 与相关真实门禁保持阻断。
- 下一步：在目标 GPU 与真机环境按 `docs/06` 第 11 节清单逐项验收，将实测数据回填本报告第 4/5 节对应行；用 `scripts/e2e_latency_report.py` 在目标设备重测 P50/P95 并恢复真机超时配置。

## 9. 交付物索引

- 需求与设计：`docs/01-requirements-and-design.md`
- 可行性验证：`docs/02-feasibility-validation.md`
- TODO 清单：`docs/03-todo-checklist.md`
- 验证报告：`docs/04-verification-report.md`（本文件）
- 过程留档：`docs/05-process-log.md`
- 真实模型集成与部署：`docs/06-model-integration-and-deployment.md`
- 本地模型下载与 CPU 真实推理验证：`docs/07-local-models-and-verification.md`
- 端到端场景延时与效果（CPU 真实权重）：`docs/08-e2e-latency-and-scenarios.md`
- LLM 转写纠错尾模块与 mock 契约验证：`docs/09-llm-transcript-correction.md`
- 多声纹注册与 TSE 多参考匹配：`docs/10-multi-voiceprint-enrollment-and-tse.md`
- 历史设计稿（已被 `docs/15` 整合取代）：`docs/11`～`docs/14`
- 综合设计（已落地实现）：`docs/15-consolidated-voice-input-overlap-tts-aec-design.md`
- 环境探测：`artifacts/env_probe.json`
- 覆盖率：`artifacts/coverage.txt`
- Demo 事件与汇总：`artifacts/demo_events.jsonl`、`artifacts/demo_summary.json`
- 基准：`artifacts/benchmark.json`
- 本地模型验证：`artifacts/local_models_verification.json`
- 端到端场景延时验证：`artifacts/e2e_latency_report.json`
- LLM 转写纠错 mock 契约验证：`artifacts/llm_correction_verification.json`
- 多声纹与 TSE 多参考验证：`artifacts/multi_voiceprint_verification.json`
- 脚本：`scripts/probe_env.py`、`scripts/simulate_demo.py`、`scripts/benchmark_stream.py`、`scripts/download_models.py`、`scripts/verify_local_models.py`、`scripts/e2e_latency_report.py`、`scripts/verify_llm_correction.py`、`scripts/verify_multi_voiceprint.py`、`scripts/run_microphone.py`、`scripts/enroll_speaker.py`
- 源码与测试：`src/rvi/`（含可选 `src/rvi/tts/`）、`tests/`
