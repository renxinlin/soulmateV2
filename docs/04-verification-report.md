# 验证报告（Verification Report）

- 日期：2026-12-21（2026-12-24 增补本地模型 CPU smoke 验证与端到端说话场景延时验证；2026-12-26 增补 LLM 转写纠错尾模块 mock 契约验证、多声纹注册与 TSE 多参考匹配验证；2026-12-28 增补 FunASR `rtf_avg` 日志配置开关验证）
- 验证对象：`robot_voice_input` v0.1.0（`src/rvi`、`scripts/`、`tests/`、`docs/`）

> 2026-12-28 增补：FunASR `AutoModel` 的 tqdm 进度条/`rtf_avg` 日志改为由 `EngineConfig.rtf_avg_log_enabled`（默认 `False`）控制，`FsmnVadBackend`/`SenseVoiceAsrBackend` 透传 `disable_pbar=not rtf_avg_log_enabled`，`build_local_backends` 按配置接线，`scripts/run_microphone.py` 新增 `--rtf-avg-log/--no-rtf-avg-log` 与 `RVI_RTF_AVG_LOG`。新增 fake `AutoModel` 断言与配置默认断言，全量 `pytest` 现为 **138 passed, 4 skipped**（共 142 收集项）；真实本地 FSMN-VAD/SenseVoice CPU smoke 实测默认关闭时输出 0 行 `rtf_avg`、开启时打印 `rtf_avg`。
> 2026-12-26 多声纹增补：注册库支持同一说话人多条声纹模板（`VoiceProfile.embeddings`、JSON schema v2 并兼容 v1），引擎 TSE cue 通过 `registry.cue_for(speaker_id, query=track.embedding)` 选择最佳模板；`WesepOnnxRunner` 支持多参考注册、`match_reference` 返回最佳 `(speaker_id, score)`；默认参考余弦阈值由 0.95 调整为可配置的 `tse_min_cue_similarity=0.50`（基于本地样本实测同人 0.667/异人 0.067）；`scripts/enroll_speaker.py` 支持重复 `--wav` 多模板注册，`run_microphone.py` 按模板逐条加载编号/legacy 参考 WAV。自动化测试新增 `tests/test_voiceprint_store.py`（5 用例）并补充注册库/配置/runner/引擎用例，全量 `pytest` 现为 **137 passed, 4 skipped**（共 141 收集项）；新增 `scripts/verify_multi_voiceprint.py` **5/5 项通过**（4 项确定性契约 + 本地真实 CAM++/WeSep ONNX CPU smoke，`artifacts/multi_voiceprint_verification.json`），详见 `docs/10-multi-voiceprint-enrollment-and-tse.md`。**真实多说话人麦克风/GPU 场景的阈值校准与发布门禁仍为 pending。**
> 2026-12-26 增补：在 ASR 后新增可选的服务端 LLM 转写纠错尾模块（OpenAI 兼容 `/chat/completions`，不加载本地 LLM 权重），新增 4 个 prompt profile 与 `llm_*` 配置，支持主路/BSS 纠错、失败回退与指标。自动化测试新增 `tests/test_llm_correction.py` 27 用例，全量 `pytest` 现为 **125 passed, 4 skipped**（共 129 收集项）；新增 `scripts/verify_llm_correction.py` 通过本机 loopback mock 服务完成 **4/4 项契约验证**（`artifacts/llm_correction_verification.json`），详见 `docs/09-llm-transcript-correction.md`。**该验证未调用真实 LLM，不代表真实纠错准确率、真实服务端时延或可用性；真实 LLM 服务端验收与 GPU/真机门禁仍为 pending。**
> 2026-12-24 增补：全部模型权重已下载到项目 `models/`（2.15 GB / 31 文件），模型后端默认离线加载本地权重，并在当前 4 核 CPU 环境完成真实权重 smoke 验证（8/8 通过，`artifacts/local_models_verification.json`，详见 `docs/07-local-models-and-verification.md`）；`pytest` 现为 98 passed, 4 skipped（2026-12-26 更新为 137 passed, 4 skipped）。随后用同一批本地真实权重完成端到端说话场景延时验证（6/6 场景通过，`artifacts/e2e_latency_report.json`，详见 `docs/08-e2e-latency-and-scenarios.md`）并修复缺陷 D-08（FunASR 动态静音默认值导致端点延迟叠加）。本文件第 1～8 节保留 2026-12-21 仿真/合约验证记录；其中“未安装 torch/funasr/transformers、未下载任何真实模型权重”的描述已被 2026-12-24 环境更新取代，但 **真实模型 GPU/真机精度、时延、显存、真机 AEC 与发布门禁仍为 pending**，CPU smoke 与 CPU 端到端实测均不构成发布批准。
- 环境（2026-12-21 时点，2026-12-24 已增补真实依赖与本地权重，见顶部增补）：Linux x86_64，Python 3.12.16，4 vCPU，8.32 GB RAM，**无 GPU**；已安装 numpy / scipy / onnxruntime / pytest 9.2.0 / coverage 7.18.0；**未安装** torch、torchaudio、funasr、transformers、nemo、wesep、wespeaker；未下载任何真实模型权重（见 `artifacts/env_probe.json`）。
- 验证结论：
  1. **本环境可验证范围：通过。** 编排状态机、路由、降级、打断、半双工、异步 BSS 修订、真实适配器合约（fake model/processor/session）、持久化与事件契约全部通过自动化测试（95 passed）、仿真 demo（8 场景 / 23 事件）与 benchmark（仿真 main RTF ≤ 0.0165）。
  2. **真实模型效果与真机性能：未验证（发布阻断）。** 所有真实模型精度、时延、显存、AEC 效果与端到端真机指标均为 `docs/06-model-integration-and-deployment.md` 中的 GPU/真机发布门禁（pending），本报告不以仿真结果替代，也不构成发布批准。

## 1. 验证方法

| 层次 | 方法 | 说明 |
|---|---|---|
| 单元测试 | pytest + 注入 fake | 配置/环形缓冲/AEC/仿真 VAD/声纹库/Track/Floor/仲裁/指标 |
| 适配器合约测试 | 注入 fake model/processor/session | FSMN-VAD 事件解析、SenseVoice 标签解析与清洗、Nemotron 流式调度、WeSep/MossFormer2 runner 契约、ONNX 声纹契约 |
| 集成测试 | 仿真后端驱动真实 `VoiceInputEngine` | 单/多说话人、TSE/BSS 路由、失败回退、回声、打断、半双工、长切分、收尾、并发与背压 |
| 系统级 demo | `scripts/simulate_demo.py` | 生成 `artifacts/demo_events.jsonl` 与 `artifacts/demo_summary.json`，脚本内置断言 |
| 基准 | `scripts/benchmark_stream.py` | 5 个场景 × 3 次重复，输出 `artifacts/benchmark.json`；仅代表无 GPU 仿真后端 |
| 覆盖率 | `coverage run --source=src/rvi -m pytest` | 输出 `artifacts/coverage.txt` |
| 本地模型真实权重（CPU） | `scripts/verify_local_models.py` | 8 项 smoke 验证，子进程隔离 + 离线 env，输出 `artifacts/local_models_verification.json` |
| 端到端说话场景（CPU 真实权重） | `scripts/e2e_latency_report.py` | 6 个说话场景实测端到端延时/路由/文本/计算负载，输出 `artifacts/e2e_latency_report.json`；仅 CPU 参考，不代表 GPU/真机 |
| LLM 转写纠错尾模块（mock 契约） | `scripts/verify_llm_correction.py` | 本机 loopback mock OpenAI 兼容服务验证 config → HTTP → 引擎尾部接入 → 失败回退，输出 `artifacts/llm_correction_verification.json`；**不调用真实 LLM** |
| 多声纹注册与 TSE 多参考（契约 + CPU smoke） | `scripts/verify_multi_voiceprint.py` | 存储/注册库/runner/引擎契约（确定性仿真）+ 项目本地真实 CAM++/WeSep ONNX CPU 样本语料 smoke，输出 `artifacts/multi_voiceprint_verification.json`；**不代表 GPU/真机门禁** |
| 真实模型门禁 | 未执行 | 无 GPU/真机；门槛见 `docs/06` 第 8 节 |

明确声明：仿真后端（`LoopbackAec`、`EnergyVadBackend`、`Spectral*`、`Scripted*`）只验证**编排与契约**，其分类/分离/识别分数不代表真实模型精度。

## 2. 自动化测试执行记录

命令：`cd /data/robot_voice_input && python3 -m pytest`

| 阶段 | 结果 | 说明 |
|---|---|---|
| 首次全量运行 | **4 failed, 91 passed** | 详见 `docs/05-process-log.md` P2 与第 6 节缺陷清单 |
| 修复后重新运行 | **95 passed in 1.51s** | 全部通过 |
| 再次运行（确定性） | **95 passed in 1.46s** | 连续两次结果一致；仿真无随机源 |
| 覆盖率运行 | 95 passed；语句覆盖率 **95%**（2470 stmts / 132 miss） | `artifacts/coverage.txt` |
| 2026-12-24 本地模型/真实适配器回归 | **97 passed, 4 skipped** | 新增 `test_local_models.py`、离线路径与 D-07 断言（`docs/05` P5） |
| 2026-12-24 D-08 修复后全量回归 | **98 passed, 4 skipped in 10.00s** | `FsmnVadBackend` 显式 `dynamic_silence=False` 及断言（`docs/05` P6）；`compileall` 通过 |
| 2026-12-26 LLM 尾模块回归 | **125 passed, 4 skipped**（129 收集项） | 新增 `tests/test_llm_correction.py` 27 用例；`compileall -q src scripts tests` 通过；`scripts/verify_llm_correction.py` 4/4 通过（mock 契约，见 `docs/09`） |
| 2026-12-26 多声纹/TSE 多参考回归 | **137 passed, 4 skipped**（141 收集项） | 新增 `tests/test_voiceprint_store.py` 5 用例，补充注册库/配置/runner/引擎用例；`compileall -q src scripts tests` 通过；`scripts/verify_multi_voiceprint.py` 5/5 通过（含本地真实模型 CPU smoke，见 `docs/10`） |
| 2026-12-28 FunASR rtf_avg 日志开关回归 | **138 passed, 4 skipped**（142 收集项） | 新增 fake `AutoModel` 断言（默认 `disable_pbar=True`、配置开启后为 `False`）与配置默认断言；`compileall -q src scripts tests` 通过；真实本地 VAD/ASR CPU smoke：默认 0 行 `rtf_avg`，开启后打印 |

测试文件与用例分布：

| 文件 | 用例数（含参数化） | 覆盖重点 |
|---|---:|---|
| `tests/test_config_and_audio.py` | 40（含 35 组非法配置参数化） | 默认值/派生采样数、跨字段校验（含 `tse_min_cue_similarity`）、环形缓冲读写与淘汰、RMS |
| `tests/test_sim_and_signal_backends.py` | 8 | 合成音色/叠加、谱特征分类、仿真 TSE/BSS/Diar/ASR、LoopbackAec、EnergyVad |
| `tests/test_funasr_vad.py` | 6 | FSMN 四类事件、200 ms 分块延迟、flush 部分块/整块、cache 传递、reset/校验、缺依赖错误 |
| `tests/test_real_adapters.py` | 11 | SenseVoice 标签解析/清洗/回退、Nemotron 流式调度/speaker_cache/概率/flush、WeSep/MossFormer2/ONNX 契约、缺依赖错误 |
| `tests/test_core_components.py` | 11 | Metrics 线程安全、Registry 质量门控/双阈值/加权/多模板识别与 cue/JSON v2 与 v1 兼容/0600 原子持久化、Track、Floor、Arbiter、事件 JSON |
| `tests/test_engine_integration.py` | 24 | 四类 Floor、TSE registry/track cue、多说话人与多模板最佳 cue 选择、TSE 关闭/失败回退、未知重叠 BSS 修订、回声/残余回声、打断、无参考半双工+尾门控、长切分、收尾/flush 异常、BSS 队列满/失败/等价抑制/内联、空转写/ASR 异常/过短丢弃、生命周期与输入校验 |
| `tests/test_local_models.py` | 10 | 本地模型路径/环境覆盖/fail-closed、缺依赖错误、FunASR `disable_pbar`/`rtf_avg_log_enabled` 接线、WeSep 多参考匹配与后端转发、CAM++ fbank 特征、模型下载脚本校验 |
| `tests/test_llm_correction.py` | 27（含参数化） | prompt 加载/防注入、`llm_*` 配置校验、OpenAI 兼容客户端请求/解析/错误路径、loopback HTTP + 引擎 roundtrip、Floor 联动、recent context、BSS 纠错、失败/空输出回退、启用配置缺 corrector 报错 |
| `tests/test_voiceprint_store.py` | 5 | 参考音频编号命名/碰撞规避/legacy 回退/0600 权限/重采样、`enroll_speaker.py` 重复 `--wav` 多模板持久化与失败回滚 |
| **合计** | **142（138 passed, 4 skipped）** | |

覆盖率摘要（详见 `artifacts/coverage.txt`）：

| 模块 | 覆盖率 | 说明 |
|---|---:|---|
| `config.py` / `floor.py` / `metrics.py` / `tracks.py` / `arbiter.py` / `vad.py` | 100% | 核心配置与规则 |
| `types.py` / `sensevoice.py` / `sim.py` | 98–99% | 事件序列化、ASR 清洗、仿真后端 |
| `registry.py` | 95% | 少量防御性分支未覆盖 |
| `aec.py` | 95% | 校验分支 |
| `voiceprint_onnx.py` / `funasr_vad.py` | 91–94% | 真实模型懒加载/环境分支 |
| `engine.py` | 90% | 未覆盖行集中在防御性异常/极少触发的缓存清理分支 |
| `nemotron_diarization.py` | 86% | 真实 Transformers 加载与部分校验分支 |
| `wesep_tse.py` / `mossformer2_bss.py` / `backends/base.py` / `__init__.py` | 100% | 契约与导出 |

## 3. Demo 场景验证（`scripts/simulate_demo.py`）

运行命令：`python3 scripts/simulate_demo.py` → 8 个场景全部通过内置断言，输出 23 条事件到 `artifacts/demo_events.jsonl`，汇总到 `artifacts/demo_summary.json`。

| 场景 | 事件数 / 类型 | 关键验证点 |
|---|---|---|
| `single_speaker_floor` | 8（`speech.started`×4、`turn.final`×4） | 注册 alice：wake_word → active_dialog → other_speaker → backchannel；说话人身份与触发标志正确 |
| `overlap_tse_registry` | 2（`speech.started`×1、`turn.final`×1） | 已知目标重叠 → `source=tse`、`route_reason=overlap_tse_registry`、alice 身份、wake_word 触发 |
| `unknown_overlap_bss_revision` | 3（`speech.started`、`turn.final`、`turn.revision`） | 未知重叠无 cue → `raw_degraded/degraded=True/route_reason=no_cue`；异步 BSS 产出两路 `turn.revision`（revision=2，不触发对话） |
| `tse_failure_fallback_bss` | 3（`speech.started`、`turn.final`、`turn.revision`） | TSE 抛异常 → `tse_errors=1`、`route_reason=tse_failed`，主路仍 wake_word 触发，异步修订含 alice/unknown_bss 分段 |
| `tts_echo_only` | 0 | 回环参考 + 纯回声被 AEC 消除，无语音事件、无 ASR |
| `tts_near_end_barge_in` | 3（`speech.started`、`barge_in.candidate`、`turn.final`） | TTS 中近端打断：候选在 800 ms 产生，`speech.started.tts_active=True`，随后正常转写并触发唤醒词 |
| `no_reference_half_duplex_tail` | 2（`speech.started`、`turn.final`） | 无参考半双工：抑制 110 帧（TTS 期 + 200 ms 尾部门控），无打断候选，最终识别“小伴我在” |
| `short_noise_discarded` | 2（`speech.started`、`utterance.discarded`） | 100 ms 短语音 → `reason=too_short`，无 `turn.final` |

## 4. 仿真性能基准（`scripts/benchmark_stream.py`）

运行命令：`python3 scripts/benchmark_stream.py` → `artifacts/benchmark.json`。同一场景重复 3 次；`main_rtf` 为逐 chunk `process_chunk` 外部计时之和 / 音频时长；`total_rtf` 额外包含 `wait_async + close`。

| 场景 | 音频 | chunks | main_rtf_mean | total_rtf_mean | wait_async_mean | chunk P95（均值） | chunk max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_speaker_10s` | 10.0 s | 500 | 0.0133 | 0.0133 | 0.0002 s | 0.56 ms | 13.45 ms |
| `overlap_tse_5s` | 5.0 s | 250 | 0.0165 | 0.0165 | 0.0003 s | 0.59 ms | 20.06 ms |
| `unknown_overlap_bss_async_2p5s`（BSS 固定延迟 0.2 s） | 2.5 s | 125 | 0.0115 | 0.1050 | 0.234 s | 0.58 ms | 9.23 ms |
| `tts_echo_only_10s` | 10.0 s | 500 | 0.0111 | 0.0111 | 0.0001 s | 0.48 ms | 0.78 ms |
| `near_end_barge_in_3s` | 3.0 s | 150 | 0.0162 | 0.0163 | 0.0002 s | 0.61 ms | 15.20 ms |

汇总（`artifacts/benchmark.json.summary`）：

- `max_main_rtf_mean = 0.0165`，满足目标 RTF < 1.0 且满足优选目标 < 0.5；单 chunk 预算 20 ms，P95 约 0.5–0.6 ms（少数首次加载/垃圾回收尖峰最大约 20 ms，属单次尖峰）。
- `bss_nonblocking_verified = true`：在 BSS 人为延迟 0.2 s 的场景中，主链路 main_rtf 仅 0.0115、`wait_async` 平均 0.234 s、total_rtf 0.105，证明慢 BSS 不阻塞主链路。
- 事件计数与预期完全一致（`all_event_contracts_passed = true`）。
- 以上均为**无 GPU 仿真后端**结果，不得外推为真实模型 RTF；真实模型门禁见 `docs/06` 第 8 节。

## 5. 需求追踪矩阵

状态图例：
- **已验证（仿真/合约）**：本环境自动化测试 + demo/benchmark 覆盖；
- **部分验证（基础）**：本环境完成基础能力，生产加固待接入；
- **待门禁（GPU/真机）**：不得以本环境结果替代。

### 5.1 功能需求 FR-01～FR-16

| 需求 | 实现位置 | 验证证据 | 本环境状态 | 真实环境待验证 |
|---|---|---|---|---|
| FR-01 音频与时间轴 | `config.py`、`audio.py`、`engine.py` | `test_default_config_derived_values`、`test_config_rejects_invalid`、`test_ring_buffer_*`、`test_engine_input_validation_and_lifecycle` | 已验证（仿真/合约） | 音频驱动时钟对齐 |
| FR-02 AEC 与回声门控 | `backends/aec.py`、`engine.py` | `test_loopback_aec_paths`、`test_tts_echo_only_with_reference_produces_no_transcript`、`test_tts_echo_risk_suppresses_residual_speech_frames`、`test_no_reference_half_duplex_and_echo_tail_gate`、demo `tts_echo_only`/`no_reference_half_duplex_tail` | 已验证（仿真/合约） | 真机 AEC ERLE/双讲/时钟对齐 |
| FR-03 VAD 与端点 | `backends/vad.py`、`backends/funasr_vad.py`、`engine.py` | `test_energy_vad_behavior`、`test_fsmn_vad_*`（6）、`test_long_utterance_forced_split_no_pre_roll_duplication`、`test_short_utterance_discarded_too_short`、demo 短噪声丢弃 | 已验证（仿真/合约） | 真实 FSMN 端点精度/延迟 |
| FR-04 Diarization 与 Track | `backends/nemotron_diarization.py`、`core/tracks.py`、`engine.py` | `test_nemotron_*`（4）、`test_speaker_track_and_manager`、单/重叠集成场景 | 已验证（仿真/合约） | 真实 diar DER/槽位稳定性/流式滞后 |
| FR-05 声纹注册与识别 | `core/registry.py`、`voiceprint_store.py`、`backends/voiceprint_onnx.py`、`engine.py`、`scripts/enroll_speaker.py` | `test_registry_enroll_identify_and_profile_management`、`test_registry_weighted_merge_and_quality_gates`、`test_registry_save_load_atomic_and_validation`、`test_registry_multi_template_identify_cue_and_v1_compat`、`test_registry_with_spectral_backend_roundtrip`、`test_onnx_voiceprint_adapter_contract`、`test_voiceprint_store.py`（5）、`verify_multi_voiceprint.py` | 已验证（仿真/合约 + CPU smoke） | 真实多说话人声纹 FAR/FRR/EER、`identity_min_score` 真机校准 |
| FR-06 重叠检测与路由 | `engine.py` | `test_overlap_known_enrolled_speaker_uses_tse`、`test_overlap_without_registry_uses_track_cue`、`test_tse_disabled_falls_back_to_raw_degraded_and_bss`、`test_unknown_overlap_without_cue_raw_degraded_then_async_bss_revision` | 已验证（仿真/合约） | 真实 diar 重叠阈值调参 |
| FR-07 在线 TSE | `backends/wesep_tse.py`、`core/engine.py`、`local_runtime.py` | `test_wesep_adapter_contract`、`test_wesep_runner_multi_voiceprint_reference_matching`、`test_wesep_backend_multi_reference_forwarding`、`test_overlap_known_enrolled_speaker_uses_tse`、`test_overlap_multi_enrolled_speakers_selects_target_voiceprint`、`test_tse_selects_best_template_from_multi_voiceprint_speaker`、`test_tse_failure_falls_back_to_raw_degraded_and_bss`、demo `overlap_tse_registry`/`tse_failure_fallback_bss`、`verify_multi_voiceprint.py` | 已验证（合约/仿真 + CPU smoke） | WeSep 研究预览导出、真实多参考 SDR/WER/RTF、`tse_min_cue_similarity` 真机校准 |
| FR-08 异步 BSS 与修订 | `backends/mossformer2_bss.py`、`engine.py`、`core/arbiter.py` | `test_mossformer2_adapter_contract`、`test_bss_queue_full_drops_without_blocking_main_path`、`test_bss_failure_is_counted_and_does_not_break_main_path`、`test_bss_equivalent_revision_suppressed`、`test_bss_inline_mode_emits_revision_without_wait`、benchmark 慢 BSS 非阻塞 | 已验证（仿真/合约） | 真实 BSS 分离质量、分块一致性、延迟 |
| FR-09 ASR | `backends/sensevoice.py`、`engine.py` | `test_parse_sensevoice_raw_tags`、`test_sensevoice_adapter_with_fake_model`、`test_sensevoice_fallback_postprocess_without_funasr`、`test_sensevoice_missing_dependency_is_unavailable`、`test_empty_transcript_discarded`、`test_asr_error_discarded_and_counted` | 已验证（合约/仿真） | SenseVoice CER/WER、GPU 时延 |
| FR-10 仲裁与 Canonical | `core/arbiter.py`、`engine.py` | `test_arbiter_register_and_revisions`、`test_bss_equivalent_revision_suppressed`、`test_unknown_overlap_..._bss_revision`、`test_event_dict_serialization` | 已验证（仿真/合约） | 与上层对话状态联调 |
| FR-11 Floor 策略 | `core/floor.py`、`engine.py` | `test_floor_policy_and_window`、`test_single_speaker_wake_active_dialog_other_speaker_backchannel`、`test_single_speaker_floor` demo | 已验证（仿真/合约） | 真实对话数据调参 |
| FR-12 打断 | `engine.py` | `test_tts_near_end_barge_in_with_reference`、demo `tts_near_end_barge_in`、无参考场景确认不产生候选 | 已验证（仿真/合约） | 真机误打断率/打断延迟 |
| FR-13 降级/背压/异常 | `engine.py`、`backends/*` | `test_tse_failure_...`、`test_bss_queue_full_...`、`test_bss_failure_...`、`test_diarization_flush_error_is_counted_and_does_not_break_close`、`test_engine_input_validation_and_lifecycle` | 已验证（仿真/合约） | 真机长时间稳定性与内存 |
| FR-14 可观测性 | `core/metrics.py`、`types.py` | `test_metrics_required_fields_snapshot_and_reset`、`test_metrics_thread_safety`、`test_event_dict_serialization`、demo JSONL、benchmark 指标 | 已验证（仿真/合约） | 接入实际监控系统 |
| FR-15 隐私 | `core/registry.py` | `test_registry_save_load_atomic_and_validation`（0600/原子替换/校验）、`test_registry_weighted_merge_and_quality_gates` | 部分验证（基础） | 加密存储/KMS、访问审计与合规 |
| FR-16 仿真/回放 | `backends/sim.py`、`scripts/simulate_demo.py`、`scripts/benchmark_stream.py` | `test_sim_and_signal_backends.py`（8）、demo 8 场景、benchmark 5 场景 | 已验证（仿真） | 与真实后端交叉比对 |

### 5.2 非功能需求 NFR-01～NFR-07

| 需求 | 验证证据 | 本环境状态 | 说明 / 待验证 |
|---|---|---|---|
| NFR-01 实时性（仿真） | benchmark：`max_main_rtf_mean=0.0165 < 0.5`，单 chunk P95 ≈ 0.6 ms | 已验证（仿真） | 真实模型 RTF/排队延迟为 GPU 门禁 |
| NFR-02 有界内存 | 环形缓冲 30 s、diar 历史 60 s 裁剪、BSS 队列上限 8、证据/回声表按 ring 清理；`test_ring_buffer_*`、`test_bss_queue_full_*` | 已验证（结构/单测） | 8 小时老化测试待真机 |
| NFR-03 确定性 | 连续两次 `pytest` 均 `95 passed`；仿真无随机源；demo 输出固定 | 已验证（仿真） | — |
| NFR-04 可替换 | Protocol 注入 + fake 适配器合约测试 + 无依赖懒加载错误 | 已验证（合约） | — |
| NFR-05 真实模型门禁 | `docs/06` 第 8 节门禁表（全部 pending） | **未验证（发布阻断）** | 必须在目标 GPU/真机完成并留档 |
| NFR-06 测试覆盖 | 95 passed；语句覆盖率 95%（`artifacts/coverage.txt`）；本追踪矩阵 | 已验证 | 真实模型权重下载分支不纳入本环境覆盖 |
| NFR-07 过程留档 | `docs/01`～`09`、`artifacts/*`、`docs/05-process-log.md`、本报告 | 已验证 | 最终交付打包 |

### 5.3 LLM 转写纠错尾模块（2026-12-26 增补，FR-17 扩展）

| 能力 | 实现位置 | 验证证据 | 本环境状态 | 真实环境待验证 |
|---|---|---|---|---|
| ASR 后纠错尾模块 | `backends/llm_corrector.py`、`core/engine.py` | `test_engine_corrects_before_floor_and_passes_context_metadata`、`test_configured_corrector_roundtrip_and_engine_integration`、`verify_llm_correction.py` | 已验证（mock/合约） | 真实 LLM 服务端纠错收益/误改率 |
| 服务端配置与鉴权 | `config.py`、`scripts/run_microphone.py` | `test_llm_config_*`、`test_openai_corrector_builds_request_and_parses_response`、`verify_llm_correction.py` config_and_http | 已验证（模拟配置/loopback HTTP） | 目标网关配置、密钥管理、并发与限流 |
| Prompt profile 与防注入 | `prompts/*` | `test_prompt_*`、`test_build_user_message_*`、`verify_llm_correction.py` prompts | 已验证（合约） | 领域 prompt 调优与过度纠错评估 |
| 主路/BSS 一致性与降级 | `core/engine.py` | `test_engine_corrects_bss_segments_with_prior_context`、`test_engine_falls_back_to_raw_text_on_correction_failure_or_empty`、`verify_llm_correction.py` failure_fallback | 已验证（仿真/mock） | 真实服务超时/失败注入与端到端时延预算 |
| 尾模块指标 | `core/metrics.py`、`core/engine.py` | `test_configured_corrector_roundtrip_and_engine_integration`、`verify_llm_correction.py` | 已验证（合约） | 监控告警接入 |

边界：上述“已验证（mock/合约）”仅证明配置、HTTP 协议与引擎接入行为，**不证明真实 LLM 纠错准确率、真实服务端 P95 时延或生产可用性**；真实 LLM 服务端门禁见 `docs/06` 第 8 节（pending）。

### 5.4 多声纹注册与 TSE 多参考匹配（2026-12-26 增补）

| 能力 | 实现位置 | 验证证据 | 本环境状态 | 真实环境待验证 |
|---|---|---|---|---|
| 同说话人多模板注册/识别/cue | `types.py`、`core/registry.py`、`core/engine.py` | `test_registry_multi_template_identify_cue_and_v1_compat`、`test_tse_selects_best_template_from_multi_voiceprint_speaker`、`verify_multi_voiceprint.py` registry/engine/real_local_cpu | 已验证（仿真/合约 + CPU smoke） | 真机多声纹识别率与阈值 |
| 注册库 v2 持久化与 v1 兼容 | `core/registry.py` | `test_registry_save_load_atomic_and_validation`、`test_registry_multi_template_identify_cue_and_v1_compat`、`verify_multi_voiceprint.py` registry_contract | 已验证（合约） | 大数据量/加密存储 |
| 多参考音频存储与 legacy 兼容 | `voiceprint_store.py`、`scripts/enroll_speaker.py`、`scripts/run_microphone.py` | `tests/test_voiceprint_store.py`（5）、`verify_multi_voiceprint.py` store_contract | 已验证（合约 + 真实 CLI smoke） | 参考库规模上限与清理策略 |
| TSE 多参考注册与最佳匹配 | `backends/wesep_tse.py`、`config.py`、`local_runtime.py` | `test_wesep_runner_multi_voiceprint_reference_matching`、`test_wesep_backend_multi_reference_forwarding`、`verify_multi_voiceprint.py` tse_runner_contract/real_local_cpu | 已验证（合约 + CPU smoke） | 真机多参考 TSE SDR/WER/延迟 |

边界：`verify_multi_voiceprint.py` 的真实模型检查仅使用项目自带 `speaker1_a/b`、`speaker2_a` 样本在 CPU 上做 smoke（同人 cosine=0.667、异人 0.067、多参考 TSE SI-SDR +15.61 dB），**不代表真实多说话人麦克风场景、GPU 精度/时延或发布门禁**；`identity_min_score=0.70` 与 `tse_min_cue_similarity=0.50` 需在目标设备真实音频上校准。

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
| D-08 | 端到端场景验证（CPU 真实权重） | 真实 FSMN-VAD 端点音频延迟约 2.59 s（远超 1.5 s 门禁） | FunASR 1.4.30 `inference()` 默认 `dynamic_silence=True`（短句 2 s 动态静音窗）叠加引擎 `end_silence_ms=500` | `FsmnVadBackend._run_model` 显式传 `dynamic_silence=False`，保留模型固定 `max_end_silence_time=800 ms`；fake 测试断言该参数 | 同场景端点音频延迟降至 1385 ms（-约 1.2 s）；`pytest` 98 passed, 4 skipped；场景断言 6/6 通过 |
| D-09 | 多声纹需求分析 | 同一说话人重复注册仅加权合并成单一质心；TSE 参考仅单文件且默认余弦阈值 0.95 高于实测同人跨音频 0.667，跨音频注册 cue 会被拒绝 | 设计仅按“多说话人”而非“多模板/多参考”实现；TSE 默认阈值未按实测校准 | 注册库保存多模板并选最佳模板 cue；TSE 参考库多参考匹配；阈值改为可配置 `tse_min_cue_similarity=0.50`；`enroll_speaker.py` 支持重复 `--wav`；`run_microphone.py` 逐模板加载参考 | `pytest` 137 passed, 4 skipped；`verify_multi_voiceprint.py` 5/5（真实 CPU smoke 跨音频 match score=0.667，TSE +15.61 dB） |

完整首轮失败清单与处理见 `docs/05-process-log.md` P1/P2。

## 7. 残余风险与限制

1. **真实模型未实测**：全部真实模型适配器仅通过 fake 合约测试；权重可加载性、输出形状细节、GPU 精度/时延/显存必须在目标硬件验证。
2. **WeSep Online BSRNN 研究预览**：上游无稳定生产推理接口，本项目以 runner 契约隔离；若无法导出可用流式模型，按配置关闭 TSE 并走 RAW_DEGRADED + 异步 BSS。
3. **ASR 线程安全**：主线程与 BSS 工作线程共享 ASR 实例，真实 FunASR 模型需独立实例/互斥锁/独立进程方案并压测（`docs/06` 7.1）。
4. **单麦物理上限**：未知多人持续重叠只能主路先给出降级结果，再异步 BSS 修订；修订不触发二次回复。
5. **声纹与隐私**：注册库已支持同说话人多模板与 JSON v2（兼容 v1），TSE 支持多参考；`identity_min_score=0.70` 与 `tse_min_cue_similarity=0.50` 仍需在目标设备真实多说话人音频上校准；参考与注册文件 0600 已验证，生产加密/KMS、参考库规模上限/清理策略、访问审计与删除合规待接入。
6. **真实 AEC**：依赖宿主回环参考对齐；无参考时半双工会屏蔽打断。
7. **仿真性能不代表真机**：benchmark 的 RTF/延迟仅说明编排开销低，无法推断真实模型实时性。
8. **LLM 纠错未接真实服务端**：当前仅通过 loopback mock 验证配置/HTTP/引擎契约；纠错同步位于 ASR 与 Floor 之间，真实服务端 P95 时延、并发能力、超时率、纠错收益/过度纠错率及文本出站合规均未验证（`docs/09`、`docs/06` 第 8/11 节）。
9. **多声纹真机门禁**：多模板/多参考能力已通过确定性契约与本地样本 CPU smoke（`docs/10`），但真实多说话人麦克风/GPU 场景下的识别率、阈值校准、参考库规模上限与长时稳定性未验证，不得以样本 smoke 替代真机门禁。

## 8. 验证结论与发布建议

- **本环境（无 GPU 仿真/合约）验证通过**：功能编排、路由、降级、回声/打断、异步修订、持久化、可观测性与事件契约均有自动化测试与 demo/benchmark 证据。
- **CPU 本地真实权重验证**：smoke 8/8 通过（`docs/07`）；端到端 6 场景 6/6 通过（`docs/08`），暴露的 CPU 延迟瓶颈为：端点音频延迟 1078–1485 ms、预热后单说话人预计端到端 1555 ms、TSE 热终结 5632 ms、BSS 异步 41.7 s、打断 500 ms；均已如实记录，不视为通过 GPU/真机门禁。
- **LLM 转写纠错尾模块**：代码/prompt/配置/引擎接入契约与失败回退已通过自动化测试（27 用例）与 loopback mock 验证（4/4，`artifacts/llm_correction_verification.json`）；**未调用真实 LLM，不代表真实纠错质量或时延**，真实服务端验收 pending。
- **多声纹注册与 TSE 多参考匹配**：已支持同说话人多模板与 TSE 多参考（JSON v2，兼容 v1）；`verify_multi_voiceprint.py` 5/5 通过（4 项确定性契约 + 本地真实 CAM++/WeSep ONNX CPU smoke，跨音频 match=0.667、多参考 TSE SI-SDR +15.61 dB，`artifacts/multi_voiceprint_verification.json`）；真实多说话人麦克风/GPU 阈值校准 pending。
- **不建议直接发布**：在完成 `docs/06` 第 8 节 GPU/真机门禁（真实模型精度/时延/显存、真机 AEC、声纹阈值、8 小时稳定性、ASR 并发方案）及真实 LLM 服务端验收并留存实测记录前，NFR-05 与真实 LLM 门禁保持阻断。
- 下一步：在目标 GPU 与真机环境按 `docs/06` 第 11 节清单逐项验收，将实测数据回填本报告第 5 节与第 4 节对应行；可用 `scripts/e2e_latency_report.py` 在目标设备重测场景 P50/P95。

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
- 环境探测：`artifacts/env_probe.json`
- 覆盖率：`artifacts/coverage.txt`
- Demo 事件与汇总：`artifacts/demo_events.jsonl`、`artifacts/demo_summary.json`
- 基准：`artifacts/benchmark.json`
- 本地模型验证：`artifacts/local_models_verification.json`
- 端到端场景延时验证：`artifacts/e2e_latency_report.json`
- LLM 转写纠错 mock 契约验证：`artifacts/llm_correction_verification.json`
- 多声纹与 TSE 多参考验证：`artifacts/multi_voiceprint_verification.json`
- 脚本：`scripts/probe_env.py`、`scripts/simulate_demo.py`、`scripts/benchmark_stream.py`、`scripts/download_models.py`、`scripts/verify_local_models.py`、`scripts/e2e_latency_report.py`、`scripts/verify_llm_correction.py`、`scripts/verify_multi_voiceprint.py`、`scripts/run_microphone.py`、`scripts/enroll_speaker.py`
- 源码与测试：`src/rvi/`、`tests/`
