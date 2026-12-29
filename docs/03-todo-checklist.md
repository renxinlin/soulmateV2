# TODO 与实施检查清单

状态图例：`[ ]` 未开始，`[~]` 进行中，`[x]` 已完成并验证，`[!]` 阻塞/待真实硬件。

## M0 环境探测与可行性

- [x] M0-1 编写并运行 `scripts/probe_env.py`，结果保存到 `artifacts/env_probe.json`
- [x] M0-2 编写需求与设计基线 `docs/01-requirements-and-design.md`
- [x] M0-3 完成逐需求可行性评估 `docs/02-feasibility-validation.md`（Conditional GO）
- [x] M0-4 明确真实模型测试为 GPU 发布门禁，不在本环境伪造结果

## M1 项目骨架与基础层

- [x] M1-1 `pyproject.toml`、包结构、README
- [x] M1-2 `config.py`：`EngineConfig` 与全部校验
- [x] M1-3 `types.py`：结果/事件数据类与 JSON 序列化
- [x] M1-4 `audio.py`：有界 `AudioRingBuffer`、RMS 辅助
- [x] M1-5 配置与环形缓冲单元测试

## M2 后端层

- [x] M2-1 `LoopbackAec` + 回声风险/ERLE
- [x] M2-2 `EnergyVadBackend`
- [x] M2-3 `FsmnVadBackend`（FunASR 200 ms 流式事件解析，懒加载）
- [x] M2-4 `SpectralVoiceprintBackend`、合成音色工具
- [x] M2-5 `ScriptedDiarizationBackend`、`SpectralTseBackend`、`SpectralBssBackend`、`ScriptedAsrBackend`
- [x] M2-6 `SenseVoiceAsrBackend`（懒加载 + fake 模型合约测试）
- [x] M2-7 `NemotronDiarizationBackend`（Transformers 流式缓存，懒加载）
- [x] M2-8 `WesepOnlineBsrnnBackend`、`MossFormer2BssBackend` Runner 适配器与校验
- [x] M2-9 `OnnxVoiceprintBackend` 通用外部声纹适配器
- [x] M2-10 后端单元/合约测试

## M3 核心状态管理

- [x] M3-1 `VoiceprintRegistry`：enroll、identify、JSON 持久化 0600、删除（M10 扩展为同一说话人多模板）
- [x] M3-2 `TrackManager`：槽位→Track、embedding 累积、身份迟滞
- [x] M3-3 ~~`FloorManager`~~：唤醒词、语气词、连续对话、换人（**已于 M12 按 `docs/15` 删除**）
- [x] M3-4 ~~`ResultArbiter`~~：canonical 存储、BSS 修订、去重（**已于 M12 按 `docs/15` 删除**）
- [x] M3-5 `Metrics`：线程安全计数与 RTF
- [x] M3-6 核心单元测试

## M4 引擎与异步 BSS

- [x] M4-1 `VoiceInputEngine.process_chunk`：AEC→VAD→端点状态机→diar→声纹 evidence
- [x] M4-2 重叠统计、主导槽位、cue 解析、RAW/TSE/BSS 路由
- [x] M4-3 有界异步 BSS 队列、工作线程、修订回收、异常与背压
- [x] M4-4 打断（barge-in）与半双工降级
- [x] M4-5 长语音切分与 `close()` 收尾
- [x] M4-6 引擎集成测试（单人、已知重叠 TSE、未知重叠 BSS、TSE 失败、回声、打断、半双工、长切分、去重）

## M5 验证与缺陷修复

- [x] M5-1 首次运行全量 pytest，记录失败清单（4 failed / 91 passed，见 `docs/05` P2）
- [x] M5-2 修复缺陷并复测（95 passed，连续两次一致）
- [x] M5-3 覆盖率/需求追踪检查（FR-01～FR-16、NFR-01～NFR-07；覆盖率 95%，见 `docs/04`）
- [x] M5-4 重复运行确认确定性

## M6 Demo、Benchmark 与交付

- [x] M6-1 `scripts/simulate_demo.py`，生成 `artifacts/demo_events.jsonl`（M12 迁移后 8 场景 / 21 事件）
- [x] M6-2 `scripts/benchmark_stream.py`，生成 `artifacts/benchmark.json`（M12 迁移后 max_main_rtf_mean=0.0139）
- [x] M6-3 真实模型集成与部署说明 `docs/06-model-integration-and-deployment.md`
- [x] M6-4 验证报告 `docs/04-verification-report.md`（含需求追踪矩阵）
- [x] M6-5 过程留档 `docs/05-process-log.md`
- [x] M6-6 README、最终代码审查、打包交付
- [!] M6-7 真实模型 GPU/真机发布门禁（GPU 精度/时延/显存、真机 AEC、声纹阈值、8 小时稳定性；见 `docs/06` 第 8 节）——**待目标硬件，未完成**

## M7 本地模型下载与真实权重 CPU 验证（2026-12-24）

- [x] M7-1 下载全部模型到项目 `models/`（VAD/ASR/Diar/声纹/TSE/BSS + samples，31 文件 / 2.15 GB）
- [x] M7-2 `rvi.models` 统一路径解析；全部模型后端默认离线加载本地权重，缺失 fail-closed 提示下载脚本
- [x] M7-3 本地 runner：CAM++ fbank 特征、WeSep ONNX 参考库、MossFormer2 local runner（vendored ClearerVoice 网络）
- [x] M7-4 `scripts/download_models.py`（幂等下载/校验 + `models/MANIFEST.json`）与 `scripts/verify_local_models.py`（子进程隔离 + 离线 env + JSON 产物）
- [x] M7-5 CPU 真实权重 smoke 验证 8/8 通过：VAD、ASR、声纹、AEC、TSE、Diarization、BSS、全本地引擎闭环（`artifacts/local_models_verification.json`）
- [x] M7-6 自动化测试更新与回归：`pytest` 97 passed, 4 skipped；demo 8 场景通过；修复 AEC 完美抵消 ERLE 边界缺陷
- [x] M7-7 文档留档 `docs/07-local-models-and-verification.md`，同步 `README`、`docs/06`、`docs/03`、`docs/05`
- [!] M7-8 本地模型 GPU/真机发布门禁与声纹阈值校准——仍按 M6-7 / `docs/06` 第 8 节 pending

## M8 端到端场景延时验证（2026-12-24，CPU 真实权重）

- [x] M8-1 新增 `scripts/e2e_latency_report.py`：6 个说话场景子进程隔离 + 离线 env + 20 ms chunk，输出延时/路由/文本/计算负载/峰值 RSS
- [x] M8-2 端到端实测 6/6 场景通过：单人短句、同人两轮、已注册目标重叠 TSE、未知重叠 RAW_DEGRADED + 异步 BSS、TTS 回声近端打断、静音短噪声（历史 2026-12-24 结果；M12 已按新流程迁移并重跑，见 M12 与 `docs/08`）
- [x] M8-3 记录各场景端到端延时：端点音频延迟 1078–1485 ms；热单说话人预计端到端 1555 ms；TSE 热 7101 ms；BSS 修订总延时 49.1 s；打断 500 ms
- [x] M8-4 修复 D-08（`FsmnVadBackend` 显式 `dynamic_silence=False`），端点音频延迟约 2.59 s → 1385 ms；补测试断言
- [x] M8-5 报告留档 `docs/08-e2e-latency-and-scenarios.md`；同步 `README`、`docs/03`～`07`
- [x] M8-6 回归：`pytest` 98 passed, 4 skipped；`compileall` 通过
- [!] M8-7 GPU/真机端到端延时复测与发布门禁（端点 ≤1.5 s、打断 ≤300 ms、BSS ≤3 s、8 小时稳定性）——**待目标硬件，未完成**

## M9 LLM 转写纠错尾模块（2026-12-26，mock 契约验证）

- [x] M9-1 新增 `src/rvi/backends/llm_corrector.py`：OpenAI 兼容 `/chat/completions` 客户端、配置工厂、错误处理、Markdown 围栏/空/超长响应校验；仅依赖标准库，不加载本地 LLM 权重
- [x] M9-2 引擎在 ASR 后执行纠错；主路/分支 segment `turn.final`（M12 后无 revision）均使用纠错文本；失败/空/超长回退原文并计数
- [x] M9-3 `EngineConfig` 新增 `llm_*` 配置与 fail-fast 校验（URL/模型/超时/温度/token/上下文/词表/prompt）；`build_local_engine` 启用时自动装配 corrector
- [x] M9-4 新增 prompt 库 `src/rvi/prompts/`：`general_zh`（默认）、`conservative_zh`、`context_zh`、`general_en`；用户消息 JSON 封装与防 prompt 注入声明
- [x] M9-5 新增指标 `llm_correction_requests/changed/errors/seconds` 与 `CorrectionContext`、`TranscriptCorrector` Protocol
- [x] M9-6 新增 `tests/test_llm_correction.py`（原 27 用例，M12 迁移后覆盖 prompt、配置、HTTP 客户端、loopback HTTP 集成、segments 文本、recent context、BSS 分支、失败回退）
- [x] M9-7 新增 `scripts/verify_llm_correction.py` 与产物 `artifacts/llm_correction_verification.json`：**4/4 项通过**（loopback mock 契约验证）
- [x] M9-8 `scripts/run_microphone.py` 支持 `--llm-*` / `RVI_LLM_*` 配置并自动启用；API Key 仅从环境变量读取，日志不打印 key
- [x] M9-9 文档留档 `docs/09-llm-transcript-correction.md`，同步 `README`、`docs/03`、`docs/04`、`docs/05`、`docs/06`
- [x] M9-10 回归：`pytest` 125 passed, 4 skipped（129 收集项）；`compileall` 通过；mock 契约验证 4/4 通过
- [!] M9-11 真实 LLM 服务端效果与时延验收（领域测试集纠错收益/误改率、P95 时延、并发可用性、失败回退率、数据出站合规）——**待真实服务端与目标测试集，未完成**

## M10 多声纹注册与 TSE 多参考匹配（2026-12-26）

- [x] M10-1 代码分析：确认原实现仅支持多说话人（每人单一聚合声纹）；同一说话人重复注册仅加权合并为单模板、JSON v1 无模板列表、TSE 参考仅单文件且默认余弦阈值 0.95 过严、引擎仅使用聚合质心 cue
- [x] M10-2 `VoiceProfile.embeddings` 保存逐次注册模板；`VoiceprintRegistry` 多模板 enroll、按模板最大余弦 identify、新增 `cue_for(speaker_id, query)` 选最佳模板；JSON schema v2 持久化并向后兼容 v1；合并时按 count 加权质心并拼接模板
- [x] M10-3 新增 `src/rvi/voiceprint_store.py`：参考 WAV 编号命名（含 speaker sha1 前缀避免清洗碰撞）、legacy 单文件回退、0600 原子写、16 kHz 读取/重采样
- [x] M10-4 `scripts/enroll_speaker.py` 支持重复 `--wav` 为同一说话人注册多模板并保存多参考 WAV；不同说话人重复调用同一注册库；失败回滚本次已写参考文件
- [x] M10-5 `WesepOnnxRunner` / `WesepOnlineBsrnnBackend` 多参考注册（线程安全）、`match_reference` 返回最佳 `(speaker_id, score)`、`reference_count/reference_speakers/clear_references`；默认阈值降至 0.50 且可通过 `EngineConfig.tse_min_cue_similarity` 配置
- [x] M10-6 引擎 TSE 注册 cue 改用 `registry.cue_for(..., query=track.embedding)`；`local_runtime` 传递阈值；`run_microphone.py` 启动时按注册库模板逐条加载编号/legacy 参考 WAV
- [x] M10-7 测试：新增 `tests/test_voiceprint_store.py` 并补充注册库/配置/runner/引擎集成用例；全量 `pytest` **137 passed, 4 skipped**
- [x] M10-8 新增 `scripts/verify_multi_voiceprint.py` 与 `artifacts/multi_voiceprint_verification.json`：**5/5 项通过**（4 项确定性契约 + 本地真实 CAM++/WeSep ONNX CPU smoke：spk1 两模板 + spk2 一模板，参考匹配 3 条，SI-SDR +15.61 dB）
- [x] M10-9 文档留档 `docs/10-multi-voiceprint-enrollment-and-tse.md`，同步 `README`、`docs/01`、`docs/03`、`docs/04`、`docs/05`、`docs/06`
- [!] M10-10 真实多说话人麦克风/GPU 场景的多声纹识别率、`identity_min_score` 与 `tse_min_cue_similarity` 阈值校准、参考库规模上限与 8 小时稳定性验收——**待目标设备真实音频，未完成**

## M11 FunASR rtf_avg 日志配置开关（2026-12-28）

- [x] M11-1 `EngineConfig` 新增 `rtf_avg_log_enabled: bool = False`
- [x] M11-2 `FsmnVadBackend` / `SenseVoiceAsrBackend` 透传 `disable_pbar=not rtf_avg_log_enabled` 到 FunASR `AutoModel`；`build_local_backends` 按配置接线
- [x] M11-3 `scripts/run_microphone.py` 新增 `--rtf-avg-log/--no-rtf-avg-log` 与 `RVI_RTF_AVG_LOG`（默认关闭）
- [x] M11-4 测试与验证：新增 fake `AutoModel` 断言与配置默认断言；全量 `pytest` **138 passed, 4 skipped**（142 收集项）；真实本地 VAD/ASR CPU smoke 默认 0 行 `rtf_avg`、开启后打印
- [x] M11-5 文档同步 `README`、`docs/01`、`docs/04`、`docs/05`、`docs/06`

## M12 综合重构：无 Arbiter/Floor，TSE→残差 BSS，可选 TTS/AEC（2026-12-29，`docs/15`）

- [x] M12-1 删除 `src/rvi/core/arbiter.py`、`floor.py` 及导出/构造参数/配置字段/事件字段（`trigger_dialogue`/`floor_reason`/`turn.revision`）；`TurnFinalEvent.revision` 固定为 1
- [x] M12-2 新增 `src/rvi/core/overlap.py`（`SpeakerRef`/`ActiveSpeakerSet`/`ResidualBuilder`）与 `executors.py`（`call_with_timeout`/`AsrExecutor`/`SeparationScheduler`）；`metrics.py` 新增 TSE/残差/BSS/ASR/收敛/覆盖指标并删除旧 revision/deferred 指标
- [x] M12-3 `engine.py` 实现固定流程：声纹确认已知说话人 → 逐个 TSE → 去除有效 TSE 构建残差 → 仅残差 BSS → 所有有效 TSE/BSS 分别 ASR → 无有效分离候选才 RAW 兜底；BSS 归属/去重/已知泄漏/回填；残差空跳过 BSS；`all_branches_failed`/`overlap_join_timeout` 丢弃；晚到计 `late_branch_results_dropped`
- [x] M12-4 新增可选包 `src/rvi/tts/`：`types.py`、`config.py`、`audio.py`、`reference.py`、`aec_bridge.py`、`session.py`、`melotts_backend.py`；核心/config/local_runtime 不导入 TTS/MeloTTS；`TtsHandle.cancel()` 幂等修复
- [x] M12-5 测试迁移与新增：`tests/test_overlap_pipeline_contract.py`、`tests/test_tts_package.py`（49 用例）覆盖导入隔离、残差、超时/取消、BSS 能力边界、TTS 会话/参考/AEC 桥；迁移 `test_engine_integration.py`/`test_llm_correction.py`/`test_config_and_audio.py`/`test_core_components.py`/`conftest.py`
- [x] M12-6 脚本迁移/重跑：`simulate_demo.py`（8 场景/21 事件通过）、`verify_llm_correction.py`（4/4）、`verify_multi_voiceprint.py`（5/5）、`benchmark_stream.py`（5 case 通过，`bss_nonblocking=True`，`max_main_rtf_mean=0.0139`）、`verify_local_models.py`（8/8 通过，2026-12-29 重跑，含 `revision==1` 断言）；`run_microphone.py` 帮助更新
- [x] M12-7 端到端脚本使用 CPU 真实模型验证收敛超时覆盖（`overlap_join_timeout_ms=180000`/`tse_target_timeout_ms=120000`/`asr_task_timeout_ms=60000`，在报告 `engine_config` 如实记录）；重跑 6 场景
- [x] M12-8 文档同步 `README`、`docs/01`～`docs/10`、`docs/11`～`docs/14` 取代声明、`docs/15` 状态；真实 GPU/真机/真实 LLM/真实模型门禁保持 pending
- [x] M12-9 全量 `compileall` 与 `pytest` 重跑：`compileall` 通过、`pytest` 204 passed/4 skipped（覆盖率 76%，见 `artifacts/coverage.txt`、`docs/04` 与 `docs/15`）
- [!] M12-10 真实 TSE 残差消除标定、5 源真实 BSS、真实 MeloTTS/设备 AEC 回环、GPU/真机/LLM 门禁——**待目标硬件/服务，未完成**

## 当前结论

- 多声纹能力：注册库支持同一说话人多条模板（JSON v2，兼容 v1），TSE 支持多参考匹配与最佳模板 cue；本地真实 CPU smoke 验证跨音频同人 cosine=0.667、异人 0.067、多参考 TSE SI-SDR +15.61 dB。**真实多说话人麦克风/GPU 场景的阈值校准仍为 pending**，不得以样本 CPU smoke 替代真机门禁。
- LLM 转写纠错尾模块（M9）已完成代码、prompt、配置接入、自动化测试与 loopback mock 契约验证（4/4）；**真实 LLM 服务端效果/时延/可用性仍为 pending**，不得以 mock 结果宣称真实纠错精度。
- CPU 端到端参考数据（M12 重跑，真实权重 CPU 收敛超时覆盖，详见 `docs/08` 与 `docs/15`）：均不构成 GPU/真机门禁通过；真实残差消除质量、5 源 BSS 覆盖与 TTS 真机回环仍 pending。
- 真实模型部署：**未通过 GPU/真机发布门禁**，按 `docs/06` 第 11 节清单在 GPU/真机环境逐项验收后方可发布；CPU smoke/实测、LLM mock 验证与多声纹 CPU smoke 均不能替代。
