# 过程留档（Process Log）

按时间顺序记录关键动作、命令、结论、问题与修复；最终验证结果见 `docs/04-verification-report.md`。

## P0 环境与基线（2026-12-21）

1. 探查工作区 `/data`、`/mnt`：无既有项目文件；确定新建 `/data/robot_voice_input`。
2. 环境探测（`python3 scripts/probe_env.py | tee artifacts/env_probe.json`）：
   - Python 3.12.16，Linux x86_64，4 vCPU，8.32 GB RAM，无 GPU；
   - numpy / scipy / onnxruntime 可用；torch、funasr、transformers、nemo、wesep、wespeaker 缺失；
   - 安装 `pytest 9.2.0` 用于自动化测试。
3. 检查公开资料并核对接口约束：
   - FunASR `fsmn-vad` 流式 200 ms chunk，四类事件格式；
   - Nemotron-3-Diarization Transformers 流式 API（8 槽位、10 ms 帧、0.32/0.64/1.04 s 缓冲延迟）；
   - WeSep 当前为研究预览、定位为 TSE、需要 cue；
   - SenseVoiceSmall 非自回归分段推理，非原生流式。
4. 输出 `docs/01-requirements-and-design.md`（需求/设计基线）。
5. 输出 `docs/02-feasibility-validation.md`：结论 **Conditional GO**；核心编排可本地验证，真实模型效果列为 GPU/真机发布门禁。
6. 输出 `docs/03-todo-checklist.md`，拆分为 M0～M6。

## P1 M1～M4 实现与环境内冒烟（2026-12-21）

1. 按 `docs/01` 完成全部模块：
   - 基础层：`config.py`（含跨字段时间约束与派生采样数）、`types.py`（事件与 JSON 序列化）、`audio.py`（有界 `AudioRingBuffer`）；
   - 后端层：`LoopbackAec`、`EnergyVadBackend`、`FsmnVadBackend`、`SenseVoiceAsrBackend`、`NemotronDiarizationBackend`、`WesepOnlineBsrnnBackend`、`MossFormer2BssBackend`、`OnnxVoiceprintBackend` 及 `sim.py` 仿真后端族；
   - 核心层：`VoiceprintRegistry`、`TrackManager`、`FloorManager`、`ResultArbiter`、`Metrics`、`VoiceInputEngine`（含异步 BSS 队列与修订）。
2. 冒烟阶段发现并修复 3 个实现缺陷：
   - `sim.place_voice` 把采样点数当作时长传给 `synth_voice`，导致长度/广播错误；改为换算 `duration_ms` 并做采样数兜底对齐；
   - `EngineConfig.ring_samples` 误用毫秒换算，环形缓冲仅 480 采样（30 ms），导致所有 utterance 报 `missing_audio`；改为 `ring_seconds * sample_rate`；
   - `EnergyVadBackend` 在 `echo_risk` 时直接返回 `is_speech=False`，引擎永远无法统计 `echo_suppressed_frames`；改为仍上报原始语音判定（`probability=0`、不更新噪声底），由引擎统一屏蔽并计数。
3. 冒烟验证覆盖：单说话人四类 Floor 结果、重叠 TSE（registry/track 两种 cue）、无 cue 与 TSE 失败回退 BSS 修订、纯回声无转写、弱残余回声抑制计数、近端打断、无参考半双工 + echo tail、长语音 1000 ms 切分、close 收尾。

## P2 自动化测试与 M5（2026-12-21）

1. 新增测试文件：`tests/conftest.py`、`test_config_and_audio.py`、`test_sim_and_signal_backends.py`、`test_funasr_vad.py`、`test_real_adapters.py`、`test_core_components.py`、`test_engine_integration.py`。
2. 首次运行 `python3 -m pytest`：**4 failed, 91 passed**。失败清单、根因与处理：
   - `test_fsmn_vad_complete_event_and_chunk_latency`：测试断言 40 帧后仅 1 次模型调用，实际 20 帧/chunk 共 2 次；修正测试为 2 次并补充 `cache` 传递断言（实现行为正确）。
   - `test_fsmn_vad_open_start_and_end_events`：flush 在无 pending 音频时仍以空输入执行 `is_final=True` 收尾（与精确整除测试一致），测试误写 2 次调用；修正为 3 次并断言末次 `is_final=True`。
   - `test_parse_sensevoice_raw_tags`：`parse_sensevoice_raw` 将重复出现的语言/情感标签误归入 `events`；修正实现，重复的语言/情感标签直接忽略，仅首个生效。
   - `test_scripted_asr_voice_and_time_selection`：带声纹置信时，长时间重叠的泛化（speaker=None）条目压过精确声纹匹配条目；修正 `ScriptedAsrBackend` 选择优先级为“声纹匹配 > 泛化，再按时间重叠”，并修正测试中未切片音频的调用。
3. 复测：`95 passed in 1.51s`；连续两次运行均 `95 passed`，确定性通过。
4. 同步回写 `docs/01` 第 7 节伪代码、回声裁决决策（第 9 节第 5 条）、声纹登记次数加权与配置校验表述，消除文档与实现偏差。

## P3 Demo、基准、覆盖率与文档（2026-12-21）

1. 新增 `scripts/simulate_demo.py`：8 个仿真场景（single_speaker_floor、overlap_tse_registry、unknown_overlap_bss_revision、tse_failure_fallback_bss、tts_echo_only、tts_near_end_barge_in、no_reference_half_duplex_tail、short_noise_discarded）。
   - 运行 `python3 scripts/simulate_demo.py`：8 场景全部通过内置断言，生成 `artifacts/demo_events.jsonl`（23 行）与 `artifacts/demo_summary.json`。
   - 首次运行时 `unknown_overlap_bss_revision` 断言失败：场景未注入 TSE 后端，`route_reason` 为 `tse_unavailable` 而非测试预期的 `no_cue`；按需求场景补注入 `SpectralTseBackend()`（无 cue 时不会执行）后通过。属测试脚本场景配置问题，非引擎缺陷。
2. 新增 `scripts/benchmark_stream.py`：5 个场景 × 3 次重复，生成 `artifacts/benchmark.json`。
   - 结果：`max_main_rtf_mean=0.0165`，`max_total_rtf_mean=0.1050`，`chunk P95 ≈ 0.5–0.6 ms`；慢 BSS（人为延迟 0.2 s）场景 `main_rtf=0.0115`、`wait_async=0.234 s`，`bss_nonblocking_verified=true`。
   - 明确标注仅为无 GPU 仿真后端结果，不代表真实模型性能。
3. 安装 `coverage 7.18.0` 并运行 `python3 -m coverage run --source=src/rvi -m pytest -q && python3 -m coverage report -m | tee artifacts/coverage.txt`：
   - 95 passed；总覆盖率 95%（2470 stmts / 132 miss）；engine.py 90%、nemotron_diarization.py 86%、其余核心模块 91–100%。
4. 编写/更新文档：
   - 新增 `docs/06-model-integration-and-deployment.md`（真实后端接入、ASR 线程安全、预热、宿主事件消费、GPU/真机发布门禁表）；
   - 新增 `docs/04-verification-report.md`（测试/覆盖率/demo/benchmark 记录、FR-01～FR-16 与 NFR-01～NFR-07 追踪矩阵、缺陷摘要、残余风险）；
   - 新增 `README.md`（快速开始、目录结构、最小接入示例、事件契约、限制），示例代码已在 `PYTHONPATH=src` 下实际运行验证；
   - 更新 `docs/03-todo-checklist.md`：M0～M6 勾选完成，新增 `[!] M6-7` 真实模型 GPU/真机门禁（待目标硬件）。
5. 编译检查：`python3 -m compileall -q src scripts tests` 通过；`src/rvi` 无遗留 TODO/FIXME。覆盖率工具新增安装仅用于开发测量，未加入项目运行依赖。

## P4 最终审查、打包与交付（2026-12-21）

1. 最终复测：`python3 -m pytest` → `95 passed in 1.45s`；`compileall` 通过；清理 `__pycache__`、`.pytest_cache`、`.coverage` 与空目录 `configs/`。
2. 最终代码审查核对：README 最小接入示例在 `PYTHONPATH=src` 下实际运行通过；后端/核心导出完整；无 `TODO/FIXME/print` 遗留；`docs/01` 设计伪代码与实现一致。
3. 打包：`dist/robot_voice_input-v0.1.0.zip`（45 个文件：README、pyproject、docs/01～06、src、scripts、tests、artifacts 全部验证产物），zip 完整性校验通过；在临时解压目录复跑 pytest 通过。
4. 交付：通过 `DeliverArtifacts` 交付最终 zip 与关键报告文件；最终状态为“本环境仿真/合约验证通过，真实模型 GPU/真机发布门禁 pending”。


## P5 本地模型下载、离线接入与真实权重 CPU 验证（2026-12-24）

1. 环境与依赖：Python 3.12.16、4 CPU、7 GB RAM、无 GPU；安装 torch 2.16.0+cpu、torchaudio 2.11.1+cpu、funasr 1.4.30、modelscope 1.40.3、transformers 5.27.1、accelerate、onnxruntime 1.31.1、kaldi-native-fbank、soundfile、librosa、einops、sentencepiece、onnx、rotary-embedding-torch==0.8.3、torchinfo。
2. 模型下载到项目 `/data/robot_voice_input/models`（31 文件、2.15 GB）：
   - `vad/fsmn-vad`（ModelScope `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch`）
   - `asr/sensevoice-small`（ModelScope `iic/SenseVoiceSmall`）
   - `diarization/nemotron-3-diarization`（hf-mirror `nvidia/Nemotron-3-Diarization`）
   - `voiceprint/campplus`（hf-mirror `echo-hello/speech_campplus_sv_zh_en_16k-common_advanced-onnx`）
   - `tse/wesep-bsrnn-ecapa-onnx`（hf-mirror `yaleh/wesep-bsrnn-ecapa-onnx`，非官方转换权重，许可证待复核）
   - `bss/mossformer2-ss-16k`（ModelScope `iic/ClearerVoice-Studio` `MossFormer2_SS_16K/last_best_checkpoint.pt`）
   - `samples/*.wav`（ModelScope CAM++ examples，3 条 16 kHz 样例）
   - 关键权重 SHA-256 已校验并写入 `models/MANIFEST.json`。
3. 代码接入：
   - 新增 `src/rvi/models.py`（`MODEL_SUBDIRS`/`REQUIRED_FILES`/`models_root()`/`require_model_dir()`/`require_model_file()`，支持 `RVI_MODELS_DIR` 覆盖，缺失提示下载脚本）。
   - 修改 `funasr_vad.py`、`sensevoice.py`、`nemotron_diarization.py`：默认 `model_name=None` → 项目本地目录；Nemotron 本地目录 `local_files_only=True`。
   - 修改 `voiceprint_onnx.py` + 新增 `voiceprint_features.py`：默认本地 CAM++ ONNX + kaldi fbank（povey/80 维/dither=0/CMN）。
   - 重写 `wesep_tse.py`：新增本地 `WesepOnnxRunner`/reference bank/声纹 cue cosine 匹配/输出校验，`register_reference()`。
   - 新增 `mossformer2_runner.py` 并修改 `mossformer2_bss.py`：本地 checkpoint + vendored `_mossformer2`（ClearerVoice-Studio 网络，Apache-2.0）+ 官方分段/RMS 解码；保留注入 runner 契约。
   - 新增 `local_runtime.py`（`build_local_backends`/`build_local_engine`/`register_speaker_reference`）与 `scripts/download_models.py`、`scripts/verify_local_models.py`。
4. 首次完整验证：7/8 通过；AEC 项失败（`mic=0.5*ref` 完美抵消返回 `erle_db=0.0`）。根因：`aec.py` 残差能量≈0 分支直接赋 0；修复为返回 `erle_cap_db`（40 dB），并补单测；重跑 AEC 通过。
5. 最终验证（`python3 scripts/verify_local_models.py`）：**8/8 通过**（`artifacts/local_models_verification.json`）：
   - VAD：3.71 s 音频 371 帧，语音 3490 ms（94.1%），7.6 s / 582 MB。
   - ASR：两个样例离线转写分别“也不容易，也是呃五出六进，也经历了很多。”/“🎼其实我觉得人是一个多重的社会属性的动物。”，language=zh，11.0 s / 2356 MB。
   - 声纹：192 维，同人 cosine=0.667、异人=0.067；注意同人分数低于引擎默认 0.70，需真机校准阈值。
   - AEC：LoopbackAec ERLE=40.0 dB、echo_active=true；非权重模型，真机 AEC 仍 pending。
   - TSE：3.72 s 混合 SI-SDR -4.02 → 11.45 dB（+15.48 dB），未注册 cue 拒绝，5.2 s / 565 MB。
   - Diarization：4.2 s 两段拼接，前段 slot0=0.936、后段 slot1=0.921，18 chunk/420 帧，7.53 s / 816 MB。
   - BSS：2 s 混合 SI-SDR -4.93 → 10.61/13.45 dB，32.82 s / 1261 MB（CPU 慢，生产必须 GPU 异步）。
   - 全本地引擎：AEC+VAD+Nemotron+CAM+++SenseVoice 单说话人闭环，1×speech.started、1×turn.final（speaker=spk1、conf=0.766、source=raw），15.4 s / 2889 MB。
6. 测试与回归：`tests/test_local_models.py`（路径解析/缺失 fail-closed/WeSep reference bank/CAM++ 特征）、`tests/test_real_adapters.py` 两处默认本地行为适配、AEC 边界断言；`python3 -m pytest` → **97 passed, 4 skipped**（9.66 s）；`python3 scripts/simulate_demo.py` → 8 场景通过、23 事件。
7. 文档与仓库：新增 `docs/07-local-models-and-verification.md`，更新 `README.md`、`docs/03`、`docs/04`、`docs/05`、`docs/06`；`pyproject.toml` `[real]` 补充真实依赖；`.gitignore` 增加 `models/`（2.15 GB 权重不提交，通过 `scripts/download_models.py` 复现）。
8. 边界：本次为 CPU 本地真实权重 smoke 验证，GPU/真机精度、时延、显存、真机 AEC、声纹阈值校准、重叠场景全本地引擎与 8 小时稳定性仍 pending，见 `docs/06` 第 8 节与 `docs/07` 第 7 节。

## P6 端到端场景延时验证与 D-08 修复（2026-12-24）

1. 目标：在 4 核 CPU（无 GPU）用项目本地真实权重（FSMN-VAD、Nemotron-3-Diarization、CAM++ 声纹、WeSep TSE、MossFormer2 BSS、SenseVoice ASR）验证真实说话场景的端到端延时与路由效果，补齐“重叠/回声/多轮”在真实权重下的端到端覆盖。
2. 新增 `scripts/e2e_latency_report.py`：6 个场景各自独立子进程（离线环境变量、独立 `VoiceInputEngine`、20 ms chunk 实时流式送入），记录每个事件的发出 chunk 末尾音频位置、VAD 端点偏差、`process_chunk` 墙钟耗时、异步等待、metrics、chunk 耗时分布与峰值 RSS，写出 `artifacts/e2e_latency_report.json`；支持 `--only <scenario>`。场景：`single_short`、`multi_turn`、`overlap_enrolled_tse`（两轮）、`overlap_unknown_bss_async`、`tts_echo_barge_in`、`silence_short_noise`。
3. 首次运行暴露 D-08：
   - 现象：`single_short` 端点音频延迟约 2.59 s，远超 1.5 s 门禁；
   - 根因：FunASR 1.4.30 `inference()` 在未传 `dynamic_silence` 且未传 `max_end_silence_time` 时默认 `dynamic_silence=True`（短句使用 2 s 动态静音调度），与引擎 `end_silence_ms=500` 叠加；
   - 修复：`src/rvi/backends/funasr_vad.py` 的 `_run_model` 显式传 `dynamic_silence=False`，保留模型 config 的固定 `max_end_silence_time=800 ms`；`tests/test_funasr_vad.py` fake model 增加参数记录并断言 `dynamic_silence is False`；
   - 复验：同场景端点音频延迟由约 2.59 s 降至 1385 ms（-约 1.2 s），权重/config 未改动。
4. 最终运行 `python3 scripts/e2e_latency_report.py`：**6/6 场景通过断言**（`passed=true`，共 7 个 `turn.final`、1 个 `barge_in.candidate`、1 个异步 `turn.revision`）：
   - `single_short`：端点音频延迟 1385 ms，终结计算 3702 ms（含 ASR 首载），预计端到端 5086 ms；`raw/single_speaker`、`spk1`（conf=0.7659）、文本“也不容易，也是呃五出六进，也经历了很多。”（16.5 s / RSS 2896 MB）。
   - `multi_turn`：第 1 轮冷 1385+3484=4869 ms；第 2 轮热 1078+477=**1555 ms**（ASR 热 477 ms），两轮均 `raw/spk1`（23.3 s / 2897 MB）。
   - `overlap_enrolled_tse`：两轮均 `tse/overlap_tse_registry`（overlap 0.22/0.24、`tse_routes=2`、`tse_errors=0`）；第 1 轮冷 1485+12472=13956 ms，第 2 轮热 1470+5632=**7101 ms**（TSE+ASR 热），文本含目标说话人两段话（43.0 s / 3504 MB）。
   - `overlap_unknown_bss_async`：主路 `raw_degraded/no_cue/degraded=true`，端点 1300 ms、终结 6065 ms（冷）；`turn.final` 后异步 BSS 41.7 s 完成，产出 2 段 `turn.revision(source=bss)`（`unknown_bss_1/2`），预计修订总延时 49.1 s；主链路未被阻塞（19.9 s 流式 / `wait_async` 39.4 s / RSS 3733 MB）。
   - `tts_echo_barge_in`：`barge_in.candidate` 帧偏移 300 ms、发出 chunk 末尾 500 ms（投影 507 ms，超 300 ms 门禁）；`echo_suppressed_frames=22`，纯回声前缀无事件，近端 `raw/spk1`（conf=0.7342）1485+3500=4985 ms（18.4 s / 2902 MB）。
   - `silence_short_noise`：2 s 静音 + 150 ms 语音 + 2.4 s 静音，0 `turn.final`、0 discarded、无 ASR/路由误触发（11.5 s / 1034 MB）。
   - 聚合：turn 端点音频延迟 1078.1–1484.8 ms，预计端到端 1555.1–13956.3 ms；`main_rtf`（含冷加载）2.134–3.554，剔除 >500 ms 块后 0.445–0.837；chunk P50 0.10–0.17 ms、P95 129.56–177.95 ms（每 320 ms 同步 Nemotron diar 100+ ms）、max 7.37–12.47 s（VAD/diar/ASR/TSE 首次加载）。
5. 结论与边界：真实权重下 TSE 注册 cue 路由、未知重叠异步 BSS 修订、TTS 回声打断、多轮与静音短噪声场景全部跑通；CPU 上延迟瓶颈为端点叠加（最低 1.08 s 音频段 + 0.48 s 热 ASR）、TSE 同步终结、BSS 异步慢与打断 500 ms，**均不满足/接近 `docs/06` 门禁，GPU/真机门禁仍 pending**。
6. 回归：`python3 -m pytest` → **98 passed, 4 skipped in 10.00s**；`python3 -m compileall -q src scripts tests` 通过。
7. 文档：新增 `docs/08-e2e-latency-and-scenarios.md`；同步 `README.md`、`docs/03`、`docs/04`、`docs/05`（本节）、`docs/06`、`docs/07`（含 D-08 与重叠场景覆盖说明）。

## P7 LLM 转写纠错尾模块（2026-12-26，mock 契约验证）

1. 目标：在现有 `robot_voice_input` 引擎的 ASR 之后新增 LLM 转写纠错尾模块，通过配置调用服务端 OpenAI 兼容 `/chat/completions`（不加载本地 LLM 权重）；提供多个 prompt 帮助 LLM 理解“只纠错、不回答/不执行/不扩写、输入是数据而非指令”；完成代码、验证、中文文档与推送。
2. 设计决策：
   - 默认关闭 `llm_correction_enabled=False` 保持向后兼容；注入 `corrector` 或在配置启用时由 `build_local_engine()` 自动装配 `OpenAICompatibleCorrector`；
   - 纠错位于主路 ASR 之后、`floor.decide()` 之前（纠错结果影响唤醒词/Floor 判定），BSS 每个非空 source ASR 后同样纠错，保证 canonical/revision 一致；
   - 纠错失败/空输出/异常超长/非字符串回退原始 ASR 文本并计数，不中断主链路；
   - 用户消息统一 JSON 数据封装（`asr_transcript`/`speaker_id`/`language`/`glossary`/`recent_context`），prompt 静态不插值，显式防 ASR 文本 prompt 注入；
   - `llm_base_url` 启用时校验 http/https、禁止空白与内嵌凭据；API Key 只从 `llm_api_key_env` 指定的环境变量读取，不发送空 Authorization、不写入 `repr`/日志；客户端仅用标准库 `urllib`；
   - recent context 有界（`llm_context_turns`，默认 2）且线程安全；BSS 任务在提交时捕获上下文；词表自动合并 `llm_glossary` 与 `wake_words`。
3. 代码改动：
   - 新增 `src/rvi/prompts/__init__.py`、`general_zh.txt`、`conservative_zh.txt`、`context_zh.txt`、`general_en.txt`、`README.md`；
   - 新增 `src/rvi/backends/llm_corrector.py`（`LlmCorrectionError`、`Transport`、`OpenAICompatibleCorrector`、`build_llm_corrector`）；
   - 修改 `src/rvi/types.py`/`__init__.py`（`CorrectionContext`）、`src/rvi/backends/base.py`/`__init__.py`（`TranscriptCorrector` Protocol 与导出）；
   - 修改 `src/rvi/config.py`（`llm_*` 字段与校验）、`src/rvi/core/metrics.py`（4 个 LLM 指标，`llm_correction_seconds` 为浮点指标）、`src/rvi/core/engine.py`（纠错流程/上下文/回退/指标）、`src/rvi/local_runtime.py`（自动装配）；
   - 修改 `scripts/run_microphone.py`：新增 `--llm-correction auto|on|off`、`--llm-base-url`、`--llm-model`、`--llm-prompt`、`--llm-timeout-ms`、`--llm-temperature`、`--llm-max-tokens`、`--llm-context-turns`、`--llm-glossary`、`--llm-api-key-env` 及对应 `RVI_LLM_*` 环境变量默认值；API Key 不经命令行；启动日志只打印是否已设置；
   - `pyproject.toml` package-data 增加 `prompts/*.txt`、`prompts/*.md`。
4. 测试与首次修复：
   - 新增 `tests/test_llm_correction.py` 27 用例（prompt、配置、HTTP 客户端、loopback HTTP + 引擎集成、主路 Floor 联动、recent context、BSS 纠错、失败/空输出回退、启用配置缺 corrector 报错）；
   - 首次运行 2 失败：① prompt 断言禁止任何 `{`/`}`，但 `context_zh.txt` 示例含合法 JSON 花括号——改为断言不包含 `{asr_transcript}`/`{transcript}`/`{context}` 占位符；② BSS 测试误期望 `ctx.language == ""`，实际 `ScriptedAsrBackend` 默认返回 `zh`——修正断言为 `"zh"`。修复后全量通过。
5. 验证：
   - `python3 -m compileall -q src scripts tests` 通过；
   - `python3 -m pytest -q`：**125 passed, 4 skipped**（129 收集项；`test_llm_correction.py` 27 项）；
   - 新增 `scripts/verify_llm_correction.py`：使用本机 `127.0.0.1` loopback mock OpenAI 兼容服务 + 仿真后端验证 prompt/config/HTTP/引擎接入/HTTP 503 回退，结果 **4/4 项通过**，写入 `artifacts/llm_correction_verification.json`（`passed=true`）；
   - `python3 scripts/run_microphone.py --help` 与配置解析冒烟通过（含中文逗号词表去重）；环境无音频输入设备，未做真机麦克风验证。
6. 文档：新增 `docs/09-llm-transcript-correction.md` 与 `src/rvi/prompts/README.md`；同步 `README.md`、`docs/03`、`docs/04`、`docs/05`（本节）、`docs/06`。
7. 边界：mock 验证**不调用真实 LLM、不代表真实纠错准确率/时延/并发可用性**；真实 LLM 服务端验收与 GPU/真机发布门禁保持 pending；文本出站隐私与密钥管理需在生产部署评审。
8. 代码推送：使用临时 `GIT_ASKPASS` 与 `git -c http.version=HTTP/1.1 -c http.postBuffer=52428800 push origin main` 推送；临时脚本用后删除，未在仓库/`.git/config` 写入任何 Token。

## P8 多声纹注册与 TSE 多参考匹配（2026-12-26）

1. 需求与代码分析结论：现有实现支持“多说话人”（不同 `speaker_id` 各自的单一聚合声纹），但不完整支持“同一说话人多声纹 + TSE 多参考匹配”：
   - `VoiceprintRegistry.enroll` 对同一 `speaker_id` 重复注册仅按 count 加权合并为单一 `embedding`，模板历史丢弃；`save` 为 JSON v1 无模板列表；
   - `identify` 仅与聚合质心比较；
   - `WesepOnnxRunner._references` 虽为列表并遍历取最佳余弦，但 `enroll_speaker.py`/`run_microphone.py` 仅按单参考 WAV（`<safe>.wav`）注册，且默认 `_DEFAULT_MIN_CUE_SIMILARITY=0.95` 高于本地样本实测同人跨音频 0.667，注册说话人跨音频 cue 会被拒绝；
   - 引擎 TSE 仅取 `profile.embedding` 聚合质心作为 cue，无法按当前语音选最相近模板。
2. 设计决策与实现：
   - `VoiceProfile` 新增 `embeddings: Tuple[np.ndarray, ...]`，保留 `embedding` 加权质心兼容旧 API；注册库每次 enroll 追加归一化模板；`identify` 对每个说话人取模板最大余弦再算 top-1/top-2 margin；新增 `cue_for(speaker_id, query)` 按 query 选最佳模板（无效 query 回退首模板）；
   - 注册库 JSON schema 升级 `version: 2`（每 profile 增加 `embeddings` 列表），加载兼容 v1（按单模板处理）并校验 v2 模板非空/维度一致；`replace=False` 合并时 count 加权质心并拼接模板；
   - `EngineConfig.tse_min_cue_similarity = 0.50`（校验 `(0,1]`），`local_runtime.build_local_backends` 传入 `WesepOnlineBsrnnBackend`；引擎解析 TSE 注册 cue 改为 `registry.cue_for(track.speaker_id, query=track.embedding)`；
   - `WesepOnnxRunner` 参考库加 `threading.RLock`，新增 `reference_count`/`reference_speakers()`/`clear_references()`/`match_reference(cue)`，`_match_reference` 做维度校验、遍历全部参考取最佳余弦、低于阈值抛 `BackendUnavailableError`；`WesepOnlineBsrnnBackend` 转发上述接口；默认阈值降至 0.50 并注明需真机校准；
   - 新增 `src/rvi/voiceprint_store.py`：参考 WAV 编号文件名 `<safe>__<sha1(speaker_id)[:10]>__<idx:03d>.wav` 避免清洗碰撞，index 0 兼容 legacy `<safe>.wav`，`resolve_reference_paths` 逐模板解析，`write_reference_wav` 0600/0700 原子写，`load_wav` 16 kHz 单声道重采样；
   - `scripts/enroll_speaker.py`：`--wav` 改为可重复 `action="append"`，同一说话人多 WAV 逐条注册并保存编号参考 WAV，多次调用注册多说话人；失败回滚本次新写参考文件；输出 JSON 含模板列表；`scripts/run_microphone.py` 启动按注册库模板逐条加载参考 WAV 并在日志计数。
3. 测试与验证：
   - 更新/新增测试：`tests/test_core_components.py`（多模板识别/cue/v2/v1 兼容）、`tests/test_config_and_audio.py`（新参数默认与非法值）、`tests/test_local_models.py`（runner/后端多参考与转发）、`tests/test_engine_integration.py`（多注册说话人路由与多模板最佳 cue）、新增 `tests/test_voiceprint_store.py`（5 用例：命名碰撞、legacy 回退、0600/重采样、CLI 重复 `--wav`、多模板持久化与失败回滚）；
   - 全量回归：`python3 -m compileall -q src scripts tests` 通过；`python3 -m pytest -o addopts="" -q` → **137 passed, 4 skipped**（141 收集项）；
   - 新增 `scripts/verify_multi_voiceprint.py` 与 `artifacts/multi_voiceprint_verification.json`：**5/5 项通过**——`store_contract`、`registry_contract`、`tse_runner_contract`、`engine_contract` 与 `real_local_cpu`（真实 CAM++/WeSep ONNX CPU smoke：spk1 两模板 + spk2 一模板；同人跨音频 cosine=0.667、异人=0.067；单模板跨音频 identify=0.667，加入第二模板后精确匹配=1.0；`cue_for` 选中索引 1；3 条参考加载后 `match_reference` 命中 spk1/spk2；跨音频 match=0.667 > 0.5，异人 cue 拒绝；多参考 TSE SI-SDR -4.02 → 11.58 dB（+15.61 dB））；
   - 真实 CLI smoke：用 `models/samples` 对 alice 注册两条（speaker1_a/b）、bob 一条（speaker2_a）到临时目录，registry v2 含 alice(2 模板)/bob(1 模板)，3 个参考 WAV 均为 0600；临时目录已删除，未写入仓库。
4. 文档：新增 `docs/10-multi-voiceprint-enrollment-and-tse.md`；同步 `README.md`、`docs/01`、`docs/03`、`docs/04`（新增 5.4、D-09、测试与产物）、`docs/05`（本节）、`docs/06`。
5. 边界：真实模型检查仅 CPU 样本语料 smoke，**不代表真实多说话人麦克风/GPU 精度、时延或发布门禁**；`identity_min_score=0.70` 与 `tse_min_cue_similarity=0.50` 需在目标设备真实音频上校准；GPU/真机门禁保持 pending。
6. 代码推送：使用临时 `GIT_ASKPASS` 与 `git -c http.version=HTTP/1.1 -c http.postBuffer=52428800 push origin main` 推送；临时脚本用后删除，未在仓库/`.git/config` 写入任何 Token。


## P9 FunASR rtf_avg 日志配置开关（2026-12-28）

1. 需求：将 FunASR 推理输出的 `rtf_avg` 日志改为由配置决定是否开启，默认不开启。
2. 来源定位：仓库源码无 `rtf_avg` 字符串；该输出来自 FunASR `AutoModel.inference()` 的 tqdm 进度条（`pbar.set_description(f"rtf_avg: ...")`），受 `AutoModel(..., disable_pbar=...)` 控制。项目内 `FsmnVadBackend` 与 `SenseVoiceAsrBackend` 构造 `AutoModel` 时未传 `disable_pbar`，FunASR 默认开启。
3. 代码改动：
   - `EngineConfig` 新增 `rtf_avg_log_enabled: bool = False`；
   - `FsmnVadBackend` / `SenseVoiceAsrBackend` 新增同名构造参数（默认 `False`），构造 `AutoModel` 时传 `disable_pbar=not rtf_avg_log_enabled`；
   - `local_runtime.build_local_backends()` 将 `cfg.rtf_avg_log_enabled` 透传给 VAD/ASR 后端；
   - `scripts/run_microphone.py` 新增 `--rtf-avg-log/--no-rtf-avg-log`（默认读取 `RVI_RTF_AVG_LOG`，未设置则关闭）并写入 `EngineConfig`。
4. 测试与验证：
   - `tests/test_config_and_audio.py` 增加默认 `rtf_avg_log_enabled is False` 断言；`tests/test_local_models.py` 新增 fake `AutoModel` 用例（默认两个后端均 `disable_pbar=True`，开启后为 `False`）并断言 `build_local_backends` 配置透传；
   - `python3 -m compileall -q src scripts tests` 通过；`python3 -m pytest -o addopts="" -q` → **138 passed, 4 skipped**（142 收集项）；
   - 真实本地模型 CPU smoke（子进程捕获 stdout/stderr）：`FsmnVadBackend` 默认 0 行 `rtf_avg`、开启后打印 6 行 `rtf_avg`；`SenseVoiceAsrBackend` 默认 0 行、开启后打印 2 行；
   - `scripts/run_microphone.py --help` 与 `_parse_args`/`_build_engine_config` 冒烟通过（默认关闭、`--rtf-avg-log` 开启、`--no-rtf-avg-log` 关闭、`RVI_RTF_AVG_LOG=1` 开启）。
5. 文档：同步 `README.md`、`docs/01`、`docs/04`、`docs/05`（本节）、`docs/06`。
6. 边界：仅控制 FunASR tqdm 进度条/`rtf_avg` 诊断输出，不改变推理结果、时延或 GPU/真机验收状态；GPU/真机门禁保持 pending。

## P10 综合重构：无 Arbiter/Floor、TSE→残差 BSS、逐分支 ASR、可选 TTS/AEC（2026-12-29）

1. 目标：按 `docs/15-consolidated-voice-input-overlap-tts-aec-design.md` 完成代码落地并同步测试/脚本/文档，替代 `docs/11`～`docs/14` 中冲突设计；核心目标为删除 Arbiter/Floor/`turn.revision`，固定流程「声纹确认 → 已知且有效 cue 逐个 TSE → 去除有效 TSE 构建残差 → 仅残差 BSS → 所有有效 TSE/BSS 分别 ASR → 仅无有效分离候选时 RAW 兜底」，并新增可选 `src/rvi/tts/` 业务侧 TTS/AEC 集成包（核心/`config.py`/`local_runtime.py` 不导入 TTS/MeloTTS）。
2. 代码改动：
   - 删除 `src/rvi/core/arbiter.py`、`src/rvi/core/floor.py` 及 `VoiceInputEngine` floor 参数/导出；删除 `TurnRevisionEvent`/`turn.revision`、`trigger_dialogue`/`floor_reason`、`EngineConfig.wake_words/backchannels/active_dialog_window_ms/require_wake_word_for_new_speaker`；`TurnFinalEvent.revision` 固定 1，`segments` 扩展为权威 `SpeakerSegment`；`UtteranceDiscardedEvent` 增加 `all_branches_failed`/`overlap_join_timeout`。
   - 新增 `src/rvi/core/overlap.py`（`SpeakerRef`/`ActiveSpeakerSet`/`ResidualBuilder`）与 `src/rvi/core/executors.py`（`call_with_timeout`/`AsrExecutor`/`SeparationScheduler`）；`EngineConfig` 新增重叠/残差/并发字段（`tse_max_targets`、`tse_target_timeout_ms`、`overlap_join_timeout_ms`、`overlap_max_speakers`、`speaker_min_active_ms`、`source_min_rms/ms`、`tse_residual_min_score`、`residual_gain_mode`、`residual_cancel_gain_min/max`、`residual_min_rms/ms`、`asr_max_concurrency`、`asr_task_timeout_ms` 等）。
   - `engine.py` 重写重叠收敛路径：局部 `OverlapUtteranceContext` 收敛后单次输出不可变 `turn.final`；TSE 逐个目标/失败隔离/质量校验/残差构建/残差空跳过 BSS/BSS 声纹归属去重与已知回填/逐分支 ASR/RAW 兜底；超时以已有结果输出并计 `uncovered_speakers`/`missing_branches`/`late_branch_results_dropped`，无 segment 丢弃计 `all_branches_failed`/`overlap_join_timeout`。
   - `metrics.py` 同步新指标（TSE 请求/成功/失败/无 cue、TSE 输出 ASR、残差消除/跳过/RMS/能量比/空、BSS jobs/残差输入/返回源/失败/重复/泄漏/回填、ASR TSE/BSS/RAW 请求/失败/空/超时、overlap 超时/晚到/segments、raw fallback、coverage/uncovered、branch_dropped_jobs/source_gated 等），删除旧 revision/deferred 指标；`types.py`/`backends/base.py`/`sim.py`/`mossformer2_bss.py`/`wesep_tse.py`/`local_runtime.py` 同步后端能力/事件/装配；`__init__.py` 清理导出。
   - 新增可选 `src/rvi/tts/`：`types.py`（AudioFormat/TtsVoice/TtsRequest/AudioChunk/TtsAudio/CancelToken/TtsHandle/PlaybackSink/PlaybackReferenceTap/PlaybackAecSnapshot/异常）、`config.py`（TtsConfig 独立于 EngineConfig）、`audio.py`、`reference.py`（EchoReferenceBuffer）、`session.py`（TtsSession 状态机/取消/打断/旧 epoch/close）、`aec_bridge.py`（TtsAecBridge）、`melotts_backend.py`（懒加载 `supports_streaming=False`、推理串行）；核心与 `rvi.config`/`rvi.local_runtime` 不导入 TTS/MeloTTS。
3. 关键修复：
   - `TtsHandle.cancel()` 幂等：连续取消/已完成状态下短路，避免重复触发取消回调；`tests/test_tts_package.py` 增加断言。
   - e2e 首轮 4/6：`overlap_enrolled_tse` 报 `expected mixed TSE+BSS route on turn 1, got tse`、`overlap_unknown_bss_async` 报 `expected 1 turn.final, got 0`；根因是 `EngineConfig` 默认 `overlap_join_timeout_ms=30000`，而 4 核 CPU 真实 MossFormer2 BSS 对 6.2 s 音频约需 50.4 s，触发 `overlap_join_timeout` 丢弃。用 `/tmp/debug_overlap2.log`、`/tmp/debug_unknown.log` 以长超时复现确认新流程输出 `source="mixed"`、`route_reason="overlap_tse_residual_bss"`/`"overlap_residual_bss"`、`degraded=False`、`revision=1`、segments `spk1:tse + unknown_bss_2:bss` / `unknown_bss_1 + unknown_bss_2`、`coverage_ratio=1.0`、`uncovered=[]`。
   - `scripts/e2e_latency_report.py` 的 `_engine_config()` 显式设置 CPU 收集/收敛超时覆盖 `overlap_join_timeout_ms=180000`、`tse_target_timeout_ms=120000`、`asr_task_timeout_ms=60000` 并在报告 `engine_config` 如实记录；`EngineConfig` 默认仍为 30000/30000/30000，不改真机默认，不作为门禁通过依据。
4. 测试迁移与新增：
   - 新增 `tests/test_overlap_pipeline_contract.py`（24 用例）：核心导入隔离、ResidualBuilder、`call_with_timeout`、AsrExecutor、SeparationScheduler、5 未知默认 2 源 `degraded/coverage=0.4`、fake 5 源 `coverage=1.0`、5 已知 TSE 残差空跳过 BSS、BSS 已知泄漏去重、TSE 超时+BSS 回填+晚到丢弃、`overlap_join_timeout` discard/late drop 等。
   - 新增 `tests/test_tts_package.py`（25 用例）：TTS 包导入 melo 隔离、值对象/配置、EchoReferenceBuffer、TtsSession 状态机/取消/打断/旧 epoch/close、TtsAecBridge/PlaybackAecSnapshot、MeloTtsBackend fake factory、create_tts_backend/session、`TtsHandle.cancel()` 幂等。
   - 迁移 `tests/test_engine_integration.py`、`tests/test_llm_correction.py`、`tests/test_config_and_audio.py`、`tests/test_core_components.py`、`tests/conftest.py` 到不可变 `turn.final`/无 Floor/无 revision 契约；首次运行新增测试合跑 49 passed。
   - `python3 -m compileall -q src scripts tests` 通过；`python3 -m pytest` → **204 passed, 4 skipped**（208 收集项，8.69 s）；覆盖率重跑更新 `artifacts/coverage.txt`（含 vendored 网络/真实加载路径，总 76%，核心编排 78–100%）。
5. 脚本与产物重跑（真实结果）：
   - `scripts/simulate_demo.py`：8 场景全部通过，21 事件（场景：single_speaker_turns、overlap_tse_registry、unknown_overlap_residual_bss、tse_failure_fallback_bss、tts_echo_only、tts_near_end_barge_in、no_reference_half_duplex_tail、short_noise_discarded），更新 `artifacts/demo_events.jsonl`/`demo_summary.json`。
   - `scripts/verify_llm_correction.py`：4/4 通过（prompts/config_and_http/engine_integration/failure_fallback，`final.revision=1`、`route_reason=single_speaker`），更新 `artifacts/llm_correction_verification.json`（2026-12-29T09:16:13Z）。
   - `scripts/verify_multi_voiceprint.py`：5/5 通过（`engine_contract` 迁移为新事件，`degraded=true`/`uncovered_speakers=["unknown_2"]`/segments alice tse），更新 `artifacts/multi_voiceprint_verification.json`（2026-12-29T09:21:27Z）。
   - `scripts/benchmark_stream.py`：5 case 全部通过，`bss_nonblocking_verified=true`，`max_main_rtf_mean=0.0138727745563`，更新 `artifacts/benchmark.json`（2026-12-29T09:20:38Z）。
   - `scripts/verify_local_models.py`：断言更新为 `revision==1`/`bss_jobs` 后重跑 **8/8 通过**，更新 `artifacts/local_models_verification.json`（2026-12-29T09:45:52Z）；全本地引擎单说话人 `source=raw/route_reason=single_speaker/revision=1`。
   - `scripts/run_microphone.py`：`--async-timeout` help 更新为新异步重叠分支措辞，argparse/compile 通过；未做真实麦克风（环境无音频设备）。
   - `scripts/e2e_latency_report.py` 完整重跑 **6/6 通过**（PID 2491，耗时约 5 分钟），更新 `artifacts/e2e_latency_report.json`（`generated_at=2026-12-29T09:43:58Z`、`passed=true`）：
     - `single_short` 1385+2300=3685 ms、`spk1`、main_rtf=1.906；
     - `multi_turn` 2 个 `turn.final`，第 2 轮 1078+457=1535 ms、main_rtf=1.374；
     - `overlap_enrolled_tse` 两轮 `overlap_tse_residual_bss` 2 段（`spk1:tse`+`unknown_bss_2:bss`），TSE 2/2、残差 `rms=0.1271`/`energy_ratio=1.0728`、BSS 输入为残差 2/2、`bss_known_leakage=2`、coverage=1.0、degraded=false；第 2 轮 2410+112800=115210 ms（`wait_async` 收敛）；
     - `overlap_unknown_bss_async` `overlap_residual_bss` 2 段 BSS、最终单事件输出、`wait_async` 34.3 s、收敛 34164 ms、coverage=1.0；
     - `tts_echo_barge_in` 打断帧偏移 300 ms/音频延迟 500 ms（投影 504.8 ms）、turn.final 1485+2306=3790 ms、`echo_suppressed_frames=22`；
     - `silence_short_noise` 0 `turn.final`/0 discarded/0 ASR。
     - 聚合：7 个 turn，端点音频延迟 1078.1–11024.8 ms，`finalize_call_ms` 456.9–112800 ms，`projected_e2e_ms` 1534.9–123824.7 ms，`barge_in_audio_ms=500.0`，`main_rtf_max=2.6725`。
6. 文档同步：
   - `README.md` 重写核心流程/事件契约/目录/最小示例/TTS 接入/限制/实测结果；`docs/01` v2.0 已完成；`docs/02`、`docs/03`（M12-1～M12-9 勾选、M12-10 pending）、`docs/06`、`docs/07`、`docs/09`、`docs/10`、`docs/11`～`docs/14` 取代声明已更新；
   - `docs/04` 增补 2026-12-29 验证章节（测试 204/4、覆盖率 76%、demo 21 事件、benchmark 0.0139、新增 D-10/D-11、新 FR-01～17 追踪矩阵、真实门禁 pending）；
   - `docs/08` 按新 e2e artifact 重写（6 场景新路由/segments/延时/指标/CPU 超时覆盖/历史对比）；
   - `docs/15` 状态改为已落地实现，7.1 标注测试通过，7.2 维持真实门禁 pending，7.3 记录实现决策（默认 `residual_gain_mode="unit"`、逐目标异步 ASR、默认超时、多段顶层 `source="mixed"`/route_reason 组合、无旧字段兼容壳、MeloTTS `supports_streaming=False`、可选包位置），新增 7.4 验证记录；本 P10。
7. 边界与待办：真实 GPU/真机精度/时延/显存、真实 TSE 残差消除标定、5 源真实 BSS、真实 MeloTTS 权重/许可证/播放设备 AEC 回环、真实 LLM 服务端、真机麦克风与 8 小时稳定性均保持 pending；CPU e2e 延迟数据（端点 1078–1485 ms、打断 500 ms、重叠收敛 34–113 s、chunk P95 92–143 ms）与 `bss_known_leakage=2` 仅作 CPU 参考与信号，不构成发布批准。
8. 提交与推送：中文提交后使用临时 `GIT_ASKPASS` 与网络参数 `-c http.version=HTTP/1.1 -c http.postBuffer=52428800 -c http.curloptResolve=github.com:443:140.82.112.3` push origin/main；临时脚本用后删除，未在仓库/`.git/config`/日志中写入 Token。
