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

