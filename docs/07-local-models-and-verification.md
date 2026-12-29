# 本地模型下载与验证报告

- 日期：2026-12-24
- 范围：将全部模型型功能模块的权重下载到项目 `models/`，后端默认离线加载项目本地模型，并在当前环境完成真实权重 CPU 推理 smoke 验证。
- 重要边界：本文结果均为 **CPU 本地模型 smoke 验证**（真实权重、真实推理、小样本），**不是** GPU/真机发布门禁验收；精度、P50/P95 时延、显存、真机 AEC、8 小时稳定性仍按 `docs/06` 第 8 节保持 pending，严禁以本文替代。端到端说话场景延时验证（6 场景，真实权重）见 `docs/08-e2e-latency-and-scenarios.md` 与 `artifacts/e2e_latency_report.json`，同样只是 CPU 参考数据。

## 1. 结论摘要

- 全部 6 个模型型模块 + 3 个示例音频已下载到 `/data/robot_voice_input/models`（共 31 个文件、2.15 GB），关键权重 SHA-256 与来源记录在 `models/MANIFEST.json`，`scripts/download_models.py --verify` 校验通过。
- 所有模型后端（FSMN-VAD、Nemotron-3-Diarization、CAM++ 声纹、WeSep TSE、MossFormer2 BSS、SenseVoice ASR）在未显式传模型参数时，默认从 `<project>/models`（或 `RVI_MODELS_DIR`）加载；缺失时抛出 `BackendUnavailableError` 并在错误中提示运行下载脚本，不自动联网下载。
- 8 项验证（VAD、ASR、声纹、AEC、TSE、Diarization、BSS、全本地引擎闭环）全部通过，结果见 `artifacts/local_models_verification.json`。
- AEC 仍为宿主 DSP 语义：`LoopbackAec` 不是权重模型；真机 AEC 仍 pending。验证过程中发现并修复了 `LoopbackAec` 在“完美抵消（残差≈0）”时 ERLE 误报 0 dB 的边界缺陷（现返回 ERLE 上限 40 dB）。
- 重要发现：CAM++ 示例音频同人 cosine=0.667，低于引擎默认 `identity_min_score=0.70`；验证中的注册库检查使用 0.50 仅证明功能链路，**上线前必须用真机/领域音频校准阈值**。
- 已知风险：WeSep TSE 使用 hf-mirror 上的非官方 ONNX 转换权重，许可证需发布前复核；其输入为参考波形，本地 runner 通过声纹 embedding 匹配已注册参考音频，未注册 cue 会拒绝并让引擎回退 BSS。

## 2. 模型清单

| 模块 | 本地路径 | 来源 | 权重文件 / 大小 | 关键 SHA-256 |
|---|---|---|---|---|
| VAD | `models/vad/fsmn-vad/` | ModelScope `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | `model.pt` 1,721,366 B + config/mvn/README | `b3be75be...a4255fc5` |
| ASR | `models/asr/sensevoice-small/` | ModelScope `iic/SenseVoiceSmall` | `model.pt` 936,291,369 B + config/bpe/tokens | `833ca2dc...6204a3ea` |
| Diarization | `models/diarization/nemotron-3-diarization/` | hf-mirror `nvidia/Nemotron-3-Diarization` | `model.safetensors` 396,954,592 B + config/processor | `c074d863...e44963cb6` |
| 声纹 | `models/voiceprint/campplus/` | hf-mirror `echo-hello/speech_campplus_sv_zh_en_16k-common_advanced-onnx` | `speech_campplus_sv_zh_en_16k-common_advanced.onnx` 28,281,164 B | `945bcefe...3638110e1`（与 `SHA256SUMS` 一致） |
| TSE | `models/tse/wesep-bsrnn-ecapa-onnx/` | hf-mirror `yaleh/wesep-bsrnn-ecapa-onnx`（非官方转换） | `model.onnx` 115,077,333 B + metadata/LICENSE | `257d6c0c...a7600712`（与 metadata 一致） |
| BSS | `models/bss/mossformer2-ss-16k/` | ModelScope `iic/ClearerVoice-Studio` `MossFormer2_SS_16K/last_best_checkpoint.pt` | `last_best_checkpoint.pt` 670,353,271 B | `00a3a48b...caf14a11a` |
| 示例音频 | `models/samples/` | ModelScope `iic/speech_campplus_sv_zh-cn_16k-common` examples | `speaker1_a` / `speaker1_b` / `speaker2_a` 16 kHz wav | 记录在 `MANIFEST.json` |

完整文件级来源、字节数与 SHA-256 见 `models/MANIFEST.json`（由 `scripts/download_models.py` 生成；`models/` 已加入 `.gitignore`，避免 2.1 GB 权重进入 Git）。

### 2.1 GitHub Release 离线资产包

- Release：<https://github.com/renxinlin/soulmateV2/releases/tag/models-v1>（tag `models-v1`）
- 资产：`vad.tar.gz`、`asr.tar.gz`、`diarization.tar.gz`、`voiceprint.tar.gz`、`tse.tar.gz`、`bss.tar.gz`、`samples.tar.gz`、`MANIFEST.json`、`SHA256SUMS`；压缩后约 1.7 GB，单个资产均小于 GitHub Release 2 GiB 上限。
- 拉取命令：

```bash
python3 scripts/download_models.py --release
# 也可仅拉取部分模块：
python3 scripts/download_models.py --release --only vad
```

- 脚本通过公开 GitHub API 解析 Release 资产，按 `SHA256SUMS` 校验后安全解压到 `models/`，随后执行与本地一致的大小/SHA-256 完整性校验；`--release-repo`、`--release-tag` 可覆盖默认仓库/tag。
- 许可提示：Release 资产保留各模型原始 `README.md` / `LICENSE`；WeSep TSE 权重再分发许可仍未确认（见其 `THIRD_PARTY_NOTICES`），发布/使用前需复核。

依赖（真实模型可选组 `pip install -e ".[real]"` 已补充）：`torch`、`torchaudio`、`funasr`、`modelscope`、`transformers`、`accelerate`、`onnxruntime`、`kaldi-native-fbank`、`soundfile`、`sentencepiece`、`einops`、`rotary-embedding-torch==0.8.3`、`torchinfo`、`psutil`、`sounddevice`。当前环境为 Python 3.12.16、4 CPU、无 GPU。

## 3. 代码接入方式

### 3.1 统一模型路径解析

新增 `src/rvi/models.py`：

- `MODEL_SUBDIRS` / `REQUIRED_FILES` 定义各模块目录与完整性检查；
- `models_root()` 默认 `<project>/models`，可用环境变量 `RVI_MODELS_DIR` 覆盖（只读卷/镜像部署）；
- `require_model_dir()` / `require_model_file()` 在缺失时抛出带修复提示的错误，各后端统一转为 `BackendUnavailableError`；
- `local_model_path()` 返回绝对路径，后端默认参数保持 `None` 即走本地模型，不触发任何下载。

### 3.2 后端默认本地加载

| 后端 | 改动 |
|---|---|
| `FsmnVadBackend` | 默认 `model_name=None` → 本地 `models/vad/fsmn-vad` |
| `SenseVoiceAsrBackend` | 默认 `model_name=None` → 本地 `models/asr/sensevoice-small` |
| `NemotronDiarizationBackend` | 默认 `model_name=None` → 本地 `models/diarization/nemotron-3-diarization`；本地目录启用 `local_files_only=True` |
| `OnnxVoiceprintBackend` | 无 `model_path`/`session` 时自动加载本地 CAM++ ONNX + `campplus_fbank_features`（kaldi-native-fbank：povey、80 维、dither=0、CMN） |
| `WesepOnlineBsrnnBackend` | 新增本地 `WesepOnnxRunner`（懒加载 ONNX、参考音频库、声纹 cue cosine 匹配、输出校验）；`register_reference()` 注册参考音频 |
| `MossFormer2BssBackend` | 新增 `MossFormer2LocalRunner`（本地 checkpoint + vendored ClearerVoice-Studio MossFormer2 网络 + 官方分段/RMS 解码流程）；保留注入 runner 契约 |

新增 `src/rvi/local_runtime.py`：`build_local_backends()`、`build_local_engine()`、`register_speaker_reference()`，一键用项目本地模型装配全部后端和引擎。

### 3.3 MossFormer2 说明

- 仅 vendored ClearerVoice-Studio `mossformer2_ss` 网络代码到 `src/rvi/backends/_mossformer2/`（Apache-2.0，保留 LICENSE），避免安装 `clearvoice` 全套重依赖。
- `MossFormer2LocalRunner` 使用 `torch.load(..., weights_only=False)` 读取本地 `last_best_checkpoint.pt` 的 `model` state_dict，按 `module.` 前缀/形状匹配加载；复刻官方 `decode_one_audio_mossformer2_ss_16k` 的窗口补齐、分段（2 s window / 1.5 s stride）与输出 RMS 对齐。
- CPU 上 2 s 混合音频推理约 15–32 s（随系统负载波动），峰值 RSS 约 1.3 GB；只能作为异步兜底，生产必须使用 GPU 并测 P95。

### 3.4 下载与验证脚本

- `scripts/download_models.py`：支持上游（ModelScope/hf-mirror）与 GitHub Release（`--release`，默认 `models-v1`）两种来源；幂等下载/跳过、大小与 SHA-256 校验、`--only`、`--verify`、生成 `models/MANIFEST.json`；不写入任何凭据。
- `scripts/verify_local_models.py`：按模块子进程隔离，设置 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 等离线环境变量，真实推理并写出 `artifacts/local_models_verification.json`；支持 `--only vad,asr,...`。

## 4. 验证结果（2026-12-24，CPU 本地真实权重）

执行命令：

```bash
cd /data/robot_voice_input
python3 scripts/download_models.py --verify
python3 scripts/verify_local_models.py
```

结果：**8/8 通过**（`artifacts/local_models_verification.json` 的 `passed=true`）。

| 模块 | 状态 | 耗时 | 峰值 RSS | 关键实测指标 |
|---|---|---:|---:|---|
| VAD | 通过 | 7.60 s | 582 MB | 3.71 s 音频流式 371 帧，检出语音 3490 ms（94.1%） |
| ASR | 通过 | 11.00 s | 2356 MB | speaker1=`也不容易，也是呃五出六进，也经历了很多。`；speaker2=`🎼其实我觉得人是一个多重的社会属性的动物。`（language=zh，BGM 事件带 🎼） |
| 声纹 | 通过 | 0.74 s | 132 MB | 192 维；同人 cosine=0.667，异人=0.067；重复提取确定性一致；注册库（阈值 0.50 sanity）识别正确 |
| AEC | 通过 | 0.13 s | 44 MB | LoopbackAec ERLE=40.0 dB、echo_active=true；无参考 TTS 标记 echo_risk（非权重模型） |
| TSE | 通过 | 5.20 s | 565 MB | 3.72 s 混合 SI-SDR -4.02 dB → 11.45 dB（+15.48 dB）；输出长度一致；未注册 cue 被拒绝 |
| Diarization | 通过 | 7.53 s | 816 MB | 4.2 s 两段说话人拼接：前段 slot0=0.936，后段 slot1=0.921（18 个输出 chunk / 420 帧） |
| BSS | 通过 | 32.82 s | 1261 MB | 2 s 混合 SI-SDR -4.93 dB → 两路 10.61 / 13.45 dB；输出长度一致、2 路 |
| 全本地引擎闭环 | 通过 | 15.40 s | 2889 MB | AEC+VAD+Nemotron+CAM++ 声纹+SenseVoice 全本地：1×`speech.started`、1×`turn.final`，speaker=spk1、identity_confidence=0.766、text 与 ASR 一致、source=raw、无错误 |

验证口径与断言：

- 所有检查在子进程内运行，设置离线环境变量；权重均从 `/data/robot_voice_input/models/...` 加载。
- VAD 断言帧数等于 10 ms 帧总数且语音帧数/比例在合理区间；ASR 断言中英文标签解析 language=zh 且文本非空、两说话人文本不同；声纹断言同人分数显著高于异人且支持注册库识别；TSE/BSS 用加混音频计算 SI-SDR 改善与输出长度/有限性；Diarization 断言前后两段主导槽位不同且置信概率 > 0.5；引擎断言全本地后端端到端产出 `turn.final`、身份与 ASR 文本正确。
- `tests/test_local_models.py` 新增离线路径解析/缺失 fail-closed/WeSep runner 参考库/CAM++ 特征测试；`tests/test_real_adapters.py` 两处原“无模型即报错”假设改为显式不存在路径；AEC 测试补充完美抵消 ERLE 断言。
- 全量 pytest：**97 passed, 4 skipped**（9.66 s）；`scripts/simulate_demo.py` 回归：8 场景全部通过，23 条事件。

### 4.1 端到端场景延时验证（2026-12-24 增补）

在 smoke 验证之外，新增 `scripts/e2e_latency_report.py` 用同一批本地真实权重对 6 个说话场景做端到端实测（子进程隔离、离线 env、20 ms chunk），结果 **6/6 通过**（`artifacts/e2e_latency_report.json`，详见 `docs/08`）：

- 单人与多轮：预热后单说话人第 2 轮端点音频延迟 1078 ms + ASR 477 ms = **预计端到端 1555 ms**；冷启动首轮 4.87–5.09 s；
- 已注册重叠 TSE：两轮均走 `tse/overlap_tse_registry`，热终结 5632 ms（预计端到端 7101 ms）；
- 已注册目标重叠 TSE：M12 前为 `tse/overlap_tse_registry`；M12 迁移后按新流程（TSE 残差 BSS）旧结果仅作历史参考，见 `docs/08`；
- 未知重叠异步 BSS（历史 2026-12-24 结果）：主路 `raw_degraded` + 2 段 `turn.revision`，BSS 修订在 `turn.final` 后 41.7 s 完成（主链路不阻塞）；M12 后统一为一次 `turn.final`（`source="mixed"`/`route_reason="overlap_residual_bss"`/两段 `unknown_bss_*`），见 `docs/08`；
- TTS 回声+近端打断：`barge_in.candidate` 500 ms，纯回声前缀无事件；
- 静音+短噪声：0 `turn.final`、0 误触发。
- 期间发现并修复 D-08（见第 5 节）；回归 `pytest` **98 passed, 4 skipped**（10.00 s）。
- 边界：以上均为 4 核 CPU 短样例实测（每场景含冷加载），不满足/接近 `docs/06` 门禁，GPU/真机门禁仍 pending。

## 5. 缺陷与修复

| 编号 | 现象 | 根因 | 处理 | 复验 |
|---|---|---|---|---|
| D-07 | `LoopbackAec` 对 `mic = 0.5 × ref` 完美回声返回 `erle_db=0.0` | 残差能量为 0 时走了 `else: erle_db=0.0` 分支 | 残差≈0 且输入能量有效时返回 `erle_cap_db` | 新增单测 + 验证脚本 AEC 项通过（40 dB） |
| D-08 | 端到端验证：真实 FSMN-VAD 短句端点音频延迟约 2.59 s | FunASR 1.4.30 `inference()` 默认 `dynamic_silence=True`（短句 2 s 动态静音调度）叠加引擎 `end_silence_ms=500` | `FsmnVadBackend._run_model` 显式传 `dynamic_silence=False`，保留模型固定 `max_end_silence_time=800 ms`；fake 测试断言参数 | 同场景端点音频延迟降至 1385 ms（-约 1.2 s）；`pytest` 98 passed, 4 skipped；端到端 6/6 场景通过（`docs/08`） |

## 6. 验证脚本与产物

- 验证记录：`artifacts/local_models_verification.json`（环境版本、离线 env、各模块 metrics/summary/耗时/RSS）。
- 模型清单：`models/MANIFEST.json`（本地，随 `models/` 被 gitignore）。
- 复现：

```bash
python3 scripts/download_models.py --verify
python3 scripts/verify_local_models.py
python3 scripts/verify_local_models.py --only bss
python3 scripts/e2e_latency_report.py
python3 -m pytest
python3 scripts/simulate_demo.py
```

- 端到端场景验证产物：`artifacts/e2e_latency_report.json`（6 场景、路由/文本/延时/计算负载/峰值 RSS；详见 `docs/08`）。

## 7. 与发布门禁的边界（仍然 pending）

以下事项**未**由本次 CPU smoke 验证覆盖，仍按 `docs/06` 第 8 节执行：

1. GPU/目标硬件的精度、时延 P50/P95、显存与吞吐（含 Nemotron BF16、SenseVoice GPU、TSE/BSS GPU、ASR 并发）；
2. 真机 AEC 的 ERLE/双讲/时钟对齐/误打断率（当前 `LoopbackAec` 仅为宿主 DSP 语义参考实现）；
3. 声纹阈值校准：本次同人 0.667 低于默认 0.70，需真机/领域数据重新标定 `identity_min_score` / `identity_min_margin` 并验证 FAR/FRR/EER；
4. 完整重叠场景的全本地引擎路径：已在 CPU 上用真实权重跑通端到端场景（2026-12-24 旧流程 TSE 两轮 / 未知重叠异步 BSS 修订；2026-12-29 按 `docs/15` 新流程重跑为已知逐个 TSE→残差 BSS→逐分支 ASR、未知重叠残差 BSS 一次 `turn.final`，见 `docs/08`）；结果仅覆盖 4 核 CPU 短样例，CPU 真实模型收敛需较长超时（脚本显式覆盖 `overlap_join_timeout_ms=180000` 等并记录在 `engine_config`），远不止于实时在途预算；目标 GPU/真机的残差消除质量、重叠率阈值与 P95 时延仍需回归；
5. WeSep 非官方 ONNX 权重的许可证复核与模型来源确认；MossFormer2 权重/代码许可证随 ClearerVoice-Studio 复核；
6. 8 小时稳定性、内存增长、BSS 队列背压与故障注入。
