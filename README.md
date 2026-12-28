# robot_voice_input

陪伴型机器人单麦克风实时多说话人语音输入模块（MVP，v0.1.0）。

核心目标：在单麦 16 kHz 输入下，把 **AEC → VAD/端点 → 流式 Diarization/声纹 Track → 重叠路由（RAW / TSE / RAW_DEGRADED）→ ASR → 可选 LLM 转写纠错 → Floor/仲裁** 组织成 20 ms 处理节拍的事件驱动引擎；未知重叠时由**异步 BSS**补做分离与转写，通过 `turn.revision` 修订 canonical 结果且不重复触发对话。

> 重要声明：当前仓库在无 GPU 的 4 核 CPU 环境开发。全部模型权重已下载到项目 `models/`（2.15 GB，本地 `.gitignore`；同时提供 GitHub Release `models-v1` 离线资产包，约 1.7 GB，可用 `python3 scripts/download_models.py --release` 拉取），所有模型后端默认离线加载项目本地权重，并已完成 **CPU 本地真实权重 smoke 验证**（8/8 通过，见 `docs/07` 与 `artifacts/local_models_verification.json`）及 **端到端说话场景延时验证**（6/6 场景通过，见 `docs/08` 与 `artifacts/e2e_latency_report.json`）。上述验证只证明本地模型可加载、可推理、场景链路与路由可用；**GPU/真机精度、P50/P95 时延、显存、真机 AEC 与 8 小时稳定性仍按 `docs/06` 第 8 节保持 pending**，不能用 CPU 实测、smoke 或仿真结果替代。新增的 LLM 转写纠错尾模块通过配置调用服务端 OpenAI 兼容接口（不加载本地 LLM 权重），已完成配置/HTTP/引擎接入契约的 loopback mock 验证（`docs/09`、`artifacts/llm_correction_verification.json`）；**真实 LLM 效果、真实服务端时延与可用性仍为 pending**。多声纹注册（同一说话人多模板 + TSE 多参考匹配、注册库 v2 兼容 v1）已完成确定性契约与本地真实 CAM++/WeSep ONNX CPU 样本 smoke（`docs/10`、`artifacts/multi_voiceprint_verification.json`）；**真实多说话人麦克风/GPU 阈值校准与发布门禁仍为 pending**。

## 快速开始

```bash
cd /data/robot_voice_input

# 全量自动化测试（138 passed + 4 skipped，共 142 收集项）
python3 -m pytest

# 模型权重校验（离线，不下载）
python3 scripts/download_models.py --verify

# 无本地 models/ 时，从 GitHub Release 拉取全部模型资产（约 1.7 GB，自动校验 SHA256）
python3 scripts/download_models.py --release

# 本地模型真实权重 CPU smoke 验证（VAD/ASR/声纹/AEC/TSE/Diar/BSS/全本地引擎）
python3 scripts/verify_local_models.py

# 端到端说话场景延时验证（6 个场景，真实权重，子进程隔离；生成 artifacts/e2e_latency_report.json）
python3 scripts/e2e_latency_report.py

# LLM 转写纠错尾模块契约验证（本机 loopback mock OpenAI 兼容服务；非真实 LLM）
python3 scripts/verify_llm_correction.py

# 多声纹/TSE 多参考验证（契约 + 本地真实 CAM++/WeSep CPU smoke；生成 artifacts/multi_voiceprint_verification.json）
python3 scripts/verify_multi_voiceprint.py

# 声纹注册（重复 --wav 为同一说话人注册多条模板；默认保存到 artifacts/voiceprints.json）
python3 scripts/enroll_speaker.py alice \
  --wav models/samples/speaker1_a_cn_16k.wav \
  --wav models/samples/speaker1_b_cn_16k.wav
python3 scripts/enroll_speaker.py bob --wav models/samples/speaker2_a_cn_16k.wav
# 参考音频保存到 artifacts/voiceprint_refs/<safe>__<sha1前缀>__<模板编号>.wav（0600；兼容旧 <safe>.wav）

# 实时麦克风端到端运行（需 sounddevice / PortAudio 与音频输入设备；自动加载默认声纹库）
python3 scripts/run_microphone.py --list-devices
python3 scripts/run_microphone.py --input-device 0
# 可选：开启 FunASR 进度条与 rtf_avg 日志（默认关闭；或用 RVI_RTF_AVG_LOG=1）
python3 scripts/run_microphone.py --input-device 0 --rtf-avg-log

# 实时麦克风 + 服务端 LLM 转写纠错（API Key 只从环境变量读取）
export RVI_LLM_BASE_URL=http://llm-server:8000/v1
export RVI_LLM_MODEL=qwen-chat
export RVI_LLM_API_KEY='...'
python3 scripts/run_microphone.py --input-device 0 --llm-prompt context_zh --llm-glossary '小伴,空调'

# 环境探测（输出 JSON）
python3 scripts/probe_env.py

# 仿真 demo：8 个场景，生成 artifacts/demo_events.jsonl 与 demo_summary.json
python3 scripts/simulate_demo.py

# 仿真基准：5 个场景 × 3 次，生成 artifacts/benchmark.json
python3 scripts/benchmark_stream.py
```

当前环境实测结果（详见 `docs/04-verification-report.md`、`docs/07-local-models-and-verification.md`、`docs/08-e2e-latency-and-scenarios.md`）：

- `pytest`：**138 passed, 4 skipped**（共 142 收集项；新增 LLM 纠错 27 用例、多声纹/参考存储/runner/引擎相关用例与 FunASR `rtf_avg` 日志开关用例）。
- 本地模型真实权重 CPU smoke：**8/8 通过**（`artifacts/local_models_verification.json`）；模型文件 31 个、2.15 GB，`models/MANIFEST.json` 记录 SHA-256；FSMN-VAD/ASR/声纹/TSE/BSS/Diar 全部从项目 `models/` 离线加载。
- 端到端说话场景延时（CPU 真实权重，6 场景）：**6/6 场景通过断言**（`artifacts/e2e_latency_report.json`）；端点音频延迟 1078–1485 ms，预热后单说话人预计端到端 **1555 ms**（音频 1078 + ASR 477），冷启动首轮 4.87–5.09 s；已注册重叠 TSE 热 7101 ms；未知重叠异步 BSS 修订 49.1 s（主链路不阻塞）；TTS 近端打断 500 ms；静音+短促语音 0 误触发。修复缺陷 D-08（FunASR 动态静音默认值导致端点延迟叠加约 1.2 s）。以上均为 CPU 参考数据，不改变 GPU/真机门禁 pending。
- LLM 转写纠错尾模块（loopback mock 契约验证）：**4/4 项通过**（`artifacts/llm_correction_verification.json`）；验证 prompt 加载/防注入、配置校验、OpenAI 兼容 HTTP 契约、`build_local_engine` 自动装配、Floor 联动与 HTTP 503 失败回退。**未调用真实 LLM，不代表真实纠错准确率/时延，真实服务端验收 pending**（`docs/09`）。
- 多声纹注册与 TSE 多参考匹配（契约 + 本地真实 CPU smoke）：**5/5 项通过**（`artifacts/multi_voiceprint_verification.json`）；注册库支持同一说话人多模板（JSON v2 兼容 v1），TSE 参考库支持多参考按 cue 最佳匹配（`tse_min_cue_similarity=0.50` 可配置），`cue_for` 为当前 track 选最佳模板；真实 CPU 样本 smoke：同人跨音频 cosine=0.667/异人 0.067，跨音频 match 0.667，3 条参考多参考 TSE SI-SDR +15.61 dB。**不代表真实多说话人麦克风/GPU 门禁，阈值仍需真机校准。**
- 声纹注意：示例音频同人 cosine=0.667，低于引擎默认 `identity_min_score=0.70`，上线前需真机校准阈值；TSE `tse_min_cue_similarity=0.50` 亦需按真机数据校准。
- demo：8 场景全部通过内置断言，输出 23 条事件。
- benchmark（仅仿真，无 GPU）：`max_main_rtf_mean = 0.0165 < 0.5`；BSS 人为延迟 0.2 s 时主链路 `main_rtf = 0.0115`，验证非阻塞。

## 目录结构

```text
robot_voice_input/
├── docs/
│   ├── 01-requirements-and-design.md      # 需求与架构设计（FR-01~16 / NFR-01~07）
│   ├── 02-feasibility-validation.md       # 可行性验证（Conditional GO）
│   ├── 03-todo-checklist.md               # TODO 与完成状态
│   ├── 04-verification-report.md          # 验证报告与需求追踪矩阵
│   ├── 05-process-log.md                  # 过程留档（缺陷、命令、修复）
│   ├── 06-model-integration-and-deployment.md  # 真实模型接入、线程安全、GPU 发布门禁
│   ├── 07-local-models-and-verification.md # 本地模型下载、离线加载与 CPU 真实推理验证
│   ├── 08-e2e-latency-and-scenarios.md     # CPU 真实权重端到端场景延时与效果报告
│   ├── 09-llm-transcript-correction.md     # LLM 转写纠错尾模块、prompt、配置与 mock 契约验证
│   └── 10-multi-voiceprint-enrollment-and-tse.md # 多声纹注册、TSE 多参考匹配与 CPU smoke 验证
├── src/rvi/
│   ├── config.py                          # EngineConfig 与跨字段校验（含 llm_* 配置）
│   ├── types.py                           # 后端 I/O、CorrectionContext、事件数据类与 JSON 序列化
│   ├── audio.py                           # 有界 AudioRingBuffer 等
│   ├── models.py                          # 项目本地 models/ 路径解析与完整性检查
│   ├── local_runtime.py                   # 全本地后端/引擎装配工厂（按配置自动注入 LLM corrector、传递 TSE 阈值）
│   ├── voiceprint_store.py                # 参考 WAV 编号存储/legacy 回退/0600 原子写与 16k 读取
│   ├── prompts/
│   │   ├── __init__.py                    # prompt 加载与 JSON 用户消息构造
│   │   ├── README.md                      # prompt profile 说明与选择/扩展
│   │   ├── general_zh.txt                 # 默认中文通用纠错
│   │   ├── conservative_zh.txt            # 高置信度保守纠错
│   │   ├── context_zh.txt                 # 利用 recent_context/glossary 消歧
│   │   └── general_en.txt                 # 英文/中英混说纠错
│   ├── backends/
│   │   ├── base.py                        # 后端 Protocol（含 TranscriptCorrector）与 BackendUnavailableError
│   │   ├── llm_corrector.py               # 服务端 OpenAI 兼容 LLM 转写纠错客户端与工厂
│   │   ├── aec.py                         # LoopbackAec（仿真/无参考降级语义）
│   │   ├── vad.py                         # EnergyVadBackend（仿真）
│   │   ├── funasr_vad.py                  # FunASR FSMN-VAD 流式适配器（默认本地模型）
│   │   ├── sensevoice.py                  # SenseVoiceSmall 分段 ASR 适配器（默认本地模型）
│   │   ├── nemotron_diarization.py        # Nemotron-3-Diarization 流式适配器（默认本地模型）
│   │   ├── wesep_tse.py                   # WeSep Online BSRNN 适配器（本地 ONNX runner + 参考库）
│   │   ├── mossformer2_bss.py             # MossFormer2 BSS 适配器（本地 runner）
│   │   ├── mossformer2_runner.py          # MossFormer2 本地 checkpoint 推理 runner
│   │   ├── _mossformer2/                  # vendored ClearerVoice-Studio 网络代码（Apache-2.0）
│   │   ├── voiceprint_onnx.py             # ONNX 声纹适配器（默认本地 CAM++）
│   │   ├── voiceprint_features.py         # CAM++ kaldi fbank 特征
│   │   └── sim.py                         # 合成音色/谱声纹/仿真 TSE/BSS/Diar/ASR
│   └── core/
│       ├── engine.py                      # VoiceInputEngine 主链路 + 异步 BSS
│       ├── registry.py                    # 声纹注册库（双阈值、0600 原子持久化）
│       ├── tracks.py                      # SpeakerTrack / TrackManager
│       ├── floor.py                       # FloorManager 唤醒词/语气词/连续对话
│       ├── arbiter.py                     # ResultArbiter canonical 与修订
│       └── metrics.py                     # 线程安全运行指标
├── scripts/
│   ├── probe_env.py
│   ├── simulate_demo.py
│   ├── benchmark_stream.py
│   ├── download_models.py                 # 幂等下载/校验模型（上游或 GitHub Release）+ 生成 MANIFEST.json
│   ├── verify_local_models.py             # 本地模型真实权重 CPU smoke 验证
│   ├── e2e_latency_report.py              # 端到端说话场景延时验证（6 场景，真实权重）
│   ├── verify_llm_correction.py           # LLM 转写纠错尾模块 mock 契约验证
│   ├── verify_multi_voiceprint.py         # 多声纹注册与 TSE 多参考匹配验证（契约 + CPU smoke）
│   ├── run_microphone.py                  # 实时麦克风宿主入口（sounddevice，20 ms chunk，支持 LLM 配置）
│   └── enroll_speaker.py                  # 从 WAV（可重复 --wav 多模板）注册声纹并保存 TSE 参考
├── models/                                # 本地模型权重（2.15 GB，gitignore；MANIFEST.json）
├── tests/                                 # pytest：单元、合约、集成、本地模型路径/离线加载、LLM 纠错
├── artifacts/                             # 验证产物（env/coverage/demo/benchmark/local_models_verification/e2e_latency_report/llm_correction_verification/multi_voiceprint_verification）
├── pyproject.toml
└── README.md
```

## 最小接入示例

```python
import numpy as np
from rvi import EngineConfig, VoiceInputEngine
from rvi.backends.aec import LoopbackAec
from rvi.backends.vad import EnergyVadBackend
from rvi.backends.sim import (
    ScriptedAsrBackend,
    ScriptedDiarizationBackend,
    SpectralVoiceprintBackend,
)

engine = VoiceInputEngine(
    EngineConfig(),
    aec=LoopbackAec(),                             # 真实部署替换为宿主 AEC
    vad=EnergyVadBackend(),                        # 真实：FsmnVadBackend()（默认本地模型）
    diarization=ScriptedDiarizationBackend([]),    # 真实：NemotronDiarizationBackend()
    asr=ScriptedAsrBackend([]),                    # 真实：SenseVoiceAsrBackend()
    voiceprint=SpectralVoiceprintBackend(),        # 真实：OnnxVoiceprintBackend()（默认本地 CAM++）
    tse=None,                                      # 真实：WesepOnlineBsrnnBackend()（本地 ONNX，需 register_reference）
    bss=None,                                      # 真实：MossFormer2BssBackend()（本地 MossFormer2）
)

# 每个 20 ms 输入 320 采样 float32 单声道；ref_chunk 为与 mic 对齐的 TTS 回放参考
chunk = np.zeros(320, dtype=np.float32)
events = engine.process_chunk(chunk, ref=None, tts_active=False)
events += engine.wait_async(timeout=5.0)
events += engine.close()
# 事件：speech.started / barge_in.candidate / utterance.discarded / turn.final / turn.revision
```

全本地模型一键装配（详见 `rvi.local_runtime`）：

```python
from rvi import EngineConfig
from rvi.local_runtime import build_local_backends, build_local_engine

backends = build_local_backends()
engine = build_local_engine(backends=backends)
# 首次调用时才加载权重；缺失模型会抛 BackendUnavailableError 并提示下载脚本

# 启用服务端 LLM 转写纠错（可选；不加载本地 LLM 权重，API Key 从环境变量读取）
cfg = EngineConfig(
    llm_correction_enabled=True,
    llm_base_url="http://llm-server:8000/v1",
    llm_model="qwen-chat",
    llm_prompt="context_zh",          # 可选 general_zh/conservative_zh/context_zh/general_en
    llm_glossary=("小伴", "空调"),
)
engine = build_local_engine(cfg, backends=backends)  # 自动构建并注入 OpenAICompatibleCorrector
```

LLM 尾模块位于 ASR 之后、Floor/仲裁之前；失败/超时/空输出自动回退原始 ASR 文本并计数。详见 `docs/09-llm-transcript-correction.md` 与 `src/rvi/prompts/README.md`。

## 事件契约

- `speech.started {utt_id, start_sample, tts_active}`
- `barge_in.candidate {utt_id, at_sample, tts_active}`
- `utterance.discarded {utt_id, start_sample, end_sample, reason}`（`too_short` / `missing_audio` / `empty_transcript` / `asr_error`）
- `turn.final {utt_id, start_sample, end_sample, speech_start_sample, speech_end_sample, speaker_id, identity_confidence, speaker_slot, track_id, overlap, overlap_ratio, source, text, language, emotion, events, revision, degraded, trigger_dialogue, floor_reason, route_reason, segments}`
- `turn.revision {utt_id, revision, revision_of, start_sample, end_sample, source="bss", text, segments, overlap=True, trigger_dialogue=False, floor_reason="revision_only"}`

关键语义：

- 非重叠 → RAW；重叠且 TSE 可用且有 cue（已注册说话人多模板中按当前 track 选最佳模板优先，否则 track embedding）→ TSE；否则 RAW_DEGRADED + 异步 BSS。
- BSS 永不阻塞主链路；修订更新 canonical（`revision=canonical+1`）且**不触发二次对话**。
- 回声：有参考时采信 AEC 的 `echo_active`；无参考且 TTS 播放时半双工全帧门控；TTS 停止后保留 `echo_tail_ms`（默认 200 ms）；引擎统一屏蔽并累计 `echo_suppressed_frames`。
- 对话触发只看 `turn.final.trigger_dialogue`（唤醒词 > 语气词 > 连续对话窗口 > 换人/无唤醒词）。

## 文档与验证索引

| 内容 | 路径 |
|---|---|
| 需求与设计 | `docs/01-requirements-and-design.md` |
| 可行性验证 | `docs/02-feasibility-validation.md` |
| TODO 检查清单 | `docs/03-todo-checklist.md` |
| 验证报告/追踪矩阵 | `docs/04-verification-report.md` |
| 过程留档 | `docs/05-process-log.md` |
| 真实模型接入与部署门禁 | `docs/06-model-integration-and-deployment.md` |
| 本地模型下载与 CPU 真实推理验证 | `docs/07-local-models-and-verification.md` |
| 端到端场景延时与效果（CPU 真实权重） | `docs/08-e2e-latency-and-scenarios.md` |
| LLM 转写纠错尾模块与 mock 契约验证 | `docs/09-llm-transcript-correction.md` |
| 多声纹注册与 TSE 多参考匹配 | `docs/10-multi-voiceprint-enrollment-and-tse.md` |
| 环境探测 | `artifacts/env_probe.json` |
| 覆盖率 | `artifacts/coverage.txt` |
| Demo 事件/汇总 | `artifacts/demo_events.jsonl`、`artifacts/demo_summary.json` |
| 基准 | `artifacts/benchmark.json` |
| 本地模型验证 | `artifacts/local_models_verification.json` |
| 端到端场景延时验证 | `artifacts/e2e_latency_report.json` |
| LLM 转写纠错 mock 契约验证 | `artifacts/llm_correction_verification.json` |
| 多声纹与 TSE 多参考验证 | `artifacts/multi_voiceprint_verification.json` |
| 模型清单（本地，gitignore） | `models/MANIFEST.json` |

## 已知限制

- 真实模型已在 CPU 完成本地权重 smoke 验证（`docs/07`）与端到端场景延时验证（`docs/08`），但 GPU/真机精度、时延、显存与真机 AEC 仍未验证，必须按 `docs/06` 第 8 节门禁验收。
- CPU 端到端实测暴露的延迟瓶颈（`docs/08`，均为参考数据）：端点音频延迟 1078–1485 ms，预热后单说话人预计端到端 1555 ms（超过/接近 1.5 s 门禁）；Nemotron diar 每 320 ms 块在 CPU 同步耗时 100+ ms 导致主循环抖动；TSE 热终结 5632 ms、BSS 异步完成约 41.7 s；TTS 近端打断 500 ms（超过 300 ms 门禁）。生产必须使用 GPU 并完成预热/异步化与真机复测。
- 声纹同人 cosine=0.667 低于默认 0.70，`tse_min_cue_similarity=0.50` 仅依据样本实测（同人 0.667 / 异人 0.067），均需真机/领域音频校准；多声纹/多参考仅在 CPU 样本语料 smoke 验证，参考库规模与删除/迁移策略未压测；WeSep ONNX 为非官方转换权重，许可证需复核；MossFormer2 CPU 推理慢（2 s 音频约 15–32 s），生产需 GPU 异步运行。
- WeSep Online BSRNN 上游为研究预览，默认本地 ONNX runner 需要先 `register_reference()` 注册参考音频；SenseVoiceSmall 为分段最终 ASR，非原生流式。
- 主线程与 BSS 工作线程共享 ASR 实例；真实 FunASR 模型上线前必须采用独立实例、互斥锁或独立进程方案（`docs/06` 7.1）。
- LLM 转写纠错尾模块默认关闭；当前仅通过 loopback mock 验证配置/HTTP/引擎契约，**真实 LLM 服务端纠错准确率、真实时延/并发可用性与数据出站合规尚未验证**。纠错同步位于 ASR 与 Floor 之间，启用前必须评估服务端 P95 延迟、失败回退率与密钥管理（`docs/06` 第 8/11 节、`docs/09`）。
- 声纹文件权限已强制 0600，生产加密/KMS 与合规审计待接入。
