# robot_voice_input

陪伴型机器人单麦克风实时多说话人语音输入模块（MVP，v0.1.0）。

核心目标：在单麦 16 kHz 输入下，把 **AEC → VAD/端点 → 流式 Diarization/声纹 Track → 重叠路由（RAW / TSE / RAW_DEGRADED）→ ASR → Floor/仲裁** 组织成 20 ms 处理节拍的事件驱动引擎；未知重叠时由**异步 BSS**补做分离与转写，通过 `turn.revision` 修订 canonical 结果且不重复触发对话。

> 重要声明：当前仓库在无 GPU 的 4 核 CPU 环境开发。全部模型权重已下载到项目 `models/`（2.15 GB，本地 `.gitignore`；同时提供 GitHub Release `models-v1` 离线资产包，约 1.7 GB，可用 `python3 scripts/download_models.py --release` 拉取），所有模型后端默认离线加载项目本地权重，并已完成 **CPU 本地真实权重 smoke 验证**（8/8 通过，见 `docs/07` 与 `artifacts/local_models_verification.json`）及 **端到端说话场景延时验证**（6/6 场景通过，见 `docs/08` 与 `artifacts/e2e_latency_report.json`）。上述验证只证明本地模型可加载、可推理、场景链路与路由可用；**GPU/真机精度、P50/P95 时延、显存、真机 AEC 与 8 小时稳定性仍按 `docs/06` 第 8 节保持 pending**，不能用 CPU 实测、smoke 或仿真结果替代。

## 快速开始

```bash
cd /data/robot_voice_input

# 全量自动化测试（98 passed + 4 skipped）
python3 -m pytest

# 模型权重校验（离线，不下载）
python3 scripts/download_models.py --verify

# 无本地 models/ 时，从 GitHub Release 拉取全部模型资产（约 1.7 GB，自动校验 SHA256）
python3 scripts/download_models.py --release

# 本地模型真实权重 CPU smoke 验证（VAD/ASR/声纹/AEC/TSE/Diar/BSS/全本地引擎）
python3 scripts/verify_local_models.py

# 端到端说话场景延时验证（6 个场景，真实权重，子进程隔离；生成 artifacts/e2e_latency_report.json）
python3 scripts/e2e_latency_report.py

# 声纹注册（从 16k 单人 WAV 注册说话人并绑定 TSE 参考；默认保存到 artifacts/voiceprints.json）
python3 scripts/enroll_speaker.py alice --wav models/samples/speaker1_a_cn_16k.wav

# 实时麦克风端到端运行（需 sounddevice / PortAudio 与音频输入设备；自动加载默认声纹库）
python3 scripts/run_microphone.py --list-devices
python3 scripts/run_microphone.py --input-device 0

# 环境探测（输出 JSON）
python3 scripts/probe_env.py

# 仿真 demo：8 个场景，生成 artifacts/demo_events.jsonl 与 demo_summary.json
python3 scripts/simulate_demo.py

# 仿真基准：5 个场景 × 3 次，生成 artifacts/benchmark.json
python3 scripts/benchmark_stream.py
```

当前环境实测结果（详见 `docs/04-verification-report.md`、`docs/07-local-models-and-verification.md`、`docs/08-e2e-latency-and-scenarios.md`）：

- `pytest`：**98 passed, 4 skipped**（约 10 s）。
- 本地模型真实权重 CPU smoke：**8/8 通过**（`artifacts/local_models_verification.json`）；模型文件 31 个、2.15 GB，`models/MANIFEST.json` 记录 SHA-256；FSMN-VAD/ASR/声纹/TSE/BSS/Diar 全部从项目 `models/` 离线加载。
- 端到端说话场景延时（CPU 真实权重，6 场景）：**6/6 场景通过断言**（`artifacts/e2e_latency_report.json`）；端点音频延迟 1078–1485 ms，预热后单说话人预计端到端 **1555 ms**（音频 1078 + ASR 477），冷启动首轮 4.87–5.09 s；已注册重叠 TSE 热 7101 ms；未知重叠异步 BSS 修订 49.1 s（主链路不阻塞）；TTS 近端打断 500 ms；静音+短促语音 0 误触发。修复缺陷 D-08（FunASR 动态静音默认值导致端点延迟叠加约 1.2 s）。以上均为 CPU 参考数据，不改变 GPU/真机门禁 pending。
- 声纹注意：示例音频同人 cosine=0.667，低于引擎默认 `identity_min_score=0.70`，上线前需真机校准阈值。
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
│   └── 08-e2e-latency-and-scenarios.md     # CPU 真实权重端到端场景延时与效果报告
├── src/rvi/
│   ├── config.py                          # EngineConfig 与跨字段校验
│   ├── types.py                           # 后端 I/O、事件数据类与 JSON 序列化
│   ├── audio.py                           # 有界 AudioRingBuffer 等
│   ├── models.py                          # 项目本地 models/ 路径解析与完整性检查
│   ├── local_runtime.py                   # 全本地后端/引擎装配工厂
│   ├── backends/
│   │   ├── base.py                        # 后端 Protocol 与 BackendUnavailableError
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
│   ├── run_microphone.py                  # 实时麦克风宿主入口（sounddevice，20 ms chunk）
│   └── enroll_speaker.py                  # 从 WAV 注册说话人声纹并保存 TSE 参考
├── models/                                # 本地模型权重（2.15 GB，gitignore；MANIFEST.json）
├── tests/                                 # pytest：单元、合约、集成、本地模型路径/离线加载
├── artifacts/                             # 验证产物（env/coverage/demo/benchmark/local_models_verification/e2e_latency_report）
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
from rvi.local_runtime import build_local_backends, build_local_engine

backends = build_local_backends()
engine = build_local_engine(backends=backends)
# 首次调用时才加载权重；缺失模型会抛 BackendUnavailableError 并提示下载脚本
```

## 事件契约

- `speech.started {utt_id, start_sample, tts_active}`
- `barge_in.candidate {utt_id, at_sample, tts_active}`
- `utterance.discarded {utt_id, start_sample, end_sample, reason}`（`too_short` / `missing_audio` / `empty_transcript` / `asr_error`）
- `turn.final {utt_id, start_sample, end_sample, speech_start_sample, speech_end_sample, speaker_id, identity_confidence, speaker_slot, track_id, overlap, overlap_ratio, source, text, language, emotion, events, revision, degraded, trigger_dialogue, floor_reason, route_reason, segments}`
- `turn.revision {utt_id, revision, revision_of, start_sample, end_sample, source="bss", text, segments, overlap=True, trigger_dialogue=False, floor_reason="revision_only"}`

关键语义：

- 非重叠 → RAW；重叠且 TSE 可用且有 cue（注册模板优先，否则 track embedding）→ TSE；否则 RAW_DEGRADED + 异步 BSS。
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
| 环境探测 | `artifacts/env_probe.json` |
| 覆盖率 | `artifacts/coverage.txt` |
| Demo 事件/汇总 | `artifacts/demo_events.jsonl`、`artifacts/demo_summary.json` |
| 基准 | `artifacts/benchmark.json` |
| 本地模型验证 | `artifacts/local_models_verification.json` |
| 端到端场景延时验证 | `artifacts/e2e_latency_report.json` |
| 模型清单（本地，gitignore） | `models/MANIFEST.json` |

## 已知限制

- 真实模型已在 CPU 完成本地权重 smoke 验证（`docs/07`）与端到端场景延时验证（`docs/08`），但 GPU/真机精度、时延、显存与真机 AEC 仍未验证，必须按 `docs/06` 第 8 节门禁验收。
- CPU 端到端实测暴露的延迟瓶颈（`docs/08`，均为参考数据）：端点音频延迟 1078–1485 ms，预热后单说话人预计端到端 1555 ms（超过/接近 1.5 s 门禁）；Nemotron diar 每 320 ms 块在 CPU 同步耗时 100+ ms 导致主循环抖动；TSE 热终结 5632 ms、BSS 异步完成约 41.7 s；TTS 近端打断 500 ms（超过 300 ms 门禁）。生产必须使用 GPU 并完成预热/异步化与真机复测。
- 声纹同人 cosine=0.667 低于默认 0.70，需真机/领域音频校准阈值；WeSep ONNX 为非官方转换权重，许可证需复核；MossFormer2 CPU 推理慢（2 s 音频约 15–32 s），生产需 GPU 异步运行。
- WeSep Online BSRNN 上游为研究预览，默认本地 ONNX runner 需要先 `register_reference()` 注册参考音频；SenseVoiceSmall 为分段最终 ASR，非原生流式。
- 主线程与 BSS 工作线程共享 ASR 实例；真实 FunASR 模型上线前必须采用独立实例、互斥锁或独立进程方案（`docs/06` 7.1）。
- 声纹文件权限已强制 0600，生产加密/KMS 与合规审计待接入。
