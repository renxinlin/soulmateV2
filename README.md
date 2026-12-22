# robot_voice_input

陪伴型机器人单麦克风实时多说话人语音输入模块（MVP，v0.1.0）。

核心目标：在单麦 16 kHz 输入下，把 **AEC → VAD/端点 → 流式 Diarization/声纹 Track → 重叠路由（RAW / TSE / RAW_DEGRADED）→ ASR → Floor/仲裁** 组织成 20 ms 处理节拍的事件驱动引擎；未知重叠时由**异步 BSS**补做分离与转写，通过 `turn.revision` 修订 canonical 结果且不重复触发对话。

> 重要声明：当前仓库在无 GPU、无 torch/funasr/transformers 的 4 核 CPU 环境完成开发与验证。**仿真后端与 fake 模型合约测试已验证编排正确性；真实模型精度/时延/显存与真机 AEC 尚未验证**，属于 `docs/06` 中的 GPU/真机发布门禁（pending），不能用仿真结果代替。

## 快速开始

```bash
cd /data/robot_voice_input

# 全量自动化测试（95 个用例，含参数化）
python3 -m pytest

# 环境探测（输出 JSON）
python3 scripts/probe_env.py

# 仿真 demo：8 个场景，生成 artifacts/demo_events.jsonl 与 demo_summary.json
python3 scripts/simulate_demo.py

# 仿真基准：5 个场景 × 3 次，生成 artifacts/benchmark.json
python3 scripts/benchmark_stream.py
```

当前环境实测结果（详见 `docs/04-verification-report.md`）：

- `pytest`：**95 passed**（连续两次一致）；语句覆盖率 **95%**（`artifacts/coverage.txt`，需 `coverage` 包）。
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
│   └── 06-model-integration-and-deployment.md  # 真实模型接入、线程安全、GPU 发布门禁
├── src/rvi/
│   ├── config.py                          # EngineConfig 与跨字段校验
│   ├── types.py                           # 后端 I/O、事件数据类与 JSON 序列化
│   ├── audio.py                           # 有界 AudioRingBuffer 等
│   ├── backends/
│   │   ├── base.py                        # 后端 Protocol 与 BackendUnavailableError
│   │   ├── aec.py                         # LoopbackAec（仿真/无参考降级语义）
│   │   ├── vad.py                         # EnergyVadBackend（仿真）
│   │   ├── funasr_vad.py                  # FunASR FSMN-VAD 流式适配器（懒加载）
│   │   ├── sensevoice.py                  # SenseVoiceSmall 分段 ASR 适配器
│   │   ├── nemotron_diarization.py        # Nemotron-3-Diarization 流式适配器
│   │   ├── wesep_tse.py                   # WeSep Online BSRNN runner 契约适配器
│   │   ├── mossformer2_bss.py             # MossFormer2 BSS runner 契约适配器
│   │   ├── voiceprint_onnx.py             # 通用 ONNX 声纹适配器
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
│   └── benchmark_stream.py
├── tests/                                 # pytest：单元、合约、集成
├── artifacts/                             # 验证产物（env/coverage/demo/benchmark）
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
    vad=EnergyVadBackend(),                        # 真实部署替换为 FsmnVadBackend()
    diarization=ScriptedDiarizationBackend([]),    # 真实：NemotronDiarizationBackend()
    asr=ScriptedAsrBackend([]),                    # 真实：SenseVoiceAsrBackend()
    voiceprint=SpectralVoiceprintBackend(),
    tse=None,                                      # 真实：WesepOnlineBsrnnBackend(runner=...)
    bss=None,                                      # 真实：MossFormer2BssBackend(runner=...)
)

# 每个 20 ms 输入 320 采样 float32 单声道；ref_chunk 为与 mic 对齐的 TTS 回放参考
chunk = np.zeros(320, dtype=np.float32)
events = engine.process_chunk(chunk, ref=None, tts_active=False)
events += engine.wait_async(timeout=5.0)
events += engine.close()
# 事件：speech.started / barge_in.candidate / utterance.discarded / turn.final / turn.revision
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
| 环境探测 | `artifacts/env_probe.json` |
| 覆盖率 | `artifacts/coverage.txt` |
| Demo 事件/汇总 | `artifacts/demo_events.jsonl`、`artifacts/demo_summary.json` |
| 基准 | `artifacts/benchmark.json` |

## 已知限制

- 真实 FSMN-VAD / Nemotron-3-Diarization / WeSep / MossFormer2 / SenseVoice / ONNX 声纹 / 真机 AEC 均未在本环境实测，必须按 `docs/06` 第 8 节门禁验证。
- WeSep Online BSRNN 上游为研究预览，当前通过外部 `runner` 注入；SenseVoiceSmall 为分段最终 ASR，非原生流式。
- 主线程与 BSS 工作线程共享 ASR 实例；真实 FunASR 模型上线前必须采用独立实例、互斥锁或独立进程方案（`docs/06` 7.1）。
- 声纹文件权限已强制 0600，生产加密/KMS 与合规审计待接入。
