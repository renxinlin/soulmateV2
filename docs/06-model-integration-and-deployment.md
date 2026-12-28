# 真实模型接入与部署说明

- 版本：v1.4（2026-12-28）
- 适用范围：将 `src/rvi` 的无模型编排引擎接入真实 FSMN-VAD / Nemotron-3-Diarization / WeSep Online BSRNN / MossFormer2 / SenseVoiceSmall / 声纹 ONNX / 真机 AEC 时的集成方式、线程模型、资源约束与发布门禁；以及可选的服务端 LLM 转写纠错尾模块配置。
- 重要声明：2026-12-24 已将全部模型权重下载到项目 `models/`，所有模型后端默认离线加载项目本地权重，并在当前 4 核 CPU 环境完成真实权重推理 smoke 验证（详见 `docs/07-local-models-and-verification.md` 与 `artifacts/local_models_verification.json`）以及端到端说话场景延时验证（6/6 场景通过，详见 `docs/08-e2e-latency-and-scenarios.md` 与 `artifacts/e2e_latency_report.json`）。2026-12-26 新增服务端 LLM 转写纠错尾模块，仅完成 loopback mock 契约验证（`docs/09`、`artifacts/llm_correction_verification.json`），**未调用真实 LLM**；同日本地实现多声纹注册与 TSE 多参考匹配并完成 CPU 样本语料 smoke（`docs/10`、`artifacts/multi_voiceprint_verification.json`），**不代表真实多说话人麦克风/GPU 门禁**。上述验证仅覆盖 CPU 短样例/模拟契约，**不代表 GPU/真机精度、时延、显存与发布门禁验收**；本文件第 8 节门禁仍为 pending，严禁以 CPU 实测、smoke 或仿真结果替代。
- 离线加载约定：权重目录由 `rvi.models` 统一解析，默认 `<project>/models`，可用 `RVI_MODELS_DIR` 覆盖；缺失时后端抛出 `BackendUnavailableError` 并提示运行 `python3 scripts/download_models.py`，不自动联网下载。适配器合约测试（`tests/test_real_adapters.py` 等）仍使用注入 fake model/processor/session，不冒充真实推理。

## 1. 模块与真实后端映射

| 能力 | 引擎接口 | 真实后端类 | 依赖 | 默认运行设备建议 |
|---|---|---|---|---|
| AEC | `AecBackend` | 宿主自备（WebRTC AEC3 / 硬件 AEC），参考 `LoopbackAec` 语义 | 宿主导入 | CPU/DSP |
| VAD | `VadBackend` | `FsmnVadBackend` | `funasr`、`torch`、`torchaudio` | CPU（轻量） |
| Diarization | `DiarizationBackend` | `NemotronDiarizationBackend` | `transformers`（流式支持）、`torch`、`accelerate` | GPU |
| 声纹 | `VoiceprintBackend` | `OnnxVoiceprintBackend` 或自实现 | `onnxruntime`（或 `onnxruntime-gpu`）+ 外部特征提取 | CPU/GPU |
| TSE | `TseBackend` | `WesepOnlineBsrnnBackend` | 外部导出 runner（WeSep 研究预览） | GPU |
| BSS | `BssBackend` | `MossFormer2BssBackend` | 外部导出 runner（ClearerVoice-Studio） | GPU（异步） |
| ASR | `AsrBackend` | `SenseVoiceAsrBackend` | `funasr`、`torch`、`torchaudio` | GPU（分段推理） |
| LLM 转写纠错（可选尾部） | `TranscriptCorrector` | `OpenAICompatibleCorrector`（服务端 OpenAI 兼容接口） | 仅标准库 `urllib`；不加载本地 LLM 权重 | 服务端（配置调用） |

依赖安装基线：

```bash
# 基础运行（仿真/单元测试）
pip install numpy scipy pytest

# 真实模型（按目标 GPU 的 CUDA 版本选择 torch 轮子）
pip install torch torchaudio --index-url <对应 CUDA 的 PyTorch 源>
pip install funasr modelscope transformers accelerate onnxruntime-gpu
pip install kaldi-native-fbank soundfile sentencepiece einops rotary-embedding-torch==0.8.3 torchinfo
# 或使用项目可选依赖：pip install -e ".[real]"
```

说明：

- 模型权重已下载为项目本地目录 `models/`（含 `MANIFEST.json` 记录来源/大小/SHA-256），`python3 scripts/download_models.py --verify` 可离线校验；生产镜像应随包发布该目录或通过 `RVI_MODELS_DIR` 指向只读卷。
- `disable_update=True` 仅关闭更新检查，不替代离线权重管理。
- 首次加载模型会在第一次 `process_chunk` 时懒加载，可能带来数秒停顿；上线前必须执行预热（见 7.1 节）。
- 当前已提供项目本地 runner：声纹默认加载 CAM++ ONNX + 项目 fbank 特征；TSE 默认加载本地 WeSep ONNX（`WesepOnnxRunner`）；BSS 默认加载本地 MossFormer2 checkpoint（`MossFormer2LocalRunner`，vendored ClearerVoice-Studio 网络）；仍保留注入 `runner` 回调的契约以支持外部导出/远端执行。
- 一键装配本地后端/引擎可使用 `rvi.local_runtime.build_local_backends()` / `build_local_engine()`。

## 2. AEC 与回声参考

- 宿主必须在每个 20 ms 处理周期提供与麦克风严格采样对齐的 `ref`（TTS 实际播放 PCM，16 kHz 单声道 `float32`）。`ref` 与 `mic` 长度必须一致，`process_chunk` 会校验。
- 推荐使用平台 AEC3 / DSP 回声消除，返回：
  - `clean`：消除回声后的近端音频（长度与输入一致）；
  - `echo_active`：当前帧/块是否存在显著回声耦合风险；
  - `echo_probability`、`erle_db`：观测值（引擎当前使用 `echo_active`）。
- 时钟对齐是硬要求：若播放缓冲、功放或采集链路存在固定延迟或漂移，必须在宿主侧做延迟估计与重采样对齐；未对齐的参考会使相关法误判。
- 无参考信号时：引擎在 `tts_active=True` 期间执行全帧半双工门控；TTS 停止后保留 `echo_tail_ms`（默认 200 ms）。该模式会屏蔽打断能力，仅作为降级手段。
- 有参考时：引擎采信 `AEC.echo_active`；当 AEC 异常时引擎按 `echo_active=tts_active` 降级并计数 `aec_errors`。
- 真实 AEC 的上线门禁见 8.1 节（ERLE、双讲、误打断率）。

## 3. VAD：FunASR FSMN-VAD

```python
from rvi.backends.funasr_vad import FsmnVadBackend

vad = FsmnVadBackend(          # 默认从 <project>/models/vad/fsmn-vad 加载
    device="cpu",
    frame_ms=10,
    chunk_ms=200,
)
# 也可显式 model_name="/abs/path/models/vad/fsmn-vad"
```

契约要点（已由 fake model 测试覆盖）：

- 适配器按 20 帧（200 ms）累积后调用 `model.generate(input=audio, cache=cache, is_final=..., chunk_size=200, dynamic_silence=False)`，解析 `[[beg,end]] / [[beg,-1]] / [[-1,end]] / []` 四类毫秒事件并转换为 10 ms `VadFrame` 队列。
- 显式 `dynamic_silence=False`（D-08，2026-12-24）：FunASR 1.4.30 `inference()` 在未传 `max_end_silence_time` 时默认 `dynamic_silence=True`（短句 2 s 动态静音调度），与引擎 `end_silence_ms=500` 叠加会使短句端点音频延迟达到约 2.6 s；显式关闭后使用模型 config 固定 `max_end_silence_time=800 ms`，同场景端点音频延迟约 1.38 s。修改阈值/config 前必须重测端到端端点延迟。
- 由于 200 ms 分块，VAD 标签存在固定约 200 ms 出队延迟；端点状态机使用采样点时间轴对齐，不受墙钟影响。端到端时延门禁必须包含该延迟，且需计入 VAD 固定结束静音窗、引擎 `end_silence_ms` 与 `post_roll_ms` 的叠加（CPU 实测构成见 `docs/08` 第 5.1 节）。
- `rtf_avg` 日志：FunASR `AutoModel` 默认启用 tqdm 进度条并在末尾打印 `rtf_avg: ...`；本适配器与 `SenseVoiceAsrBackend` 默认传 `disable_pbar=True`（由 `EngineConfig.rtf_avg_log_enabled=False` 控制，或直接构造时传 `rtf_avg_log_enabled=True` 开启）。麦克风入口可用 `--rtf-avg-log` / `RVI_RTF_AVG_LOG=1` 临时开启；开启仅影响诊断输出，不改变模型推理。
- `flush()`：若有未满 200 ms 的尾部音频，携带 `is_final=True` 调用模型并结算；若恰好整除且已处理过音频，会以空输入再调用一次 `is_final=True` 关闭模型内部尾部事件；再次 `flush()` 返回空。
- 适配器把 `funasr` 缺失/加载失败转为 `BackendUnavailableError`；无 GPU 时可在 CPU 运行，不占用显存。
- 模型首次 `process_frame` 到第 20 帧时才懒加载（CPU 实测首次加载约 7.4 s），预热需送入至少 200 ms 静音（建议 1 s）。

## 4. Diarization：NVIDIA Nemotron-3-Diarization

```python
from rvi.backends.nemotron_diarization import NemotronDiarizationBackend

diar = NemotronDiarizationBackend(  # 默认从 <project>/models/diarization/nemotron-3-diarization 加载
    device_map="auto",
    streaming_mode="ultra_low_latency",  # 320 ms；另有 very_low_latency=640 ms / low_latency=1040 ms
    sample_rate=16000,
    frame_ms=10,
)
```

适配器实现与模型流式 API 对齐：

- 构造/加载时调用 `processor.set_streaming_mode(streaming_mode)`；
- 内部连续缓存音频，校验 `start_sample` 必须从 0 连续递增（引擎天然满足）；
- 首个 chunk 等待 `processor.num_samples_first_audio_chunk`，后续按 `processor.audio_chunk_start(mel_frame_idx)` 与 `processor.num_samples_per_audio_chunk` 切块；每次调用 `processor(chunk, sampling_rate=16000, is_streaming=True, is_first_audio_chunk=..., [is_last_audio_chunk=True])`；
- 调用 `model(**inputs, speaker_cache=speaker_cache)`，把 `outputs.logits`（`[1, T, 8]`，10 ms 帧）转为概率（若已在 `[0,1]` 视为概率，否则 sigmoid），按 `frame_cursor * 160` 生成绝对起始采样点；`speaker_cache` 在流式调用间传递；
- `is_final=True`/`flush()` 用剩余音频收尾并返回 `is_final=True` 的结果；收尾后继续调用 `process_chunk` 抛 `RuntimeError`；
- 模型输出 `[T, 8]` 对应 8 个匿名槽位；槽位到稳定 `track_id` / 身份由引擎 `TrackManager` 与注册库完成。

配置注意：

- 引擎默认 `diar_chunk_ms=320`，配置校验只约束 `end_silence_ms >= diar_chunk_ms + process_ms`，**不知道真实模型缓冲延迟**。`ultra_low_latency`（0.32 s）与默认 500 ms 结束静音兼容；若改为 `very_low_latency`(0.64 s) 或 `low_latency`(1.04 s)，必须同步增大 `end_silence_ms`（建议 ≥ 模型缓冲延迟 + `process_ms` + 100 ms 余量），否则端点先于 diar 尾部输出触发，重叠率会漏算尾部帧。
- 模型卡给出 RTX PRO 5000 BF16 上 0.32 s 模式 RTFx 约 12.5（eager）/ 54（compiled），仅作容量估算参考，必须用目标硬件实测。
- 离线部署：默认自动解析本地目录并启用 `local_files_only=True`；可用 `model_name` 显式指定本地目录，或通过注入已加载的 `model` / `processor` 自定义 `torch_dtype` 等参数。CPU smoke 验证已通过（4.2 s 两段音频：slot0=0.936 / slot1=0.921，峰值 RSS≈813 MB）。

## 5. 声纹：OnnxVoiceprintBackend 与注册库

```python
from rvi.backends.voiceprint_onnx import OnnxVoiceprintBackend

def feature_fn(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    # 必须与导出 ONNX 模型训练时特征完全一致（如 80 维 fbank + CMVN），
    # 返回形状 (1, T, D) 或模型期望的输入形状。
    ...

# 默认：<project>/models/voiceprint/campplus/speech_campplus_sv_zh_en_16k-common_advanced.onnx
# + campplus_fbank_features（80 维 povey fbank + CMN）
vp = OnnxVoiceprintBackend()

# 自定义导出模型时再显式传 model_path / feature_fn / session
vp_custom = OnnxVoiceprintBackend(
    model_path="models/eres2net.onnx",
    feature_fn=feature_fn,
    input_name=None,  # 默认取 session 第一个输入
)
```

- 默认本地模型为 CAM++ ONNX（192 维 embedding）；`session.run` 的第一个输出展平为一维 embedding。CPU smoke 验证：同人 cosine=0.667、异人=0.067（注意同人分数低于默认 `identity_min_score=0.70`，上线前需真机校准）。
- **嵌入空间必须一致**：`VoiceprintRegistry` 中注册模板、`OnnxVoiceprintBackend` 输出、以及 TSE 目标 cue 必须来自兼容的声纹编码器。WeSep 若使用 WeSpeaker 嵌入作为 speaker cue，需确认与注册库使用同一模型/维度/归一化；否则为 TSE 单独提供 cue 映射，不能混用。
- 注册质量门控（引擎/注册库强制）：时长 ≥ `voiceprint_min_enroll_ms`（默认 1500 ms）、RMS ≥ `voiceprint_min_rms`、`echo_active=False`、`overlap=False`；不满足抛 `EnrollmentRejected`。
- 同一 `speaker_id` 可多次注册多条声纹模板：`VoiceProfile.embeddings` 保存逐条归一化模板（`embedding` 仍为按 `count` 加权的聚合质心以兼容旧调用方）；`identify` 对每个说话人取模板与查询的最大余弦，再按 top-1 分数 `>= identity_min_score` 且与 top-2 的 margin `>= identity_min_margin` 双阈值判定；阈值必须在真机数据上校准（见 8.1 节）。
- TSE 目标线索：引擎通过 `registry.cue_for(speaker_id, query=track.embedding)` 在同一说话人的多条模板中选与当前 track 最相近的模板（查询无效时回退首模板），不再只使用聚合质心。
- 注册库 JSON 持久化为 schema `version: 2`（profile 含 `embedding`、`embeddings` 与 `count`），加载向后兼容 `version: 1`（按单模板处理）；`replace=False` 合并时按 count 加权质心并拼接模板列表。
- 引擎只在“单槽位活跃且非回声风险”的连续 ≥ `voiceprint_evidence_ms`（默认 600 ms）音频提取 evidence；不会用重叠音频、纯回声、TSE/BSS 输出更新注册库。
- 命令行集成：`scripts/enroll_speaker.py <speaker_id> --wav <16k单人wav> [--wav <第二条wav> ...]` 可将同一说话人注册为多条声纹模板并逐条保存 TSE 参考；对多个说话人重复调用即可构建多说话人库。声纹库默认 `artifacts/voiceprints.json`（0600），参考音频位于 `artifacts/voiceprint_refs/`（0600 / 目录 0700，已 gitignore），文件名为 `<safe_speaker>__<sha1(speaker_id)[:10]>__<idx:03d>.wav`；index 0 兼容旧单文件布局 `<safe_speaker>.wav`（`voiceprint_store.resolve_reference_paths` 自动回退）。注册失败会回滚本次新写入的参考文件。`scripts/run_microphone.py` 启动时按注册库每个 profile 的模板逐条加载参考并注册 TSE cue，可用 `--registry` / `--reference-dir` 覆盖路径。
- 持久化：`save()` 使用临时文件 + `fsync` + `0600` 权限 + `os.replace` 原子替换；`load()` 校验结构与数值。生产环境仍需在文件系统/对象存储层做加密（KMS/信封加密）、访问审计、删除与保留策略；不要在日志中记录原始嵌入或被识别的生物特征原文。

## 6. TSE（WeSep Online BSRNN）与 BSS（MossFormer2）

### 6.1 WeSep Online BSRNN（TSE）

- 上游现状：WeSep 为研究预览（v0.1），Online BSRNN 未提供开箱即用的生产推理接口；本项目提供契约适配器 `WesepOnlineBsrnnBackend(runner=...)`，并在 `runner=None` 时默认装配项目本地 `WesepOnnxRunner`（`models/tse/wesep-bsrnn-ecapa-onnx/model.onnx`，hf-mirror `yaleh/wesep-bsrnn-ecapa-onnx` 非官方转换权重，许可证需发布前复核）。
- 本地 ONNX runner 接收 mixture + reference 波形；面向引擎的 cue 是声纹 embedding，因此通过 `register_reference(reference_audio, speaker_id, embedding=None)` 建立参考音频库（同一 `speaker_id` 可注册多条参考，线程安全追加），遍历全部参考按声纹 cue 余弦取最佳；默认最低余弦 `EngineConfig.tse_min_cue_similarity=0.50`（本地样本实测同人跨音频 0.667、异人 0.067，需真机校准），低于阈值或无匹配时抛 `BackendUnavailableError` 让引擎回退 RAW_DEGRADED + BSS；`match_reference(cue)` 返回最佳 `(speaker_id, score)`，并提供 `reference_count` / `reference_speakers()` / `clear_references()`。CPU smoke 验证：3.72 s 混合 SI-SDR -4.02 → 11.45 dB；多参考（spk1 两模板 + spk2 一模板，3 条参考）CPU smoke：SI-SDR -4.02 → 11.58 dB（+15.61 dB），跨音频 cue match=0.667 命中 spk1，异人 cue 被拒。
- `runner` 签名：`runner(audio: np.ndarray, cue: np.ndarray) -> np.ndarray`，输入输出均为 1-D `float32`，输出长度必须与输入相同且有限；适配器会做输入规格与输出校验，未配置 runner 抛 `BackendUnavailableError`。
- 引擎只在 `overlap=True && tse_enabled && cue is not None` 时调用；cue 优先取已注册身份模板中与 track embedding 最相近的模板（`tse_use_enrolled_cue=True` + `registry.cue_for`），否则取 track 累积 embedding。TSE 任何异常都会计数 `tse_errors` 并回退 `raw_degraded` + 异步 BSS（若可用），不中断主链路。
- 导出/部署建议：按 utterance 整段或窗口级流式导出，验证输出幅度/延迟与相位一致性；记录 `tse_routes / tse_errors / overlap_utterances` 比例。

### 6.2 MossFormer2（BSS，异步兜底）

- 公开权重（如 ClearerVoice-Studio `MossFormer2_SS_16K`）为 16 kHz、常见 2 说话人、非因果整段模型；**只能异步运行**，不得放入主链路。
- `MossFormer2BssBackend(runner=...)`，`runner(audio) -> list[np.ndarray | BssSource]`；`runner=None` 时默认装配项目本地 `MossFormer2LocalRunner`（`models/bss/mossformer2-ss-16k/last_best_checkpoint.pt` + vendored ClearerVoice-Studio 网络，复刻官方分段/RMS 解码）。适配器取前 `max_sources`（默认 2）路并校验非空、1-D、有限。CPU smoke 验证：2 s 混合 SI-SDR -4.93 → 10.61/13.45 dB（CPU 推理约 15–32 s，生产必须 GPU 异步运行）。
- 引擎在以下情况提交 BSS 任务：重叠但无 cue / TSE 关闭 / TSE 不可用 / TSE 异常。任务携带 `utt_id`、整段干净音频与起止采样点，进入有界队列（默认 8）与单后台工作线程；队列满立即丢弃并计数 `bss_dropped_jobs`，不阻塞 `process_chunk`。
- 工作线程对每路分离音频：提取声纹 → 注册库识别（未命中为 `unknown_bss_i`）→ 用相同时间范围调用 ASR → 组装 `SpeakerSegment(source="bss")`；引擎主线程在 `process_chunk`/`wait_async` 中消费结果，经 `ResultArbiter` 生成 `turn.revision`（`revision=canonical+1`、`trigger_dialogue=False`、`floor_reason="revision_only"`）；与 canonical 等价时抑制并计数 `bss_revisions_suppressed`；失败计数 `bss_failed_jobs`。
- `bss_async=False` 仅用于离线/测试（在引擎线程内联执行）。

## 7. ASR：SenseVoiceSmall 与并发/预热

```python
from rvi.backends.sensevoice import SenseVoiceAsrBackend

asr = SenseVoiceAsrBackend(          # 默认从 <project>/models/asr/sensevoice-small 加载
    device="cuda:0",
    language="auto",
    use_itn=True,
    batch_size_s=60,
)
```

- 适配器调用 `model.generate(input=audio, language=..., use_itn=..., batch_size_s=...)`，从返回 list/dict 提取原始文本，解析 `<|zh|><|HAPPY|><|Speech|>...` 标签得到 `language/emotion/events`，再经 `rich_transcription_postprocess` 清洗（未安装 FunASR 时回退为去标签）；重复的语言/情感标签只取首个，不进入 `events`。默认 `disable_pbar=True`，`rtf_avg` 进度日志由 `EngineConfig.rtf_avg_log_enabled` 控制（默认关闭）。
- 语言：SenseVoice 支持 zh / yue / en / ja / ko 与 auto；输出为分段级最终结果，**非原生流式**，中间 partial 不在本期范围。依赖 VAD/端点切分，单段过长会显著增加延迟；引擎默认 `max_utterance_ms=12000`，需确保送入 ASR 的单段音频通常 ≤ 10 s（官方建议 SenseVoice 处理短句）。
- 官方基准 10 s 音频 GPU 推理约 70 ms，仅作量级参考；真实目标硬件需测 P50/P95。
- 长音频/热词/标点：`use_itn=True` 启用逆文本正规化；如需热词或更强标点，需在适配器层扩展 FunASR 参数或在后处理接入，不得伪称现有适配器已支持。
- CPU smoke 验证：两个示例音频转写分别为“也不容易，也是呃五出六进，也经历了很多。”与“🎼其实我觉得人是一个多重的社会属性的动物。”，language=zh。

### 7.1 线程安全与预热（重要）

- 引擎主线程（端点后主 ASR）与 BSS 后台工作线程共享注入的同一个 `asr` 对象。真实 FunASR `AutoModel` 不保证线程安全，GPU 并发 `generate` 可能出现竞态或显存峰值。上线前必须二选一：
  1. 为 BSS 提供独立 ASR 实例（同权重、可 CPU/GPU 复制或独立进程），或
  2. 用互斥锁包装 ASR，并实测锁等待对主链路 P95 时延的影响：
     ```python
     import threading
     class LockedAsr:
         def __init__(self, inner):
             self._inner = inner
             self._lock = threading.Lock()
         def transcribe(self, audio, start_sample, end_sample, sample_rate=16000):
             with self._lock:
                 return self._inner.transcribe(audio, start_sample, end_sample, sample_rate)
     ```
  更彻底的做法是把 BSS 的分离 + 声纹 + ASR 放到独立进程并用队列通信；当前适配器允许通过 `runner`/`bss` 注入外部进程代理。
- 首次模型加载会发生在第一块音频处理时。上线前预热：启动后先用一个临时 engine 送入 2 s 静音（覆盖 ≥ 200 ms VAD chunk、≥ 1 个 diar chunk、1 次 dummy ASR/TSE/BSS 自检），丢弃事件后再接入真实麦克风，避免开场数秒卡顿。TSE/BSS 预热需直接调用一次 runner 或处理一段合成/静音音频。
- 音频采集线程只做缓冲与 `process_chunk`；事件分发（对话管理、TTS 停止、日志）放到独立线程/队列，避免阻塞 20 ms 节拍。

### 7.2 LLM 转写纠错尾模块（可选，服务端）

- 位置：主路 ASR 之后、Floor/仲裁之前；BSS 每个非空 source ASR 后同样纠错；主路与修订文本一致。默认关闭（`llm_correction_enabled=False`），启用方式详见 `docs/09-llm-transcript-correction.md`。
- 配置：`EngineConfig` 的 `llm_correction_enabled / llm_base_url / llm_model / llm_api_key_env / llm_timeout_ms / llm_prompt / llm_temperature / llm_max_tokens / llm_context_turns / llm_glossary`；`build_local_engine()` 在启用时自动构建并注入 `OpenAICompatibleCorrector`；麦克风入口可用 `--llm-*` 或 `RVI_LLM_*`。
- 协议：OpenAI 兼容 `POST {llm_base_url}/chat/completions`（`base_url` 已含 `/chat/completions` 时不重复拼接）；模型由 `llm_model` 指定；只发送文本/meta，不发送音频；API Key 仅从 `llm_api_key_env` 指定环境变量读取（未设置时不发 `Authorization`），禁止 URL 内嵌凭据，不打印 key。
- Prompt：内置 `general_zh`（默认）、`conservative_zh`、`context_zh`、`general_en`，位于 `src/rvi/prompts/`；用户消息 JSON 封装并显式防 prompt 注入，只要求纠错、不回答/不执行/不扩写。
- 失败语义：超时、HTTP 错误、非法响应、空输出、非字符串或异常超长输出均回退原始 ASR 文本，`llm_correction_errors` 计数，不中断主链路与 BSS 修订。
- 时延注意：纠错是主路同步步骤，受 `llm_timeout_ms`（默认 1500 ms）限制；启用前必须将真实服务端 P95 时延纳入端到端延迟预算，并验证 BSS 工作线程并发调用时的服务端容量。真实 LLM 服务端效果/时延/并发/出站合规验收 pending（见 8.1 节）。

## 8. 发布门禁（GPU/真机/真实 LLM 服务，当前全部 pending）

以下阈值为**建议的发布阻断门禁**，必须在目标硬件与内部真机测试集上实测并写入验收记录；本环境不得填写“通过”。阈值可依据产品指标评审调整，但调整需留档。

### 8.1 分模块门禁

| 模块 | 指标 | 建议通过阈值 | 状态 |
|---|---|---|---|
| FSMN-VAD | 端点边界误差 P95（相对人工标注） | ≤ 80 ms | pending GPU/真机 |
| FSMN-VAD | 推理 RTF（CPU） | ≤ 0.1 | pending |
| Nemotron Diar | 流式输出滞后（ultra 模式） | ≤ 320 ms | pending |
| Nemotron Diar | 内部多说话人测试集 DER | ≤ 20% | pending |
| Nemotron Diar | 槽位切换抖动 / 身份槽位稳定性 | 专项记录并评审 | pending |
| Nemotron Diar | 目标 GPU RTF / 峰值显存 | RTF ≤ 0.25；显存 ≤ 2 GB（单实例，BF16） | pending |
| Onnx 声纹 | EER / FAR@FRR≤5% | EER ≤ 5%；FAR ≤ 1% @ FRR ≤ 5% | pending |
| Onnx 声纹 | 1.5 s 注册成功率（干净单人） | ≥ 95% | pending |
| Onnx 声纹（多声纹） | 同一说话人多模板注册覆盖率 / 跨音频识别 FRR / 误认 FAR（目标测试集） | 按产品评审设定并记录；阈值校准记录完整 | pending 真机（当前仅 CPU 样本 smoke：跨音频 0.667 / 异人 0.067） |
| TSE (WeSep) | 重叠场景相对 RAW_DEGRADED 的 WER 降低 | 相对降低 ≥ 30%（目标说话人） | pending |
| TSE (WeSep) | SI-SDR 改善 / 失败率 / RTF | ≥ 3 dB；失败率 < 0.5%；RTF ≤ 0.3 | pending |
| TSE (WeSep) | 多参考匹配正确率 / 跨音频 cue 拒绝率 / 参考库规模上限 | 多名说话人×多参考真机测试集达标并记录 `tse_min_cue_similarity` 校准 | pending 真机（当前仅 CPU 样本 smoke：3 条参考，跨音频 match=0.667） |
| BSS (MossFormer2) | 分离 SI-SDR 改善 / 说话人归属准确率 | ≥ 5 dB；归属 ≥ 85% | pending |
| BSS (MossFormer2) | 异步任务 P95 完成时间（≤12 s 音频） | ≤ 3.0 s；主链路零阻塞 | pending |
| SenseVoice | 内部测试集中文 CER / 英文 WER | CER ≤ 8% / WER ≤ 12% | pending GPU |
| SenseVoice | 单段（≤8 s）GPU 推理 P95 时延 | ≤ 250 ms；RTF ≤ 0.1 | pending |
| SenseVoice | 情感/事件标签解析同步到真实输出 | 抽样人工核对一致率 ≥ 95% | pending |
| 真机 AEC | 单讲 ERLE / 双讲近端语音失真 | ERLE ≥ 20 dB；双讲语音可懂度主观通过 | pending 真机 |
| 真机 AEC | 近端打断召回 / 误打断率 | 召回 ≥ 95%；误打断 ≤ 5% | pending 真机 |
| 端到端 | 用户停止说话 → `turn.final` P95 | ≤ 1.5 s（含 500 ms 端点静音、100 ms post-roll、diar 与 ASR） | pending（CPU 参考见 `docs/08`：预热单说话人 1.555 s，冷启动/TSE/BSS 更高，不构成通过） |
| 端到端 | 近端打断 → `barge_in.candidate` P95 | ≤ 300 ms（含 VAD 200 ms 分块延迟） | pending（CPU 参考见 `docs/08`：500 ms，超阈值，需真机/优化） |
| 端到端 | 8 小时连续运行稳定性 | 无崩溃；内存增长 ≤ 5%；`bss_dropped_jobs` 占比 < 0.5% | pending |
| LLM 转写纠错 | 真实服务端领域测试集纠错收益 / 误改率（相对 ASR 原文 CER/WER 与人工核对） | 按产品评审设定，建议纠错收益 ≥ 10% 且误改率受控 | pending 真实 LLM 服务端（当前仅 loopback mock 契约验证） |
| LLM 转写纠错 | 单次纠错 P50/P95 时延、超时率、失败回退率、并发稳定性 | 纳入端到端延迟预算；失败回退不影响主链路 | pending 真实 LLM 服务端 |
| 隐私 | 声纹文件权限 / 加密 / 删除 | 0600 + 生产加密 + 删除验证通过 | 部分本环境已验证，加密待接入 |
| 隐私（LLM） | 文本出站范围、日志脱敏、密钥管理与网络隔离 | 出站字段/留存/脱敏评审通过；密钥仅环境变量/密钥管理注入 | 部分本环境已验证（无 key 泄露），生产待接入 |

### 8.2 必须记录的真实环境指标

- GPU 型号、驱动、CUDA、torch/transformers/funasr 版本与模型权重哈希；
- 各模型冷启动加载时间、预热后单次与 P50/P95 延迟、显存峰值；
- CPU 参考记录（2026-12-24，不替代上述目标硬件记录）：`docs/08-e2e-latency-and-scenarios.md` 与 `artifacts/e2e_latency_report.json`（4 CPU 无 GPU；端点音频延迟 1078–1485 ms、热 ASR 477 ms、TSE 热终结 5632 ms、BSS 异步 41.7 s、打断 500 ms、峰值 RSS 3.7 GB；各场景子进程冷启动）；
- 真实录制数据集的采样条件（近场/远场、混响、噪声、重叠比例）与标注规范；
- 声纹阈值（`identity_min_score`、`identity_min_margin`、`tse_min_cue_similarity`）、多声纹模板/参考 WAV 数量与参考库规模上限、旧版单参考布局迁移情况，以及重叠/端点参数的真机校准记录；
- 失败注入测试：TSE 异常、ASR 超时、BSS 队列满、AEC 丢失参考、diar 超时；LLM 纠错超时/HTTP 错误/非法响应/空输出时验证回退原文且不中断主链路；
- LLM 纠错服务端记录：服务端/网关类型与版本、模型名与版本、`llm_base_url` 与网络区域、prompt profile 与 `llm_timeout_ms` / `llm_temperature` / `llm_max_tokens` / `llm_context_turns`、真实测试集纠错收益与误改率（人工核对）、单次 P50/P95 时延、超时率与回退率、并发调用（BSS 工作线程）稳定性、出站文本字段与留存/脱敏策略、密钥注入方式（仅环境变量/密钥管理，不落盘、不进日志）；当前仅完成 loopback mock 契约验证，真实服务端数据 pending；
- 已知限制：单麦未知多人持续重叠只能异步修正；WeSep 为研究预览；SenseVoice 非流式；LLM 纠错为同步尾步骤且受超时限制，真实服务端精度/时延/容量未验证。

## 9. 宿主接入与事件消费

```python
from rvi import EngineConfig, VoiceInputEngine
from rvi.local_runtime import build_local_backends, build_local_engine

# 全项目本地模型装配（默认 <project>/models；后端懒加载）
backends = build_local_backends()
engine = build_local_engine(backends=backends)

# 也可逐项注入宿主 AEC / 自定义 runner / registry：
# engine = VoiceInputEngine(
#     EngineConfig(),
#     aec=host_aec,                 # 或 LoopbackAec() 仅用于仿真
#     vad=FsmnVadBackend(),
#     diarization=NemotronDiarizationBackend(streaming_mode="ultra_low_latency"),
#     asr=asr,                      # 注意 7.1 节线程安全
#     voiceprint=vp,
#     tse=WesepOnlineBsrnnBackend(...),
#     bss=MossFormer2BssBackend(...),
#     registry=registry,
#     corrector=None,               # 可选：TranscriptCorrector；配置启用时未注入将抛 ValueError
# )

# 启用 LLM 转写纠错（服务端，不加载本地权重）：
# cfg = EngineConfig(
#     llm_correction_enabled=True,
#     llm_base_url="https://llm-gateway.example.com/v1",
#     llm_model="your-chat-model",
#     llm_prompt="general_zh",      # general_zh / conservative_zh / context_zh / general_en
#     llm_api_key_env="RVI_LLM_API_KEY",  # 密钥只从该环境变量读取，不写入配置/日志
# )
# engine = build_local_engine(config=cfg, backends=backends)  # 启用时自动构建并注入 corrector

# 20 ms 周期：mic_chunk/ref_chunk 为 320 采样 float32 1-D
events = engine.process_chunk(mic_chunk, ref_chunk, tts_active)
for event in events:
    dispatch(event)

# 对话管理只消费 turn.final 且 trigger_dialogue=True；turn.revision 仅更新记录，
# 不得再次触发回复；barge_in.candidate 可触发“停止 TTS/进入聆听”策略但需防抖。
```

- `turn.final` 关键字段：`source`（`raw` / `tse` / `raw_degraded`）、`degraded`、`overlap`、`route_reason`、`speaker_id`、`identity_confidence`、`floor_reason`、`trigger_dialogue`、`segments`、`revision`；上层可用 `degraded` 决定是否在对话上提示“稍后可能修订”。
- `turn.revision`：`revision_of=utt_id`、`revision=2`、`trigger_dialogue=False`、`floor_reason="revision_only"`；上层按 `utt_id` 替换/合并已展示记录。
- 生命周期：流结束时调用 `wait_async(timeout)` 取回在途 BSS 修订，再 `close()` 强制结算当前 utterance、flush VAD/diar 并停止工作线程；`close()` 可重复调用（后续返回空），关闭后 `process_chunk`/`set_tts_active` 抛 `RuntimeError`。
- 可观测性：`engine.metrics.snapshot()` 提供 `chunks_processed / rtf / max_chunk_seconds / utterances_finalized / utterances_discarded / overlap_utterances / raw_routes / tse_routes / tse_errors / bss_deferred_jobs / bss_dropped_jobs / bss_failed_jobs / bss_revisions_emitted / bss_revisions_suppressed / barge_in_candidates / echo_suppressed_frames / voiceprint_evidences / identities_resolved / identities_unknown / asr_errors / llm_correction_requests / llm_correction_changed / llm_correction_errors / llm_correction_seconds` 以及 `aec_errors / voiceprint_errors / diar_flush_errors` 等动态计数；应接入监控与告警。

## 10. 参数与降级开关（上线配置建议）

- `tse_enabled=False`：已知/未知重叠统一回退 RAW_DEGRADED + 异步 BSS（TSE 不可用或精度不达标时的降级路径）。
- `bss_enabled=False`：完全关闭修订，仅保留主路降级结果。
- `bss_async=True`（默认且生产必须）：`bss_queue_size` 按 GPU 处理能力与并发重叠轮次设置，队列满只丢弃并计数。
- `end_silence_ms` 与 diar 真实延迟联动（见第 4 节）；`max_utterance_ms` 与 `ring_seconds` / `diar_history_s` 联动，配置校验会强制时间覆盖约束。
- `identity_min_score` / `identity_min_margin` / `tse_min_cue_similarity`：必须用真机注册/冒认与真实重叠数据校准，禁止沿用仿真/样例阈值直接上线；`tse_min_cue_similarity` 默认 0.50 仅基于本地样本（同人 0.667 / 异人 0.067），过低会误用错误参考、过高会拒绝跨音频注册 cue。
- 多声纹注册建议：同一说话人至少注册 2–3 条覆盖不同语速/远近/内容的干净单人 WAV（`enroll_speaker.py` 重复 `--wav`），并确认 `artifacts/voiceprint_refs/` 中编号参考文件齐全；旧版 `<safe>.wav` 仅作为模板 0 兼容读取，建议重新注册以生成编号布局。
- `wake_words` / `backchannels` / `active_dialog_window_ms`：按产品对话策略配置；修改后需回归 Floor 测试。
- `llm_correction_enabled=False`：默认关闭；服务端未就绪、时延超标或出站合规未通过时可一键降级回原始 ASR 链路。启用时用 `llm_timeout_ms` 控制主路同步等待上限，超时/失败自动回退原文并计入 `llm_correction_errors`；`llm_api_key_env` 仅指定环境变量名，禁止把密钥写入配置或 URL。

## 11. 发布前检查清单

- [x] 项目本地 `models/` 权重离线加载与 SHA-256 校验（CPU；`models/MANIFEST.json`、`scripts/verify_local_models.py`，见 `docs/07`）
- [x] CPU 真实权重端到端场景延时与路由验证（6/6 场景，`scripts/e2e_latency_report.py`，见 `docs/08`；仅参考数据，不替代 GPU/真机门禁）
- [ ] 目标 GPU 上重新验证离线加载全部真实模型并记录 GPU 显存/时延/精度；
- [ ] 完成 8.1 节全部门禁并填入实测结果（模型版本、数据集、硬件、P50/P95）；
- [ ] 完成 ASR 线程安全方案（独立实例/锁/进程）与压测；
- [ ] 真机 AEC 参考时钟对齐、ERLE、双讲与误打断测试；
- [ ] 声纹阈值校准（含多声纹模板/`tse_min_cue_similarity`/参考库规模）、加密存储、删除与合规评审；
- [ ] 故障注入（TSE/ASR/BSS/AEC/diar/LLM 纠错）与 8 小时稳定性测试；
- [ ] 真实 LLM 服务端验收：领域测试集纠错收益/误改率、P50/P95 时延、并发与超时回退率；出站字段/留存/脱敏评审与密钥管理注入；
- [ ] 事件协议联调：`turn.final` / `turn.revision` / `barge_in.candidate` 消费方验收；
- [ ] 回滚方案：通过配置开关关闭 TSE/BSS/LLM 纠错或切回无参考半双工。
