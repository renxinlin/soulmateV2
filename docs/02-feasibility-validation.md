# 可行性验证报告（实现前门禁）

- 日期：2026-12-21（2026-12-24 环境增补；2026-12-29 按 `docs/15` 综合重构增补）
- 输入基线：`docs/01-requirements-and-design.md` v1.0
- 增补说明：2026-12-24 已安装真实依赖、下载全部模型到项目 `models/` 并完成 CPU 本地真实权重 smoke 验证（8/8 通过，见 `docs/07`）；真实模型 GPU/真机精度、时延、显存与真机 AEC 仍按本文与 `docs/06` 第 8 节作为发布门禁（pending）。
- 结论：**Conditional GO（有条件通过）**
  - 软件架构、流式状态机、仿真全链路、适配器代码可在当前 CPU 环境完成并验证；
  - 真实模型的精度、时延、显存与 AEC 效果**不在本环境通过**，列为 GPU/真机发布前门禁，禁止用仿真结果冒充真实模型验收。

## 1. 环境探测结果

探测脚本：`scripts/probe_env.py`，原始输出：`artifacts/env_probe.json`。

| 项目 | 结果 |
|---|---|
| Python | 3.12.16 |
| 平台 | Linux x86_64 |
| CPU | 4 核 |
| 内存 | 8.32 GB |
| GPU | 无，`nvidia-smi` 不存在 |
| NumPy / SciPy / onnxruntime | 已安装 |
| pytest | 已安装（9.2.0） |
| torch / torchaudio / funasr / transformers / nemo / wesep / wespeaker | **均未安装** |
| 外网 | PyPI 可达，仅用于安装 pytest；未下载模型权重 |

环境结论：

- 可以运行纯 NumPy/SciPy 的仿真后端与完整引擎测试；
- 无法在本机执行 FunASR、Nemotron、WeSep、MossFormer2、SenseVoice 的真实推理，也无法测量真实 GPU 延迟和 AEC 效果；
- 因此项目必须将“编排正确性”和“真实模型效果”分开验收。

## 2. 需求逐项可行性评估

| 需求 | 可行性 | 依据/约束 | 本环境验证方式 | 发布前待验证 |
|---|---|---|---|---|
| FR-01 音频与时间轴 | 高 | 采样点时间轴与有界环形缓冲是确定性数据结构 | 单元测试 + 场景测试 | 与真实音频驱动时钟对齐 |
| FR-02 AEC/回声门控 | 高（架构）；中（真机） | 仿真 AEC 可验证回声消除/门控/半双工逻辑；真实 AEC3 依赖参考回环与时钟同步 | 仿真回声与打断测试 | 真实回环参考、双讲、ERLE、误打断率 |
| FR-03 VAD/端点 | 高 | FSMN-VAD 官方支持 200 ms 分块流式调用与四类事件；引擎端点逻辑与后端解耦 | 仿真 VAD 测试 + FSMN 事件解析 fake 测试 | GPU/CPU 真实 FSMN 时延与端点参数校准 |
| FR-04 Diarization/Track | 高（架构）；中高（真实） | Nemotron-3-Diarization 支持流式 0.32/0.64/1.04 s、8 槽位、10 ms 帧概率；Track/身份映射由本项目实现 | 脚本化 diar + Track 单测 | 真机 DER、槽位稳定性、流式输出对齐 |
| FR-05 声纹注册/识别 | 高 | 注册库、阈值、质量门控、0600 存储可完全实现并测试 | 谱特征仿真声纹单测 + 引擎集成 | WeSpeaker/ERes2Net 真机 FAR/FRR 与阈值校准 |
| FR-06 重叠路由 | 高 | 纯逻辑，可在仿真中覆盖 RAW、已知逐个 TSE → 残差 BSS、无分离候选 RAW 兜底 | 集成/契约测试 | 真实 diar 重叠判定阈值调参、残差消除标定 |
| FR-07 Online TSE | 中 | WeSep 定位为 TSE 且需要 cue；官方仓库当前自述 v0.1 research preview、生产部署未支持，官方预训练包/本地 CLI 仍在完善 | Runner 合约测试 + 仿真 TSE 路由/失败回退 | BSRNN 流式导出、RTF、SDR/WER 改善、失败率 |
| FR-08 残差构建与 BSS | 中高 | MossFormer2 公开模型以整段/非因果、2 人混合为主；仅处理 TSE 后残差可行，放入主链路不可行 | `ResidualBuilder`/残差 BSS/归属去重/能力边界契约测试 + 慢 BSS 非阻塞测试 | 残差消除质量、分块一致性、排列归属、真实延迟与算力、5 源模型升级 |
| FR-09 ASR | 高（分段） | SenseVoiceSmall 非自回归、分段推理快；非原生 cache-aware 流式，端点后 final 可行，partial 列为非目标 | fake 模型验证适配器清洗/标签解析 | GPU 真机短句延迟、WER、热词/标点 |
| FR-10 不可变最终事件与收敛 | 高 | 局部收敛/超时/晚到丢弃为纯状态逻辑；已删除 Arbiter/revision | 契约/集成测试 | 真实模型分支时延下 `overlap_join_timeout_ms` 标定 |
| FR-11 去除 Floor | 高 | 删除 Floor 模块/字段/调用；业务侧自行实现策略 | 导入/配置/事件断言 + 集成测试 | 业务侧对话策略联调 |
| FR-12 打断 | 中高 | 架构可测；效果依赖 AEC 质量 | 仿真回声下打断测试 | 真机双讲误打断率/打断延迟 |
| FR-13 降级/背压 | 高 | 队列有界、异常捕获、降级路径明确 | 单测 + 故障注入 | 真机长时间稳定性/内存 |
| FR-14 可观测性 | 高 | 线程安全计数器 + JSONL 事件 | 测试 + demo/benchmark | 接入实际监控系统 |
| FR-15 隐私 | 高（基础） | 文件 0600、原子写、删除；生产加密/KMS 待接入 | 持久化权限测试 | 加密存储、合规评审 |
| FR-16 仿真/回放 | 高 | 仿真后端全部可在 4 核 CPU 运行 | 全量 pytest + demo + benchmark | 与真实后端交叉比对 |
| NFR-01 实时性（仿真） | 高 | 轻量 NumPy/SciPy 处理预计远快于实时 | benchmark 输出 RTF | 真实模型 RTF/排队延迟压测 |
| NFR-02 有界内存 | 高 | 各缓冲/队列有上限 | 单测 + 审查 | 8 小时老化测试 |
| NFR-03 确定性 | 高 | 仿真后端无随机过程 | 重复运行测试 | - |
| NFR-04 可替换 | 高 | Protocol + 依赖注入 | 合约测试 | - |
| NFR-05 真实模型门禁 | 未验证 | 当前无 GPU/权重/依赖 | 仅记录门槛 | **发布阻断项** |
| NFR-06 测试覆盖 | 高 | 需求→测试映射 | pytest + 追踪表 | - |
| NFR-07 过程留档 | 高 | docs/artifacts 全链路 | 文档检查 | - |

## 3. 关键技术判断（来自公开资料）

1. **Nemotron-3-Diarization**：约 1 亿参数，输出 `[T, 8]` 逐帧活动概率，8 个通道按首次到达顺序排列，帧步长 10 ms；Transformers 流式模式最低推荐输入缓冲延迟 0.32 s（另有 0.64 s、1.04 s）。模型卡给出在 RTX PRO 5000 BF16 上 0.32 s 模式 RTFx 约 12.5（eager）/ 54（compiled）。这说明“流式 diarization 提供匿名槽位”可行，但必须使用 GPU 并自行完成流式缓存与时间对齐。
   参考：<https://huggingface.co/nvidia/Nemotron-3-Diarization>、<https://huggingface.co/docs/transformers/model_doc/nemotron3_diarization>。
2. **FunASR FSMN-VAD**：流式调用以 200 ms chunk 调用 `generate(input, cache, is_final, chunk_size)`，事件语义为绝对毫秒：`[[beg,end]]`、`[[beg,-1]]`、`[[-1,end]]`、`[]`。适配器可据此生成排队帧标签。
   参考：<https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README_zh.md>。
3. **SenseVoiceSmall**：官方定位为非自回归端到端多任务语音理解模型，10 s 音频 GPU 推理约 70 ms（官方基准），支持中/粤/英/日/韩、情感和音频事件；官方主路径依赖 VAD 分段，不是原生 cache-aware 流式模型。FunASR 的实时分块方案使用专用流式 checkpoint（如 Paraformer streaming），而非 SenseVoiceSmall。
   参考：<https://github.com/FunAudioLLM/SenseVoice/blob/main/README_zh.md>、<https://github.com/modelscope/FunASR/blob/main/README.md>。
4. **WeSep Online BSRNN**：官方仓库当前定位为目标说话人提取（TSE）工具包，支持 speaker/spatial/visual/textual cue；README 标注 v0.1 为研究预览，生产部署尚未支持，官方预训练模型与本地 CLI 仍在收尾。因此项目中只能以 Runner 合约 + 仿真 TSE 验证路由，真实模型集成列为专项风险。
   参考：<https://github.com/wenet-e2e/wesep>。
5. **MossFormer2 BSS**：公开可用的 ClearerVoice-Studio `MossFormer2_SS_16K` 面向 16 kHz、常见 2 说话人混合，非因果整段模型；可以按窗口异步补转写，不适合作为低延迟主链路。
6. **TSE → 残差 BSS + 逐分支 ASR**（`docs/15` 取代并行方案）：先由已知说话人逐个 TSE 去除目标，再仅对残差 BSS 覆盖未知/失败目标；所有有效分支分别 ASR，收敛为不可变 `turn.final`，不再有 revision/重复触发。

## 4. 本环境可执行的验证方案（可行性确认）

| 验证项 | 方法 | 通过标准 |
|---|---|---|
| 仿真全链路能跑通 | 用合成音色 + 脚本 diar + 仿真 ASR/TSE/BSS 驱动引擎 | 生成预期 `speech.started`/`turn.final`（含 `segments`） |
| 路由正确 | 单人、已知重叠、未知重叠、TSE 失败四个场景 | 分别命中 RAW、TSE、BSS、回退 BSS |
| 回声/打断 | 回声-only 与 TTS 中近端打断 | 前者无转写；后者有 `barge_in.candidate` 且正确识别 |
| 非阻塞分离 | 慢 BSS/慢 TSE 分支 + 触发终点的 `process_chunk` 计时 | 单次 `process_chunk` 远小于分支延迟；`wait_async` 后收敛出 `turn.final` |
| 去重/归属 | TSE 已覆盖已知 + BSS 泄漏返回同一人 vs 返回未知 | 泄漏仍 ASR 但不新增 segment（`bss_known_leakage`）；未知生成 `unknown_bss_i`；只发一次 `turn.final` |
| 有界内存 | 环形缓冲淘汰、队列上限 | 无越界读取、队列满丢任务被计数 |
| 仿真实时性 | benchmark 处理 10 s 左右音频 | RTF < 1.0（目标 < 0.5） |

## 5. 明确不可在本环境验证的项目（发布门禁）

- 真实 FSMN-VAD、Nemotron-3-Diarization、SenseVoiceSmall、WeSep Online BSRNN、MossFormer2、真实声纹模型与 AEC 的准确率/时延/资源；
- 真实麦克风、扬声器、声学结构、远场混响条件下的双讲、ERLE、误打断率；
- 真实多说话人对话数据上的 DER、cpWER、说话人归属准确率、注册 FAR/FRR；
- GPU 上的端到端 P50/P95 延迟、显存、连续运行稳定性。

这些项目的具体测试矩阵与通过阈值见 `docs/06-model-integration-and-deployment.md`。

## 6. 可行性结论与执行决定

1. **GO（有条件）**：按需求文档进入代码实现；仿真后端承担本环境全部自动化验收。
2. **真实模型适配器先落地接口与懒加载实现**，用 fake 模型做合约测试；不在本环境下载/安装大模型，不伪造真实推理结果。
3. **实施中必须解决的风险点**：
   - FSMN 200 ms 排队 VAD 与端点状态机的时间戳一致性；
   - 端点确认时 diarization 覆盖到尾帧（已用配置约束 `end_silence_ms >= diar_chunk_ms + process_ms` 保证）；
   - 分支调度线程安全、BSS 归属去重、晚到结果丢弃不修改已输出事件；
   - TSE 无 cue/异常/超时时的确定性残差与 RAW 兜底。
4. 若实现阶段测试暴露需求冲突，必须回写需求/可行性文档并记录在 `docs/05-process-log.md`，不得静默偏离。

## 7. 2026-12-29 综合重构可行性增补（`docs/15`）

1. **已实现范围**：删除 Arbiter/Floor/revision；重叠固定流程“声纹确认已知说话人 → 逐个 TSE → 去除有效 TSE 构建残差 → 仅残差 BSS → 所有有效 TSE/BSS 分别 ASR → 无任何有效分离候选才 RAW 兜底”；BSS 声纹归属/去重/已知回填；残差无效/空跳过 BSS；无 segment 丢弃 `all_branches_failed`/`overlap_join_timeout`；晚到结果计 `late_branch_results_dropped`；可选 `src/rvi/tts/` 包（MeloTTS 适配 + `EchoReferenceBuffer`/`TtsAecBridge`/`TtsSession`）与核心解耦。
2. **可行性结论**：纯 NumPy/SciPy 仿真与注入 fake 可完整验证编排、超时、能力边界、导入隔离与 TTS/AEC 参考桥语义；真实残差消除质量、5 源与 GPU 时延仍需目标硬件验证（`docs/15` 7.2，pending）。当前实现与原 `docs/11`～`docs/14` 设计一致，冲突以 `docs/15` 与 `docs/01` v2 为准。
