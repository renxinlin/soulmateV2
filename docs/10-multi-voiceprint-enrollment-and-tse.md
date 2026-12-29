# 多声纹注册与 TSE 多参考匹配（Multi-Voiceprint Enrollment & TSE Reference Matching）

- 日期：2026-12-26
- 范围：同一说话人多条声纹模板注册与识别、注册库持久化 v2（兼容 v1）、TSE 多参考音频库与最佳匹配、引擎按当前语音选择最佳模板 cue、多 WAV 注册入口与运行时加载。
- 重要边界：**真实模型验证仅为项目本地 CAM++/WeSep ONNX 在 4 核 CPU 上使用 `models/samples` 语料的 smoke（spk1 两模板 + spk2 一模板）；不代表真实多说话人麦克风场景、GPU 精度/时延、参考库规模上限或发布门禁**。`identity_min_score=0.70` 与 `tse_min_cue_similarity=0.50` 需在目标设备真实音频上校准，GPU/真机门禁仍为 pending（`docs/06` 第 8 节）。

## 1. 结论摘要

- **改写前分析结论**：原代码只支持“多说话人”（不同 `speaker_id` 各自一条聚合声纹），不完整支持“同一说话人多声纹 + TSE 多参考匹配”：
  - `VoiceprintRegistry.enroll` 对同一 `speaker_id` 重复注册仅按 count 加权合并为单一质心，历史模板丢失；JSON v1 无模板列表；
  - `identify` 仅与聚合质心比较，多模板能力缺失；
  - `WesepOnnxRunner._references` 虽为列表且遍历取最佳余弦，但 CLI 与运行时只注册单条参考 WAV（`<safe_speaker>.wav`），且默认阈值 `0.95` 高于本地样本实测同人跨音频相似度 `0.667`，跨音频注册说话人 cue 会被拒绝；
  - 引擎 TSE 只使用 `profile.embedding` 聚合质心，无法按当前语音选择最相近模板。
- **改写后能力**：
  - `VoiceProfile.embeddings` 保留同一说话人的逐条归一化模板（`embedding` 仍为 count 加权质心以兼容旧 API）；`identify` 按“每说话人模板最大余弦”再算 top-1/top-2 margin；`cue_for(speaker_id, query)` 按当前 query 选最佳模板；
  - 注册库 JSON schema 升级 `version: 2` 并兼容 `version: 1`；`replace=False` 合并按 count 加权质心并拼接模板；
  - TSE 参考库线程安全支持同一说话人多条参考；`match_reference(cue)` 返回最佳 `(speaker_id, score)`；默认阈值降至可配置的 `tse_min_cue_similarity=0.50`，低于阈值仍 fail-closed 回退 BSS；
  - `scripts/enroll_speaker.py` 支持重复 `--wav` 为同一说话人注册多模板；`scripts/run_microphone.py` 启动时按模板逐条加载编号/legacy 参考 WAV；
  - 参考音频编号命名含 speaker 哈希前缀避免清洗碰撞，0600 原子写，index 0 兼容旧单文件布局。
- **验证结果**：
  - 全量 `pytest` **137 passed, 4 skipped**（141 收集项）；`compileall` 通过；
  - `scripts/verify_multi_voiceprint.py` **5/5 项通过**（4 项确定性契约 + 本地真实 CAM++/WeSep ONNX CPU smoke），产物 `artifacts/multi_voiceprint_verification.json`；
  - 真实 CPU smoke：同人跨音频 cosine=0.667、异人=0.067；单模板跨音频 identify=0.667，加入第二模板后精确匹配=1.0；`cue_for` 命中索引 1；3 条参考（spk1×2 + spk2×1）匹配正确；跨音频 match=0.667 > 0.5 命中 spk1，异人 cue 被拒；多参考 TSE SI-SDR -4.02 → 11.58 dB（+15.61 dB）。

## 2. 架构与关键实现

| 能力 | 位置 |
|---|---|
| 多模板字段 `VoiceProfile.embeddings` | `src/rvi/types.py` |
| 多模板注册/识别/`cue_for`/JSON v2/v1 兼容/合并 | `src/rvi/core/registry.py` |
| 引擎 TSE 注册 cue 选择最佳模板 | `src/rvi/core/engine.py`（`registry.cue_for(track.speaker_id, query=track.embedding)`） |
| 参考 WAV 路径/legacy 回退/0600 原子写/16 kHz 读取 | `src/rvi/voiceprint_store.py` |
| 多 `--wav` 注册入口与失败回滚 | `scripts/enroll_speaker.py` |
| 启动时按模板逐条加载参考 | `scripts/run_microphone.py` |
| 配置项与校验 | `src/rvi/config.py`（`tse_min_cue_similarity`） |
| 装配传参 | `src/rvi/local_runtime.py`（`build_local_backends`） |
| 多参考匹配/锁定/查询接口/阈值默认 0.50 | `src/rvi/backends/wesep_tse.py` |
| 验证脚本与产物 | `scripts/verify_multi_voiceprint.py`、`artifacts/multi_voiceprint_verification.json` |

### 2.1 注册库数据模型（schema v2）

```json
{
  "version": 2,
  "sample_rate": 16000,
  "profiles": [
    {
      "speaker_id": "alice",
      "embedding": [/* count 加权聚合质心（归一化） */],
      "embeddings": [[/* 模板 0 */], [/* 模板 1 */]],
      "count": 2
    }
  ]
}
```

- `embedding` 兼容旧调用方与旧测试；识别、TSE cue 与展示以 `embeddings` 为主。
- 加载 `version: 1`（无 `embeddings`）时按 `[embedding]` 单模板处理；v2 校验 `embeddings` 非空、每条维度与 `embedding` 一致。
- `load(..., replace=False)` 合并时：质心按 `count` 加权并归一化，模板列表拼接。

### 2.2 参考音频存储

```text
artifacts/voiceprint_refs/
├── alice__522b276a35__000.wav   # 模板 0（0600）
├── alice__522b276a35__001.wav   # 模板 1（0600）
└── bob__48181acd22__000.wav     # 模板 0（0600）
```

- 文件名：`<safe_speaker_name>__<sha1(speaker_id.strip())[:10]>__<template_index:03d>.wav`；哈希前缀避免 `alice/1` 与 `alice_1` 清洗后同名碰撞。
- 兼容旧布局：模板 0 若编号文件不存在，回退读取 `<safe_speaker_name>.wav`。
- 目录 0700、文件 0600、临时文件原子替换；声纹与参考音频属生物特征，`artifacts/voiceprint_refs/` 与 `artifacts/voiceprints.json` 已 gitignore。

### 2.3 TSE 多参考匹配

- `WesepOnnxRunner.register_reference(audio, speaker_id, embedding)` 使用 `RLock` 追加参考 `(unit_cue, ref_audio, speaker_id)`；同一说话人可注册多条。
- `match_reference(cue) -> (speaker_id, score)`：校验维度一致后遍历全部参考取最大余弦；低于 `min_similarity` 或无参考抛 `BackendUnavailableError`（按 `docs/15`：该目标 TSE 失败/跳过，不参与残差消除，保留在残差中由 BSS 兜底，最终必要时 RAW 兜底）。
- 新增接口：`reference_count`、`reference_speakers()`、`clear_references()`；`WesepOnlineBsrnnBackend` 原样转发，未装配本地 runner 时 `match_reference` 抛 `BackendUnavailableError`。
- `WesepOnlineBsrnnBackend.__call__` / `extract` 从最佳参考中取对应参考波形送入 ONNX；cue 匹配阈值默认 0.50。
- 引擎路由：重叠且启用 TSE 时，若注册库已解析说话人身份，则 `cue_for(speaker_id, query=track.embedding)` 选择最相近模板；否则回退 track 累积 embedding。

## 3. 配置与 CLI

新增配置：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `tse_min_cue_similarity` | `0.50` | TSE 参考匹配最低余弦，范围 `(0,1]`；低于则拒绝并回退。默认值基于样本实测（同人 0.667 / 异人 0.067），需真机校准 |

注册示例：

```bash
# 同一说话人两条模板（重复 --wav）
python3 scripts/enroll_speaker.py alice \
  --wav models/samples/speaker1_a_cn_16k.wav \
  --wav models/samples/speaker1_b_cn_16k.wav

# 第二个说话人追加到同一注册库
python3 scripts/enroll_speaker.py bob \
  --wav models/samples/speaker2_a_cn_16k.wav
```

- 输出 JSON 含 `speaker_id`、`profile_count`、`template_count`、`templates[{template_index, source_wav, reference_wav, duration_ms}]`、`registry`、`note`。
- 注册失败（如某条 WAV 被 `EnrollmentRejected`）会删除本次新写入的参考文件且不修改已保存注册库；保存失败同样回滚。
- `scripts/run_microphone.py` 启动日志输出“已加载 N 个说话人（TSE 参考 M 条，覆盖 K 个说话人）”，并逐模板加载编号/legacy 参考。

## 4. 测试与验证

自动化测试新增/更新：

- `tests/test_voiceprint_store.py`（5 用例）：命名碰撞规避、legacy 回退、0600/0700 与重采样、`enroll_speaker.py` 重复 `--wav` 多模板持久化、第二条被拒时回滚；
- `tests/test_core_components.py`：多模板 `identify`、`cue_for`、v2 保存加载、v1 兼容；
- `tests/test_config_and_audio.py`：`tse_min_cue_similarity` 默认值与非法值；
- `tests/test_local_models.py`：runner 多参考匹配/阈值/维度校验/清空，后端转发；
- `tests/test_engine_integration.py`：多注册说话人重叠路由、同一说话人多模板时选择最佳模板 cue。

验证脚本 `scripts/verify_multi_voiceprint.py`（`--skip-real` 可跳过真实模型检查）：

| 检查项 | 类型 | 结果 |
|---|---|---|
| `store_contract` | 确定性契约 | 通过：编号参考、legacy 回退、0600/0700、读写一致 |
| `registry_contract` | 确定性契约 | 通过：多模板识别 1.0、`cue_for` 最佳模板、v2 持久化、v1 兼容 |
| `tse_runner_contract` | 确定性契约（fake session） | 通过：3 参考匹配 alice/bob、按 cue 选参考波形、阈值与维度拒绝、转发/清空 |
| `engine_contract` | 仿真引擎集成 | 通过：重叠 `overlap_tse_registry`、cue 与选中模板余弦 1.0、与另一模板 0.267 |
| `real_local_cpu` | 本地真实 ONNX CPU smoke | 通过：cosine 0.667/0.067，跨音频 match 0.667，多参考 TSE +15.61 dB，异人 cue 拒绝 |

产物：`artifacts/multi_voiceprint_verification.json`（`passed=true`，`skipped_checks=[]`）。

## 5. 已知限制与待办

1. **阈值未真机校准**：`identity_min_score=0.70` 高于样本同人跨音频 0.667；`tse_min_cue_similarity=0.50` 仅依据本地 3 条样本，生产必须以真机多说话人重叠/注册数据校准并留档。
2. **样本规模小**：真实模型验证仅 spk1（speaker1_a/b）+ spk2（speaker2_a）在 CPU 上 smoke；多参考库规模上限、匹配延迟与内存占用未压测。
3. **参考库管理**：当前无参考文件删除/重建/迁移 CLI；旧版 `<safe>.wav` 仅作为模板 0 兼容读取，建议用新版脚本重新注册生成编号文件。
4. **GPU/真机门禁**：多声纹识别率、误认率、跨音频 cue 拒绝率、多参考 TSE SDR/WER/RTF 与 8 小时稳定性均列在 `docs/06` 第 8 节，保持 pending。
5. **隐私**：参考音频与注册库为生物特征，已强制 0600/0700 且 gitignore；生产加密/KMS、访问审计与删除合规待接入。
