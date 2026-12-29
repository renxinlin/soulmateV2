# 19 · 2–5 人重叠场景：测试音频与"时间-声音图"（TSE / BSS 结果直观化）

> 对应代码：`scripts/build_overlap_scenarios.py`（构建 + 引擎实跑 + 断言 + 出图）
> 产物：`artifacts/overlap_scenarios/`（`clean/`、`mix/`、`diagrams/`、`manifest.json`）
> 引擎版本：本文所有"引擎输出"均由脚本在真实 `VoiceInputEngine` 上运行得到并写入 `manifest.json`，不是手写预期。

---

## 19.1 目的与速览

用 5 个**频谱互不重叠**的合成语音构造 2–5 人、不同重叠方式的场景，并回答两个问题：

1. **TSE 处理谁、BSS 处理谁**——已知说话人走 TSE、未知说话人走残差 BSS，容量边界在哪里；
2. **测试音频可复用**——每个场景都有混音 wav、脚本化 diarization/ASR 脚本与期望结果，供后续回归测试直接加载。

| 场景 | 人数 | 已知/未知 | 重叠方式 | 检出 | TSE 路 | BSS 路 | 覆盖 | degraded | route_reason |
|---|---|---|---|---|---|---|---|---|---|
| S01 已知×2 错峰 | 2 | 2/0 | 两端错峰（中段重叠） | 2 | 2 | 0 | 2/2 | false | `overlap_tse` |
| S02 已知+未知 错峰 | 2 | 1/1 | 两端错峰 | 2 | 1 | 1 | 2/2 | false | `overlap_tse_residual_bss` |
| S03 嵌套 | 3 | 1/2 | 两个未知嵌套在已知长句内 | 3 | 1 | 2 | 3/3 | false | `overlap_tse_residual_bss` |
| S04 链式接力 | 4 | 2/2 | 相邻两两重叠、链式传递 | 4 | 2 | 2 | 4/4 | false | `overlap_tse_residual_bss` |
| S05 满编 | 5 | 3/2 | 链式接力 + 三重叠加 | 5 | 3 | 2 | 5/5 | false | `overlap_tse_residual_bss` |
| S06 容量溢出 | 5 | 1/4 | 同 S05 时间线，仅 alice 已注册 | 5 | 1 | 2 | 3/5 | **true** | `overlap_tse_residual_bss` |
| S07 完全同步重叠 | 3 | 3/0* | 三人同时起止，无独处证据 | 3 | 0 | 2 | 2/3 | **true** | `overlap_residual_bss` |
| S08 不重叠基线 | 2 | 2/0 | 顺序发言（中间 800ms 静音） | — | 0 | 0 | 2 轮 | false | `single_speaker` |

\* S07 三人均已注册，但全程同步说话、没有任何 ≥600ms 独处窗口，拿不到声纹证据 → 引擎视为未知（TSE 0 目标），详见 S07 解读。

**一句话结论**：
- TSE 目标数 = 已通过独处证据确认身份的已知说话人数（S01→2、S05→3、S07→0）；
- BSS 路数 = `min(检出的未知说话人数, bss_max_sources=2)`（S05 未知 2 → 2 路；S06 未知 4 → 只出 2 路，2 人未覆盖）；
- 全覆盖时 `degraded=false`，任一容量溢出 / 分支缺失 → `degraded=true` 且 `missing_branches` 指出缺哪条分支。

---

## 19.2 声音资产

### 19.2.1 五个合成语音（频谱互不重叠）

合成音由确定性的三频余弦叠加生成（16 kHz 单声道 float32，混音后以 PCM16 写 wav），频带互不重叠，因此纯 NumPy 频谱声纹可稳定区分，谱掩码 TSE / 模板 BSS 也能确定性分离。

| 语音 | 角色 | 频率组合 (Hz) | 干净音频 | 时长 | 典型文本 |
|---|---|---|---|---|---|
| alice | 已知（已注册） | 250 / 350 / 450 | `clean/alice.wav` | 2000ms | 小伴，帮我查一下明天的天气 |
| bob | 已知（已注册） | 900 / 1050 / 1200 | `clean/bob.wav` | 2000ms | 我也想知道会不会下雨 |
| carol | 已知（已注册） | 1700 / 1900 / 2100 | `clean/carol.wav` | 2000ms | 记得提醒我带伞 |
| dave | 未知（未注册） | 2500 / 2800 / 3100 | `clean/dave.wav` | 2000ms | 等等，先别开灯 |
| robot | 未知（未注册） | 3400 / 3600 / 3800 | `clean/robot.wav` | 2000ms | 会议资料发我一份 |

- 默认声纹库：注册 alice / bob / carol 的 2000ms 干净音频（≥ `voiceprint_min_enroll_ms=1500`）；dave / robot 不注册，只能由残差 BSS 产出。
- 干净音频可直接当作后续测试的**注册参考**或**单说话人样本**；混音场景的注册/未注册组合见 `manifest.json → scenarios[].enroll`。

### 19.2.2 目录与 manifest

```
artifacts/overlap_scenarios/
├── clean/{alice,bob,carol,dave,robot}.wav     干净单人语音（2s）
├── mix/<scenario_id>.wav                      8 个混音场景（= 人声叠加 + 1s 尾静音）
├── diagrams/<scenario_id>.svg                 时间-声音图（本文 19.4 嵌入的同款文件）
└── manifest.json                              输入脚本 + 期望 + 引擎实跑结果
```

`manifest.json` 每个场景包含：

| 字段 | 含义 |
|---|---|
| `clips[]` | 说话人时间线：`voice / start_ms / end_ms / known / text` |
| `solo_windows_ms` | 每个说话人的独处窗口（只有他在说话的时间段），判定 TSE 资格的原始依据 |
| `overlap_regions_ms` | ≥2 人同时说话的区间 |
| `diar_slots` / `diar_script` | 脚本化 diarization：`(start_ms, end_ms, slot)`，每个说话人一个 slot |
| `asr_script` | 脚本化 ASR：按语音标签 + 时间区间给出文本 |
| `expected` | 场景应命中的路由 / 降级 / 覆盖断言 |
| `result.events` / `result.finals` | 引擎实跑的全部事件与 `turn.final`（含 `segments / missing_branches / uncovered_speakers / overlap_ratio`） |
| `result.metrics` | 关键指标快照（`tse_* / bss_* / asr_* / coverage_ratio / voiceprint_evidences` 等 24 项） |

### 19.2.3 复现

```bash
# 任意含 numpy 的 Python 3 环境，在仓库根目录：
python scripts/build_overlap_scenarios.py
# 本仓库验证环境（WSL）：
wsl -e bash -c "cd /mnt/d/renxinlin/work/2027/robot_voice_input && ~/rvi-venv/bin/python scripts/build_overlap_scenarios.py"
```

脚本逐场景打印 `[ok] ...` 并在不符时 `AssertionError` 退出；重复运行结果逐字节一致（合成音与后端全确定性）。

---

## 19.3 判定规则速查（引擎默认值）

| 规则 | 默认参数 | 行为 |
|---|---|---|
| 是否重叠 | `overlap_ratio_threshold=0.15`、`min_overlap_ms=160` | 语音段内 ≥2 个 slot 同时活跃的帧占比 ≥0.15 且重叠时长 ≥160ms → 走重叠管线；否则 `single_speaker`（raw ASR） |
| 已知身份确认 | `voiceprint_evidence_ms=600`、`identity_min_score=0.70`、`identity_min_margin=0.08` | 单 slot **连续独处** ≥600ms 才抽取声纹 → `registry.identify` 命中才把 track 标记为已知 |
| TSE 目标 | `tse_max_targets=8` | 每个"已确认 + 有 cue"的已知说话人一个 TSE 目标（cue 优先取注册模板 `registry`，否则用 track 均值 `track`） |
| 残差 BSS | `bss_max_sources=2` | 在"原音 − 各 TSE 输出"的残差上分离，`min(未知人数, 2)` 路；超出部分进入 `uncovered_speakers` |
| 已知泄漏 | — | 残差 BSS 的路若被声纹判定为"已走 TSE 的已知人"→ `bss_known_leakage` 丢弃；若是"未走 TSE 的已知人"→ `bss_recovered_known` 恢复（`source=bss`、`fallback=true`） |
| 降级判定 | — | 任何容量溢出 / 分支失败 / 兜底 → `degraded=true`，`missing_branches` 列出 `tse/bss/asr` 中缺失的分支 |

**`route_reason` 取值**（`turn.final.route_reason`）：

| 值 | 含义 | 本次出现 |
|---|---|---|
| `single_speaker` | 非重叠单说话人，raw ASR | S08 |
| `overlap_tse` | 重叠段全部由 TSE 段覆盖 | S01 |
| `overlap_residual_bss` | 全部由 BSS 段覆盖（无 TSE 段） | S07 |
| `overlap_tse_residual_bss` | TSE + BSS 混合 | S02–S06 |
| `raw_fallback` / `overlap_branch_dropped` / `overlap_join_timeout` / `all_branches_failed` | 无分离分支 / 分支丢弃 / 并发超时 / 全部分支失败（本组未触发） | — |

**`segment.route_reason`**：`overlap_tse_registry`（TSE，cue 来自注册模板）、`overlap_tse_track`、`bss_residual_unknown`、`bss_residual_recovery`、`single_speaker`。

---

## 19.4 逐场景时间-声音图与结果

> 每张 SVG 图分两段：**① 输入**为"说话人 × 时间"泳道（色条 = 该说话人开口区间，浅红底纹 = ≥2 人重叠段，底部色带 = 同时说话人数 1/2/3/≥4）；**② 输出**为引擎实际 `turn.final` 的每个分支（蓝 = TSE、橙 = BSS、灰 = RAW、虚线 = 未覆盖），图上文本与 `manifest.json` 一致。

### S01 · 2 人 · 已知×2 错峰重叠

![s01](images/overlap_scenarios/s01_two_known_staggered.svg)

**输入时间线**（重叠区 1300–2300ms，重叠帧占比 0.33，语音段 300–3300ms）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已知 | 300–2300 | 300–1300（**1000ms** ✔） | 小伴，帮我查一下明天的天气 |
| bob | 已知 | 1300–3300 | 2300–3300（**1000ms** ✔） | 我也想知道会不会下雨 |

**引擎输出**（`route_reason=overlap_tse`，degraded=false，覆盖 2/2）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| TSE | alice | 小伴，帮我查一下明天的天气 | 0.997 | overlap_tse_registry |
| TSE | bob | 我也想知道会不会下雨 | 0.977 | overlap_tse_registry |

指标：`tse_targets_requested=2`、`tse_targets_succeeded=2`、`tse_routes=2`、`bss_jobs=1`、`bss_sources_returned=0`、`asr_requests=2`（tse 2 / bss 0 / raw 0）、`voiceprint_evidences=2`。

**解读**：两人各有一段 ≥600ms 独处 → 均确认为已知 → 各 1 个 TSE 目标。两路 TSE 后残差能量过低，BSS 被调用但返回 0 路（无缺失：覆盖已满 2/2），`route_reason` 落在 `overlap_tse`。

### S02 · 2 人 · 已知 + 未知 错峰重叠

![s02](images/overlap_scenarios/s02_known_unknown_staggered.svg)

**输入时间线**（重叠区 1200–2400ms，重叠帧占比 0.39，语音段 300–3400ms）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已知 | 300–2400 | 300–1200（**900ms** ✔） | 小伴，打开客厅的灯 |
| dave | 未知 | 1200–3400 | 2400–3400（未知无需独处） | 等等，先别开灯 |

**引擎输出**（`route_reason=overlap_tse_residual_bss`，degraded=false，覆盖 2/2）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| TSE | alice | 小伴，打开客厅的灯 | 0.997 | overlap_tse_registry |
| BSS | unknown_bss_1 | 等等，先别开灯 | 0.000 | bss_residual_unknown |

指标：`tse_targets_requested=1`、`tse_routes=1`、`bss_jobs=1`、`bss_sources_returned=1`、`bss_routes=1`、`asr_requests=2`（tse 1 / bss 1 / raw 0）。

**解读**：alice 独处确认 → TSE 提取并减去 → 残差只剩 dave → BSS 1 路 `unknown_bss_1`，文本正确。未知说话人的段置信度为 0（没有声纹分数，属正常）。

### S03 · 3 人 · 已知×1 + 未知×2 嵌套重叠

![s03](images/overlap_scenarios/s03_three_nested.svg)

**输入时间线**（重叠区 1200–2800ms，重叠帧占比 0.53，语音段 300–3300ms）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已知 | 300–3300 | 300–1200（900ms ✔）、2800–3300（500ms） | 小伴，把今天下午的会议安排念一下 |
| dave | 未知 | 1200–2200 | — | 等等，我先确认下时间 |
| robot | 未知 | 1800–2800 | — | 会议改到四点了 |

其中 1200–2200 为 alice+dave，1800–2800 为 alice+robot（1800–2200 有 400ms 三人同时）。

**引擎输出**（`route_reason=overlap_tse_residual_bss`，degraded=false，覆盖 3/3）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| TSE | alice | 小伴，把今天下午的会议安排念一下 | 0.997 | overlap_tse_registry |
| BSS | unknown_bss_1 | 会议改到四点了（robot） | 0.000 | bss_residual_unknown |
| BSS | unknown_bss_2 | 等等，我先确认下时间（dave） | 0.000 | bss_residual_unknown |

指标：`tse_targets_requested=1`、`tse_routes=1`、`bss_jobs=1`、`bss_sources_returned=2`、`bss_routes=2`、`asr_requests=3`（tse 1 / bss 2 / raw 0）。

**解读**：两个未知说话人完全嵌套在 alice 的长句内；alice 靠开头 900ms 独处完成声纹确认 → TSE 1 路；残差同时含 dave+robot → BSS 恰好 2 路全部兜住。注：`unknown_bss_1/2` 的序号由 BSS 返回顺序决定（本例 robot 在前），与文本对应关系以 ASR 文本为准。

### S04 · 4 人 · 已知×2 + 未知×2 链式接力

![s04](images/overlap_scenarios/s04_four_chain.svg)

**输入时间线**（重叠区 1100–1900、2600–2900、3400–4000ms，重叠帧占比 0.38，语音段 300–4800ms）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已知 | 300–1900 | 300–1100（800ms ✔） | 小伴，现在谁在会议室 |
| bob | 已知 | 1100–2900 | 1900–2600（700ms ✔） | 我看看日程，十点有评审 |
| dave | 未知 | 2600–4000 | 2900–3400（500ms） | 我十点到 |
| robot | 未知 | 3400–4800 | 4000–4800（800ms） | 那我也参加 |

**引擎输出**（`route_reason=overlap_tse_residual_bss`，degraded=false，覆盖 4/4）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| TSE | alice | 小伴，现在谁在会议室 | 0.997 | overlap_tse_registry |
| TSE | bob | 我看看日程，十点有评审 | 0.977 | overlap_tse_registry |
| BSS | unknown_bss_1 | 那我也参加（robot） | 0.000 | bss_residual_unknown |
| BSS | unknown_bss_2 | 我十点到（dave） | 0.000 | bss_residual_unknown |

指标：`tse_targets_requested=2`、`tse_routes=2`、`bss_jobs=1`、`bss_sources_returned=2`、`bss_routes=2`、`asr_requests=4`（tse 2 / bss 2 / raw 0）、`voiceprint_evidences=3`。

**解读**：4 人链式接力，每对相邻说话人两两重叠。两个已知各靠 700–800ms 独处确认 → 2 路 TSE；两个未知由残差 BSS 2 路分离 → 4/4 全覆盖。`voiceprint_evidences=3`：alice、bob 各 1 次，加上一个未知说话人独处段也触发了声纹抽取（identify 未命中即保持未知）。

### S05 · 5 人 · 已知×3 + 未知×2 满编接力

![s05](images/overlap_scenarios/s05_five_full_team.svg)

**输入时间线**（重叠区 1100–2100、2800–3000、3700–5500ms，重叠帧占比 0.52，语音段 300–6100ms）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已知 | 300–2100 | 300–1100（800ms ✔） | 小伴，通知一下大家开会 |
| bob | 已知 | 1100–3000 | 2100–2800（700ms ✔） | 收到，我马上到 |
| carol | 已知 | 2800–4800 | 3000–3700（700ms ✔） | 我在路上了 |
| dave | 未知 | 3700–5500 | — | 帮我留个位置 |
| robot | 未知 | 4500–6100 | 5500–6100（600ms） | 会议资料发我一份 |

其中 4500–4800 为 carol+dave+robot 三人同时；3700–4500 为 carol+dave 两人。

**引擎输出**（`route_reason=overlap_tse_residual_bss`，degraded=false，覆盖 5/5）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| TSE | alice | 小伴，通知一下大家开会 | 0.997 | overlap_tse_registry |
| TSE | bob | 收到，我马上到 | 0.977 | overlap_tse_registry |
| TSE | carol | 我在路上了 | 0.982 | overlap_tse_registry |
| BSS | unknown_bss_1 | 帮我留个位置（dave） | 0.000 | bss_residual_unknown |
| BSS | unknown_bss_2 | 会议资料发我一份（robot） | 0.000 | bss_residual_unknown |

指标：`tse_targets_requested=3`、`tse_targets_succeeded=3`、`tse_routes=3`、`bss_jobs=1`、`bss_sources_returned=2`、`bss_routes=2`、`asr_requests=5`（tse 3 / bss 2 / raw 0）、`voiceprint_evidences=4`、`coverage_ratio=1.0`。

**解读**：这就是"注册 3 + 未知 2，最终 TSE 3 人、BSS 2 人"的满编示例：已知 3 人各自独处 ≥600ms → 3 个 TSE 目标；残差剩 dave+robot → BSS 2 路（正好等于 `bss_max_sources=2`，不降级）；5 路 ASR 一次收敛输出 5 个 segment 的一个 `turn.final`。

### S06 · 5 人 · 容量边界：仅 alice 已注册（1 已知 + 4 未知）

![s06](images/overlap_scenarios/s06_five_capacity_overflow.svg)

**输入时间线**：与 S05 完全相同的混音音频，但声纹库只注册 alice → 已知 alice，未知 bob / carol / dave / robot（4 人）。

**引擎输出**（`route_reason=overlap_tse_residual_bss`，**degraded=true**，`missing_branches=["bss"]`，覆盖 3/5，`uncovered_speakers=["unknown_4","unknown_5"]`）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| TSE | alice | 小伴，通知一下大家开会 | 0.997 | overlap_tse_registry |
| BSS | unknown_bss_1 | 收到，我马上到（bob） | 0.000 | bss_residual_unknown |
| BSS | unknown_bss_2 | 帮我留个位置（dave） | 0.000 | bss_residual_unknown |
| 未覆盖 | unknown_4 | —（无文本输出） | — | — |
| 未覆盖 | unknown_5 | —（无文本输出） | — | — |

指标：`overlap_speakers_detected=5`、`overlap_speakers_known=1`、`overlap_speakers_covered=3`、`coverage_ratio=0.6`、`uncovered_speakers=2`、`tse_targets_requested=1`、`bss_jobs=1`、`bss_sources_returned=2`、`asr_requests=3`（tse 1 / bss 2 / raw 0）。

**解读**：未知 4 人但 `bss_max_sources=2` 硬上限 → 残差 BSS 只出 2 路，`2 + 1 < 5` → `missing_branches=["bss"]`、`degraded=true`。实际缺文本的是 **carol 与 robot**（对比 S05 的 5 条文本即可看出）；`uncovered_speakers` 返回的 `unknown_4/unknown_5` 是 diarization 轨道的序号标签——未知说话人与轨道之间没有声纹绑定，引擎只按"未覆盖数量 = 2"做核算，标签不代表真实身份（这是引擎的已知语义，文档如实记录）。

### S07 · 3 人 · 完全同时重叠（无 600ms 独处证据）

![s07](images/overlap_scenarios/s07_three_full_overlap_no_solo.svg)

**输入时间线**（重叠区 300–2400ms，重叠帧占比 1.00）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已注册（但无证据） | 300–2400 | **无** | 小伴，现在几点了 |
| bob | 已注册（但无证据） | 300–2400 | **无** | 快三点了 |
| carol | 已注册（但无证据） | 300–2400 | **无** | 该出发了 |

**引擎输出**（`route_reason=overlap_residual_bss`，**degraded=true**，`missing_branches=["bss"]`，覆盖 2/3，`uncovered_speakers=["unknown_3"]`）：

| 分支 | speaker_id | 文本 | 置信度 | segment.route_reason |
|---|---|---|---|---|
| BSS | alice | 小伴，现在几点了 | 0.875 | bss_residual_recovery |
| BSS | bob | 快三点了 | 0.978 | bss_residual_recovery |
| 未覆盖 | unknown_3 | —（无文本输出） | — | — |

指标：`voiceprint_evidences=0`、`tse_targets_requested=0`、`overlap_speakers_known=0`、`bss_jobs=1`、`bss_sources_returned=2`、`bss_recovered_known=2`、`overlap_speakers_covered=2`、`coverage_ratio=0.67`、`asr_requests=2`（tse 0 / bss 2 / raw 0）。

**解读**：三人从 300ms 到 2400ms 完全同步，没有任何单 slot 独处帧 → `voiceprint_evidences=0` → track 一个都没 resolved → **TSE 0 目标**（"已注册 ≠ 能 TSE"，TSE 的前置条件是独处 600ms 先确认身份）。残差 = 原混音，BSS 出 2 路；两路经 `registry.identify` 反查为已注册的 alice / bob，走 `bss_recovered_known` 恢复（`source=bss`、`fallback=true`）；第三人 carol 超出 BSS 上限未被覆盖。对应的反向启示：要唤醒 TSE 能力，交互上需要给每个已知说话人留出 ≥600ms 的独处窗口。

### S08 · 2 人 · 不重叠基线（顺序发言）

![s08](images/overlap_scenarios/s08_sequential_baseline.svg)

**输入时间线**（无重叠区；1600–2400ms 为 800ms 静音）：

| 说话人 | 角色 | 区间 (ms) | 独处窗口 (ms) | 文本 |
|---|---|---|---|---|
| alice | 已知 | 300–1600 | 300–1600（1300ms ✔） | 小伴，现在几点了 |
| bob | 已知 | 2400–3800 | 2400–3800（1400ms ✔） | 快三点了 |

**引擎输出**（两次独立 `turn.final`，均 `route_reason=single_speaker`，degraded=false）：

| 轮次 | speaker_id | 文本 | 置信度 | segment.source |
|---|---|---|---|---|
| 轮 1 | alice | 小伴，现在几点了 | 0.999 | raw |
| 轮 2 | bob | 快三点了 | 0.977 | raw |

指标：`overlap_speakers_detected=0`、`tse_targets_requested=0`、`bss_jobs=0`、`asr_requests=2`（tse 0 / bss 0 / raw 2）、`voiceprint_evidences=4`。

**解读**：中间 800ms 静音超过 `end_silence_ms=500` 把语音切成两轮；每轮只有 1 个说话人 → 不走重叠管线，直接 raw ASR（`source=raw`），TSE/BSS 完全不介入。这是"不重叠"与 S01–S07"重叠"的对照基线。

---

## 19.5 观察与边界结论

1. **TSE/BSS 分工公式**：`TSE 路数 = 已确认已知人数`，`BSS 路数 = min(未知人数, 2)`；总覆盖 `≤ TSE 路数 + 2`。S05 是满配（3+2=5），S06 是 1+2=3 < 5 → 降级。
2. **独处证据是 TSE 的门槛**：S07 证明"已注册"不等于"能 TSE"。没有 ≥600ms 独处段，声纹证据数为 0，track 不 resolved，该说话人只能落到残差 BSS 或被丢弃，且可通过 `registry` 反查恢复文本（`bss_recovered_known`）。
3. **残差 BSS 是"受上限约束的兜底"**：当已知全部被 TSE 覆盖（S01）时残差近乎为空，BSS 返回 0 路且不降级；当未知人数超过 2（S06）时明确降级并列出 `missing_branches=["bss"]`，不假装覆盖。
4. **已知泄漏与恢复是两条不同路径**：被声纹判定为"已 TSE 的已知人"的残差路会被丢弃（`bss_known_leakage`），判定为"未走 TSE 的已知人"则恢复文本（`bss_recovered_known`，S07 两路）。
5. **覆盖标签精度**：未知说话人与 diarization track 无身份绑定，`uncovered_speakers` 里的 `unknown_N` 只是轨道序号；判断"谁真的缺了"以对比各分支文本为准（S06）。
6. **合成音 ≠ 真实精度**：纯音 + 脚本化 diarization/ASR，验证的是编排、路由、降级、容量等管线语义；真实模型精度需另用真人录音验证（本语料不用于此）。

---

## 19.6 后续测试如何使用

| 用途 | 做法 |
|---|---|
| 编排/路由回归（sim 后端） | 读 `manifest.json` 的 `clips` → 重建 `diar_script` / `asr_script`，加载 `mix/<id>.wav` 作为输入分块喂给 `VoiceInputEngine`，与 `result.finals` 字段逐项比对（`route_reason / degraded / segments / uncovered_speakers / missing_branches`） |
| 声纹注册参考 | `clean/<voice>.wav`（2000ms ≥ `voiceprint_min_enroll_ms=1500`）可直接用于 `VoiceprintRegistry.enroll`；`enroll=alice/bob/carol` 即"已知 3"，去掉某个即"该说话人变未知"（S06 就是这么构造的） |
| 换真实后端做基线 | 保持同样的说话人时间线，把 `ScriptedDiarizationBackend / ScriptedAsrBackend` 换成真实后端，用 `expected` 里的路由/覆盖作为语义断言，文本断言按真实后端重录 |
| 脚本自检 | 直接运行 `python scripts/build_overlap_scenarios.py`（断言不通过即非零退出），可作为 CI 的端到端冒烟 |

---

## 19.7 附录：文档多轮自评迭代记录

判定标准（每轮统一）：①图文与 manifest 实跑一致（无手写失真）；②规则与引擎默认参数一一对应；③覆盖 2–5 人 × 不同重叠方式 × 容量边界 × 不重叠基线；④无冗余/无过度设计；⑤可复现（命令 + 断言）。达标即"完美"，停止迭代。

**第 1 轮（初稿 → 修订）**
- 删除项：去掉"逐场景重复列出 metrics 全量 24 目"的写法，每场景只保留能解释该场景结论的 2–4 个指标；
- 修复项：初稿没有前置"判定规则速查"，S07"已注册却 TSE=0"与 S06 覆盖核算容易被误读 → 新增 19.3 规则表并在 S07 解读中点明"已注册 ≠ 能 TSE"；
- 增强项：每个场景增加"独处窗口"列并标注毫秒数（✔ = 满足 600ms 证据门槛），这是 TSE 路数的直接依据；
- 完美度评估：未达标——缺覆盖标签精度说明与后续用法。

**第 2 轮（补充 → 收敛）**
- 修复项：在 S06 解读与 19.5 明确说明"`unknown_4/unknown_5` 是轨道序号，实际缺文本的是 carol 与 robot"（对比 S05 文本可验），避免把轨道标签误当身份；
- 增强项：新增 19.6"后续测试如何使用"（回归/注册参考/换真实后端/CI 自检四类用法）；
- 删除项：去掉初稿中 Gantt/Mermaid 版本的重复时间线草图，只保留 SVG 时间-声音图（避免双份维护失真）；
- 完美度评估：接近达标——需再核对全部数字与 manifest 的一致性及边界覆盖。

**第 3 轮（核对 → 完美判定）**
- 核对项：逐场景比对图、表、manifest：S01–S08 的 `route_reason / degraded / missing_branches / uncovered_speakers / segments / 置信度 / 覆盖数` 与 `manifest.json → result.finals / metrics` 完全一致（图与文本均由 `scripts/build_overlap_scenarios.py` 从实跑结果生成，非手写）；
- 核对项：19.3 参数默认值逐项对照 `src/rvi/config.py`（`overlap_ratio_threshold=0.15`、`min_overlap_ms=160`、`voiceprint_evidence_ms=600`、`identity_min_score=0.70`、`identity_min_margin=0.08`、`bss_max_sources=2`、`tse_max_targets=8`、`end_silence_ms=500`、`max_speakers=8`、`overlap_max_speakers=8`）；
- 覆盖项：2/3/4/5 人 ✓；已知 1–3 / 未知 0–4 组合 ✓；错峰/嵌套/链式/完全同步/不重叠 5 种重叠方式 ✓；容量溢出与无独处证据两种降级 ✓；
- 删除项：删除无信息量的修饰语与重复声明（"详见上文"类）；
- 完美度结论：**达到完美**（①—⑤全部满足），停止迭代。
