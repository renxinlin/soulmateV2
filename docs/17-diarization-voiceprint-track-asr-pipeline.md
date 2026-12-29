# 17. Diarization → ASR 全链路：声纹处理与 Track 管理

> 基于 `src/rvi/core/tracks.py`、`src/rvi/core/registry.py`、`src/rvi/core/engine.py` 的代码梳理，覆盖声纹证据累积、身份绑定迟滞策略、track 生命周期与各路由分支对声纹的消费方式。

## 1. 三层概念模型

理解这条链路的关键是分清三个层次的身份概念：

| 层次 | 标识 | 生命周期 | 来源 |
|---|---|---|---|
| **Slot** | diarization 输出的通道号 0~7 | 每一帧都可能变 | Nemotron diarization 概率矩阵的列 |
| **Track** | `track_N` / 显示名 `unknown_N` | 整个 engine 会话（`TrackManager` 不自动清理） | slot 首次活跃时 `get_or_create` 创建 |
| **身份** | 注册的 `speaker_id` | 持久化（JSON 文件） | track 的声纹证据命中注册库后绑定 |

Diarization 的 slot 只保证**同一块音频内的时序一致性**，不保证跨话段稳定；track 层就是用来把"slot 3 这会儿的说话人"和"slot 3 两分钟前的说话人"关联起来的桥梁——靠的不是 slot 号相同，而是**声纹 embedding 的连续累积与比对**。

## 2. Diarization 消费流程（每个 process_chunk 内）

`_handle_diar_results`（engine.py `_handle_diar_results`）对 diarization 返回的 `probs[帧数 × slot数]` 逐帧做四件事：

1. **写历史**：`_diar_history[ts] = (probs行, hop)`，保留 60s（`diar_history_s`），供后续收尾时做重叠统计和活跃说话人统计——注意这里是**事后查表**，收尾一条话时用的是话段期间积累的历史帧。
2. **维护 track**：概率 ≥ `diar_active_threshold`(0.5) 的 slot → `tracks.get_or_create(slot)` + `touch`（更新 last_seen）；非回声帧再加 `add_clean_speech(hop)` 累计干净语音量。
3. **累积声纹证据**：仅当**恰好一个 slot 活跃且非回声帧**时，同一 slot 的连续帧并入 evidence 区间（换 slot 或出现多人/回声就重置）；连续满 `voiceprint_evidence_ms`=600ms 触发一次提取。
4. **提取+识别**：从 clean 环形缓冲取证据区间音频 → `voiceprint.extract` → `registry.identify` → `track.add_evidence`，然后重置证据窗口。

两个工程细节值得注意：

- **证据只取单人段**：多人重叠帧不提声纹（embedding 会被混合语音污染），回声风险帧也不提（TTS 声纹污染）。
- **track.embedding 是加权滑动平均**（`SpeakerTrack.add_embedding`）：每次新 embedding 归一化后按计数加权合并，`embedding_count` 越大代表越确信——track 层自己维护一个"该 slot 说话人的平均声纹"，即使未命中注册库也有可用的 cue。

## 3. 声纹识别与身份绑定

**Registry.identify**（`VoiceprintRegistry.identify`）：

- 对注册库每个 profile 的**所有模板**取最大余弦相似度（多模板抗偏移）；
- **双门限**才判匹配：top score ≥ 0.70 **且** margin（第一名 − 第二名）≥ 0.08。margin 门限防止注册库里两个声音相近的人被混淆。

**Track 绑定的迟滞策略**（`TrackManager.add_evidence`）：

```python
if identification.matched and identification.speaker_id:
    track.speaker_id = identification.speaker_id
    track.identity_confidence = float(identification.score)
```

只有**置信匹配**才覆盖 `speaker_id`；失败的证据**从不清除已解析的身份**。这保证了身份一旦确认就稳定，不会被一次低质量证据抖掉——这是会话内身份稳定性的关键设计。

**注册入口的质量门**（`VoiceprintRegistry.enroll`）：回声活跃或重叠语音直接拒绝注册；音频时长 ≥ `voiceprint_min_enroll_ms`(1500ms) 且 RMS 达标才提取 embedding；多次注册按计数加权合并并保留多模板（`embeddings` 元组）。

## 4. 收尾路由时 track/声纹的角色

`_finalize_utterance` 时按用途分三处消费：

**1. 单说话人路径**（`_finalize_single_speaker`）：

- `speaker_id = track.label`（已解析用注册名，否则 `unknown_N`）；
- 兜底补证据：非重叠、track 还没有 embedding、话段够 600ms → 直接对整段 clean 音频提声纹补一次识别——照顾那些首句就较长、但单人证据还没攒满 600ms 的情况；
- LLM 纠错的 `speaker_id` 参数也用 track.label。

**2. 重叠路径 `_build_active_speakers`**：

- 从 diar_history 统计每个 slot 的活跃时长，≥ `speaker_min_active_ms`(100ms) 才算有效说话人，按活跃时长排序截到 `overlap_max_speakers`；
- `confirmed = track.resolved && confidence ≥ identity_min_score` 决定该 slot 走 TSE 还是留给 BSS；
- cue 三级来源：`registry.cue_for(speaker_id, query=track.embedding)`（注册库中选与 track 平均声纹**余弦最近**的模板，适应说话人状态变化）→ track 在线平均 embedding → 无 cue（跳过 TSE，记 `no_cue`）。

**3. 重叠 worker 中 BSS 源归属**（`_attribute_bss_source`）：

- 分离源优先用 BSS 自带的 embedding，没有就现场 `voiceprint.extract`；
- `registry.identify` 匹配上 → 挂已知说话人（与 TSE 结果去重防泄漏）；匹配不上 → `unknown_bss_N`。
- 注意：这里**只查注册库，不回写 track**——BSS 源是分离出来的片段，与 slot 的对应关系不可靠，不能直接绑身份。

## 5. 全链路流程图

```mermaid
flowchart TD
    subgraph DIA [Diarization 消费 每 process_chunk]
        A[clean 音频累积 320ms 分块] --> B[diarization.process_chunk<br/>→ probs 帧x槽位]
        B --> C{逐帧处理}
        C --> D1[_diar_history ts 缓存 60s<br/>供收尾时重叠统计]
        C --> D2{概率 ≥ 0.5 的槽位}
        D2 --> E[tracks.get_or_create slot<br/>touch 更新 last_seen]
        E --> F{单人活跃 且 非回声帧?}
        F -- 是 --> G[evidence 累积<br/>同槽位连续帧拼接]
        F -- 否 --> H[重置证据窗口<br/>多人/回声/换槽位都不提声纹]
        G --> I{连续 ≥ 600ms?}
        I -- 是 --> J[clean ring 取证据音频<br/>voiceprint.extract → embedding]
        J --> K[registry.identify<br/>全模板最大余弦<br/>score≥0.70 且 margin≥0.08]
        K --> L[track.add_evidence<br/>embedding 加权滑动平均合并]
        L --> M{匹配成功?}
        M -- 是 --> N[绑定 speaker_id + confidence<br/>迟滞: 不再被低分证据覆盖]
        M -- 否 --> O[只合并 embedding<br/>身份保持不变]
    end

    subgraph FIN [收尾路由 _finalize_utterance]
        P[_diar_summary 查 diar_history<br/>重叠帧比例≥0.15 且 ≥min_ms] --> Q{overlap?}
        Q -- 否 --> R[单人路径<br/>track 无 embedding 且段长够<br/>→ 补一次证据提取识别]
        R --> S[speaker_id = track.label<br/>已解析→注册名 / 否则 unknown_N]
        S --> T[raw ASR + LLM 纠错]
        Q -- 是 --> U[_build_active_speakers<br/>查 diar_history<br/>活跃≥100ms 才算数<br/>按活跃时长排序]
        U --> V{track.confirmed?<br/>resolved 且 conf≥0.70}
        V -- 是 --> W[TSE 分支<br/>cue = registry.cue_for<br/>选与 track 平均声纹最近的模板<br/>兜底 track.embedding]
        V -- 否 --> X[BSS 兜底分支<br/>残差盲分离]
        W --> Y[TSE 音频 → ASR]
        X --> Z[_attribute_bss_source<br/>现场提声纹 → identify<br/>匹配→已知说话人 / 否则 unknown_bss_N]
        Z --> AA[BSS 源 → ASR]
    end

    N -.槽位身份就绪.-> V
    O -.槽位声纹就绪.-> W
```

## 6. 时序图（以两人重叠会话为例：张三注册过，李四未注册）

```mermaid
sequenceDiagram
    autonumber
    participant App as 调用方
    participant Eng as Engine 主线程
    participant DIAR as Diarization
    participant VP as VoiceprintBackend
    participant REG as VoiceprintRegistry
    participant TM as TrackManager/tracks
    participant ASRE as AsrExecutor
    participant SepW as separation-worker
    participant TSE as TseBackend
    participant BSS as BssBackend

    Note over Eng: 会话前置: registry.enroll(张三,>=1.5s 干净音频)<br/>回声/重叠音频拒收, 多次注册加权合并多模板

    loop 每个 process_chunk
        App->>Eng: process_chunk(mic, ref)
        Eng->>DIAR: process_chunk(320ms clean)
        DIAR-->>Eng: probs[32帧 x slot]
        loop 每帧
            Eng->>TM: get_or_create(slot)/touch/add_clean_speech
            alt 单人活跃且非回声 连续≥600ms
                Eng->>VP: extract(证据区间音频)
                VP-->>Eng: embedding
                Eng->>REG: identify(embedding)
                REG-->>Eng: speaker_id/score/margin/matched
                Eng->>TM: add_evidence(slot, embedding, ident)
                Note over TM: track.embedding ←加权平均<br/>matched 才写 speaker_id(迟滞)
            end
        end
    end

    Note over App,DIAR: 张三李四同时说话 → 断句

    App->>Eng: (断句触发 _finalize_utterance)
    Eng->>Eng: _diar_summary → overlap=true
    Eng->>Eng: _build_active_speakers:<br/>slot1=张三(confirmed) slot2=未注册
    Eng->>SepW: submit(_OverlapJob)
    par TSE 张三
        SepW->>REG: cue_for("张三", query=track平均声纹)
        REG-->>SepW: 最相近注册模板
        SepW->>TSE: extract(clean, cue)
        TSE-->>SepW: 张三单独音轨
        SepW->>ASRE: submit(kind=tse)
    and BSS 残差
        SepW->>BSS: separate(residual, max=1)
        BSS-->>SepW: 李四音轨
        SepW->>VP: extract(李四音轨)
        SepW->>REG: identify → 未匹配
        Note over SepW: 归属 unknown_bss_1<br/>不回写 track
        SepW->>ASRE: submit(kind=bss)
    end
    SepW->>ASRE: 汇聚两分支(纠错/排序)
    SepW-->>Eng: TurnFinalEvent<br/>segments=[张三:tse, unknown_bss_1:bss]
    Eng-->>App: drain 后返回事件
```

## 7. 要点总结

1. **声纹有三个消费点，但只有 track 证据会回写身份**：diarization 期间的单人段证据（写 track）、单人收尾的兜底证据（写 track）、BSS 源归属（只读不写）。BSS 现场识别不绑 track 是刻意的——分离片段与 slot 对应不可靠。
2. **track 是"模糊身份"缓冲层**：即使从未命中注册库，track 的加权平均 embedding 也能作为 TSE cue（`cue_source="track"` 路由），这意味着**未注册但持续说话的人也能被 TSE 分离**——只是身份显示为 `unknown_N`。
3. **迟滞防抖**：身份绑定单向（只在置信匹配时写入/覆盖），失败证据不清除，保证同一会话内同一 track 的身份不抖动。
4. **cue 选择精细**：`cue_for` 不是简单取第一个模板，而是用 track 当前平均声纹去注册库多模板里选余弦最近的那个，适应说话人嗓音随状态（感冒/情绪）的漂移。
5. **回声/重叠段全程隔离声纹**：回声帧不累计 clean_speech、多人帧不提证据、enroll 接口直接拒收回声/重叠音频——声纹库和 track 证据的纯净性贯穿所有入口。
