# 16. VoiceInputEngine 流程图与时序图

> 基于 `src/rvi/core/engine.py`（约 2300 行）与 `src/rvi/core/executors.py` 的代码梳理，涵盖整体流程、重叠分离六阶段、线程时序、端点状态机与 TSE/BSS 路由逻辑。

## 1. 整体架构

`VoiceInputEngine` 是流式单麦克风多说话人语音输入引擎，核心组件：

| 组件 | 职责 |
|---|---|
| AEC (`aec`) | 回声消除，输出 clean 音频 + echo_active 标志 |
| VAD (`vad`) | 逐帧检测语音，配合回声风险做端点检测 |
| Diarization (`diarization`) | 分块输出说话人概率，支撑重叠判定与 track |
| Voiceprint + Registry | 声纹提取 / 注册 / 识别，解析说话人身份 |
| TrackManager | 说话人 slot → track 的生命周期管理 |
| TSE (`tse`) | 已知说话人目标提取（用声纹 cue） |
| BSS (`bss`) | 盲源分离，处理残差中的未知说话人 |
| AsrExecutor | 有界并发 ASR 线程池（per-task timeout） |
| SeparationScheduler | 单 worker 重叠分离任务调度（队列满则丢弃→raw 兜底） |
| Corrector | LLM 转写纠错（带上下文与术语表） |

线程模型：主线程跑 `process_chunk`；`rvi-separation-worker` 跑重叠分离 job；`rvi-asr-N` 跑 ASR；`call_with_timeout` 用守护线程包 TSE/BSS 调用实现超时。

## 2. 总体流程图

```mermaid
flowchart TD
    A[process_chunk mic/ref/tts_active] --> B{输入校验}
    B -- 非法 --> B1[抛 ValueError]
    B -- 合法 --> C[TTS 状态迁移<br/>echo_hold_until 回声尾音门控<br/>无 ref 时半双工抑制]
    C --> D[AEC 处理<br/>失败则 metrics+1 并用原始音频]
    D --> E[clean/raw 写入环形缓冲<br/>推进 _next_sample]
    E --> F[帧循环: VAD.process_frame<br/>risk = echo_active 或 在回声尾音期]
    F --> G[_handle_vad_frame 端点状态机]
    G --> H[diarization 分块<br/>_handle_diar_results]
    H --> I[收割重叠结果 _drain_overlap_results<br/>轮询被丢弃分支 _poll_dropped_jobs]
    I --> J[_prune 裁剪历史<br/>记录 metrics]
    J --> K[返回事件列表]

    subgraph G2 [端点状态机 _handle_vad_frame]
        G1{当前有 utterance?}
        G1 -- 无 & 有效语音 --> S1[_start_utterance<br/>pre-roll / SpeechStartedEvent<br/>TTS 播放中→BargeInCandidateEvent]
        G1 -- 有 & 语音帧 --> S2[清零静音计数<br/>barge-in 检测<br/>超 max_length→finalize max_length]
        G1 -- 有 & 静音帧 --> S3[静音累积 ≥ end_silence<br/>→ finalize end_silence]
    end
    G -.-> G2

    subgraph F2 [_finalize_utterance 收尾]
        F1{speech时长 ≥ min?}
        F1 -- 否 --> F1d[Discarded: too_short]
        F1 -- 是 --> F2a[_diar_summary<br/>重叠判定 + dominant_slot]
        F2a --> F2b{overlap?}
        F2b -- 否 --> F3[单说话人路径<br/>_finalize_single_speaker]
        F2b -- 是 --> F4[构建 ActiveSpeakerSet<br/>打包 _OverlapJob]
    end
    S1 -.-> F2
    S2 -.-> F2
    S3 -.-> F2

    F3 --> F3a[提交 raw ASR 同步等待]
    F3a -- 错误/空文本 --> F3d[Discarded]
    F3a -- 成功 --> F3b[LLM 纠错<br/>→ TurnFinalEvent source=raw<br/>记住上下文]
    F4 --> F5{bss_async?}
    F5 -- 是 --> F6[SeparationScheduler.submit<br/>队列满→_on_overlap_job_dropped<br/>改为 raw ASR 兜底]
    F5 -- 否 --> F7[同步 _run_overlap_job]
    F6 --> F8[rvi-separation-worker<br/>执行 _run_overlap_job<br/>结果入 _overlap_results]
    F7 --> F8b[结果直接入 events]
```

## 3. 重叠分离 `_run_overlap_job` 六阶段流程

```mermaid
flowchart TD
    J0[_OverlapJob: clean音频+ActiveSpeakerSet+deadline] --> P0[按声纹确认拆分<br/>known_with_cue / known_no_cue]

    P0 --> S1[Stage1 TSE 目标提取 串行<br/>对每个已知说话人用 cue 提取<br/>超时/失败→missing+tse+degraded]
    S1 --> S1v{输出校验+source_gate<br/>RMS/时长门限}
    S1v -- 通过 --> S1a[提交分支 ASR kind=tse]
    S1v -- 不通过 --> S1b[跳过, metrics source_gated]

    S1a --> S2[Stage2 ResidualBuilder<br/>从 clean 减去 TSE 输出得残差]
    S1b --> S2
    S2 --> S3{残差有效?}
    S3 -- 否 --> S3e[metrics residual_empty<br/>跳过 BSS]
    S3 -- 是 --> S3a[Stage3 残差 BSS 分离<br/>max_sources 受 TSE 已覆盖数约束]
    S3a --> S3v{逐源校验+source_gate}
    S3v -- 通过 --> S3b[_attribute_bss_source<br/>声纹匹配归属已知/未知]
    S3b --> S3c[提交分支 ASR kind=bss]
    S3v -- 不通过 --> S3a

    S3c --> S4{没有任何<br/>分离候选?}
    S3e --> S4
    S1b --> S4
    S4 -- 是 --> S4a[Stage4 raw 兜底<br/>直接对 clean 提交 ASR]
    S4 -- 否 --> S5
    S4a --> S5[Stage5 汇聚各分支 ASR<br/>受 deadline 约束 + LLM 纠错]
    S5 --> S5a[BSS 已知说话人分组<br/>按 confidence/quality 选优<br/>与 TSE 重复则丢弃 leakage]
    S5a --> S6[Stage6 覆盖度映射 slot<br/>tse→bss→raw 排序]
    S6 --> S6a{segments 为空?}
    S6a -- 是 --> S6d[Discarded:<br/>overlap_join_timeout / all_branches_failed]
    S6a -- 否 --> S6e[TurnFinalEvent<br/>degraded / missing_branches /<br/>uncovered_speakers / route_reason]
```

## 4. 主时序图（单说话人 + 重叠双路径）

```mermaid
sequenceDiagram
    autonumber
    participant App as 调用方 run_microphone
    participant Eng as VoiceInputEngine 主线程
    participant AEC as AecBackend
    participant VAD as VadBackend
    participant DIAR as DiarizationBackend
    participant VP as Voiceprint/Registry
    participant ASRE as AsrExecutor 线程池
    participant LLM as Corrector
    participant Sched as SeparationScheduler
    participant SepW as rvi-separation-worker
    participant TSE as TseBackend
    participant BSS as BssBackend

    App->>Eng: process_chunk(mic, ref, tts_active)
    Eng->>AEC: process(mic, ref, tts)
    AEC-->>Eng: clean + echo_active
    Eng->>Eng: 写入 clean/raw 环形缓冲
    loop 每帧 (frame_ms)
        Eng->>VAD: process_frame(frame, risk)
        VAD-->>Eng: VadFrame(is_speech)
        alt 无 utterance 且有效语音
            Eng-->>App: SpeechStartedEvent (+BargeIn 若 TTS 中)
        else 静音累计达 end_silence
            Eng->>Eng: _finalize_utterance(end_silence)
        end
    end
    Eng->>DIAR: process_chunk(diar_chunk)
    DIAR-->>Eng: probs[帧 x slot]
    Eng->>Eng: 更新 diar_history / tracks
    opt 单人非重叠段累计 ≥ evidence_samples
        Eng->>VP: extract(audio)
        VP-->>Eng: embedding
        Eng->>VP: identify(embedding) → track 绑定身份
    end
    Eng->>Eng: _diar_summary → overlap? dominant_slot?

    alt 单说话人路径
        Eng->>ASRE: submit(clean, kind=raw)
        ASRE-->>Eng: AsrResult(text/language/emotion)
        Eng->>LLM: correct(text, 说话人+上下文+术语表)
        LLM-->>Eng: 纠错后文本
        Eng-->>App: TurnFinalEvent(source=raw, overlap=false)
    else 重叠路径 (bss_async)
        Eng->>Sched: submit(_OverlapJob)  [队列满→走 raw 兜底]
        Sched->>SepW: 取任务执行 _run_overlap_job
        par Stage1 已知说话人
            SepW->>TSE: extract(clean, cue) 带超时
            TSE-->>SepW: 目标说话人音频
            SepW->>ASRE: submit(kind=tse)
        and Stage3 残差未知说话人
            SepW->>BSS: separate(residual) 带超时
            BSS-->>SepW: 分离源列表
            SepW->>VP: 归属匹配 identify
            SepW->>ASRE: submit(kind=bss)
        end
        SepW->>ASRE: 等待各分支结果 (deadline 内)
        SepW->>LLM: 各分支文本纠错
        SepW->>SepW: 覆盖度映射+排序 → TurnFinalEvent
        SepW-->>Eng: 结果放入 _overlap_results
        Eng->>Eng: process_chunk 中 drain
        Eng-->>App: TurnFinalEvent(source=mixed/tse/bss,<br/>degraded?, segments=[...])
    end
```

## 5. 异步收尾与丢弃路径时序

```mermaid
sequenceDiagram
    autonumber
    participant Eng as 主线程 process_chunk/wait_async/close
    participant Sched as SeparationScheduler
    participant SepW as separation-worker
    participant ASRE as AsrExecutor
    participant App as 调用方

    Note over Sched: 队列满或已关闭时拒绝任务
    Sched-->>Eng: on_drop → _on_overlap_job_dropped
    Eng->>ASRE: submit(clean, kind=raw) 兜底
    Eng->>Eng: 记入 _dropped_jobs (带 deadline)

    loop 每次 process_chunk / wait_async 轮询
        Eng->>ASRE: 检查 dropped 任务状态
        alt ASR 成功且非空
            Eng->>Eng: _build_dropped_overlap_event
            Eng-->>App: TurnFinalEvent(degraded=true,<br/>route_reason=overlap_branch_dropped)
        else 超过 deadline
            Eng-->>App: UtteranceDiscardedEvent(overlap_join_timeout)
        else ASR 失败/空文本
            Eng-->>App: UtteranceDiscardedEvent(all_branches_failed)
        end
    end

    App->>Eng: close(wait_async=True)
    Eng->>Eng: VAD.flush → diar flush → 收尾当前 utterance
    Eng->>Eng: wait_async 等待 pending 重叠任务
    Eng->>ASRE: cancel 剩余任务, close(cancel_pending)
    Eng->>Sched: close(wait=True)
    Eng-->>App: 全部事件
```

## 6. 端点状态机

逐帧驱动（默认每帧 10ms），所有判断基于有效语音帧 `effective = is_speech and not echo_risk`。

关键参数（`EngineConfig` 默认值）：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `frame_ms` | 10ms | 状态机步进粒度 |
| `pre_roll_ms` | 300ms | 起音前回带 |
| `post_roll_ms` | 100ms | 尾音后多带 |
| `end_silence_ms` | 500ms | 断句静音阈值 |
| `min_speech_ms` | 200ms | 低于则丢弃 |
| `max_utterance_ms` | 12s | 强制截断 |
| `echo_tail_ms` | 200ms | TTS 停止后的回声压制窗口 |

```mermaid
stateDiagram-v2
    [*] --> IDLE

    IDLE : 空闲（无当前话段）
    IN_UTT : 话中（跟踪 _Utterance）
    COLLECT : 收尾处理 _finalize_utterance

    IDLE --> IN_UTT : 有效语音帧\nstart = speech_start - pre_roll(300ms)\n发 SpeechStartedEvent\nTTS 播放中→发 BargeInCandidate
    IDLE --> IDLE : 静音帧 / 回声风险帧(risk)\n仅累计统计

    IN_UTT --> IN_UTT : 有效语音帧\nsilence_run=0\nlast_speech_end=帧尾\n若TTS在播→发一次BargeIn
    IN_UTT --> IN_UTT : 静音帧\nsilence_run += frame_len\n(< 500ms)

    IN_UTT --> COLLECT : silence_run ≥ end_silence(500ms)\nreason=end_silence\nend=speech_end+post_roll(100ms)
    IN_UTT --> COLLECT : last_speech_end-start ≥ 12s\nreason=max_length（下一条不带pre-roll）
    IN_UTT --> COLLECT : close()/流结束\nreason=stream_end

    COLLECT --> IDLE : speech_samples < 200ms\n→ UtteranceDiscarded(too_short)
    COLLECT --> IDLE : 音频不在环形缓冲\n→ UtteranceDiscarded(missing_audio)
    COLLECT --> ASR : 通过时长校验\n→ diar重叠判定 → 单人raw / 重叠六阶段
    ASR --> [*] : TurnFinalEvent / Discarded
```

`echo_hold_until` 的作用：定义"从 TTS 停止那一刻起，还要压制多久的音频"。TTS 由播放转停止时设为 `chunk_start + echo_tail_samples`（默认 200ms）；TTS 播放但无参考信号 `ref` 时（半双工兜底）延长到整个 chunk 结束。与 `echo_active`（AEC 实时回声状态）共同构成双保险，压制的帧既不算有效语音也不提声纹证据。

## 7. TSE / BSS 路由：diarization 与声纹的分工

两者是配合关系：diarization 负责"这里有几个人、在什么时间活跃"（结构骨架），注册声纹负责"这些 slot 分别是谁"（身份和 TSE 参考信号）。

| 环节 | diarization | 注册声纹 |
|---|---|---|
| 是否重叠、几个人、主 slot | 决定 | 不参与 |
| slot ↔ 身份绑定 | 不参与 | 决定（evidence → identify） |
| TSE 是否执行、对谁执行 | 只提供 slot 位置 | 决定（confirmed + cue） |
| TSE 参考信号 | 不参与 | 注册 embedding |
| BSS 分离本身 | 不参与 | 不参与（纯盲分离） |
| BSS 源数量 | 决定（detected） | 间接（减去 TSE 覆盖数） |
| BSS 源归属 | 不参与 | identify 匹配 |

容量边界示例（默认配置 `tse_max_targets=8`、`bss_max_sources=2`、`overlap_max_speakers=8`）：注册 8 人、diarization 检出 5 人活跃、其中 3 人匹配上注册声纹时——**TSE 处理 3 人，BSS 分离 2 个源**（`needed_bss = 5 - 3 = 2`）。注册人数本身不参与计算，只有活跃且匹配的人才产生处理量；`bss_max_sources=2` 是 BSS 源数硬上限，未知人超过 2 个时溢出者进入 `missing_branches` 并置 `degraded=True`。

## 8. 关键设计点

1. **事件驱动输出**：所有结果以事件返回（`SpeechStartedEvent` / `BargeInCandidateEvent` / `TurnFinalEvent` / `UtteranceDiscardedEvent`），`TurnFinalEvent` 携带多 `segments` 和 `degraded`/`missing_branches`/`uncovered_speakers` 降级信息。
2. **鲁棒降级链**：TSE（已知人）→ 残差 BSS（未知人）→ raw 兜底，任何一环失败只标记 degraded，不阻塞主链路；丢弃任务还有独立的 raw 兜底轮询路径。
3. **回声防护**：TTS 播放期间及尾音期的帧被 `echo_risk` 门控，不计入 VAD 有效语音与声纹证据，避免把 TTS 回声当用户说话；TTS 中说话触发 `BargeInCandidateEvent`。
4. **确定性顺序**：segments 按 slot（tse→bss→raw 优先级）排序，primary 取第一个，route_reason 按分支组合命名（如 `overlap_tse_residual_bss`）。
5. **上下文记忆**：最近 N 条转写（`llm_context_turns`）作为 LLM 纠错的上下文，重叠分支的多段文本也去重后记入。
