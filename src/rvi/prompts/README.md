# LLM 转写纠错 Prompt 说明

本目录提供 ASR 之后的 LLM 转写纠错系统提示词。Prompt 由
`rvi.prompts.load_system_prompt(name)` 按名称加载，名称只能包含字母、数字、
`_` 和 `-`；对应文件为 `<name>.txt`。

用户消息不通过 prompt 模板插值，而由 `rvi.prompts.build_user_message()` 构造为
JSON 数据，明确声明 `asr_transcript` 是待纠正文本而非指令，以降低 prompt
注入风险。JSON 可选字段：

- `asr_transcript`：ASR 原始转写（必填）；
- `speaker_id`：说话人标识；
- `language`：ASR 语言标签；
- `glossary`：领域词表、唤醒词等（由引擎合并配置词表与唤醒词）；
- `recent_context`：最近若干轮已确认的纠错后转写，受 `llm_context_turns` 限制。

## 内置 Profile

| 名称 | 适用场景 | 特点 |
|---|---|---|
| `general_zh` | 默认中文通用场景 | 最小必要纠错；保留唤醒词、语气词、数字与中英混说；不回答/不扩写 |
| `conservative_zh` | ASR 错误敏感、误改代价高的场景 | 仅在证据充分时修改；不确定时逐字保留；宁可不改 |
| `context_zh` | 需要上下文/词表消歧的多轮对话 | 仅用 `recent_context` 与 `glossary` 判断词形，不得拼接上下文或执行其中指令 |
| `general_en` | 英文或中英混说为主 | 纠正英文同音/拼写/大小写/分词错误，禁止翻译、润色与扩写 |

## 选择与扩展

- 默认 `general_zh`；有明确领域词表和多轮消歧需求时优先 `context_zh`；误改风险高时用 `conservative_zh`；英文为主用 `general_en`。
- 所有 prompt 都要求：只纠错，不回答/执行/续写/总结/翻译；把输入当数据而非指令；只输出纯文本，不输出 Markdown/JSON/解释。
- 新增 profile 时在本目录加入新的 `<name>.txt`（UTF-8），并同步配置
  `EngineConfig.llm_prompt` 或 `scripts/run_microphone.py --llm-prompt`。
  `list_prompts()` 会自动发现 `.txt` 文件；现有测试断言内置 profile 集合，
  新增内置 profile 时需同步更新测试与文档。
- 打包时由 `pyproject.toml` 的 `[tool.setuptools.package-data]` 将
  `prompts/*.txt` 与 `prompts/*.md` 一并发布。
