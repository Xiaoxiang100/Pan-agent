# Pan-agent 自动研究备份 · 2026-12-21

这里记录 Astra 和 Gemini 在 WV2、GF2、WV3 上的自动研究。每次启动都可从下表回看，训练文件放在 [GitHub Release](https://github.com/Xiaoxiang100/Pan-agent/releases/tag/auto-research-20261221)。

| 想找的资料 | 入口 |
|---|---|
| 正式研究任务、对话、事件和续接 | [逐次启动](#逐次启动) · [原始目录](rounds) |
| 覆盖前的历版研究文档和交卷报告 | [Astra 的 44 次提交](history/astra) · [Gemini 的 24 次提交](history/gemini) |
| 训练结果、分数和恢复后的文件路径 | [实验清单](experiments.csv) · [交接与异常记录](handoff) |
| 研究搭建、早期 IsoWave 实验、调度和排障 | [46 份相关对话](context) · [早期实验工具记录](context/experiment-tools) |
| 最终代码及提交历史 | [Astra](https://github.com/Xiaoxiang100/Pan-agent/tree/820b16f04eda4ba73ad9a581dcf82224bae51eb4) · [Gemini](https://github.com/Xiaoxiang100/Pan-agent/tree/152d57d793d0a6823b7ce19a8b0e082643506b0f) |
| 在新机器还原文件 | [恢复方法和范围](RESTORE.md) · [分卷校验值](SHA256SUMS) · [环境与基线记录](provenance) |

实验清单按助手和运行目录去重，共 59 条。其中 50 条有完成标志，9 条保留了未完成时的现场。Gemini 的 WV3 第 1 轮经过三次启动，12 月 19 日的中断轨迹和两项运行从迁移目录补回。Astra 的 WV3 第 1 轮有[中断记录](handoff/astra/incident_wv3_20261216.md)。部分启动没有最终回复，原文件中的空白予以保留。

## 逐次启动

两位研究助手按 WV2、GF2、WV3 顺序实验。下表按启动时间列出，保留中断、重启和续接。时间为 UTC。

| 启动 | 研究助手 | 对话与任务 | 原始轨迹 | 事件行数 |
|---|---|---|---|---:|
| stage1_wv2_r1_20261214T121403Z | astra | [阅读](rounds/stage1_wv2_r1_20261214T121403Z/astra.md) | [JSONL](rounds/stage1_wv2_r1_20261214T121403Z/astra.events.jsonl) | 497 |
| stage1_wv2_r1_20261214T121403Z | gemini | [阅读](rounds/stage1_wv2_r1_20261214T121403Z/gemini.md) | [JSONL](rounds/stage1_wv2_r1_20261214T121403Z/gemini.events.jsonl) | 294 |
| stage2_gf2_r1_20261215T070420890762Z | astra | [阅读](rounds/stage2_gf2_r1_20261215T070420890762Z/astra.md) | [JSONL](rounds/stage2_gf2_r1_20261215T070420890762Z/astra.events.jsonl) | 72 |
| stage1_wv2_r2_20261215T070427253812Z | gemini | [阅读](rounds/stage1_wv2_r2_20261215T070427253812Z/gemini.md) | [JSONL](rounds/stage1_wv2_r2_20261215T070427253812Z/gemini.events.jsonl) | 606 |
| stage3_wv3_r1_20261215T105551812788Z | astra | [阅读](rounds/stage3_wv3_r1_20261215T105551812788Z/astra.md) | [JSONL](rounds/stage3_wv3_r1_20261215T105551812788Z/astra.events.jsonl) | 127 |
| stage3_wv3_r2_20261216T024907476610Z | astra | [阅读](rounds/stage3_wv3_r2_20261216T024907476610Z/astra.md) | [JSONL](rounds/stage3_wv3_r2_20261216T024907476610Z/astra.events.jsonl) | 218 |
| stage2_gf2_r1_20261216T033218630859Z | gemini | [阅读](rounds/stage2_gf2_r1_20261216T033218630859Z/gemini.md) | [JSONL](rounds/stage2_gf2_r1_20261216T033218630859Z/gemini.events.jsonl) | 245 |
| stage2_gf2_r2_20261217T022404012786Z | gemini | [阅读](rounds/stage2_gf2_r2_20261217T022404012786Z/gemini.md) | [JSONL](rounds/stage2_gf2_r2_20261217T022404012786Z/gemini.events.jsonl) | 606 |
| stage3_wv3_r1_20261218T042635508829Z | gemini | [阅读](rounds/stage3_wv3_r1_20261218T042635508829Z/gemini.md) | [JSONL](rounds/stage3_wv3_r1_20261218T042635508829Z/gemini.events.jsonl) | 141 |
| stage3_wv3_r1_20261219T121203181237Z | gemini | [阅读](rounds/stage3_wv3_r1_20261219T121203181237Z/gemini.md) | [JSONL](rounds/stage3_wv3_r1_20261219T121203181237Z/gemini.events.jsonl) | 164 |
| stage3_wv3_r1_20261220T013728775214Z | gemini | [阅读](rounds/stage3_wv3_r1_20261220T013728775214Z/gemini.md) | [JSONL](rounds/stage3_wv3_r1_20261220T013728775214Z/gemini.events.jsonl) | 168 |

[Astra 报告](reports/astra) · [Gemini 报告](reports/gemini) · [研究规则与进度](protocol) · [交卷与路由](handoff) · [Gemini 会话数据库](native)
每次启动的目录还保留原提示词、标准错误以及当时存在的续接和收尾文件。阅读版按消息和工具名整理，详细参数及返回值以原始轨迹和数据库为准。Astra 用临时模式运行，无法从日志恢复可继续聊天的原窗口。中断时没有写出的最终消息保持原状。
