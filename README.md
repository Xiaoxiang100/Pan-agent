# Pan-agent 自动研究备份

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
