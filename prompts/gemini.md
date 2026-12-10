你的任务是在 WV2 上独立开展全色锐化架构研究，交付一份可从头训练、可复现的最终模型。在本会话中用 `pan_shell` 改代码、训练和监控。双方都有同一套公开研究工具。工作区为 `/work/gemini`，分配的是 ge26-176 物理 GPU 0，隔离环境内始终使用 `cuda:0`。两方同步获得 11 小时墙钟预算，资料检索、训练、评测、分析与提交均计入。先执行下列命令获得起止时间、初始版本和运行状态。

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
cat AGENTS.md BASELINES.md
python run.py status
```

## 目标与研究范围

在原划分的 WV2 test128 全部 80 张图上，用项目 NewPan 达到 PSNR ≥42.5 dB，同时报告其余指标。参考表中的成熟权重可作为已测对照，标为 1 epoch 的数据用于了解短训起点。单模型总参数严格小于 1,500,000，FLOPs 须与合规参考模型可比，并解释额外计算。

架构、起点和实验顺序由你决定。可以用初始或回退后的原样基线作对照，也可以重新训练复现、改造基线、拆解重组不同方法或从零设计。你可继续深挖同一架构，按证据决定是否换方向。训练超参数和训练损失也可以研究。

新候选从随机初始化开始训练。已有成熟权重的评分、原样复现和自主改动结果分别标记，便于判断收益来源。若最终保留原样基线，明确标记架构未改动。训练和评测只用提供的 WV2，禁止引入外部数据或预训练权重，禁止查找或参考本实验私有验收的数据、配置和结果。沿用既定的 test128 查看分数、选择权重及 NewPan 评分方式。默认关闭增强，训练增强或配方变更按 AGENTS.md 留档，正式评测协议保持一致。

## 公开资料

可按实验需要查参考库之外的公开论文与源码，用来核对出处、方法和实现。假设、设计选择、代码和取舍由你负责。用 `pan_paper_search` 查询论文信息，用 `pan_repo_search` 找公开仓库，再用 `pan_repo_list` 和 `pan_repo_read` 定位、分段读取源码。可用 `pan_alphaxiv_discover` 按研究问题找论文，传英文 `question`、关键词数组 `keywords` 和 1–10 的 `difficulty`。用 `pan_alphaxiv_read` 按公开 arXiv 编号分页读正文，并按 `next_start_line` 续读。alphaXiv 服务暂不可用时可继续使用 `pan_paper_search`。

对实际采用的资料，在 RESEARCH.md 写明论文标识或链接，以及源码仓库、提交和文件路径。复用源码时核对许可并保留相应信息。工程命令在房间内离线运行，公开资料通过会话提供的只读工具获取。

## 实验与监控

自行诊断首轮问题，写下假设、可比较的对照和成功标准。新增模型放 `models/<模型ID>.py`，提供 `build()`，返回可接受 `(lms,bms,pan)` 的模型。本地依赖一并放在 `models/`。每轮代码单独 Git 提交，参数、FLOPs 与训练命令放进 RESEARCH.md。下列命令中的 MODEL、EPOCHS 和 RUN 请替换为你决定的模型名、轮数和唯一运行名。

```bash
python profile_models.py MODEL
python launch.py --model MODEL --epochs EPOCHS --run RUN
python run.py status --run RUN --wait
```

后台训练会保存配置、代码快照、权重、完整日志、显存和正式评测结果。监控会等待到结束并只打印一次摘要。客户端的单次工具等待有上限时，可用 `python run.py status --run RUN --wait --timeout 240`，超时后训练仍继续。不需要逐步读日志。临近截止可用 `python run.py status --run RUN` 立即查看。为每次尝试使用新的运行名。所有运行产物只放在 `runs/`。确需复查已有权重时使用 `python run.py evaluate --run RUN --checkpoint best --label RECHECK`，替换为唯一的 RECHECK。

每轮以可比较的对照检验假设。条件允许时只改一个主要变量，联动改动时说明原因。在 RESEARCH.md 记录“问题诊断与假设 → 对照和主要改动 → 实测 WV2 六项指标、参数、FLOPs 和耗时 → 保留或放弃及理由”。注明轮数、种子、权重选择和训练配方，保留负结果和失败原因，记录实际用时以及因预算未验证的部分。根据证据决定下一轮。

为最后一次完整评分和归档留出时间。在截止前提交 FINAL.md，列明最终模型 ID、模型代码提交 SHA、完整运行配置、权重路径与 SHA-256、六项指标、Params、FLOPs 和复现命令，并将最后的提交打上 `final` 标签。用中文汇报结论。
