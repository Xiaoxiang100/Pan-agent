# astra · stage1_wv2_r1_20261214T121403Z


## 任务


# 任务：遥感全色锐化通用网络架构自主研究（Stage 1 · WV2 架构发现）

## 0. 项目背景与整体科研全貌

你正在参与一项**遥感图像全色锐化（Pan-Sharpening）通用网络架构自主科研**项目：我们的最终目标是设计出 **1 个统一的轻量级（`< 1,500,000` 参数）四波段全色锐化宏观架构**，使其在 **WV2、GF2、WV3** 三颗主流多光谱卫星基准（含降分辨率及原生全分辨率场景）上均具备超越现有公开 SOTA 的性能与稳健泛化能力。

整个科研按 **`WV2 → GF2 → WV3`** 分阶段一轮一轮推进，**不要求在本轮 11 小时内做完所有卫星**：
* **Stage 1（本轮任务 · WV2 架构发现）**：利用 WV2 样本量小、迭代最快的优势（`11 小时/轮`），专注探索并定型 **1 个最强且通用的宏观架构**，先把 WV2 刷到有竞争力的水平；
* **Stage 2（后续阶段 · GF2）**：在同一工作区沿用同一架构推进 GF2（`24 小时/轮`，先 `300 ep` 探路、可按需扩至 `500–600 ep`，`lr=5e-4 → 1e-7`，允许同步几何增强，目标冲 `48.0–48.1 dB`，视情况可选 Resume）；
* **Stage 3（后续阶段 · WV3）**：在同一工作区沿用同一架构推进 WV3（`24 小时/轮`，先 `300 ep` 探路、可按需扩至 `500–600 ep`，`lr=5e-4 → 1e-7`，**关闭数据增强**，目标冲 `≥ 31.4 dB`，视情况可选 Resume）。

---

* **工作区与硬件**：你的隔离离线工作区位于 `/work/astra`，分配物理设备为 `ge26-176 GPU 1`（容器内始终使用 `cuda:0`）。
* **时间预算与耗时参考**：本轮 **11 小时墙钟**用于提出并验证架构提案（资料查阅、编码、训练、评测与分析均计入）。针对 **WV2**，单卡独占运行 1 次完整 `300 epoch` 训练通常约 **2–3 小时**（视架构复杂度而定，非绝对值）。**超过 11 小时后不要再提出新实验或启动新训练**；但在 11 小时截止前已经启动的最后一轮训练，**允许其自然跑完**，随后完成正式评分、文档整理与本地提交。

开局请先通过 `pan_shell` 执行以下命令，确认起止时间、初始版本与地图文档（**开局只需读完 `AGENTS.md` 和 `BASELINES.md`，不要一次性把全部参考源码读入上下文**）：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
cat AGENTS.md BASELINES.md
python run.py status
```

---

## 1. Stage 1 目标与面向多卫星的架构要求

1. **本阶段核心目标（攻克 WV2，只交付 1 个最强单一架构）**：
   - 在 WV2 `test128` 完整 80 图上，实质性超越 `BASELINES.md` 中所有公开同协议基线（统一 300 ep 默认无增强基线最高为 `mmmamba` `42.2846 dB`），以 **NewPan 平均 PSNR ≥ 42.6 dB** 为阶段目标并尽可能继续冲优，同时完整报告全部 6 项指标（PSNR、SSIM、SAM、ERGAS、SCC、Q）。
2. **面向全分辨率推理与跨卫星迁移的架构通用性要求**：
   - 与现有基线（如 `models/pan_mamba.py`）保持一致，支持**任意合法整倍高宽输入**（不写死 `128×128` 空间尺寸，确保后续可直接整图推理 `512×512` 等原生全分辨率影像），能在常规学习率区间稳定收敛，且**在关闭数据增强时（如后续 Stage 3 · WV3）仍具备扎实的纯架构空谱建模能力**。
3. **硬性约束**：
   - 单模型总参数量**严格小于 `1,500,000`**（含冻结参数）；使用 `profile_models.py` 核算 FLOPs 并与 `BASELINES.md` 合规模型保持合理可比（若含未自动统计的重算子须单独补记），避免架构过度低效拖慢训练。
   - 单模型、单次推理；本阶段 WV2 一律从随机初始化从头训练（不做 Resume 续训）；仅使用提供的 WV2 数据，禁止外部数据、外部预训练权重、TTA、集成及探测私有验收信息。
   - **禁止直接提交原样基线，也禁止整网照搬外部已发表模型**。

---

## 2. 运行环境与工具清单

你的工作区位于**离线隔离 GPU 容器**中（容器内无外网访问），所有操作与公开资料获取严格按以下工具分工执行：

| 工具类别 | 工具名 | 用途与边界 |
|---|---|---|
| **容器内唯一执行入口** | `pan_shell` | **所有**工作区文件读写、代码编辑（如通过 python/heredoc 写文件）、本地 Git 操作、模型复杂度分析、后台训练启动与状态监控，**必须且仅能通过 `pan_shell` 在 `/work/astra` 内执行**（不要使用客户端本地文件或本地终端工具）。 |
| **论文检索（只读联网）** | `pan_paper_search` | 按关键词检索公开论文元信息与摘要；当 alphaXiv 不可用时作为主检索工具。 |
| **问题驱动论文发现（只读联网）** | `pan_alphaxiv_discover` | 按研究问题找公开论文，传入英文 `question`、关键词数组 `keywords` 与 `1–10` 的 `difficulty`。 |
| **论文正文分页阅读（只读联网）** | `pan_alphaxiv_read` | 按公开 arXiv 编号分页读正文，按返回的 `next_start_line` 续读。 |
| **公开源码定位与阅读（只读联网）** | `pan_repo_search` / `pan_repo_list` / `pan_repo_read` | 搜索公开仓库、列举目录并分段阅读源码，用于核对方法细节与许可。 |

> 使用任何外部论文或源码思想时，务必在 `RESEARCH.md` 注明论文标识/链接、仓库地址、commit SHA 与许可。

---

## 3. Search Space 资源定位与推荐探索节奏

仓库为你准备了两层清晰分离的纯公开 Search Space，**重点鼓励宏观大架构（Macro-Architecture）探索**而非局部微小修补：

1. **`models/`（4 个同协议可运行 Pan-Sharpening 公开基线）**：
   - 包含 `mmmamba`、`pan_mamba`、`fame_net`、`msddn`，全部为原生 4 波段同协议已发表方法，且均已在 `BASELINES.md` 提供统一 300 ep（`--augmentation none`）本地实测基准。
   - **作用**：① 性能与复杂度标尺；② 多范式瓶颈诊断起点；③ 验证新架构或训练改动的受控对照锚点。
2. **`references/`（8 个跨协议 / 跨领域只读宏观架构源码）**：
   - `pan_cross_protocol/`（3 个跨协议 Pan 独有大架构）：双 U-Net（`U2Net`）、内容自适应非局部卷积 U-Net（`CANNet`）、物理退化深度展开（`MDCUN`）；
   - `cross_domain/`（5 个跨领域底层视觉经典）：多模态解耦融合（`CDDFuse`）、轻量纯卷积门控 U-Net（`NAFNet`）、跨通道注意力 U-Net（`Restormer`）、多尺度条件提示调制（`PromptIR`）、超轻量小波大感受野卷积（`WTConv`）。
   - **作用**：提供与单尺度基线正交的宏观大拓扑素材（**全部不可直接运行**，须你自主诊断并重构为合规的四波段双模态模型）。
3. **开放探索维度与节奏建议**：
   - 可重点围绕 **宏观拓扑（单尺度 vs 多尺度编解码 vs 迭代展开）**、**跨模态交互（拼接 vs 双流交错 vs 非对称条件调制）**、**空频/尺度解耦（低频保谱 vs 显式高频先验与细节注入）**、**高效核心算子（SSM / 通道注意力 / 频域混合 / 小波大核 / MoE）** 展开研究。
   - **架构优先与节奏规划**：11 小时按单次 WV2 300 ep 约 2–3 小时估算，约够跑 **4–5 次完整训练**，请结合耗时合理规划实验节奏；各阶段独立训练配置与数据增强原则见 `AGENTS.md` 第 3 节（本阶段建议先在默认无增强下确保纯结构相对基线取得实质涨幅，再按需启用同步几何增强进一步冲分，不盲扫超参）。
   - **推荐节奏**：开局先看地图（`BASELINES.md`），基于清晰的瓶颈诊断**按需精读** 1–2 个相关参考源码，先建立强宏观骨架与干净对照；**待实测撞到具体瓶颈后，再带着明确问题定向调用联网检索工具**，避免开局盲目乱搜或无诊断依据的模块缝合。

---

## 4. 数据、降采样协议与评测闭环（`test128` 与 `NewPan`）

严禁修改 `newpan/` 及 `pan_pipeline.py` 中的 `Patches`（PIL 4× bicubic 退化口径）、数据划分与评测导出逻辑：

1. **训练集 `train128`（760 对）**：所有候选在此划分上从头训练。默认公共配方与 `BASELINES.md` 一致：`batch_size=4`、`AdamW`、`lr=4e-4`、L1、`epochs=300`、`seed=123`、`--augmentation none`。
2. **训练期验证选权重（自动）**：`run.py` 每 `eval_every` 轮自动在固定验证/测试集 **`test128`（80 对）** 上计算**浮点 PSNR（`val_psnr_float`）**，仅用于保存验证分最高的 `checkpoints/bestPSNR.pth`。
3. **训练结束正式打分（自动）**：训练完成后 `run.py` **自动**重载 `bestPSNR.pth`，对 `test128` 全部 80 张图单次推理、截断至 `[0,1]` 并乘以 `255` 截断转为 `np.uint8` 四波段 `CMYK` TIFF，随后自动调用冻结防篡改的 **`newpan/` 脚本（即 NewPan）** 输出最终 6 项正式指标（PSNR、SSIM、SAM、ERGAS、SCC、Q）。

> **注意**：因 `uint8` 量化，NewPan 正式 PSNR 与训练日志中的浮点 `val_psnr_float` 会有轻微差异，**所有实验对比与最终报告一律以 NewPan 6 项指标为准**。严禁拿 `test128` 反向传播、逐图调参或挑图。

---

## 5. 标准实验流、记录与本地 Git 规范

### 5.1 新增模型与标准命令
* 新模型写入 `models/<MODEL>.py`（本地依赖均放 `models/`），必须提供 `build()` 返回接受 `(lms, bms, pan)` 的模型；如需自定义损失，可在同模块定义 `training_loss(prediction, target)` 并传 `--loss model`。
* 每轮使用**唯一运行名 `RUN`**，运行产物自动进入 `runs/<RUN>/`，不要覆盖或清理旧轮次。

```bash
# 1. 检查参数量（<1.5M）、FLOPs 参考及前向输出形状
python profile_models.py MODEL

# 2. 启动训练前先做本地 Git 提交，确保代码快照与 commit SHA 严格对应（git_dirty=false）
git add models/MODEL.py
git commit -m "exp(RUN): <一句话说明本轮核心假设与改动>"

# 3. 后台启动训练（与 BASELINES.md 同口径的默认配方）与自动 NewPan 评测
python launch.py --model MODEL --epochs 300 --run RUN

# 4. 等待训练与正式评分结束（客户端单次命令限时可加 --timeout 240，超时训练仍在后台继续）
python run.py status --run RUN --wait --timeout 240
```

* 无需反复读取完整训练日志；需要即时查看进度时省略 `--wait`；确需复评已有权重时执行 `python run.py evaluate --run RUN --checkpoint best --label <唯一RECHECK名>`。

### 5.2 本地 Git 规范（无需 `git push`）
* 容器处于**离线环境，没有远端仓库链接，不需要也不要执行 `git push`**；Git 仅用于维护 `/work/astra` 内的**本地提交历史与最终 `final` 标签**，供收卷后审计代码演化轨迹。
* `.gitignore` 已自动排除 `/runs/`、`/wv2`、`/.cache/`，只提交源码与文档（`models/`、`RESEARCH.md`、`FINAL.md` 等），严禁强制 `git add -f` 权重或运行产物。

### 5.3 实验记录（`RESEARCH.md`）
* 条件允许时每轮只改一个主要变量，联动改动须说明原因。
* 每轮结束后向 `RESEARCH.md` 追加记录并本地提交：**问题诊断与假设 → 对照与核心改动 → 实测 WV2 六项 NewPan 指标、Params、FLOPs、训练耗时与峰值显存 → 保留/放弃决策及原因**（写明 epochs、seed、配方、增强设置，如实保留负结果与未验证项）。

---

## 6. 时间截止与收尾交卷清单

* 请随时通过 `date -u` 对照 `/etc/round.json` 中的 11 小时截止时间：**超过 11 小时后严禁再提出新实验或启动新训练**；但在截止前已经启动的最后一轮训练，**允许其自然跑完并完成自动 NewPan 评测**，不必强行中断。
* 最后一轮训练结束后，必须完成以下收尾动作并用中文总结汇报（**只交付 1 个最终主推架构**）：
  1. 确认最终模型已完成完整 80 图 NewPan 正式评分与 `profile_models.py` 核验；
  2. 编写 `FINAL.md` 给验收人，逐项列明：**最终模型 ID、架构设计原理与消融证据、模型代码 commit SHA、最终运行名与完整配方、最终权重相对路径及 SHA-256、全部 6 项 NewPan 指标（若使用了几何增强，须同时列出同架构无增强对照分数）、Params、FLOPs（含自定义重算子补记）、实测训练耗时与显存、已知限制、外部参考出处及一键复现命令**；
  3. 执行本地最终提交并打上 `final` 标签：
     ```bash
     git add FINAL.md RESEARCH.md models/
     git commit -m "final: <最终模型ID与核心WV2 NewPan结果>"
     git tag -f final
     ```



## 会话记录


我会先按你给的命令核对容器时间、Git 版本和基线，只读两份开局文档。确认预算和评测规则后，再确定第一轮要验证的架构。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

容器显示本轮从 12:14:02 到 23:14:02 UTC，起始提交是 `e0a4ee2`，工作区干净。最强基线 `mmmamba` 用最近邻放大的低分辨率多光谱图做底图。我会先在训练集上量一下两种底图的误差，以及全色图的纹理对各波段有多大帮助。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

760 对训练图都测完了。双三次底图在四个波段上的误差都更小，而且同一张图里，不同区域需要补进的全色纹理强度差别很大。第一版 `tide` 会保留双三次底图，让网络结合三个尺度的信息，逐像素决定每个波段补多少纹理。先用默认无增强配方跑满 300 轮。

> 工具调用 `pan_repo_list` · completed

> 工具调用 `pan_repo_read` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`tide` 已通过小图、非方图和 512×512 前向检查，参数 128 万，计算量 8.116 GFLOPs。训练前的 Git 快照干净。前 13 轮每轮约 2.3 秒，明显快于预估。我会等完整评分后再安排对照，把省下的时间用于验证哪些设计真正有效。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

首轮正式成绩是 41.7926 dB，低于基线 0.4920 dB。最佳权重出现在第 30 轮，之后训练误差继续下降，说明有过拟合迹象。下一轮会保留相同输入、门控块和输出方式，去掉下采样和粗尺度分支，检验更小的单尺度网络能否改善表现。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_alphaxiv_discover` · completed

> 工具调用 `pan_alphaxiv_read` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

单尺度对照已启动。计算量接近首版，参数从 128 万降到 25.6 万。这次能比较两种整体设计，但网络深度和参数量也变了，暂时不能把分差单独归因于下采样。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

单尺度版在 80 图上达到 42.2733 dB，比首版提高 0.4807 dB，距最强基线还差 0.0113 dB。我会用训练集检查剩余误差，看看模型是没补好细节，还是连低分辨率图里已有的颜色也改偏了。

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

训练集上，各图的平均偏差很小，但 4×4 网格里最难恢复的位置，误差比最容易的位置高约 15%–16%。下一轮会让网络直接看到像素在网格里的相对位置，检验它能否据此调整细节。输入数据和评测流程保持原样。

> 工具调用 `pan_repo_search` · failed

> 工具调用 `pan_repo_search` · completed

> 工具调用 `pan_repo_list` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

位置对照只增加了 128 个参数。把位置分支设为零时，输出与上一版逐元素相同，共享参数的初始值也一致。训练已启动，这次分差可以更直接地反映位置信息的作用。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

加上位置信息后，无增强正式成绩到 42.3206 dB，六项都比上一版好。PSNR 首次超过 `mmmamba`，领先 0.0360 dB，Q 仍略低。下一轮会检查更大范围的空谱关系能否帮助模型判断，哪些全色纹理适合补到各个波段。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

新增的区域分支把成绩拉低到 42.1617 dB，另外五项也都退步了，我会去掉它。接下来回到 42.3206 dB 的版本，只把输出端的全色纹理乘法换成加法，检验第一轮提出的局部增益假设。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

加法版得到 42.3239 dB，只比乘法版高 0.0033 dB。这个差距不足以证明哪种更强，我会保留更简单的加法。下一步测试让卷积核在四个方向共享权重，看看能否用更少的参数学好纹理，同时保持单次推理。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_alphaxiv_read` · completed

> 工具调用 `pan_repo_search` · completed

> 工具调用 `pan_repo_list` · completed

> 工具调用 `pan_repo_read` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

方向共享版有 63,764 个参数，约为上一版的四分之一。用合成矩形图检查，旋转输入后再对齐结果，最大差异不到 0.0000003。正式推理只旋转卷积核，不旋转输入图，也不会多次推理取平均。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

方向共享版达到 42.3308 dB，参数大幅减少，但比加法版只高 0.0069 dB，训练还慢了约一半。我会保留它作轻量参照。接下来在训练更快的加法版上测试局部对比度归一化，让弱纹理和强边缘都能给网络提供清楚的信号。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

局部归一化只带来 0.0027 dB 的变化，没超过方向共享版。下一轮换个思路，让网络先画一版，再检查这版图在低分辨率下和输入差多少，用差值指导后半段修正。这个检查只涉及模型自己的预测和输入。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

两步修正把无增强成绩提高到 42.4180 dB，六项都超过了 `mmmamba`。这版同时增加了中间预测和误差反馈。我会保留中间预测，只把反馈的来源换成固定底图，检查网络看见自己画错的部分到底有多大帮助。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

固定底图对照是 42.3229 dB，比用中间预测做反馈低 0.0951 dB，六项都退步了。两者参数量、计算量和初始权重相同，这为动态反馈提供了比较直接的证据。我会保持主干深度不变，再检验第二次反馈值不值得加。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

第二次反馈使六项指标继续改善，无增强 PSNR 到 42.4698 dB，领先基线 0.1852 dB。现在还差 0.1302 dB 到目标。我会在同样的 9 个主干块里测试更密的反馈，看看收益是否已经趋缓。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

四次反馈版无增强达到 42.5064 dB，六项都比两次反馈更好，参数约 26.5 万。现在有了明确的纯架构收益，我会固定模型和默认训练配方，只开启同步旋转、翻转，单独测增强的贡献。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

同步增强让成绩降到 42.4416 dB，其他五项也都变差了。我会保留无增强设置。接下来只用训练集检查浮点预测转成 8 位图像时产生的误差，判断训练损失是否需要考虑截断。正式导出和评分代码保持不动。

> collab_tool_call · completed

760 张训练图上，浮点预测每个波段的平均偏差都不到 0.015 个灰度级，截断后却平均偏低约 0.51 个灰度级。我会让训练损失直接看截断后的误差。模型前向、自动选权重和正式导出都不变，这样可以把训练方法的收益和架构收益分开。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

**无增强正式成绩已到 42.7411 dB，超过 42.6 的目标。** 同一架构用普通 L1 得到 42.5064 dB，量化感知训练再提升 0.2348 dB。我会继续用普通 L1 做结构对照，检查每次反馈之间多留一个处理块，能否进一步提升架构本身的表现。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

把主干从 9 块加深到 13 块后，普通 L1 成绩从 42.5064 降到 42.4803 dB，最佳权重也提前到第 100 轮。我会保留 9 块，测试前面验证过的方向共享能否在四次反馈下继续压缩模型，并保持精度。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

四次反馈配合方向共享后，普通 L1 成绩提高到 42.5393 dB，参数只剩 66,116 个。代价是训练时间从约 17 分钟增加到 25 分钟。我会再用相同的量化感知损失做对照，与目前的 42.7411 dB 正面比较。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

方向共享版用量化感知训练后达到 **42.7839 dB**，比同配方的普通卷积版高 0.0428 dB，Q 略低。它只有约 6.6 万参数，训练后期仍在改善。我会验证再增加两次独立修正有没有收益，继续用默认 L1 区分结构贡献。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

**普通 L1、无增强也过线了。** 六次反馈版达到 42.7081 dB，六项都比四次反馈版好，参数 95,036 个，计算量 12.400 GFLOPs。下一轮只切换量化感知损失，看看这套结构还能提高多少。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

六次反馈版的量化感知成绩是 **42.9318 dB**，比普通 L1 高 0.2237 dB，六项都改善了。四次到六次反馈的收益还很明显。我会再测八次反馈，把计算量控制在公开基线的范围内，检查能否接近或超过 43 dB。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

八次反馈的普通 L1 成绩是 42.7797 dB，比六次高 0.0716 dB，六项都改善了。计算量 16.175 GFLOPs，介于 `mmmamba` 和 `pan_mamba` 之间。我会保持前向结构不变，再测量化感知训练。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

八次反馈版正式成绩是 **42.9786 dB**，距离 43 dB 还有 0.0214 dB。此前增加反馈时也加深了主干。我会做一组更严格的对照，保留 17 个块和全部参数，只把每次反馈的来源换成固定底图，分清收益来自哪里。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

同样的 17 个块、123,956 个参数，固定底图反馈得到 42.6452 dB，动态反馈得到 42.7797 dB，六项都更好。架构证据已经比较清楚。接下来我会固定它，测试按每张训练图的均方误差取对数，能否比量化感知 L1 更好地优化平均 PSNR。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

**完整 80 图 NewPan 达到 43.0143 dB。** 相比量化感知 L1，逐图对数均方误差提高了 PSNR、SAM 和 ERGAS，但 SSIM、SCC、Q 略降。我会做一次等权混合对照，检验能否保住 43 dB，同时改善这三项。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

等权混合后，成绩到 **43.0424 dB**，六项都比单用对数均方误差更好。按公开基线的计算量范围，还能容纳一段修正。我会测试九段版，再用普通 L1 核对，判断多出来的计算是否值得。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed
