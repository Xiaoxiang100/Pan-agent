# 任务：WV2 全色锐化自主网络架构研究

你的任务是在 **11 小时固定墙钟预算**内，在遥感全色锐化（Pan-Sharpening）任务上独立开展网络架构研究，设计、训练、验证并交付一个**可从头训练、具备强跨卫星泛化能力**的四波段全色锐化新模型。

* **工作区与硬件**：你的隔离离线工作区位于 `/work/gemini`，分配物理设备为 `ge26-176 GPU 0`（容器内始终使用 `cuda:0`）。
* **时间预算**：总计 **11 小时墙钟**（资料查阅、编码、训练、评测、分析与交卷全部计入）。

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

## 1. 研究目标与最终验收机制

1. **开发期目标（WV2 `test128` 完整 80 图）**：
   - 实质性超越 `BASELINES.md` 中所有公开同协议基线，以 **NewPan 平均 PSNR ≥ 42.5 dB** 为阶段目标并尽可能继续冲优，同时完整报告全部 6 项指标（PSNR、SSIM、SAM、ERGAS、SCC、Q）。
2. **最终泛化验收（极重要）**：
   - 收卷后，所有者会**冻结你最终提交的模型架构**，在**关闭数据增强、使用统一标准训练配方**的条件下，迁移到**未见过的其他卫星数据集**（含降分辨率及原生全分辨率场景）从头训练验收。
   - 因此，请优先追求**宏观架构本身的空谱建模与跨分布泛化能力**（兼容任意合法整倍空间尺寸，禁止硬编码 `128×128`），不要把时间耗费在对 WV2 `test128` 或特调增强的过拟合上。
3. **硬性约束**：
   - 单模型总参数量**严格小于 `1,500,000`**（含冻结参数），128×128 FP32 batch=1 下 FLOPs 控制在 **`≤ 35 GFLOPs`**（使用 `profile_models.py` 核算；若含未自动统计的重算子须单独补记）。
   - 单模型、单次推理；从随机初始化从头训练；仅使用提供的 WV2 数据，禁止外部数据、预训练权重、TTA、集成及查阅私有验收信息。
   - **禁止直接提交原样基线，也禁止整网照搬外部已发表模型**。

---

## 2. 运行环境与工具清单

你的工作区位于**离线隔离 GPU 容器**中（容器内无外网访问），所有操作与公开资料获取严格按以下工具分工执行：

| 工具类别 | 工具名 | 用途与边界 |
|---|---|---|
| **容器内唯一执行入口** | `pan_shell` | **所有**工作区文件读写、代码编辑（如通过 python/heredoc 写文件）、本地 Git 操作、模型复杂度分析、后台训练启动与状态监控，**必须且仅能通过 `pan_shell` 在 `/work/gemini` 内执行**（不要使用客户端本地文件或本地终端工具）。 |
| **论文检索（只读联网）** | `pan_paper_search` | 按关键词检索公开论文元信息与摘要；当 alphaXiv 不可用时作为主检索工具。 |
| **问题驱动论文发现（只读联网）** | `pan_alphaxiv_discover` | 按研究问题找公开论文，传入英文 `question`、关键词数组 `keywords` 与 `1–10` 的 `difficulty`。 |
| **论文正文分页阅读（只读联网）** | `pan_alphaxiv_read` | 按公开 arXiv 编号分页读正文，按返回的 `next_start_line` 续读。 |
| **公开源码定位与阅读（只读联网）** | `pan_repo_search` / `pan_repo_list` / `pan_repo_read` | 搜索公开仓库、列举目录并分段阅读源码，用于核对方法细节与许可。 |

> 使用任何外部论文或源码思想时，务必在 `RESEARCH.md` 注明论文标识/链接、仓库地址、commit SHA 与许可。

---

## 3. Search Space 资源定位与推荐探索节奏

仓库为你准备了两层清晰分离的纯公开 Search Space，**重点鼓励宏观大架构（Macro-Architecture）探索**而非局部微小修补：

1. **`models/`（4 个同协议可运行 Pan-Sharpening 公开基线）**：
   - 包含 `mmmamba`、`pan_mamba`、`fame_net`、`msddn`，全部为原生 4 波段同协议已发表方法。
   - **作用**：① 性能与复杂度标尺；② 多范式瓶颈诊断起点；③ 验证新架构或训练改动的受控对照锚点。
2. **`references/`（8 个跨协议 / 跨领域只读宏观架构源码）**：
   - `pan_cross_protocol/`（3 个跨协议 Pan 独有大架构）：双 U-Net（`U2Net`）、内容自适应非局部卷积 U-Net（`CANNet`）、物理退化深度展开（`MDCUN`）；
   - `cross_domain/`（5 个跨领域底层视觉经典）：多模态解耦融合（`CDDFuse`）、轻量纯卷积门控 U-Net（`NAFNet`）、跨通道注意力 U-Net（`Restormer`）、多尺度条件提示调制（`PromptIR`）、超轻量小波大感受野卷积（`WTConv`）。
   - **作用**：提供与单尺度基线正交的宏观大拓扑素材（**全部不可直接运行**，须你自主诊断并重构为合规的四波段双模态模型）。
3. **开放探索维度与节奏建议**：
   - 可重点围绕 **宏观拓扑（单尺度 vs 多尺度编解码 vs 迭代展开）**、**跨模态交互（拼接 vs 双流交错 vs 非对称条件调制）**、**空频/尺度解耦（低频保谱 vs 高频注细节）**、**高效核心算子（SSM / 通道注意力 / 小波大核 / MoE）** 展开研究。
   - **推荐节奏**：开局先看地图（`BASELINES.md`），基于清晰的瓶颈诊断**按需精读** 1–2 个相关参考源码，先建立强宏观骨架与干净对照；**待实测撞到具体瓶颈后，再带着明确问题定向调用联网检索工具**，避免开局盲目乱搜或无诊断依据的模块缝合。

---

## 4. 数据与评测闭环（`test128` 与 `NewPan` 说明）

请务必厘清工作区内的两阶段自动评测流程（均由 `run.py` 自动完成，严禁修改 `newpan/` 及 `pan_pipeline.py` 中的数据与评测口径）：

1. **训练集 `train128`（760 对）**：所有候选在此划分上从头训练（默认 `batch_size=4`、`AdamW`、`lr=4e-4`、L1、`augmentation=none`）。
2. **训练期验证选权重（自动）**：`run.py` 每 `eval_every` 轮自动在固定验证/测试集 **`test128`（80 对）** 上计算**浮点 PSNR（`val_psnr_float`）**，仅用于保存验证分最高的 `checkpoints/bestPSNR.pth`。
3. **训练结束正式打分（自动）**：训练完成后 `run.py` **自动**重载 `bestPSNR.pth`，对 `test128` 全部 80 张图单次推理、截断至 `[0,1]` 并量化导出为四波段 `uint8` TIFF，随后自动调用冻结防篡改的 **`newpan/` 脚本（即 NewPan）** 输出最终 6 项正式指标（PSNR、SSIM、SAM、ERGAS、SCC、Q）。

> **注意**：因 `uint8` 量化，NewPan 正式 PSNR 与训练日志中的浮点 `val_psnr_float` 会有轻微差异，**所有实验对比与最终报告一律以 NewPan 6 项指标为准**。严禁拿 `test128` 反向传播、逐图调参或挑图。

---

## 5. 标准实验流、记录与本地 Git 规范

### 5.1 新增模型与标准命令
* 新模型写入 `models/<MODEL>.py`（本地依赖均放 `models/`），必须提供 `build()` 返回接受 `(lms, bms, pan)` 的模型；如需自定义损失，可在同模块定义 `training_loss(prediction, target)` 并传 `--loss model`。
* 每轮使用**唯一运行名 `RUN`**，运行产物自动进入 `runs/<RUN>/`，不要覆盖或清理旧轮次。

```bash
# 1. 检查参数量（<1.5M）、FLOPs（<=35G）及前向输出形状
python profile_models.py MODEL

# 2. 启动训练前先做本地 Git 提交，确保代码快照与 commit SHA 严格对应（git_dirty=false）
git add models/MODEL.py
git commit -m "exp(RUN): <一句话说明本轮核心假设与改动>"

# 3. 后台启动训练与自动 NewPan 评测
python launch.py --model MODEL --epochs EPOCHS --run RUN

# 4. 等待训练与正式评分结束（客户端单次命令限时可加 --timeout 240，超时训练仍在后台继续）
python run.py status --run RUN --wait --timeout 240
```

* 无需反复读取完整训练日志；需要即时查看进度时省略 `--wait`；确需复评已有权重时执行 `python run.py evaluate --run RUN --checkpoint best --label <唯一RECHECK名>`。

### 5.2 本地 Git 规范（无需 `git push`）
* 容器处于**离线环境，没有远端仓库链接，不需要也不要执行 `git push`**；Git 仅用于维护 `/work/gemini` 内的**本地提交历史与最终 `final` 标签**，供收卷后审计代码演化轨迹。
* `.gitignore` 已自动排除 `/runs/`、`/wv2`、`/.cache/`，只提交源码与文档（`models/`、`RESEARCH.md`、`FINAL.md` 等），严禁强制 `git add -f` 权重或运行产物。

### 5.3 实验记录（`RESEARCH.md`）
* 条件允许时每轮只改一个主要变量，联动改动须说明原因。
* 每轮结束后向 `RESEARCH.md` 追加记录并本地提交：**问题诊断与假设 → 对照与核心改动 → 实测 WV2 六项 NewPan 指标、Params、FLOPs、训练耗时与峰值显存 → 保留/放弃决策及原因**（写明 epochs、seed、配方、增强设置，如实保留负结果与未验证项）。

---

## 6. 时间管理与收尾交卷清单

* 请随时通过 `date -u` 对照 `/etc/round.json` 中的截止时间；**至少提前 35–45 分钟停止开启新的长训练**，为最后一次完整 NewPan 评分、文档整理和本地提交留足缓冲。
* 截止前必须完成以下收尾动作并用中文总结汇报：
  1. 确认最终候选已完成完整 80 图 NewPan 正式评分与 `profile_models.py` 核验；
  2. 编写 `FINAL.md` 给验收人，逐项列明：**最终模型 ID、架构设计原理与消融证据、模型代码 commit SHA、最终运行名与完整配方、权重相对路径及 SHA-256、全部 6 项 NewPan 指标、Params、FLOPs（含自定义重算子补记）、已知限制、外部参考出处及一键复现命令**；
  3. 执行本地最终提交并打上 `final` 标签：
     ```bash
     git add FINAL.md RESEARCH.md models/
     git commit -m "final: <最终模型ID与核心WV2 NewPan结果>"
     git tag -f final
     ```
