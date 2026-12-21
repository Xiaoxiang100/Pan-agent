# gemini · stage2_gf2_r1_20261216T033218630859Z


## 任务


当前为 GF2 第 1 轮，本轮从独立的新对话开始。研究预算为 24 小时，实际开钟与截止时间以 /etc/round.json 为准。请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。

# 任务：遥感全色锐化通用架构跨卫星推进（Stage 2 · GF2）

## 0. 阶段定位与核心目标

本项目按 `WV2 → GF2 → WV3` 分阶段推进，目标是让 **1 个统一的轻量级（`< 1,500,000` 参数）宏观架构**在三颗卫星（含降分辨率及原生全分辨率场景）上均具备超越公开 SOTA 的竞争力。你已在 Stage 1（WV2）完成架构定型，现正式进入 **Stage 2 · GF2**：

* **核心目标**：沿用工作区 `final` 标签定型的**同一架构代码**，在 **GF2** 上验证并推进其性能，以 **NewPan 平均 PSNR `48.0–48.1 dB`** 为阶段目标（对标同协议公开基线 `mmmamba 47.99 dB`），完整报告全部 6 项 NewPan 指标。
* **工作区与硬件**：沿用同一离线工作区 `/work/gemini` 与物理设备 `ge26-176 GPU 0`（容器内始终使用 `cuda:0`）。本阶段文档独立归档至 `reports/gf2/RESEARCH.md` 与 `reports/gf2/FINAL.md`，训练产物隔离在 `runs/gf2/`（不覆盖根目录 WV2 资产）。
* **时间预算与截止规则**：本轮墙钟 **24 小时**（GF2 数据规模约为 WV2 的 3 倍，单次 300–600 ep 耗时较长，请结合实测单轮耗时合理规划节奏）。**超过 24 小时后严禁启动新训练**；截止前已启动的训练允许自然跑完并完成正式评测与收尾。

开局请先通过 `pan_shell` 核验时间、命令参数、守则与已有阶段记录：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
git tag -l
cat AGENTS.md FINAL.md
ls -la reports/gf2/ 2>/dev/null || true
python run.py --help
python run.py train --help
python run.py status --dataset gf2
```

主训可用 `python launch.py --dataset gf2 --model MODEL --run main300 --epochs 300 --augmentation none`，将 MODEL 替换为定型模型名并按本阶段配置选择损失与增强。等主训完成后，若符合下文条件，可用 `python launch.py --dataset gf2 --run short01 --resume main300`。用 `python run.py status --run gf2/short01` 查看进度。逐轮正式指标与权重哈希见 `runs/gf2/short01/resume_scores.jsonl`，需与主训一并比较。

---

## 1. 运行环境与工具边界

* **`pan_shell`（容器内唯一执行入口）**：所有文件读写、代码编辑、本地 Git 操作、`profile_models.py`、训练与评测均在 `/work/gemini` 内通过 `pan_shell` 执行。
* **只读联网检索工具**：`pan_paper_search`、`pan_alphaxiv_discover`、`pan_alphaxiv_read`、`pan_repo_search` / `pan_repo_list` / `pan_repo_read`（仅在遇到明确跨卫星瓶颈时按需使用）。

---

## 2. Stage 2（GF2）独立训练配置

严格遵循 `AGENTS.md` 硬红线（`< 1.5M` 参数、单次推理、禁止修改 `newpan/` 与 PIL 4× bicubic 降采样及 uint8 评测协议），本阶段配置如下（具体 CLI 选项名以 `run.py train --help` 为准）：

* **基础配方**：`batch_size=4`、`AdamW(weight_decay=1e-6)`、`lr=5e-4` 余弦退火至 `eta_min=1e-7`、`clip_norm=1.0`、`L1`（若 Stage 1 最终模型定义了专用 `training_loss` 则沿用或做受控对照）。
* **训练轮次**：**首次测试先跑 `300 ep` 探路**；后续视实测效果与曲线自主决定是否扩至 **`500–600 ep`**。
* **数据增强**：**允许同步几何增强（如 `--augmentation d4`）**；严禁颜色扰动、单模态独立变换或改变波段顺序；正式评测始终关闭增强。

---

## 3. 推进与三层递进决策逻辑（L1 / L2 / L3）

1. **全分辨率兼容快检（秒级）**：若本阶段尚未核验，先跑一次轻量前向检查，确认当前架构对 `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` 输入输出形状严格匹配且数值有限。
2. **首轮 `300 ep` 原架构探路**：若 `reports/gf2/RESEARCH.md` 尚无 GF2 的 `300 ep` 实测记录，先直接用 Stage 1 定型架构按第 2 节配置跑完 1 次 `300 ep` 探路与 NewPan 正式评测，拿到真实基线与收敛曲线（不先凭空魔改架构）。
3. **基于实测曲线的三层递进决策（L1 → L2 → L3）**：
   - **L1 · 训练与收敛优化（不动架构，优先原地解决）**：
     - 结合 `300 ep` 实测分与曲线，大概率长训更强，可自主扩训至 **`500–600 ep`**，或按曲线诊断调整学习率/训练配方；
     - 若主训已刷到约 **`47.9+ dB`** 附近，可按需启用可选 Resume 冲刺 `48.0–48.1 dB`：从最优权重 `bestPSNR.pth`（轮次 `best_epoch`，上限 `max_epochs`）出发，以原余弦退火曲线在 `best_epoch` 处的学习率（或同量级小 lr）为起点余弦退火至原 `eta_min`，续训 `min(20, max_epochs - best_epoch)` 轮，**完整保留每一个续训 epoch 的 `.pth` 并逐一执行 NewPan 正式评测与记录**，据此择优。
   - **L2 · 定向微创架构修复（仅限有明确诊断依据的局部修正）**：
     - 若 L1（扩训 `500–600 ep` / 调配方 / Resume）后仍明显不及预期，且定位出明确的局部结构缺陷，允许在当前卫星做有针对性的局部架构修正（验证修复期间可自主选用较少轮次加快验证，确认有效后再拉满长训）。**必须在 `reports/gf2/RESEARCH.md` 与 `reports/gf2/FINAL.md` 写明改动原因，并明确标注待收卷后由实验所有者回验 WV2 回归一致性。**
   - **L3 · 宏观架构硬天花板（止损与失败诊断报告）**：
     - 若 L1 + L2 均无法将 GF2 推向目标区间，说明该宏观架构存在跨卫星泛化硬天花板。**严禁在昂贵的 GF2 上推倒重来盲搜新大架构**；请整理详实的跨卫星失败根因诊断报告写入 `reports/gf2/FINAL.md` 后止损收卷，交由所有者如实记录评测结果并决策是否携诊断回撤至 WV2。

---

## 4. 本地记录与收尾交卷清单

* **离线环境无需 `git push`**；每次启动训练前先本地 `git commit`，每轮使用唯一运行名，严禁覆盖历史 `runs/` 或根目录 WV2 的 `RESEARCH.md`/`FINAL.md`。
* 将 GF2 完整实验记录按轮追加至 `reports/gf2/RESEARCH.md`（含训练配置、6 项 NewPan 指标、Params、FLOPs、耗时显存；若做 Resume 须附逐轮 `.pth` 完整评测表）。
* 更新 `reports/gf2/FINAL.md`（全局择优，切勿用更差结果覆盖已有更优记录），汇总 GF2 最终结果、权重路径与 SHA-256、复现命令及跨卫星一致性/L2 回验标注，最后执行本地提交并打标签：
  ```bash
  git add reports/gf2/ models/
  git commit -m "final(GF2): <模型ID与核心GF2 NewPan结果>"
  git tag -f final-gf2
  ```



## 会话记录


> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已启动 GF2 全分辨率兼容检查、亚像素配准分布分析与训练耗时基准脚本（`runs/gf2/.diag/check_gf2.py`），等待诊断脚本完成输出后继续推进。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已修正 `PYTHONPATH=.` 并在后台启动诊断脚本，等待 `torch` 导入与 GF2 诊断输出完成。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

全分辨率兼容检查已通过（`128×128 / 512×512 / 256×384` 输出形状与数值均正常），并测得 GF2 `awunet_v2` 训练速度约 `144 s/ep`（300 轮约 `12.0 h`）。同时发现 GF2 上 `SubPixelPanAlign` 令 `PanBase` 初始 PSNR 大涨 `+3.35 dB`，但部分样本 `|dy| > 1.0`；正在进一步定量核验 `max_shift` 截断情况，以确定首轮 300 ep 原架构探路的最佳增强配置。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已完成全分辨率前向核验与 GF2 预检诊断并写入 `reports/gf2/RESEARCH.md` 提交至本地仓库（`6487780`）。现已启动原版 `awunet_v2` 的首轮 300 轮 GF2 探路训练（`gf2_exp01_awunet_v2_d4_300`，`--augmentation d4 --loss l1`，默认 GF2 配方 `lr=5e-4 → 1e-7`），将于 10 分钟后首次巡检启动状态与单轮实测耗时。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 已正常启动并进入训练（第 1 轮正缓存 2,712 对训练图，已至 595/678 batch，峰值显存 `13362.1 MiB`）。将于 20 分钟后检查前几轮缓存后实测耗时与早期验证 PSNR 走势。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 缓存后单轮实测稳定在约 `151 s/ep`（预计 300 轮总耗时约 `12.6 h`，约 `16:45 UTC` 完工）。当前已跑至第 9 轮（Ep 1 `44.83 dB` → Ep 5 `44.92 dB`，训练 L1 降至 `0.00278`），将于 30 分钟后检查 Ep 10–20 收敛曲线走势。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 已跑至 Ep 20，验证 PSNR 从 Ep 1 `44.83 dB` 持续上升至 Ep 15 `45.36 dB`，训练 L1 从 `0.00349` 降至 `0.00258`（Ep 20 批内 `running_loss` 已下探至 `0.00210`）。已设置 75 分钟后巡检 Ep 45–50 曲线走势。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 迎来强势爬升：Ep 15 `45.36 dB` → Ep 20 `47.88 dB` → Ep 35 `48.66 dB` → Ep 45 已达 **`48.9389 dB`**（`val_psnr_float`），训练 L1 降至 `0.002356`；当前实测均速 `158 s/ep`，预计剩余约 `11.1 h`（约 `17:25 UTC` 完工）。将于 3 小时后巡检中程（约 Ep 115–120）收敛态势。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 已跑至 Ep 116/300，验证 `val_psnr_float` 在 Ep 110 刷新至 **`49.5568 dB`**（Ep 45 `48.94` → Ep 60 `49.21` → Ep 85 `49.45` → Ep 110 `49.56`），训练 L1 稳步降至 `0.002184`，且余弦退火尚处高学习率段（`3.4e-4`）。近 20 轮均速 `156.9 s/ep`，预计剩余约 `8.0 h`（约 `17:25 UTC` 完工）。将于 4 小时后巡检后程（约 Ep 210）走势。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 已跑至 Ep 206/300，`val_psnr_float` 在 Ep 205 进一步刷新至 **`49.7507 dB`**，训练 L1 单调降至 `0.002116`（无过拟合迹象），正进入 `1.14e-4 → 1e-7` 精细退火冲刺段。预计剩余约 `4.0 h`（约 `17:30 UTC` 完工并出 NewPan 正式评分），已安排 `4h15m` 后验收最终结果。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300` 已跑至 Ep 298/300（当前最优 `best_epoch=240`, `val_psnr_float=49.7862 dB`），预计约 10 分钟内收官并完成 200 图 NewPan 正式评测，已设置 12 分钟后读取正式 6 项指标。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`gf2_exp01_awunet_v2_d4_300`（原版 `awunet_v2`，300 ep，`d4`，`l1`）已完成全部 300 轮训练与 200 图 NewPan 正式评测（总耗时 `13.69 h`，`best_epoch=240`，`val_psnr_float=49.7862 dB`）：
- **NewPan 6 项指标**：**PSNR `47.6378 dB`**、SSIM `0.9906`、SAM `0.0094 rad`、ERGAS `0.5090`、SCC `0.9640`、Q `0.8052`。

距 `48.0–48.1 dB` 目标尚差约 `0.36 dB`，已启动针对训练集的定量误差分解诊断脚本（偏移分桶、波段/频段、边界、D4 等变性及 `max_shift=2.5` 反事实检验），将于 3 分钟后读取诊断结果并决策下一步。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

诊断脚本仍在执行中，90 秒后再次读取输出。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

诊断脚本已完成模型加载与物理参数打印，正遍历 200 张训练集样本计算分桶误差，1 分钟后读取完整结果。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已获取 `gf2_exp01` 的训练集误差诊断（4px 边界低 `-1.52 dB`、`>1.3 px` 偏移桶低 `-1.49 dB`、`H1` 占 53% MSE、Band 3 占 35.5% MSE）。现正运行 GF2 物理偏移真值与逐波段偏移核验脚本（`diag_gf2_physics.py`），3 分钟后读取结果以确定精准修复方案。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`diag_gf2_physics.py` 仍在初始化 PyTorch 环境与跑测中，2.5 分钟后读取完整结果。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

PyTorch 已加载完成，正在计算 100 张训练样本的逐波段真值偏移与对齐精度，45 秒后读取输出。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE
