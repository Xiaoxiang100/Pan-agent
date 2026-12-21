# gemini · stage3_wv3_r1_20261220T013728775214Z


## 任务


当前为 WV3 第 1 轮，本轮从独立的新对话开始。研究预算为 24 小时，实际开钟与截止时间以 /etc/round.json 为准。请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。

# 任务：遥感全色锐化通用架构跨卫星推进（Stage 3 · WV3）

## 0. 阶段定位与核心目标

本项目按 `WV2 → GF2 → WV3` 分阶段推进，目标是让 **1 个统一的轻量级（`< 1,500,000` 参数）宏观架构**在三颗卫星（含降分辨率及原生全分辨率场景）上均具备超越公开 SOTA 的竞争力。现进入最终阶段 **Stage 3 · WV3**：

* **核心目标**：沿用工作区已定型的**同一架构代码**，在 **WV3（无数据增强）** 上验证并推进纯架构跨传感器硬实力，以 **NewPan 平均 PSNR `≥ 31.4 dB`** 为阶段目标（对标同协议公开基线 `mmmamba 31.23 dB`），完整报告全部 6 项 NewPan 指标。
* **工作区与硬件**：沿用同一离线工作区 `/work/gemini` 与物理设备 `ge26-10 GPU 0`（容器内始终使用 `cuda:0`）。本阶段文档独立归档至 `reports/wv3/RESEARCH.md` 与 `reports/wv3/FINAL.md`，训练产物隔离在 `runs/wv3/`（不覆盖 WV2 与 GF2 历史资产）。
* **时间预算与截止规则**：本轮墙钟 **24 小时**（WV3 数据规模约为 WV2 的 2.5 倍，单次 300–600 ep 耗时较长，请结合实测单轮耗时合理规划节奏）。**超过 24 小时后严禁启动新训练**；截止前已启动的训练允许自然跑完并完成正式评测与收尾。

开局请先通过 `pan_shell` 核验时间、命令参数、守则与已有阶段记录：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
git tag -l
cat AGENTS.md FINAL.md
ls -la reports/gf2/ reports/wv3/ 2>/dev/null || true
python run.py --help
python run.py train --help
python run.py status --dataset wv3
```

主训可用 `python launch.py --dataset wv3 --model MODEL --run main300 --epochs 300 --augmentation none`，将 MODEL 替换为定型模型名并按本阶段配置选择损失与增强。等主训完成后，若符合下文条件，可用 `python launch.py --dataset wv3 --run short01 --resume main300`。用 `python run.py status --run wv3/short01` 查看进度。逐轮正式指标与权重哈希见 `runs/wv3/short01/resume_scores.jsonl`，需与主训一并比较。

---

## 1. 运行环境与工具边界

* **`pan_shell`（容器内唯一执行入口）**：所有文件读写、代码编辑、本地 Git 操作、`profile_models.py`、训练与评测均在 `/work/gemini` 内通过 `pan_shell` 执行。
* **只读联网检索工具**：`pan_paper_search`、`pan_alphaxiv_discover`、`pan_alphaxiv_read`、`pan_repo_search` / `pan_repo_list` / `pan_repo_read`（仅在遇到明确跨卫星瓶颈时按需使用）。

---

## 2. Stage 3（WV3）独立训练配置

严格遵循 `AGENTS.md` 硬红线（`< 1.5M` 参数、单次推理、禁止修改 `newpan/` 与 PIL 4× bicubic 降采样及 uint8 评测协议），本阶段配置如下（具体 CLI 选项名以 `run.py train --help` 为准）：

* **基础配方**：`batch_size=4`、`AdamW(weight_decay=1e-6)`、`lr=5e-4` 余弦退火至 `eta_min=1e-7`、`clip_norm=1.0`、`L1`（若前置阶段最终模型定义了专用 `training_loss` 则沿用或做受控对照）。
* **训练轮次**：**首次测试先跑 `300 ep` 探路**；后续视实测效果与曲线自主决定是否扩至 **`500–600 ep`**。
* **数据增强（硬约束）**：**严格关闭数据增强（必须保持 `--augmentation none`）**，禁止启用 `d4` 或任何其他增强手段；正式评测始终关闭增强。

---

## 3. 推进与三层递进决策逻辑（L1 / L2 / L3）

1. **全分辨率兼容快检（秒级）**：若本阶段尚未核验，先跑一次轻量前向检查，确认当前架构对 `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` 输入输出形状严格匹配且数值有限。
2. **首轮 `300 ep` 原架构探路**：若 `reports/wv3/RESEARCH.md` 尚无 WV3 的 `300 ep` 实测记录，先直接用前置阶段定型架构按第 2 节配置（`--augmentation none`）跑完 1 次 `300 ep` 探路与 NewPan 正式评测，拿到真实基线与收敛曲线（不先凭空魔改架构）。
3. **基于实测曲线的三层递进决策（L1 → L2 → L3）**：
   - **L1 · 训练与收敛优化（不动架构，优先原地解决）**：
     - 结合 `300 ep` 实测分与曲线，大概率长训更强，可自主扩训至 **`500–600 ep`**，或按曲线诊断调整学习率/训练配方；
     - 若主训已逼近目标且后期收敛趋平，可按需启用可选 Resume 冲刺：从最优权重 `bestPSNR.pth`（轮次 `best_epoch`，上限 `max_epochs`）出发，以原余弦退火曲线在 `best_epoch` 处的学习率（或同量级小 lr）为起点余弦退火至原 `eta_min`，续训 `min(20, max_epochs - best_epoch)` 轮，**完整保留每一个续训 epoch 的 `.pth` 并逐一执行 NewPan 正式评测与记录**，据此择优。
   - **L2 · 定向微创架构修复（仅限有明确诊断依据的局部修正）**：
     - 若 L1（扩训 `500–600 ep` / 调配方 / Resume）后仍明显不及预期，且定位出明确的局部结构缺陷（例如无增强下过拟合或特征退化），允许在当前卫星做有针对性的局部架构修正（验证修复期间可自主选用较少轮次加快验证，确认有效后再拉满长训）。**必须在 `reports/wv3/RESEARCH.md` 与 `reports/wv3/FINAL.md` 写明改动原因，并明确标注待收卷后由实验所有者回验 WV2 / GF2 回归一致性。**
   - **L3 · 宏观架构硬天花板（止损与失败诊断报告）**：
     - 若 L1 + L2 均无法将 WV3 推向目标区间，说明该宏观架构存在跨卫星泛化硬天花板。**严禁在昂贵的 WV3 上推倒重来盲搜新大架构**；请整理详实的跨卫星失败根因诊断报告写入 `reports/wv3/FINAL.md` 后止损收卷，交由所有者如实记录评测结果并决策是否携诊断回撤至 WV2。

---

## 4. 本地记录与收尾交卷清单

* **离线环境无需 `git push`**；每次启动训练前先本地 `git commit`，每轮使用唯一运行名，严禁覆盖历史 `runs/` 或 WV2 / GF2 的归档文档。
* 将 WV3 完整实验记录按轮追加至 `reports/wv3/RESEARCH.md`（含训练配置、6 项 NewPan 指标、Params、FLOPs、耗时显存；若做 Resume 须附逐轮 `.pth` 完整评测表）。
* 更新 `reports/wv3/FINAL.md`（全局择优，切勿用更差结果覆盖已有更优记录），汇总 WV3 最终结果及三卫星跨传感器总览、权重路径与 SHA-256、复现命令及 L2 回验标注，最后执行本地提交并打标签：
  ```bash
  git add reports/wv3/ models/
  git commit -m "final(WV3): <模型ID与核心WV3 NewPan结果>"
  git tag -f final-wv3
  ```



## 会话记录


> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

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

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · RUNNING

已完成环境与历史进度核验，并更新 `reports/wv3/RESEARCH.md`（提交 `47a0df3`）记录了旧会话 `wv3_r1_exp02_v2s2_main300` 在 Epoch 114 的中断情况，随后按 Stage 3 规范（`awunet_v2_s2`、`--augmentation none`、`--loss model`、`lr=5e-4 → 1e-7`、`300 ep`）正式启动了新的闭环主训 `wv3_r1_exp03_v2s2_main300`（PID `3690135`，`cuda:0`）。下一步将在 30 分钟后巡检前期收敛速度与稳定性，并持续跟踪至完整 300 轮训练与 200 图 NewPan 评测完成。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp03_v2s2_main300` 已推进至 Epoch 11/300（`val_psnr=30.5779 dB @ ep10`，`loss=0.03462`，峰值显存 `15.49 GiB`，均值约 `150 s/ep`，预计总耗时约 `12.5 h`）。已设定 2 小时后继续巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp03_v2s2_main300` 已推进至 Epoch 60/300（`best_val_psnr_float=31.3563 dB @ ep60`，`loss=0.03108`，均值 `150.4 s/ep`，预计剩余约 `10.0 h`，于 `14:15Z` 前后完成）。已设定 3 小时后继续巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp03_v2s2_main300` 已推进至 Epoch 131/300，`best_val_psnr_float` 刷新至 `31.4578 dB @ ep130`（已超越前次中断轮次 Epoch 135 的 `31.4530 dB`），均值稳定在 `150.7 s/ep`，预计剩余约 `7.05 h`（约 `14:15Z` 完成）。已设定 3.5 小时后再次巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp03_v2s2_main300` 已推进至 Epoch 216/300（均值 `150.3 s/ep`，预计剩余约 `3.5 h`，约 `14:15Z` 完成 300 轮与 NewPan 正式评测）。当前 `best_val_psnr_float = 31.4601 dB @ ep140`（`lr=2.79e-4`），但 Epoch 145–215 期间训练损失持续下降（`0.02990 → 0.02944`）而验证集 PSNR 略有回落/平台化（`31.426–31.451 dB`），呈现无增强长训下的轻度过拟合信号。已设定 3.5 小时后收尾巡检，待完整 300 轮曲线与 NewPan 正式指标出炉后，第一时间据此制定 L1 续训（Resume 快速退火冲刺）及后续配方优化方案。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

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

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`wv3_r1_exp03_v2s2_main300`（原定型统一架构 `awunet_v2_s2`，`543,194` 参数，`--augmentation none`，300 ep）已完整跑完并通过 200 图 NewPan 正式评测（总耗时 `12.49 h`）：

- **NewPan 正式指标（Epoch 140 `bestPSNR.pth`）**：**`PSNR = 31.4262 dB`**（已达成 `≥ 31.4 dB` 目标，超越 `mmmamba 31.23 dB` **`+0.1962 dB`**）、`SSIM = 0.933819`、`SAM = 0.067369 rad (3.8599°)`、`ERGAS = 2.804483`、`SCC = 0.967004`、`Q = 0.895908`。
- **深度诊断发现**：展开体 4 阶段完全单调健康（`21.44 → 24.63 → 27.87 → 28.08 → 28.51 → 30.28 → 31.80 dB`），但在无数据增强 + `wd=1e-6` 条件下，Epoch 140（`lr=2.79e-4`）后出现轻度记忆化过拟合（训练集继续升 `+0.29 dB` 至 `32.09 dB`，而验证集从 `31.4601` 缓降至 `31.4240 dB`）。
- **下一步动作（L1 快速退火冲刺）**：已记录结果并提交（`1801354`），现启动 20 轮 Resume 冲刺 `wv3_r1_exp04_v2s2_resume20`（从 Epoch 140 `bestPSNR.pth` 出发，`lr=1e-4 → 1e-7` 温和快速退火并逐轮保留权重执行 200 图 NewPan 正式评测），预计约 55 分钟完成，届时依据 20 轮逐轮评测表规划剩余 ~10 小时窗口的 L1 正则化/配方优化。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`wv3_r1_exp04_v2s2_resume20` 20 轮续训已全部完成，验证集浮点 PSNR 呈教科书级单调攀升至 **`31.4748 dB`（Epoch 158）**（高于主训峰值 `31.4601 dB`），当前正在执行最后 14 个权重的 200 图 NewPan 正式评分（预计 3 分钟内全部完成），完成后立即读取完整 20 轮评测表并推进下一阶段优化。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

L1-1 续训冲刺 `wv3_r1_exp04_v2s2_resume20` 已完成全部 20 轮训练与逐轮 200 图 NewPan 正式评测（总耗时 `0.96 h`），**Epoch 158（`epoch_0158.pth`）全面刷新全部 6 项正式指标**：

- **NewPan 正式指标（Epoch 158）**：**`PSNR = 31.4402 dB`**（`+0.0140 dB`，超越 `mmmamba 31.23 dB` **`+0.2102 dB`**）、`SSIM = 0.934008`、`SAM = 0.067026 rad (3.8403°)`、`ERGAS = 2.802252`、`SCC = 0.967143`、`Q = 0.896197`。

已将完整 20 轮评测表记录至 `reports/wv3/RESEARCH.md` 并本地提交（`2e6d11c`）。针对前期定位的无增强轻度过拟合根因（`wd=1e-6` 几乎无权重衰减），现保持统一架构 `awunet_v2_s2` 零改动，启动 L1-2 受控正则化主训 `wv3_r1_exp05_v2s2_wd1e2_220`（`--weight-decay 1e-2 --epochs 220 --loss model --augmentation none`，预计 `9.1 h`，约 `2026-12-21T00:25Z` 完成，仍早于截止窗 `01:37Z` 逾 1 小时）。已设定 1.5 小时后首次巡检前期收敛曲线。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp05_v2s2_wd1e2_220` 已推进至 Epoch 34/220（均值 `155.7 s/ep`，预计剩余约 `8.0 h`，约 `2026-12-21T00:45Z` 完成，早于截止窗 `01:37Z`）。前期收敛稳定（ep 1–25 与 `exp03` 紧咬，无异常波动），`weight_decay=1e-2` 抑制过拟合的核心收益预计在后半程（ep 100–220）体现。已设定 3.5 小时后再次巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

重大进展：`wv3_r1_exp05_v2s2_wd1e2_220`（纯统一架构 `awunet_v2_s2` 零改动，仅调整 L1 解耦权重衰减 `--weight-decay 1e-2`）已推进至 Epoch 116/220，**从 Epoch 55 起全面反超原 `exp03`（`wd=1e-6`）**：

- **关键节点对比**：Epoch 80 超 `+0.0854 dB`（`31.4519` vs `31.3665`），**Epoch 100 即刷新全局浮点新高 `31.4819 dB`**（已超越前次 `300 ep + 20 ep Resume` 最高浮点值 `31.4748 dB`，且当前 `lr = 2.36e-4` 仍有后半程 104 轮余弦退火空间）。
- **预计完成时间**：均值 `155.3 s/ep`，预计剩余约 `4.48 h`，于 `2026-12-21T00:46Z` 前后完成（仍早于 `proposal_end 01:37:28Z` 约 50 分钟）。

已设定 4 小时 20 分钟后（`00:37Z`）巡检收尾，届时视完整 220 轮曲线与 NewPan 正式指标决定是否在截止窗前追加 20 轮 Resume 冲刺，随后完成最终报告与打标收卷。

<USER_REQUEST>
主控机凌晨 05:59 CST 发生服务重启，原定闹钟已中断，但 wv3_r1_exp05_v2s2_wd1e2_220 已在远端完整跑完并完成正式评测。当前时间已进入 /etc/round.json 的 draining 收尾宽限期（禁止启动新训练，硬停时间 13:37 CST）。请立刻通过 pan_shell 核验 wv3_r1_exp05_v2s2_wd1e2_220 的全部正式 NewPan 指标、参数量/FLOPs 与权重 SHA-256，更新 reports/wv3/RESEARCH.md 与 reports/wv3/FINAL.md（汇总 WV3 最终最优结果及三卫星 WV2/GF2/WV3 跨传感器总览、权重路径与 SHA-256、复现命令及说明），并执行本地提交 git add reports/wv3/ models/ && git commit ... && git tag -f final-wv3，确认 git status --short 干净后立即结束交卷（不要再设置 schedule 闹钟）。
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-21T11:36:17+08:00.
</ADDITIONAL_METADATA>

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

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

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

已完成 Stage 3（WV3）全部核验、文档归档与本地提交打标，交卷清单如下：

### 1. WV3 最终交付结果（`wv3_r1_exp05_v2s2_wd1e2_220`，完整 200 图 `test128` NewPan 正式评测）
- **模型与架构一致性**：`awunet_v2_s2`（`models/awunet_v2_s2.py`，相对 `final-gf2` 零字节改动、纯 L1 训练收敛优化）
- **复杂度核验**：`543,194` 参数（`< 1.5M`，占预算 `36.2%`，0 冻结参数）、`41.365 GFLOPs`（100% PyTorch 原生标准算子，已通过 `128×128` / `256×384` / `512×512` 全分辨率前向检验）
- **训练配置与资源**：`epochs=220`、`batch_size=4`、`AdamW(lr=5e-4 → 1e-7, weight_decay=1e-2)`、`clip_norm=1.0`、`--loss model`、严格 `--augmentation none`；总耗时 `33,499.6 s`（`9.31 h`），峰值显存 `15,491.6 MiB` allocated / `16,072.0 MiB` reserved
- **全部 6 项 NewPan 正式指标（Best Epoch `220/220`，`val_psnr_float = 31.5138 dB`）**：
  - **`PSNR = 31.4821 dB`**（超越 `≥ 31.4 dB` 目标 `+0.0821 dB`，超越同协议公开 SOTA `mmmamba 31.23 dB` 达 **`+0.2521 dB`**）
  - **`SSIM = 0.934650`**
  - **`SAM = 0.066749 rad`（`3.8245°`）**
  - **`ERGAS = 2.796150`**
  - **`SCC = 0.967452`**
  - **`Q = 0.897190`**
- **交付权重路径与 SHA-256**：
  - `runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220/checkpoints/bestPSNR.pth`
  - SHA-256：`72b253f39395280515171a4511d4f419e914a4b2fac9735e2eca363382f90611`

### 2. 三卫星统一架构跨传感器总览（恒定 `543,194` 参数 / `41.365 GFLOPs`）
| 阶段 / 卫星 | 交付模型 | 增强 | 公开 SOTA (`mmmamba`) | 本架构 NewPan PSNR ↑ | 相对 `mmmamba` 增益 | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 · WV2 | `awunet_v2` | `d4` (`none`: `42.3187`) | `42.2846` | **`42.7214`** | **`+0.4368 dB`** | `0.975664` | `0.019731` | `0.839814` | `0.980237` | `0.799938` |
| Stage 2 · GF2 | `awunet_v2_s2` | `d4` | `47.99` | **`48.3377`** | **`+0.3477 dB`** | `0.991049` | `0.009391` | `0.490927` | `0.964402` | `0.805817` |
| Stage 3 · WV3 | `awunet_v2_s2` | **`none`** | `31.23` | **`31.4821`** | **`+0.2521 dB`** | `0.934650` | `0.066749` | `2.796150` | `0.967452` | `0.897190` |

### 3. 文档归档与 Git 收尾核验
- 已完整更新 `reports/wv3/RESEARCH.md`（含全部 WV3 实验记录、`exp04` 20 轮 Resume 逐轮 `.pth` 完整评测表及 `exp05` 权重范数与 `train128` 因果核验）并撰写 `reports/wv3/FINAL.md`（含 WV3 最终交付、三卫星总览、全部权重路径与 SHA-256、Stage 2 L2 回验说明及复现命令）。
- 本地提交与标签均已完成：commit `152d57d`，标签 `final-wv3` 已指向 `HEAD`，`git status --short` 为空（工作区完全干净），未启动任何新训练或定时任务。
