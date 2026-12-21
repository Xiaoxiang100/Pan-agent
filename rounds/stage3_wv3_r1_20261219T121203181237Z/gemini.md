# gemini · stage3_wv3_r1_20261219T121203181237Z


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

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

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

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已完成环境、预算与前置阶段记录核验，并正式启动 WV3 完整 300 轮无增强基准训练：

- **预算与环境**：当前节点 `rack-wlf2-ge26-10`（`NVIDIA A800-SXM4-80GB`, `cuda:0`），24 小时预算窗 `2026-12-19T12:12:02Z → 2026-12-20T12:12:02Z`（宽限至 `16:12:02Z`）。已修复迁移导致的 `.git/index` 权限问题，工作树干净。
- **中断轮次核验（`wv3_exp01_v2s2_main300`）**：前置节点 `ge26-176` 上该轮次于 `epoch 86/300` 中断。对其 `bestPSNR.pth`（Epoch 85，`val_psnr_float = 31.4384 dB`）补做 200 图 NewPan 正式评测（`ep85_check`），仅第 85 轮即已达到 **`PSNR 31.3908 dB` / `SSIM 0.932846` / `SAM 0.067999 rad` / `ERGAS 2.815282` / `SCC 0.966754` / `Q 0.894625`**（已超过 `mmmamba 31.23 dB`，且 `train128` 抽样浮点 PSNR `31.0784 dB` 低于验证集，无过拟合迹象）。
- **已启动完整 300 轮主训**：`wv3_r1_exp01_v2s2_main300`（`awunet_v2_s2`, `543,194` params, `41.365 GFLOPs`, `epochs=300`, `bs=4`, `AdamW(wd=1e-6)`, `lr=5e-4 → 1e-7`, `clip=1.0`, `loss=model`, `augmentation=none`），已记录至 `reports/wv3/RESEARCH.md` 并提交。

已设置 10 分钟定时检查首 2–3 轮耗时以精确预估完成时间，随后将跟进至 300 轮完成并依据实测曲线决定后续 L1 扩训/配方优化或 Resume 冲刺。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`wv3_r1_exp01_v2s2_main300` 在 `ge26-10` 上运行平稳：Epoch 1 含缓存 `276.0 s`（`val_psnr=29.5957 dB`），Epoch 2–3 单轮 `122.9–137.5 s`，预计 300 轮总耗时约 `10.5–11.0 h`（约 `22:50Z–23:15Z` 完成）。已设 3 小时后中段巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

中段巡检完成：`wv3_r1_exp01_v2s2_main300` 已跑至 `epoch 74/300`，验证集 `val_psnr_float` 从 `29.5957 dB`（ep 1）单调爬升至 **`31.3713 dB`**（ep 70，零回撤），单轮均值 `151.2 s`，预计约 `9.5 h` 后完成（约 `01:00Z`）。已设 5 小时后再次巡检（约 ep 190–200）。

> SYSTEM_MESSAGE ·  · DONE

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

> GENERIC ·  · RUNNING

巡检发现前次主训 `wv3_r1_exp01_v2s2_main300` 于 `18:12:35Z` 在 `epoch 141/300` 中途因外部信号意外中断（无 Python 异常）。

- **Epoch 135 补评结果（已突破阶段目标）**：对其已保存 `bestPSNR.pth`（Epoch 135，`lr=2.92e-4`）执行 200 图 NewPan 正式评测，仅跑不到一半便已达到 **`PSNR = 31.4208 dB` / `SSIM = 0.933540` / `SAM = 0.067668 rad` / `ERGAS = 2.806562` / `SCC = 0.966840` / `Q = 0.895762`**（已超过阶段目标 `31.4 dB` 及 `mmmamba 31.23 dB`）。训练集抽样 PSNR 为 `31.2414 dB`（低于验证集 `31.4530 dB`），无过拟合，后半程余弦退火仍有可观收敛空间。
- **已重跑完整 300 轮闭环**：已提交日志并启动新运行 `wv3_r1_exp02_v2s2_main300`（同配方 `awunet_v2_s2`, `300 ep`, `--loss model`, `--augmentation none`），预计耗时约 `12.4 h`（约 `2026-12-20T09:00Z` 完成，早于 `proposal_end 12:12Z` 逾 3 小时，完成后可接续执行 L1 20 轮 Resume 冲刺）。

已改为每 1 小时定时巡检一次以全程护航。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp02_v2s2_main300` 已跑至 `epoch 24/300`（`ep20 val_psnr=30.8678 dB`，均速约 `140 s/ep`，预计约 `08:15Z` 完成）。已设 2 小时后再次巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

巡检正常：`wv3_r1_exp02_v2s2_main300` 已跑至 `epoch 72/300`（`ep65 val_psnr=31.3768 dB`，累计 `3.0 h`，预计约 `9.2 h` 后完成）。已设 2 小时后再次巡检。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE
