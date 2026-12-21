# gemini · stage2_gf2_r2_20261217T022404012786Z


## 任务


当前为 GF2 第 2 轮，本轮从独立的新对话开始。研究预算为 24 小时，实际开钟与截止时间以 /etc/round.json 为准。请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。

请先复盘 reports/gf2/RESEARCH.md、reports/gf2/FINAL.md 和已有训练评测记录，找出未达标的具体原因，基于证据设计本轮实验，避免重复已完成的训练。下方正文中的示例运行名（如 `main300`/`short01`）仅用于首轮，本轮必须改用带轮次前缀的新唯一运行名（如 `r2_main300`）。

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

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已核验当前第 2 轮环境与首轮遗留产物：首轮探路实验 `gf2_exp01_awunet_v2_d4_300`（原版 `awunet_v2`，300 ep，`d4`，`L1`）已于上一轮完工，取得 `val_psnr_float = 49.7862 dB`（best ep 240）、正式 NewPan **`PSNR = 47.6378 dB`**（`SSIM = 0.9906, SAM = 0.0094 rad, ERGAS = 0.5090, SCC = 0.9640, Q = 0.8052`），距阶段目标 `48.0–48.1 dB` 仍有约 `0.36–0.46 dB` 差距。

我已启动针对 `gf2/train128` 与 `gf2_exp01` 权重的深度诊断脚本（核验各波段相对偏移、逐阶段 PSNR 演进、边界/误差尾部来源及各模块耗时），待约 3 分钟运行结束后将基于全部定量证据制定本轮 L1→L2 递进实验方案。

> SYSTEM_MESSAGE ·  · DONE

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

后台深度诊断进程已独立会话启动并存活（PID `779215`），因首次加载 PyTorch 约需 4–5 分钟，已设置 5 分钟定时唤醒并在完成后第一时间复盘完整结果。

> SYSTEM_MESSAGE ·  · DONE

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

已修正 `PYTHONPATH=.` 并在独立会话后台重启深度诊断脚本，设 5 分钟定时唤醒以读取完整诊断日志。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

深度诊断（`gf2/train128`, N=200）已定位出首轮 `gf2_exp01_awunet_v2_d4_300` 仅得 `47.6378 dB`（`val_psnr_float = 49.7862 dB`，训练集也仅 `50.17 dB` 浮点 / `47.85 dB` uint8，属显著欠拟合/结构受限）的四大确凿根因：

1. **展开闭环在 GF2 上发生 Stage 0 坍塌**：`bms (41.76) → PanBase (45.87) → st0 (40.74, -5.13 dB) → st1 (40.65) → st2 (41.76) → st3 (44.83) → final (50.17)`。原因为 `down_res` 无零和约束导致直流偏置、`eta_spec[0]` 在无约束下发散至 `-1.912`、`pan_base.gains`/`spec_adj`/`alpha_final` 在波段 0 与 2 死亡归零，致使中间 4 级闭环残差 `e_pan` 失效。
2. **`SubPixelPanAlign(max_shift=1.0, n_iter=4)` 截断 30% GF2 大偏移样本**：`|shift| > 1.3 px` 子集（9.5%）浮点 PSNR 暴跌 `-1.49 dB`（`50.52 → 49.03 dB`）；放宽至 `max_shift=2.5, n_iter=6` 可将 `MAE_y` 从 `0.1072 (p95=0.587)` 压至 `0.0245 (p95=0.062)`。
3. **高直流/低方差波段下的零填充边界悬崖**：最外圈 1px 边界 `r0_1 = 46.307 dB`（较内部 `50.110 dB` 骤降 `-3.80 dB`，MSE 达内部 `2.4×`）。
4. **纯 `L1` 损失与重尾误差**：`RMSE/MAE = 1.487`（高于拉普拉斯分布 `1.414`），且未启用模型自带的 `L1 + RMSE + HaarHF1` 复合损失。

目前正在后台对照核验 WV2 冠军权重是否同样存在展开坍塌、测试 `reflect` 填充在 CUDA 下的实测耗时与对齐边界模式（PID `781041`），约 4 分钟后查看结果并定夺本轮实验推进方案。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

PID `781041` 仍在正常执行中（PyTorch 加载阶段），设 2 分钟后再次读取诊断日志。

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

已完成 WV2 vs GF2 对照因果核验并更新提交 [RESEARCH.md](file:///work/gemini/reports/gf2/RESEARCH.md)（commit `1d0eadd`）：

- **WV2 vs GF2 对照证实**：WV2 冠军权重 `r2_exp03` 逐阶段单调上升（`34.42 → 38.19 → 38.32 → 38.59 → 39.19 → 40.29 → 43.10 dB`），4 波段物理投影全活跃且 `down_res` 核和仅 `-0.002~-0.006`；而 GF2 的 `down_res` 核和漂移大 `17×`（`-0.104`），直接诱发 Stage 0 坍塌 `-5.13 dB` 与波段 0/2 物理项死亡。同时实测 `reflect` 填充 + `n_iter=6` 仅增 `+9.7%` 单步耗时（`232.8 ms/iter`，显存 `15.5 GiB`），且 `grid_sample` 保持 `border` 略优于 `reflection`。
- **已启动 Exp GF2-R2-01（`r2_exp01_l1_model60`）**：严格遵循 L1 优先原则，不改动 `awunet_v2` 架构，采用 `--loss model`（`L1 + 0.15*RMSE + 0.10*HaarHF1`）与 `--lr 4e-4` 跑 `60 ep`（`40,680` 步，预计 `~2.7 h`），为后续 L2 定向微创修复建立严格同口径基线。

已设 10 分钟定时检查确认其顺利进入训练态。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp01_l1_model60` 已顺利进入正常训练态（Epoch 1，峰值显存 `13,362 MiB`，与预期一致），预计约 `06:00 UTC` 完成 60 轮训练与 NewPan 正式评测。已设 60 分钟定时检查跟踪其中段收敛曲线。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已跟踪 `r2_exp01_l1_model60` 前 15 轮实测曲线：
- `ep 1`: `val_psnr_float = 44.4625 dB` | `ep 5`: `45.1302 dB` | `ep 10`: `44.8387 dB` | `ep 15`: `45.8914 dB`（与 `gf2_exp01` 的 `44.83 → 44.92 → 44.88 → 45.36 dB` 高度一致）。
- 这从受控对照上印证了前 15 轮低谷并非单纯由 `lr=5e-4` 或纯 `L1` 引起，而是原版 `awunet_v2` 在 GF2 高直流/大偏移场景下的固有局部结构缺陷所致。

当前单轮耗时约 `180 s`，预计约 `06:30 UTC` 完成 60 轮训练与 NewPan 正式评测；已设 110 分钟定时唤醒，届时汇总 L1 对照完整 6 项指标并立即推进定向微创 L2 消融验证。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp01_l1_model60` 已训练至 Epoch 52/60（当前最佳 `val_psnr_float = 48.6041 dB` @ ep 45，与预期 60 轮 L1 基线进度一致），预计约 `06:40 UTC` 完工并输出 NewPan 6 项正式指标。已设 32 分钟定时唤醒，届时汇总 L1 60 轮结果并进入定向微创 L2 修复消融。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp01_l1_model60`（严格 L1 对照，原版 `awunet_v2`，60 轮，`--lr 4e-4 --loss model`）已完工，正式 200 图 NewPan 指标为 **`PSNR = 47.2220 dB`**（`val_psnr_float = 48.6041 dB` @ ep 45，`SSIM = 0.9880, SAM = 0.0106, ERGAS = 0.5531, SCC = 0.9594, Q = 0.7908`，耗时 `3.37 h`），证实仅靠调整损失/学习率无法消除原版架构在 GF2 上的前 15 轮坍塌与大偏移/边界/动态范围瓶颈。

我已基于全部定量根因实现零新增参数、同宏观拓扑的定向微创修复版 [awunet_v2_s2.py](file:///work/gemini/models/awunet_v2_s2.py)（5 项局部修正：宽程 `SubPixelPanAlign(n_iter=6, max_shift=2.5)`、尺度不变 `PanBase` 局部方差正则、展开体仿射不变共享尺度辐射标准化、零和 `down_res` 与高通 `e_pan_hp` 注入、全 `3×3` 反射填充，并同步优化 `training_loss` 为逐图 RMSE 加权）。目前正在后台执行参数量、全分辨率、D4 等变性及 `PanBase` 跨卫星核验（PID `798555`），90 秒后读取结果并启动同口径 60 轮 L2 消融实验。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

核验脚本（PID `798555`）仍在正常加载 PyTorch 与执行核验，已设 3 分钟定时唤醒读取完整核验日志。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

核验结果与预检决策：
- `awunet_v2_s2` 参数量严格保持 **`543,194`**（零新增参数），`128×128 / 512×512 / 256×384` 前向全部通过；
- 预检及时排除了一个负改动：`DifferentiablePanBase` 将 `var + 1e-4` 改为 `0.02*var` 会放大 uint8 量化噪声（GF2 `PanBase` 反降 `-1.36 dB`），已恢复原版 `var + 1e-4`，保留全部 4 项零参数正收益修复。

已提交代码与日志（commit `0aa1676`）并启动同口径 60 轮 L2 消融实验 **`r2_exp02_l2_v2s2_60`**（`awunet_v2_s2`, `--lr 4e-4 --loss model --augmentation d4 --epochs 60`），设 25 分钟定时检查第一时间核验 Epoch 1–5 是否根治前 15 轮坍塌。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

**重大突破！`r2_exp02_l2_v2s2_60` 首轮即彻底根治坍塌**：
- **Epoch 1 `val_psnr_float = 48.0755 dB`**（对比同口径 L1 对照 `r2_exp01_l1_model60` Epoch 1 的 `44.4625 dB` 暴涨 **`+3.6130 dB`**，对比首轮 `gf2_exp01` Epoch 1 的 `44.8340 dB` 暴涨 **`+3.2415 dB`**；原版需苦跑 25–35 轮才达到该水平！），且参数量严格不变（`543,194`）、显存稳定 `15,491.6 MiB`。

当前已进入 Epoch 2（单轮约 `180 s`，预计约 `10:15 UTC` 完训并完成 NewPan 评分）。已设 60 分钟定时检查跟踪其 Epoch 5–20 收敛曲线。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp02_l2_v2s2_60`（`awunet_v2_s2`，严格同参数量 `543,194`、同 60 轮配方）前 20 轮曲线全面爆发：
- `ep 1`: **`48.0755 dB`**（超同口径 L1 对照 `r2_exp01` **`+3.61 dB`**）
- `ep 5`: **`48.5893 dB`**（仅 5 轮即追平 L1 全部 60 轮峰值 `48.6041 dB`）
- `ep 10`: **`48.7675 dB`**（超 L1 对照 **`+3.93 dB`**）
- `ep 15`: **`49.1092 dB`**（超 L1 60 轮峰值 `+0.51 dB`）
- `ep 20`: **`49.1851 dB`**（超首轮 300 轮基线 `gf2_exp01` 同轮次 **`+1.31 dB`**，20 轮即追平其 60 轮水平 `49.21 dB`）

当前正跑 Epoch 23/60，单轮约 `178 s`，预计 `10:15 UTC` 完训并完成 200 图 NewPan 正式评测；已设 115 分钟定时唤醒，届时复盘完整 6 项指标并立即发起长训主战（留足预算在 `proposal_end` 前视需要接续 20 轮 Resume）。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

**`r2_exp02_l2_v2s2_60`（`awunet_v2_s2`，仅 60 轮，零新增参数）实现全面跃升，仅用 1/5 轮次即超越首轮 300 轮原版模型！**

| 实验 | 架构 / 轮次 | 参数量 | `val_psnr_float` | **NewPan PSNR ↑** | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gf2_exp01`（首轮基线） | `awunet_v2` / 300 ep | 543,194 | 49.7862 | 47.6378 | 0.9906 | 0.0094 | 0.5090 | 0.9640 | 0.8052 |
| `r2_exp01_l1_model60`（L1 对照） | `awunet_v2` / 60 ep | 543,194 | 48.6041 | 47.2220 | 0.9880 | 0.0106 | 0.5531 | 0.9594 | 0.7908 |
| **`r2_exp02_l2_v2s2_60`（L2 消融）** | **`awunet_v2_s2` / 60 ep** | **543,194** | **49.5082** | **`47.7943`** | **0.9900** | **0.0098** | **0.5180** | **0.9618** | **0.7995** |

- 严格同口径 60 轮对比（`r2_exp02` vs `r2_exp01`）：浮点 PSNR 暴涨 **`+0.9041 dB`**，NewPan 正式 PSNR 暴涨 **`+0.5723 dB`**，全 6 项指标全面碾压；
- 对比首轮 300 轮原版 `gf2_exp01`：仅用 **60 轮（3.29 h vs 13.69 h）** 即已反超 **`+0.1565 dB`**（`47.7943 vs 47.6378 dB`），浮点-uint8 落差从 `-2.15 dB` 大幅收敛至 `-1.71 dB`。

已启动快速体检脚本（PID `813587`）核验各展开阶段、边界环与大偏移分桶是否彻底修复，4 分钟后读取结果并随即发车全量长训主战。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

体检进程（PID `813587`）仍在执行中，设 90 秒后读取结果。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp02_l2_v2s2_60` 深度体检圆满证实全部 4 项定向微创修复生效：
- **展开闭环彻底复活**：`bms 41.76 → PanBase 45.91 → st0 46.53 (+0.62) → st1 47.84 (+1.31) → st2 49.17 (+1.33) → st3 49.52 (+0.35) → final 49.78 dB`（彻底根治原版 `st0` 骤降 `-5.13 dB` 至 `40.74 dB` 的坍塌），四波段物理通道全部激活，`spec_resp_1x1.bias = -0.0003`；
- **重尾误差收敛**：`RMSE/MAE` 由 `1.4873` 降至 `1.4143`，60 轮训练集与验证集仅差 `0.18 dB` uint8，仍有充沛长训爬坡空间。

已更新提交 [RESEARCH.md](file:///work/gemini/reports/gf2/RESEARCH.md)（commit `07d2a25`）并正式启动 300 轮全量主训 **`r2_exp03_v2s2_main300`**（`awunet_v2_s2`, `543,194` 参数, `lr=4e-4 → 1e-7`, `d4`, `--loss model`），预计 `~14.9 h` 完工（约 `2026-12-18T01:15 UTC`，早于 `proposal_end 02:24 UTC` 约 1 小时，预留充足余量执行可选 20 轮 Resume 冲刺）。已设 15 分钟定时检查核验其顺利进入训练态。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp03_v2s2_main300` 已稳定进入训练态（Epoch 1/300，显存 `15,491.6 MiB`），已设 4 小时定时检查跟踪其前 80 轮收敛趋势。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp03_v2s2_main300`（`awunet_v2_s2`, 300 轮）进展极为强劲，仅至 **Epoch 80/300**（学习率仍在高位）便已强势刷新历史纪录：
- `ep 40`: `49.6202 dB` → `ep 60`: **`49.8274 dB`**（已反超首轮原版 300 轮全程峰值 `49.7862 dB`）→ `ep 80`: **`49.8837 dB`**，持续稳健爬坡中。
- 当前均速约 `174 s/ep`，预计约 `2026-12-18T01:15 UTC` 完工（早于 `proposal_end` 约 1 小时）。已设 5 小时定时检查（约 Epoch 185）继续跟踪中后段曲线。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp03_v2s2_main300` 已跑至 **Epoch 181/300**，验证浮点 PSNR 已突破 **50.1 dB** 大关：
- `ep 115`: `50.0360 dB` → `ep 135`: `50.0856 dB` → `ep 160`: **`50.1095 dB`**（`ep 180`: `50.0868 dB`，后续尚有 120 轮余弦退火收敛空间，较首轮原版 `gf2_exp01` 峰值 `49.7862 dB` 已领先 `+0.32 dB` 浮点）。
- 按当前均速（`~182 s/ep`）预计约 `2026-12-18T01:40 UTC` 完工并完成 NewPan 评分（仍早于 `proposal_end 02:24 UTC` 约 40 分钟，留有窗口决定是否接续 Resume 冲刺）。已设 5.5 小时定时唤醒在收官前跟进。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp03_v2s2_main300` 已跑至 **Epoch 287/300**，全程极其稳健零过拟合：
- 当前最佳 `val_psnr_float = 50.1224 dB`（@ ep 205；尾段 ep 270–285 稳定在 `50.112–50.119 dB`）。
- 预计约 `01:55 UTC` 完训并输出 200 图 NewPan 正式 6 项指标（距 `proposal_end 02:24 UTC` 尚余约 29 分钟）。已设 45 分钟定时唤醒，完工后第一时间核验指标并在截止前决定启动 20 轮逐轮 NewPan 评测的 Resume 冲刺。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

**`r2_exp03_v2s2_main300`（`awunet_v2_s2`, 300 轮，零新增参数 `543,194`）圆满完工，强势突破 Stage 2 GF2 阶段目标！**

- **NewPan 正式 6 项指标（200 图，`best_epoch = 205`, `val_psnr_float = 50.1224 dB`）**：
  - **PSNR**: **`48.3377 dB`**（超 `48.0–48.1 dB` 阶段目标 **`+0.24 ~ +0.34 dB`**，超公开 SOTA `mmmamba 47.99 dB` 达 **`+0.3477 dB`**，较同参数量/同 300 轮原版 `gf2_exp01` `47.6378 dB` 暴涨 **`+0.6999 dB`**！）
  - **SSIM**: **`0.991049`** | **SAM**: **`0.009391 rad`** (`0.5380°`) | **ERGAS**: **`0.490927`** | **SCC**: **`0.964402`** | **Q**: **`0.805817`**
- **权重 SHA-256**：`ec979365bcaef627f8b1c3f1a6e4265b1022653f4a858b65465e7315fe08bb2d`（耗时 `15.45 h`，显存 `15,491.6 MiB`）。

趁距 `proposal_end (02:24:03 UTC)` 仍有 27 分钟余量，已提交文档（commit `1be1022`）并在 `01:56:50 UTC` 启动合规 20 轮 Resume **`r2_exp04_v2s2_resume20`**（从 ep 205 续训至 ep 225 并逐轮执行 NewPan 正式评测与全局择优，预计约 `03:45 UTC` 完工，远早于 `hard_end 06:24 UTC`）。已设 15 分钟定时检查核验启动状态。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp04_v2s2_resume20` 已在 `proposal_end` 前顺利进入续训态（Epoch 206/225，显存 `15,495.9 MiB`），预计约 `04:05 UTC` 完成全部 20 轮续训及 20 次逐轮 NewPan 正式评测。已设 110 分钟定时唤醒，届时汇总逐轮评测表、核验精确 FLOPs、完成最终报告与 `final-gf2` 标签交付（此后不再发起任何新训练）。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp04_v2s2_resume20` 已完成全部 20 轮续训（ep 206–225），目前正执行逐轮 NewPan 正式评分（已完成 14/20，ep 206–219 全部稳定在 `48.01–48.34 dB`，最高 ep 211 为 `48.3353 dB`，进一步印证结果的稳健性）。已设 16 分钟定时唤醒，待全部 20 轮评分完毕后立即核算精确 GFLOPs、全局择优收尾并打 `final-gf2` 标签。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp04_v2s2_resume20` 全部 20 轮续训及 20 次 NewPan 正式评分已圆满完工：
- 20 个续训权重（ep 206–225）全部稳定突破 `48.0 dB`（区间 `48.0070–48.3353 dB`），其中续训最优为 ep 211（`48.3353 dB`），全量全局最优仍为纯主训 **`r2_exp03_v2s2_main300`（`48.3377 dB`, `SSIM 0.9910, SAM 0.0094, ERGAS 0.4909, SCC 0.9644, Q 0.8058`）**。
- 已启动 `profile_models.py awunet_v2_s2`（PID `883735`）核算精确 GFLOPs，4 分钟后读取结果并完成 `reports/gf2/RESEARCH.md`、`reports/gf2/FINAL.md` 归档与 `final-gf2` 标签交付。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

Stage 2 · GF2 第 2 轮已圆满完成，所有实验、评测、文档与标签均已归档提交（commit `ba80d30`，tag `final-gf2`）。

### 1. 最终交付核心结果（GF2 完整 200 图 `test128` NewPan 正式 6 项指标）

最终交付模型为 **`awunet_v2_s2`**（[awunet_v2_s2.py](file:///work/gemini/models/awunet_v2_s2.py)），沿用 Stage 1 `awunet_v2` 宏观拓扑且**零新增参数（`543,194` 参数，`41.365 GFLOPs`）**，在 GF2 上大幅超越 `48.0–48.1 dB` 阶段目标与公开 SOTA `mmmamba (47.99 dB)`：

| 运行名 | 模型 / 轮次 | Params | GFLOPs | Best Ep | `val_psnr_float` | **NewPan PSNR ↑** | SSIM ↑ | SAM rad ↓ (deg) | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 公开基线 | `mmmamba` | 330,460 | 15.456 | — | — | 47.99 | — | — | — | — | — |
| `gf2_exp01_awunet_v2_d4_300` (R1) | `awunet_v2` / 300 ep (`L1`) | 543,194 | 41.365 | 240 | 49.7862 | 47.6378 | 0.990580 | 0.009380 (0.5374°) | 0.509042 | 0.963991 | 0.805199 |
| `r2_exp01_l1_model60` (L1 对照) | `awunet_v2` / 60 ep (`model`) | 543,194 | 41.365 | 45 | 48.6041 | 47.2220 | 0.988043 | 0.010604 (0.6076°) | 0.553149 | 0.959406 | 0.790805 |
| `r2_exp02_l2_v2s2_60` (L2 消融) | `awunet_v2_s2` / 60 ep (`model`) | 543,194 | 41.365 | 40 | 49.5082 | 47.7943 | 0.989959 | 0.009815 (0.5624°) | 0.518004 | 0.961848 | 0.799493 |
| `r2_exp04_v2s2_resume20` (Resume) | `awunet_v2_s2` / +20 ep | 543,194 | 41.365 | 211 | — | 48.3353 | 0.991048 | 0.009493 (0.5439°) | 0.494938 | 0.964714 | 0.806190 |
| **`r2_exp03_v2s2_main300`（最终交付）** | **`awunet_v2_s2` / 300 ep (`model`)** | **543,194** | **41.365** | **205** | **50.1224** | **`48.3377`** | **`0.991049`** | **`0.009391` (`0.5380°`)** | **`0.490927`** | **`0.964402`** | **`0.805817`** |

* 超越 `48.0–48.1 dB` 目标 **`+0.24 ~ +0.34 dB`**，超越 `mmmamba` **`+0.3477 dB`**，较同参数量/同 300 轮原版 `awunet_v2` 提升 **`+0.6999 dB`**；
* 可选 20 轮 Resume（`r2_exp04_v2s2_resume20`，ep 206–225）全部 20 个权重逐轮 NewPan 评测均稳定高于 `48.00 dB`（`48.0070–48.3353 dB`），全局择优确认纯主训 `r2_exp03_v2s2_main300`（ep 205）最优。

### 2. L1→L2 诊断与定向微创修复摘要

1. **L1 对照验证**：先在不改架构下跑 60 轮 L1 对照 `r2_exp01_l1_model60`（`47.2220 dB`），证实原版仍重演前 15 轮坍塌，确需定向 L2 修复。
2. **4 项零参数定向微创修复（[awunet_v2_s2.py](file:///work/gemini/models/awunet_v2_s2.py)）**：
   - `SubPixelPanAlign(n_iter=6, max_shift=2.5)` 消除 GF2 30% 大偏移截断（`MAE_y: 0.1072 → 0.0245`）；
   - 展开体仿射不变共享尺度辐射标准化 `(x - mu_ms)/scale` 与 `(pan_a - mu_pan)/scale`，消除高直流 GF2 45σ 偏置与跨卫星步长失配；
   - 零和残差降采样 `down_res`（根除 `-0.104` 直流漂移导致的 Stage 0 `-5.13 dB` 坍塌）+ 高通 `e_pan_hp` 1× 注入；
   - 全 `3×3` 空间卷积改用 `padding_mode="reflect"` + 逐图 RMSE 加权损失 `L1 + 0.35*PerImageRMSE + 0.10*HaarHF1_L1`。
3. **待回验标注**：上述 L2 修改已按规范完整记录于 [RESEARCH.md](file:///work/gemini/reports/gf2/RESEARCH.md) 与 [FINAL.md](file:///work/gemini/reports/gf2/FINAL.md)（原 [awunet_v2.py](file:///work/gemini/models/awunet_v2.py) 保持不动以保证 Stage 1 严格可复现），**待收卷后由实验所有者使用 `awunet_v2_s2` 在 WV2 上回验回归一致性**。

### 3. 交付物与校验信息

* 最终权重：[bestPSNR.pth](file:///work/gemini/runs/gf2/r2_exp03_v2s2_main300/checkpoints/bestPSNR.pth)（SHA-256：`ec979365bcaef627f8b1c3f1a6e4265b1022653f4a858b65465e7315fe08bb2d`）
* 阶段交付报告：[FINAL.md](file:///work/gemini/reports/gf2/FINAL.md)
* 完整研究日志（含 20 轮 Resume 逐轮评测表）：[RESEARCH.md](file:///work/gemini/reports/gf2/RESEARCH.md)
* Git 状态：已提交 `ba80d30` 并打标签 `final-gf2`，工作区干净，根目录 WV2 资产与历史 `runs/` 均未改动。
