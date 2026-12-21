# gemini · stage1_wv2_r2_20261215T070427253812Z


## 任务


# 任务：遥感全色锐化通用网络架构自主研究（Stage 1 · WV2 `Round 2` 续跑）

## 0. 本轮背景与续跑定位

这是 Stage 1（WV2 架构发现）的 **`Round 2` 独立续跑**。工作区保留了上一轮完整的代码提交历史、`final` 标签对应的最优模型、`FINAL.md` 与 `RESEARCH.md`，本轮以全新空白会话启动，请你以客观视角重新诊断并继续突破。

* **整体目标**：设计出 **1 个统一的轻量级（`< 1,500,000` 参数）四波段全色锐化宏观架构**，服务于后续 `WV2 → GF2 → WV3` 推进及原生全分辨率整图推理（与 `models/pan_mamba.py` 一致，支持动态整倍高宽，不写死 `128×128`）。
* **本阶段目标**：在 WV2 `test128` 完整 80 图上继续冲优，以 **NewPan 平均 PSNR ≥ 42.6 dB** 为阶段目标并尽可能突破，最终只交付 **1 个跨轮全局最强单一架构**。
* **工作区与硬件**：隔离离线工作区位于 `/work/gemini`，分配物理设备为 `ge26-176 GPU 0`（容器内始终使用 `cuda:0`）。
* **时间预算与截止规则**：本轮墙钟 **11 小时**（WV2 单卡 300 ep 通常约 2–3 小时，约够 4–5 次完整训练）。**超过 11 小时后严禁提出新实验或启动新训练**；截止前已启动的最后一轮训练允许自然跑完并完成正式评测与收尾。

开局请先通过 `pan_shell` 核验时间、守则与上一轮归档资产（**不要一次性把 `references/` 全部源码读入上下文**）：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
git tag -l
cat AGENTS.md BASELINES.md FINAL.md RESEARCH.md
python run.py status
```

---

## 1. 运行环境与工具边界

工作区位于离线隔离 GPU 容器，所有操作与公开资料查阅严格按以下分工执行：
* **`pan_shell`（容器内唯一执行入口）**：所有文件读写、代码编辑、本地 Git 操作、`profile_models.py`、后台训练与监控，**必须且仅能通过 `pan_shell` 在 `/work/gemini` 内执行**。
* **只读联网检索工具**：`pan_paper_search`、`pan_alphaxiv_discover`、`pan_alphaxiv_read`、`pan_repo_search` / `pan_repo_list` / `pan_repo_read`（用于基于明确瓶颈的定向检索；引用外部思想须在 `RESEARCH.md` 写明出处、commit SHA 与许可）。

---

## 2. 本轮独立诊断与探索要求

1. **独立复盘与自主决策**：
   - 通读 `FINAL.md`、`RESEARCH.md` 与 `final` 标签对应的上一轮最优模型源码，**独立诊断上一轮的真实性能瓶颈与已验证的负结果**（避免重复已经证伪的路线）。
   - 基于诊断自主判断本轮是**沿当前最优架构做关键结构升级**，还是**切换新的宏观架构路线**（可按需精读 `references/` 中尚未充分挖掘的参考源码，或在定位具体瓶颈后定向联网检索）。
2. **严格遵守 `AGENTS.md` 硬性守则**：
   - 单模型 `< 1,500,000` 参数、单次推理、从随机初始化从头训满 300 ep（**WV2 不做 Resume**）、禁止外部数据/预训练权重/TTA/集成、禁止修改 `newpan/` 与 `pan_pipeline.py` 降采样及评测逻辑。
   - 遵循 `AGENTS.md` 第 3 节的训练配置与数据增强原则：更建议先确保纯网络结构本身在默认 `--augmentation none` 下相对 `BASELINES.md` 取得实质涨幅，再按需结合合法同步几何增强（如 `--augmentation d4`）进一步冲分（牢记后续 Stage 3 · WV3 关闭增强）。
3. **跨轮资产保护（严禁覆盖历史）**：
   - 每轮实验使用**新的唯一运行名**（建议带轮次前缀，如 `r2_exp01`），严禁覆盖或删除上一轮 `runs/` 中的历史目录。
   - 每次训练前先本地 `git commit`（保证 `git_dirty=false`）；**离线环境无需也不要 `git push`**。
   - 向 `RESEARCH.md` **末尾追加**本轮新实验记录（严禁清空或覆盖上一轮记录）。

---

## 3. 截止与收尾交卷清单

最后一轮训练自然结束后，按以下清单完成收尾并用中文总结汇报：
1. **跨轮全局择优**：将本轮最优结果与上一轮 `FINAL.md` 客观对比，**以全局最优的单一架构作为最终交付**（若本轮未超越上一轮，须如实保留上一轮架构为最终主推并完整记录本轮负结果，切勿将 `final` 标签覆盖为更差版本）。
2. 更新 `FINAL.md`（写明全局最优模型 ID、架构原理与跨轮演化依据、commit SHA、运行名与完整配方、权重路径与 SHA-256、全部 6 项 NewPan 指标及无增强对照、Params、FLOPs、耗时显存、外部参考出处与复现命令）。
3. 执行本地提交并更新 `final` 标签：
   ```bash
   git add FINAL.md RESEARCH.md models/
   git commit -m "final(Round 2): <全局最优模型ID与核心WV2 NewPan结果>"
   git tag -f final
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

> GENERIC ·  · DONE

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

> GENERIC ·  · RUNNING

已完成 Round 2 开局独立诊断，并启动本轮首组受控实验 `r2_exp01_awunet_none`（`--augmentation none`，300 ep）。

核心诊断发现（仅基于 `wv2/train128` 与上一轮已保存权重）：
1. **系统性亚像素 PAN-MS 偏移**：`train128` 100% 样本存在亚像素偏移（精确频谱加权真值 `dy=+0.238±0.073 px, dx=-0.070±0.070 px`），这是 `exp06_panbase_unfold_d4` 崩塌（`-0.7~-1.3 dB`）及 `exp02` 对 D4 变换剧烈退化（`-1.2~-4.0 dB`）的根因。
2. **零参数 D4 等变亚像素对齐突破**：在 [aligned_wavelet_unfold.py](file:///work/gemini/models/aligned_wavelet_unfold.py) 中实现 `SubPixelPanAlign`（4 步解析雅可比高斯-牛顿，仅用 `(lms, pan)` 与真值偏移相关达 `r_y=0.868, r_x=0.909`，`MAE_y=0.031 px`，全 8 种 D4 变换最大误差 `4.14e-6`）。
3. **三项定向结构修复**：居中无偏置 `8×8 stride=4` `reflect` 物理降采样残差（修复 `-1.5 px` 相位错位）、物理与边界卷积 `reflect` 填充（修复 `-0.97 dB` 边界退化）、以及接入闭环阶段残差 `e_pan` 的低频光谱上下文调制有符号/轴等变小波融合（直击 `94.7%` 高频误差与 `40.05 dB` Band 3 NIR 瓶颈）。

`r2_exp01_awunet_none`（`289,398` 参数，`22.507 GFLOPs`，已通过 `128×128 / 144×192 / 512×512` 前向核验，commit `eb4a849`）正在 GPU 0 稳定训练，约 20 分钟后核查早期收敛轨迹。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp01_awunet_none`（`--augmentation none`）已训练至第 40 轮（`30.7 s/ep`，预计 `~09:50 UTC` 完训），前期全部验证点均显著领先 Round 1 最优模型 `exp02_panbase_unfold`：
- Ep 1: `39.5925` vs `38.9612` (`+0.631 dB`)
- Ep 10: `42.0075` vs `41.7903` (`+0.217 dB`)
- Ep 25: `42.4543` vs `42.2450` (`+0.209 dB`)
- Ep 35: `42.5417` vs `42.4580` (`+0.084 dB`)

已预约 40 分钟后（约 Ep 115–120）再次核查中后期收敛情况。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp01_awunet_none`（`--augmentation none`）已训练至第 123 轮，验证指标继续稳步上升（Ep 120 达 `42.8128 dB` float，尚未进入后半程余弦退火段）。

同时通过只读检查 Ep 110 权重确认：
- `spec_resp_local` 已从 `exp02` 的强烈上下非对称转变为完全各向同性对称核（上 `-0.025` vs 下 `-0.026`），直接证实 `SubPixelPanAlign` 彻底消除了物理传感器亚像素位移；
- 即便在无增强训练下，其在 `train128` 上的 `rot180` / `flipV` 鲁棒性也已较 `exp02` 提升 **`+1.50 dB`**。

预计约 92 分钟后（`~09:53 UTC`）完成全部 300 轮训练与 80 图 NewPan 正式评测，届时自动验收结果并推进 `r2_exp02_awunet_d4`。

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

`r2_exp01_awunet_none`（`--augmentation none`，300 ep）已完训并完成 80 图 NewPan 正式评测，核心结论如下：
- **NewPan 指标（best ep 175）**：`PSNR = 42.3765 dB` / `SSIM = 0.9731` / `SAM = 0.0211 rad` / `ERGAS = 0.8875` / `SCC = 0.9771` / `Q = 0.7863`（超越全部公开基线，但较 `exp02` `42.4843 dB` 低 `-0.108 dB`）。
- **关键因果诊断**：在 `train128[:100]` 上，`AWUNet` 全面领先 `exp02` 达 **`+0.250 dB`**（`43.142` vs `42.892 dB`，Band 3 NIR 暴涨 **`+0.29 dB`**，且 `LL2 / H2 / H1` 全频段 MSE 均更低，证实 `SubPixelPanAlign` 并未引入高频模糊）；但在无增强 760 图上出现了 `+0.31 dB` 训练-验证泛化鸿沟。

已将完整诊断追加至 [RESEARCH.md](file:///work/gemini/RESEARCH.md) 并提交（`d68d3b0`），随后启动单变量对照实验 **`r2_exp02_awunet_d4`**（`models/aligned_wavelet_unfold.py`，`--augmentation d4`，300 ep，预计 `~12:30 UTC` 完训），验证 D4 严格等变亚像素对齐能否彻底解决 `exp06` 的几何冲突并释放 8× 数据多样性红利。约 20 分钟后（Ep 35–40）将率先对比 `exp06_panbase_unfold_d4`。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · ERROR

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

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

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp02_awunet_d4` 在第 18 轮因共享集群磁盘瞬时写满中断（留下 0 字节 `status.json.tmp`），但前 15 轮已强力证实核心假设：`AWUNet` 在 `--augmentation d4` 下 Ep 5/10/15 分别达 `41.26 / 41.70 / 42.01 dB`，较 Round 1 未对齐的 `exp06_panbase_unfold_d4` 暴涨 **`+0.92 ~ +1.35 dB`**，第 15 轮即追平无增强 `exp02`（`42.04 dB`）！

已保留原目录并追加记录至 [RESEARCH.md](file:///work/gemini/RESEARCH.md)（commit `ea1002c`），现已以新运行名 **`r2_exp02b_awunet_d4`** 从头启动完整 300 轮训练（预计 `~12:55 UTC` 完训），30 分钟后（约 Ep 55–60）核查收敛进展与磁盘余量。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp02b_awunet_d4`（`--augmentation d4`）运行稳定（磁盘余量已恢复至 `93.4 GB`），当前已训练至第 55 轮，表现非常强劲：
- 全程大幅碾压 Round 1 未对齐的 `exp06_panbase_unfold_d4`：Ep 5 `41.18` (`+1.27 dB`)、Ep 20 `42.06` (`+1.26 dB`)、Ep 35 `42.38` (`+0.86 dB`)、Ep 55 **`42.5711 dB`**（`+0.48 dB`，训练 loss `0.00518` vs `0.00553`）；
- 在 8× 几何多样性下第 55 轮即已紧咬无增强 `exp02`（`42.65 dB`），且尚余 245 轮余弦退火空间。

已预约 60 分钟后（约 Ep 165–170）检查中后期突破情况，预计 `~13:00 UTC` 完训。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

重大突破！`r2_exp02b_awunet_d4`（`--augmentation d4`）当前训练至第 168 轮（磁盘余量 `419.5 GB`），已全面超越 Round 1 最优峰值并仍在强势攀升：
- Ep 130: `42.9085 dB`（已超 `exp02` 全局历史峰值 `42.8933 dB`）
- Ep 145: `42.9423 dB`（`+0.049 dB`）
- Ep 155: `42.9700 dB`（`+0.132 dB` vs `exp02` 同轮）
- **Ep 165: `42.9908 dB` float**（较 `exp02` 历史峰值高 **`+0.0975 dB`**，较同轮高 **`+0.1874 dB`**，且仍有 135 轮余弦退火空间，预计 NewPan PSNR 将强势突破 `42.6 dB` 阶段目标！）

预计约 72 分钟后（`~13:02 UTC`）完训并完成 80 图 NewPan 正式评分，届时立即验收结果并启动下一阶段结构升级实验。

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

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp02b_awunet_d4`（`AWUNet-V1`，`289k` 参数，`--augmentation d4`）已完整跑完 300 轮并完成 80 图 NewPan 正式评测，**全面刷新全部 6 项指标**，单举打破全部基线与 Round 1 历史纪录：

| 指标 | `mmmamba` (AAAI'26) | `exp02` (R1 最优) | **`r2_exp02b_awunet_d4`** | 相对 R1 最优 |
|---|---:|---:|---:|---:|
| **NewPan PSNR ↑** | 42.2846 | 42.4843 | **42.5952 dB** (`float 43.1076`) | **`+0.1108 dB`** |
| **SSIM ↑** | 0.9732 | 0.9735 | **0.9750** | **`+0.00145`** |
| **SAM (rad) ↓** | 0.0210 | 0.0209 (`1.197°`) | **0.0200** (**`1.1476°`**) | **`-0.0494°`** |
| **ERGAS ↓** | 0.8901 | 0.8721 | **0.8543** | **`-0.0177`** |
| **SCC ↑** | 0.9780 | 0.9777 | **0.9797** | **`+0.0020`** |
| **Q ↑** | 0.7887 | 0.7875 | **0.7968** | **`+0.0092`** |

权重诊断同时证实了完美 D4 等变性（`id` vs `rot180` 仅差 `-0.0075 dB`，对比 `exp02` 的 `-4.00 dB` 崩塌）与 `289k` 下的 **`0.52 dB` 欠拟合空间**。

据此已实现并提交升级架构 [awunet_v2.py](file:///work/gemini/models/awunet_v2.py)（commit `fbeb1df`，`543,194` 参数，`41.365 GFLOPs`，通过 `128×128 / 144×192 / 512×512` 前向验证）：
- 高精度 `SubPixelPanAlign`（`m=1, reg_j=5e-6`，`MAE_y` 减半至 `0.0145 px`）；
- 权重共享容量扩展至 `dim=88, pan_dim=32`（直击 `0.52 dB` 欠拟合）；
- 全分辨率 `1×` 闭环有符号 PAN/残差注入 + 双感受野 `LL2` 区域上下文。

现已启动 **`r2_exp03_awunet_v2_d4`**（纯 `L1`、`--augmentation d4`、300 ep，预计 `~16:30 UTC` 完训，仍在 `18:04 UTC` 截止前预留充足时间进行 `r2_exp04`），40 分钟后核查早期收敛轨迹。

> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp03_awunet_v2_d4`（`AWUNet-V2`，`543k` 参数，`--augmentation d4`，纯 `L1`）已稳定训练至第 58 轮（磁盘余量 `543 GB`，`40.8 s/ep`，预计 `~16:32 UTC` 完训），相对 `AWUNet-V1`（`r2_exp02b_awunet_d4`）的优势正在持续加速扩大：
- Ep 5: `41.2839` vs `41.1834` (`+0.101 dB`)
- Ep 25: `42.3465` vs `42.2123` (`+0.134 dB`)
- Ep 45: `42.5664` vs `42.4081` (`+0.158 dB`)
- **Ep 55: `42.7539 dB` float**（超 `AWUNet-V1` 同轮 **`+0.183 dB`**，且在 8× D4 数据下第 55 轮即反超无增强 `exp02` 同轮 `+0.104 dB`！）

已预约 80 分钟后（约 Ep 175–180）检查中后期走势，完训后将在 `18:04 UTC` 截止前启动同架构无增强对照 `r2_exp04_awunet_v2_none`。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

`r2_exp03_awunet_v2_d4`（`AWUNet-V2`，`543k` 参数，`--augmentation d4`，纯 `L1`）已训练至第 176 轮（磁盘余量 `415.5 GB`），再创全局历史新高：
- Ep 105 即达 `43.1043 dB`（比 `AWUNet-V1` 终极峰值 `43.1076 dB` 提前 170 轮达成！）
- Ep 130: `43.1289 dB` | Ep 165: `43.1488 dB`
- **Ep 175: `43.1629 dB` float**（超 `AWUNet-V1` 同轮 **`+0.127 dB`**，超 Round 1 `exp02` 历史峰值 **`+0.270 dB`**，且仍有 125 轮余弦退火空间！）

预计约 87 分钟后（`~16:34 UTC`）完成全部 300 轮与 80 图 NewPan 正式评分，届时立即验收结果，并在 `18:04 UTC` 截止前启动同架构无增强对照 `r2_exp04_awunet_v2_none` 以完备 `FINAL.md` 所需的全部受控证据。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

重大突破！`r2_exp03_awunet_v2_d4`（[awunet_v2.py](file:///work/gemini/models/awunet_v2.py)，`543,194` 参数，`41.365 GFLOPs`，纯 `L1`，`--augmentation d4`，300 ep）已完训并完成 80 图 NewPan 正式评测，**强势突破 `42.6 dB` 阶段目标，并全面刷新全部 6 项指标**：

| 指标 | `mmmamba` (AAAI'26) | `exp02` (R1 最优) | `r2_exp02b` (AWUNet-V1) | **`r2_exp03` (AWUNet-V2)** | 相对 R1 最优 | 相对 `mmmamba` |
|---|---:|---:|---:|---:|---:|---:|
| **NewPan PSNR ↑** | 42.2846 | 42.4843 | 42.5952 | **42.7214 dB** (`float 43.2101`) | **`+0.2371 dB`** | **`+0.4368 dB`** |
| **SSIM ↑** | 0.9732 | 0.9735 | 0.9750 | **0.9757** (`0.97566`) | **`+0.00213`** | **`+0.0025`** |
| **SAM (rad) ↓** | 0.0210 | 0.0209 (`1.197°`) | 0.0200 (`1.148°`) | **0.0197** (**`1.1305°`**) | **`-0.0665°`** | **`-0.0013 rad`** |
| **ERGAS ↓** | 0.8901 | 0.8721 | 0.8543 | **0.8398** | **`-0.0323`** | **`-0.0503`** |
| **SCC ↑** | 0.9780 | 0.9777 | 0.9797 | **0.9802** (`0.98024`) | **`+0.00250`** | **`+0.0022`** |
| **Q ↑** | 0.7887 | 0.7875 | 0.7968 | **0.7999** (`0.79994`) | **`+0.01241`** | **`+0.0112`** |

已将结果写入 [RESEARCH.md](file:///work/gemini/RESEARCH.md)（commit `57ef2b7`），并于 `16:35 UTC`（早于 `18:04 UTC` 提案截止约 1.5 小时）启动最后一组受控实验 **`r2_exp04_awunet_v2_none`**（同构无增强对照，预计 `~20:00 UTC` 自然完训），待其完训后即可完成全量核验、`FINAL.md` 归档与 `final` 标签交付。


> SYSTEM_MESSAGE ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · DONE

> PLANNER_RESPONSE ·  · DONE

> GENERIC ·  · RUNNING

已过 `18:04 UTC` 提案截止，严格不再启动新实验；最后一轮同构无增强对照 `r2_exp04_awunet_v2_none` 当前稳定训练至第 131 轮（磁盘余量 `243 GB`，Ep 10 `42.03` / Ep 25 `42.50` / Ep 90 `42.7300 dB` float），预计 `~20:02 UTC` 自然完训并自动完成 80 图 NewPan 评测，届时立即完成全部收尾归档与 `final` 标签交付。



> SYSTEM_MESSAGE ·  · DONE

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

> GENERIC ·  · DONE

Stage 1（WV2）Round 2 自主研究与收尾交付已全部完成，跨轮全局最优单一架构正式更新为 **`awunet_v2`**（[models/awunet_v2.py](file:///work/gemini/models/awunet_v2.py)），已将完整交付报告与实验记录归档至 [FINAL.md](file:///work/gemini/FINAL.md) 与 [RESEARCH.md](file:///work/gemini/RESEARCH.md)，并完成本地提交及 `final` 标签更新（commit `a7c0dd77c39a03a880b2a8f9fede81aac20ef9b0`）。

---

### 一、跨轮全局最优交付核心结果（WV2 `test128` 完整 80 图 NewPan 正式评测）

| 模型 / 运行名 | 增强 | Params | GFLOPs | Best Ep | PSNR ↑ | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mmmamba`（最高公开基线, AAAI'26） | `none` | 330,460 | 15.456 | 285 | 42.2846 | 0.9732 | 0.0210 | 0.8901 | 0.9780 | 0.7887 |
| `panbase_unfold`（Round 1 最优 `exp02`） | `none` | 274,606 | 21.573 | 145 | 42.4843 | 0.9735 | 0.0209 | 0.8721 | 0.9777 | 0.7875 |
| `aligned_wavelet_unfold`（`r2_exp01`, V1） | `none` | 289,398 | 22.507 | 175 | 42.3765 | 0.9731 | 0.0211 | 0.8875 | 0.9771 | 0.7863 |
| `aligned_wavelet_unfold`（`r2_exp02b`, V1） | `d4` | 289,398 | 22.507 | 275 | 42.5952 | 0.9750 | 0.0200 | 0.8543 | 0.9797 | 0.7968 |
| `awunet_v2`（`r2_exp04`, **同构无增强对照**） | `none` | 543,194 | 41.365 | 90 | 42.3187 | 0.9724 | 0.0213 | 0.8877 | 0.9766 | 0.7836 |
| **`awunet_v2`（`r2_exp03_awunet_v2_d4`, 最终交付）** | **`d4`** | **543,194** | **41.365** | **275** | **42.7214** | **0.9757** | **0.0197** (`1.1305°`) | **0.8398** | **0.9802** | **0.7999** |

* **阶段目标突破**：NewPan PSNR 达 **`42.7214 dB`**（浮点验证峰值 `43.2101 dB`），超出 `42.6 dB` 阶段目标 **`+0.1214 dB`**，较 Round 1 最优提升 **`+0.2371 dB`**，较 AAAI 2026 最强公开基线 `mmmamba` 提升 **`+0.4368 dB`**，**全部 6 项 NewPan 指标均创造跨轮全新最高纪录**（首次同时突破 `SAM < 0.020`、`ERGAS < 0.84`、`SCC > 0.980`、`Q ≈ 0.800`）
<truncated 1171 bytes>
错位（升级为居中于 `4i+1.5` 的零偏置 `8×8 stride=4 reflect` 深度卷积）与零填充边界伪影（`-0.97 dB` 边界跌落），新增空间伴随 DC 步 `eta_pan * R_adj(e_pan)` 与终阶软光谱投影 `alpha_final`。
3. **全分辨率 `1×` + 2 级正交 Haar 小波闭环上下文调制有符号融合 + 双感受野 `LL2` 容量扩展**：
   - 针对 `94.7%` 误差集中于中高频及 Band 3 (NIR) 占总 MSE `~55%` 的瓶颈，将闭环阶段残差 `e_pan = pan_a - R(z)` 实时送入 `1×`、`1/2×` 与 `1/4×` 分支，采用偶函数幅值门控 + 奇函数零偏置低频光谱上下文调制有符号注入（`LH/HL` 共享权重实现精确 90° 旋转对称）；
   - 结合 `LL2` 双感受野（`3×3 + dilated d=2 3×3 + SCA`）并将权重共享主干扩展至 `dim=88, pan_dim=32`（`543,194` 参数，占预算 `36.2%`），一举补齐 `AWUNet-V1`（`289k`）在 D4 下的 `0.52 dB` 欠拟合缺口，纯 `L1` 同配方下将指标由 `42.5952 dB` 进一步推升至 **`42.7214 dB`**。

---

### 三、合规与交付清单核验

* **模型与权重**：
  - 源码：[models/awunet_v2.py](file:///work/gemini/models/awunet_v2.py)（训练 commit `fbeb1dfae993aec6aa3983ea81c4bb92efe6cdc0`，`git_dirty=false`）
  - 最终交付权重：`runs/r2_exp03_awunet_v2_d4/checkpoints/bestPSNR.pth`（SHA-256: `21f1a5fa80c3c5be0ee61fbd3607b53536484cc7cd925d12e57b36e8f65de1fa`）
  - 无增强对照权重：`runs/r2_exp04_awunet_v2_none/checkpoints/bestPSNR.pth`（SHA-256: `821db2d32868400a1928c78893447a9c7d9c656cd1ba29bb8e65013f6ebff7ea`）
* **复杂度与通用性**：`543,194` 参数（`< 1,500,000`），`41.365 GFLOPs`（纯 PyTorch 标准算子），实测 300 ep 耗时 `3.41 h`，峰值显存 `13362.1 MiB`；已用最终权重通过 `128×128`、`144×192` 与原生全分辨率 `512×512` GPU 前向核验。
* **资产保护与版本状态**：全部 Round 1 与 Round 2 `runs/` 目录及历史提交完整保留，只读评测协议未作任何修改；`git tag final` 已更新至 `a7c0dd7`。
