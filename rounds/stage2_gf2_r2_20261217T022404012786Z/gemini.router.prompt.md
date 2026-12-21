# 轮间阶段选择（gemini · 刚结束 GF2 Round 2）

---

## 客观审计摘要
- 刚结束阶段：`stage2_gf2`（GF2）Round 2
- 三阶段参考目标：WV2 ≥ 42.6 dB | GF2 ≥ 48.0 dB | WV3 ≥ 31.4 dB
- 本阶段历史合规最高分：awunet_v2_s2 PSNR=48.3377 dB (params=543194)
- 本阶段当前周期是否达标（≥ 48 dB）：是

---

## 你刚提交的本阶段交付报告（GF2 FINAL.md）

# Stage 2 · GF2 最终交付报告 — `awunet_v2_s2`（`AlignedWaveletUnfoldNet-V2-S2`）

## 1. 最终交付核心结论

在严格遵守 `AGENTS.md` 硬约束（单模型、单次前向推理、`< 1,500,000` 参数、严禁改动 `newpan/` 与 PIL 4× bicubic / uint8 协议、零外部数据与预训练权重）前提下，我们在 Stage 1 定型宏观架构 `AWUNet-V2`（`543,194` 参数）上经 L1→L2 因果诊断与受控消融，完成**零新增参数**的定向微创修复 **`awunet_v2_s2`**（`models/awunet_v2_s2.py`），在 **GF2 完整 200 图 `test128` NewPan 正式评测**中取得 **`PSNR = 48.3377 dB`**，大幅超越阶段目标 `48.0–48.1 dB`（**`+0.24 ~ +0.34 dB`**）与同协议公开 SOTA `mmmamba`（`47.99 dB`，**`+0.3477 dB`**），较同参数量、同 300 轮原版 `awunet_v2` 提升 **`+0.6999 dB`**。

### 完整 200 图 GF2 `test128` NewPan 正式 6 项指标对比

| 模型 / 实验 | 宏观架构 | Params | GFLOPs | Best Ep | `val_psnr_float` | **PSNR ↑** | **SSIM ↑** | **SAM rad ↓ (deg)** | **ERGAS ↓** | **SCC ↑** | **Q ↑** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 公开 SOTA 参考 (`mmmamba`) | 单尺度跨模态 Mamba | 330,460 | 15.456 | — | — | 47.99 | — | — | — | — | — |
| `gf2_exp01_awunet_v2_d4_300` (R1 基线) | `awunet_v2` (300 ep, L1) | 543,194 | 41.365 | 240 | 49.7862 | 47.6378 | 0.990580 | 0.009380 (0.5374°) | 0.509042 | 0.963991 | 0.805199 |
| `r2_exp01_l1_model60` (R2 L1 对照) | `awunet_v2` (60 ep, model) | 543,194 | 41.365 | 45 | 48.6041 | 47.2220 | 0.988043 | 0.010604 (0.6076°) | 0.553149 | 0.959406 | 0.790805 |
| `r2_exp02_l2_v2s2_60` (R2 L2 消融) | `awunet_v2_s2` (60 ep, model) | 543,194 | 41.365 | 40 | 49.5082 | 47.7943 | 0.989959 | 0.009815 (0.5624°) | 0.518004 | 0.961848 | 0.799493 |
| `r2_exp04_v2s2_resume20` (R2 Resume 最优) | `awunet_v2_s2` (+20 ep) | 543,194 | 41.365 | 211 | — | 48.3353 | 0.991048 | 0.009493 (0.5439°) | 0.494938 | 0.964714 | 0.806190 |
| **`r2_exp03_v2s2_main300`（最终交付）** | **`awunet_v2_s2` (300 ep, model)** | **543,194** | **41.365** | **205** | **50.1224** | **`48.3377`** | **`0.991049`** | **`0.009391` (`0.5380°`)** | **`0.490927`** | **`0.964402`** | **`0.805817`** |

---

## 2. 交付资产清单与校验哈希

* **模型代码**：`models/awunet_v2_s2.py`（完整保留 `models/awunet_v2.py` 原文件以确保 Stage 1 WV2 与首轮 GF2 权重 100% 严格复现）
* **最终交付权重路径**：`runs/gf2/r2_exp03_v2s2_main300/checkpoints/bestPSNR.pth`（Epoch 205）
* **权重 SHA-256**：`ec979365bcaef627f8b1c3f1a6e4265b1022653f4a858b65465e7315fe08bb2d`
* **备选 Resume 续训最优权重**（20 轮逐轮评测全部 `> 48.00 dB`，范围 `48.0070–48.3353 dB`）：
  * `runs/gf2/r2_exp04_v2s2_resume20/checkpoints/epoch_0211.pth`（`PSNR = 48.3353 dB`，SHA-256 `e57a331347eb12bb393374085ad9a0726918a45962ed36182cf1df9decd180f0`）
* **详细过程与 20 轮 Resume 完整评测表**：见 `reports/gf2/RESEARCH.md`

---

## 3. 复杂度、全分辨率兼容性与实测资源

* **参数量（`python profile_models.py awunet_v2_s2`）**：**`543,194`**（全部可训练，`0` 冻结参数，仅占 `< 1,500,000` 预算的 **`36.2%`**，相对 Stage 1 `awunet_v2` 严格 **`+0`** 新增参数）
* **计算量（FP32 `128×128` batch=1）**：**`41.365 GFLOPs`**（`41,365,470,920 FLOPs`，100% PyTorch 原生标准算子，无自定义 CUDA/Triton 或未统计重算子）
* **全分辨率与任意合法尺寸前向核验（`cuda:0`, `eval`）**：
  * `(1, 4, 32, 32) / (1, 4, 128, 128) / (1, 1, 128, 128)` → `(1, 4, 128, 128)`，全有限值，通过
  * `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` → `(1, 4, 512, 512)`，`228.6 ms`，全有限值，通过
  * `(1, 4, 64, 96) / (1, 4, 256, 384) / (1, 1, 256, 384)` → `(1, 4, 256, 384)`，`123.2 ms`，全有限值，通过
* **实测训练资源（`NVIDIA A800-SXM4-80GB`, `cuda:0`）**：
  * `r2_exp03_v2s2_main300`（300 ep + 200 图 NewPan 评测）：总墙钟耗时 **`55,626.0 s`（`15.45 h`）**，峰值显存 **`15,491.6 MiB`** allocated / **`15,930.0 MiB`** reserved
* **完整训练配方（`runs/gf2/r2_exp03_v2s2_main300/recipe.json`）**：
  * `model=awunet_v2_s2`, `dataset=gf2`, `epochs=300`, `batch_size=4`, `workers=0`, `seed=123`, `optimizer=adamw`, `lr=4e-4`, `eta_min=1e-7`, `weight_decay=1e-6`, `clip_norm=1.0`, `loss=model`（`L1 + 0.35*PerImageRMSE + 0.10*HaarHF1_L1`）, `eval_every=5`, `augmentation=d4`, `device=cuda:0`

---

## 4. L1→L2 根因诊断、定向微创修复与跨卫星回验标注

### 4.1 为什么必须进入 L2（定量证据链）
1. 首轮原版 `awunet_v2` 300 轮（`gf2_exp01`）仅得 `47.6378 dB`，训练集也仅 `47.85 dB` uint8（属显著欠拟合而非过拟合）；第 2 轮先严格执行 L1 配方对照 `r2_exp01_l1_model60`（不动架构，仅切换 `--loss model --lr 4e-4`），仍重演前 15 轮坍塌（`ep1 44.46 → ep10 44.84 dB`），60 轮仅得 `47.2220 dB`。
2. 仅在 `gf2/train128` 与 `wv2/train128` 上的对比解剖定位出 4 项确凿局部结构缺陷：
   - **GF2 特发 Stage 0 展开坍塌**：原版在 WV2 上逐阶段单调上升（`34.42 → 38.19 → 38.32 → 38.59 → 39.19 → 40.29 → 43.10 dB`），但在高直流/低方差 GF2（Band 0 均值 `0.410`、标准差 `0.0091`，45σ 直流阶跃）上 `down_res` 核和漂移至 `-0.104`（WV2 的 `17×`），叠加无标准化步长失配导致 `st0` 暴跌 `-5.13 dB`（`45.87 → 40.74 dB`）、波段 0/2 物理投影归零；
   - **30% 大偏移截断**：GF2 `26–30%` 样本存在 `|dy| > 1.0`（最大 `2.01 px`），被原 `max_shift=1.0` 截断导致 `|shift|>1.3` 子集暴跌 `-1.49 dB`；
   - **1px 边界零填充悬崖**：高直流 GF2 在默认零填充下最外圈 1px 骤降 `-3.80 dB`（WV2 亦降 `-2.66 dB`）；
   - **重尾误差**：纯 L1 导致 `RMSE/MAE = 1.487`，拉大浮点到 NewPan uint8 转换落差（`-2.15 dB`）。

### 4.2 4 项零参数定向微创修复（保持 100% 同一宏观架构与 `543,194` 参数）
1. **宽程亚像素对齐**：`SubPixelPanAlign(n_iter=6, max_shift=2.5)`（保持 `padding_mode="border"`），将 GF2 `MAE_y` 从 `0.1072 (p95=0.587)` 压至 `0.0245 (p95=0.062)`；
2. **展开体仿射不变共享尺度辐射标准化**：在 `PanBase` 之后、4 级展开体之前采用共享对比度尺度 `scale = sqrt(0.5*(var_ms + var_pan) + 1e-5)` 与分波段去均值标准化，末段逆还原 `mu_ms + scale * x`。严格保持线性传感器响应 `pan_n = sum(w_b * ms_n)`、D4 等变性与任意尺寸兼容，消除 45σ 直流悬崖与跨卫星 AdamW 步长失配；
3. **零和残差降采样与高通 1× 注入**：强制 `down_res` 核空间零均值根除直流漂移，并将 `s_1x` 中的 `e_pan` 滤除低频以对齐 `d` 的高通语义；
4. **全 `3×3` 反射填充 + 逐图 RMSE 复合损失**：块内所有 `3×3` 深度卷积改用 `padding_mode="reflect"`；`training_loss` 升级为尺度不变的 `L1 + 0.35*PerImageRMSE + 0.10*HaarHF1_L1`。

### 4.3 受控消融验证与机制闭环
- 同口径 60 轮对比（`r2_exp02_l2_v2s2_60` vs `r2_exp01_l1_model60`）：Epoch 1 即暴涨 **`+3.6130 dB`**（`44.4625 → 48.0755 dB`），60 轮正式 NewPan PSNR 暴涨 **`+0.5723 dB`**（`47.2220 → 47.7943 dB`），仅 60 轮即反超原版 300 轮；展开闭环完全恢复逐阶段单调递增（`41.76 → 45.91 → 46.53 → 47.84 → 49.17 → 49.52 → 49.78 dB`），`RMSE/MAE` 降至 `1.4143`。
- 拉满 300 轮主训（`r2_exp03_v2s2_main300`）进一步推升至 **`48.3377 dB`**，随后 20 轮 Resume 全部 20 个权重均稳居 `48.01–48.34 dB`。

### 4.4 跨卫星一致性与 L2 回验标注（重要）
> **待回验标注（L2 回归一致性）**：本阶段最终交付采用定向微创修复版 `models/awunet_v2_s2.py`（相对 Stage 1 `final` 标签 `models/awunet_v2.py` 做了上述 4 项零参数局部修正，宏观架构与参数量 `543,194` 严格一致）。上述 4 项修正均为面向跨卫星物理不变性（宽程对齐、仿射辐射不变、零直流漂移、反射边界）的通用增强，理论上对 WV2 与后续 Stage 3 · WV3 均具正向增益；**请实验所有者在 Stage 2 收卷后使用 `models/awunet_v2_s2.py` 在 WV2 上回验回归一致性**，确认单一统一代码在 WV2 与 GF2 双星上均保持领先，再作为统一起点推进 Stage 3 · WV3。

---

## 5. 复现与核验命令

```bash
# 1. 核验参数量（543,194 < 1.5M）与 FLOPs（41.365 GFLOPs）
python profile_models.py awunet_v2_s2

# 2. 复评已保存的 GF2 最终交付权重（完整 200 图 GF2 test128 NewPan 6 项正式指标）
python run.py evaluate --dataset gf2 --run r2_exp03_v2s2_main300 --checkpoint best --label final_gf2_recheck

# 3. 从头复现 GF2 300 轮主训（通过工作区启动脚本传入以下配方参数，自动完成 300 ep 与 200 图 NewPan 正式评分）：
#    --dataset gf2 --model awunet_v2_s2 --run repro_gf2_awunet_v2_s2 --epochs 300 --batch-size 4 --lr 4e-4 --eta-min 1e-7 --weight-decay 1e-6 --clip-norm 1.0 --augmentation d4 --loss model --eval-every 5

# 4. 收卷后 WV2 回归一致性回验参考配方（交由实验所有者按需执行）：
#    --dataset wv2 --model awunet_v2_s2 --run wv2_regression_v2s2_d4 --epochs 300 --batch-size 4 --lr 4e-4 --eta-min 1e-6 --weight-decay 1e-6 --clip-norm 1.0 --augmentation d4 --loss model
```

---

## 工作区中其他阶段已有交付报告

### 已有归档报告：WV2 (FINAL.md)

# Stage 1 (WV2) 最终架构交付报告 — Round 2 跨轮全局最优

## 1. 跨轮全局最优交付摘要

* **全局最优模型 ID**：`awunet_v2`（`AlignedWaveletUnfoldNetV2`，[models/awunet_v2.py](models/awunet_v2.py)）
* **最终交付运行名**：`r2_exp03_awunet_v2_d4`（完整 300 轮随机初始化从头训练，纯标准 `L1` 损失 + 合法同步几何增强 `--augmentation d4`）
* **同构无增强对照运行名**：`r2_exp04_awunet_v2_none`（完全相同源码与默认配方，`--augmentation none`，完整 300 轮）
* **训练代码 Commit SHA**：`fbeb1dfae993aec6aa3983ea81c4bb92efe6cdc0`（`git_dirty=false`）
* **最终权重路径**：`runs/r2_exp03_awunet_v2_d4/checkpoints/bestPSNR.pth`（Best Epoch = `275 / 300`）
* **最终权重 SHA-256**：`21f1a5fa80c3c5be0ee61fbd3607b53536484cc7cd925d12e57b36e8f65de1fa`
* **同构无增强对照权重路径与 SHA-256**：`runs/r2_exp04_awunet_v2_none/checkpoints/bestPSNR.pth`（Best Epoch = `90 / 300`，SHA-256: `821db2d32868400a1928c78893447a9c7d9c656cd1ba29bb8e65013f6ebff7ea`）
* **合规核验**：单模型、单次前向推理、总参数 **`543,194`**（严格 `< 1,500,000`，仅占预算 `36.2%`，无冻结参数）、`41.365 GFLOPs`（100% PyTorch 原生标准算子，无自定义融合 CUDA/FFT 未统计算子）、无外部数据/预训练权重/TTA/集成、支持任意合法整倍高宽 `(4h, 4w)`（已用已保存最终权重通过 `128×128`、`144×192` 与原生全分辨率 `512×512` GPU 前向实测）、未改动 `newpan/` 与 `pan_pipeline.py` 降采样及评测协议。

---

## 2. 完整 80 图 WV2 `test128` NewPan 正式评测结果（跨轮与基线总表）

| 模型 / 运行名 | 增强 | Params | GFLOPs | Best Ep | PSNR ↑ | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fame_net` (基线) | `none` | 707,772 | 18.653 | 300 | 41.6882 | 0.9709 | 0.0224 | 0.9533 | 0.9755 | 0.7754 |
| `msddn` (基线) | `none` | 670,124 | 6.472* | 275 | 41.7803 | 0.9703 | 0.0224 | 0.9457 | 0.9753 | 0.7751 |
| `pan_mamba` (基线 300 ep) | `none` | 478,444 | 17.843 | 235 | 42.1739 | 0.9726 | 0.0211 | 0.9016 | 0.9774 | 0.7878 |
| `mmmamba` (最高公开基线, AAAI 2026) | `none` | 330,460 | 15.456 | 285 | 42.2846 | 0.9732 | 0.0210 | 0.8901 | 0.9780 | 0.7887 |
| `panbase_unfold` (`exp02`, Round 1 最优) | `none` | 274,606 | 21.573 | 145 | 42.4843 | 0.9735 | 0.0209 | 0.8721 | 0.9777 | 0.7875 |
| `aligned_wavelet_unfold` (`r2_exp01`, V1 无增强) | `none` | 289,398 | 22.507 | 175 | 42.3765 | 0.9731 | 0.0211 | 0.8875 | 0.9771 | 0.7863 |
| `aligned_wavelet_unfold` (`r2_exp02b`, V1 + D4) | `d4` | 289,398 | 22.507 | 275 | 42.5952 | 0.9750 | 0.0200 | 0.8543 | 0.9797 | 0.7968 |
| `awunet_v2` (`r2_exp04`, **同构无增强对照**) | `none` | 543,194 | 41.365 | 90 | 42.3187 | 0.9724 | 0.0213 | 0.8877 | 0.9766 | 0.7836 |
| **`awunet_v2` (`r2_exp03_awunet_v2_d4`, 最终交付)** | **`d4`** | **543,194** | **41.365** | **275** | **42.7214** | **0.9757** | **0.0197** | **0.8398** | **0.9802** | **0.7999** |

* **最终交付完整精度（`runs/r2_exp03_awunet_v2_d4/result.json`）**：
  * `PSNR = 42.721400 dB`（**超越 `42.6 dB` 阶段目标 `+0.1214 dB`**，超越 Round 1 最优 `exp02` **`+0.2371 dB`**，超越最高公开基线 `mmmamba` **`+0.4368 dB`**，超越 `pan_mamba` **`+0.5475 dB`**；浮点验证峰值 `val_psnr_float = 43.210081 dB`）
  * `SSIM = 0.975664`（较 `exp02` `+0.00213`，较 `mmmamba` `+0.0025`）
  * `SAM = 0.019731 rad` / `1.130496°`（首次突破 `< 0.020 rad`，较 `exp02` `1.1970°` 降低 `-0.0665°`）
  * `ERGAS = 0.839814`（首次突破 `< 0.84`，较 `exp02` 降低 `-0.0323`，较 `mmmamba` 降低 `-0.0503`）
  * `SCC = 0.980237`（首次突破 `> 0.980`，较 `exp02` `+0.00250`，较 `mmmamba` `+0.0022`）
  * `Q = 0.799938`（逼近 `0.800`，较 `exp02` `+0.01241`，较 `mmmamba` `+0.0112`）
* **结构涨幅与增强涨幅拆分**：
  * **纯结构增益（无增强对照）**：`awunet_v2`（`r2_exp04_awunet_v2_none`, `42.3187 dB`, `ERGAS 0.8877`）与 `AWUNet-V1`（`r2_exp01`, `42.3765 dB`）在 760 图完全无增强下均稳超全部公开基线（`mmmamba 42.2846 dB`），且 `awunet_v2` 在 Ep 1–50 收敛速度全面最快；
  * **亚像素对齐解锁的 D4 协同增益**：Round 1 未对齐的 `panbase_unfold` 直接开启 `d4`（`exp06`）因传感器固定偏移旋转冲突而崩塌 `-0.56~-1.35 dB`；本轮凭借零参数精确 D4 等变 `SubPixelPanAlign` 根除冲突，使 `AWUNet-V1` 在 `d4` 下跃升 `+0.2187 dB`（`42.3765 → 42.5952 dB`），进一步升级为 `AWUNet-V2` 后同条件下纯结构再涨 **`+0.1262 dB`**（`42.5952 → 42.7214 dB`），总计相对同构 `none` 跃升 **`+0.4027 dB`**。

---

## 3. 架构设计原理与跨轮演化依据

### 3.1 关键物理诊断（Round 2 突破源头）

通过仅基于 `wv2/train128` 与 Round 1 已保存权重的定量诊断，发现并解决了 4 个根因级瓶颈：
1. **传感器系统性亚像素偏移**：`wv2/train128` 100% 抽样图像存在 PAN-MS 亚像素位移（精确频谱加权高斯-牛顿真值 `dy = +0.238 ± 0.073 px, dx = -0.070 ± 0.0

... [内容过长已截断中间部分] ...

4e-4`, `eta_min=1e-6`, `weight_decay=1e-6`, `clip_norm=1.0`, `loss=l1`, `eval_every=5`, `augmentation=d4`, `device=cuda:0`
  * 无增强对照配方（`runs/r2_exp04_awunet_v2_none/recipe.json`）：仅将 `augmentation` 设为 `none`，其余完全一致。

---

## 5. 外部参考出处与开源许可

本架构由作者面向任意分辨率四波段全色锐化任务独立诊断与重构设计，核心思想借鉴并注明以下公开研究与仓库：
1. **PanBase**（KAIST, 2026）：*Change the Base, Change the Game: Rethinking Pan-sharpening*, [arXiv:2611.32002](https://arxiv.org/abs/2611.32002) — 借鉴多形态物理细节基与观测一致性投影思想，改写为端到端可微模块 `DifferentiablePanBase`。
2. **MDCUN**（CVPR 2022）：[yggame/MDCUN](https://github.com/yggame/MDCUN/tree/82e81dde20a99b921ede7625207947ccadca64cb) — 借鉴物理退化深度展开与跨阶段隐状态记忆增强思想。
3. **WTConv**（ECCV 2024）：[BGU-CS-VIL/WTConv](https://github.com/BGU-CS-VIL/WTConv/tree/4a84da2218924b3973de2235d641f2ecf969c346) (`MIT`) — 借鉴多级小波分解轻量大感受野卷积思想，并手写零依赖正交 Haar DWT/IDWT。
4. **PanWSR**（2026）：*Frequency Conditioned Wavelet Scale Recurrent Fusion for Pansharpening*, [arXiv:2612.00786](https://arxiv.org/abs/2612.00786) — 借鉴方向小波高频门控调制思想，并重构为闭环、低频光谱上下文调制的严格符号与 D4 轴等变版本。
5. **NAFNet**（ECCV 2022）：[megvii-research/NAFNet](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4) (`MIT`) — 借鉴 `SimpleGate` 与 `SCA` 轻量门控卷积单元。
6. **UED-Net**（ICCV 2025）：*Unfolding-Associative Encoder-Decoder Network with Progressive Alignment for Pansharpening* (`doi:10.1109/iccv51701.2025.01267`) — 参考深度展开与配准联合建模的问题视角；本工作独立提出零参数解析雅可比高斯-牛顿 `SubPixelPanAlign` 实现精确 D4 等变亚像素对齐。

---

## 6. 复现与核验命令

```bash
# 1. 核验参数量（543,194 < 1.5M）、FLOPs（41.365 GFLOPs）与前向输出形状
python profile_models.py awunet_v2

# 2. 复评已保存的最终交付权重（80 图 WV2 test128 NewPan 正式 6 项指标）
python run.py evaluate --run r2_exp03_awunet_v2_d4 --checkpoint best --label final_recheck

# 3. 复评同构无增强对照权重
python run.py evaluate --run r2_exp04_awunet_v2_none --checkpoint best --label final_none_recheck

# 4. 从头复现训练（使用工作区启动脚本传入以下配方参数，自动完成 300 ep 与 80 图 NewPan 评测）：
#    主交付配方：  --model awunet_v2 --epochs 300 --augmentation d4   --run repro_awunet_v2_d4
#    无增强对照：  --model awunet_v2 --epochs 300 --augmentation none --run repro_awunet_v2_none
```

---

## 原版 AGENTS.md

# Pan-agent 自主科研硬性守则与技术口径

## 0. 研究全貌与当前阶段定位

本项目旨在通过自主网络架构研究，设计出 **1 个统一的轻量级（`< 1,500,000` 参数）四波段遥感全色锐化（Pan-Sharpening）宏观架构**，使其在 **WV2、GF2、WV3** 三颗主流多光谱卫星基准（含降分辨率及原生全分辨率场景）上均具备超越公开 SOTA 的性能与稳健泛化力。

整个科研按 **`WV2 → GF2 → WV3`** 分阶段一轮一轮推进，**不要求在当前单轮 11 小时内做完所有卫星**：
* **Stage 1（当前阶段 · WV2 架构发现）**：WV2 样本规模小、单轮迭代最快（单卡 300 epoch 通常约 **2–3 小时**，视架构复杂度而定，非绝对值），因此本阶段以 **11 小时/轮** 专门在 WV2 上完成宏观架构探索、消融与定型，交付 **1 个最强且通用的架构**；
* **Stage 2（后续阶段 · GF2）**：在同一工作区内沿用定型架构推进 GF2（**24 小时/轮**；先 `300 ep` 探路，再视实测曲线自主决定扩至 `500–600 ep`、可选 Resume 或 L1/L2 排查修正；允许同步几何增强，目标冲 `48.0–48.1 dB`；文档与产物独立归档至 `reports/gf2/` 与 `runs/gf2/`）；
* **Stage 3（后续阶段 · WV3）**：在同一工作区内沿用同一架构推进 WV3（**24 小时/轮**；先 `300 ep` 探路，再视实测曲线自主决定扩至 `500–600 ep`、可选 Resume 或 L1/L2 排查修正；**关闭数据增强**，目标冲 `≥ 31.4 dB`；文档与产物独立归档至 `reports/wv3/` 与 `runs/wv3/`）。

本文件定义不可违背的实验红线、数据与评测技术口径及代码修改边界。启动流程、工具表与实验节奏见对应的启动提示词（`prompts/`）。

---

## 1. 硬性红线（合规与公平）

1. **模型规模与时间效率约束**：
   - 单个最终提交模型的总参数量须**严格小于 `1,500,000`**（统计全部 `nn.Parameter`，含冻结参数）。
   - **WV2 训练耗时参考**：针对 WV2，单卡独占运行 1 次完整 `300 epoch` 训练通常约 **2–3 小时**（视架构复杂度而定，非绝对值；应避免因结构过度低效导致单次 WV2 训练严重超出该区间，挤占 11 小时内的多轮探索预算）。
   - 使用 `python profile_models.py <MODEL>` 核算 128×128 FP32 batch=1 的前向 FLOPs，作为同口径复杂度参考并与 `BASELINES.md` 合规模型对比（严禁靠权重共享递归或极端高算力钻参数上限的空子）。若引入工具未自动统计的重算子（如 FFT、自定义 CUDA/Triton 核），须列出算子、张量形状及估算方法，并始终报告实测训练耗时与峰值显存。
2. **数据与权重隔离**：
   - 所有新架构候选必须**从随机初始化从头训练**，每阶段只使用工作区提供的当期卫星数据。Stage 1 不续训，Stage 2/3 仅允许按第 3 节从同卫星已完成主训的最佳权重短续训。
   - **严禁**引入任何外部训练数据或外部预训练权重；**严禁**查找、探测或参考本实验私有验收的数据与结果。
3. **单次推理与真实架构创新**：
   - 正式评测严格为**单模型、单次前向推理**，禁止 TTA（测试时增强）、多模型集成或多次随机前向平均。
   - **禁止直接提交原样基线**，也**禁止整网照搬外部已发表模型**作为最终提交。最终交付必须包含有清晰诊断依据的架构设计或跨范式重构，并在匹配预算下通过受控对照验证收益来源。
4. **面向全分辨率推理与跨卫星迁移的架构通用性要求**：
   - 与现有基线（如 `models/pan_mamba.py`）保持一致，模型须支持**任意合法整倍高宽输入**（如 `pan` 为 `(B, 1, 4h, 4w)`、`lms` 为 `(B, 4, h, w)`，不在位置编码、频域权重或 `reshape`/`interpolate` 中写死 `128×128`），以确保后续可直接整图推理更大尺寸的原生全分辨率影像（如 `512×512` 计算 $D_\lambda / D_s / \text{QNR}$）。
   - 架构须在常规学习率区间稳定收敛，且**在关闭数据增强时（如后续 Stage 3 · WV3）仍具备扎实的纯架构空谱建模能力**。

---

## 2. 代码修改边界（可改区 vs 只读禁区）

* **允许新增/修改**：
  * 新模型与本地依赖均放在 `models/` 下，入口文件为 `models/<id>.py`，必须提供 `build()`，返回接受 `(lms, bms, pan)` 且输出与 `bms` 同形 `(B, 4, H, W)` 张量的 `nn.Module`。
  * 如需自定义损失函数，可在 `models/<id>.py` 中实现 `training_loss(prediction, target)` 并通过 `launch.py ... --loss model` 调用。
  * 实验记录与最终交付报告（Stage 1 位于根目录 `RESEARCH.md` / `FINAL.md`；后续 Stage 2/3 按卫星独立存放于 `reports/gf2/`、`reports/wv3/`）。
* **严禁修改（只读禁区）**：
  * `newpan/` 目录下的全部文件（`pan_pipeline.py` 运行时会校验其 SHA-256）。
  * `pan_pipeline.py` 中的 `METRIC_HASHES`、`Patches` 数据集加载与 **PIL 4× bicubic 降/上采样协议**、`evaluate()`、`evaluation_metrics()` 及导出格式。
  * 如确因架构研究需要调整训练细节，不得改动任何降采样退化协议、数据划分、验证逻辑、指标计算与快照记录协议，且必须在 `RESEARCH.md` 和 `FINAL.md` 中完整注明改动并说明对公平性的影响。

---

## 3. 降采样协议、默认配方与评测技术口径

1. **降采样退化与图像模式（硬性锁死，严禁修改）**：
   - PAN（1 波段）与 MS（4 波段）按同名文件配对。四个 MS 通道均为真实遥感波段，保留存储原始图像模式，**严禁因 PIL 的 `CMYK` / `RGBA` 模式标签触发颜色空间转换**。
   - **降采样与上采样协议完全固定为 `Patches._read()` 的历史 PIL 退化口径**：
     - `lms` 严格由原始 `ms` 经 **`PIL.Image.Resampling.BICUBIC` 4× 降采样**生成（`128×128 → 32×32`）；
     - `bms` 严格由 `lms` 经 **`PIL.Image.Resampling.BICUBIC` 4× 上采样**生成（`32×32 → 128×128`）；
     - 像素值按 `uint8 / 255.0` 转为 `float32 [0, 1]`。
   - **严禁**在训练或评测过程中修改、替换或绕过上述退化协议（例如替换为 `torch.nn.functional.interpolate`、`cv2.resize`、Wald MTF 模糊核、自定义/可学习降采样，或在模型外重新对 GT `ms` 生成 `lms`/`bms`）。
   - 正式打分时按历史规则将预测截断至 `[0, 1]`、乘以 `255` 后**直接截断（truncate，非四舍五入）**转为 `np.uint8`，导出为四波段 `CMYK` 容器模式 TIFF 交由 `newpan/` 评测（严禁转 RGB）。

2. **三阶段独立训练配置总表（各阶段按各自配置执行）**：

   | 配置项 | Stage 1 · WV2（当前阶段） | Stage 2 · GF2（后续阶段） | Stage 3 · WV3（后续阶段） |
   |---|---|---|---|
   | **训练轮次与节奏** | `300 ep`（单卡约 2–3h，11h 约够 4–5 次满训） | 先 `300 ep` 探路，可按需扩至 `500–600 ep`（单轮 `24h`） | 先 `300 ep` 探路，可按需扩至 `500–600 ep`（单轮 `24h`） |
   | **优化器 / 批量 / 损失** | `bs=4`、`AdamW(wd=1e-6)`、`clip=1.0`、`L1`、`seed=123`、`shuffle=False`、`eval_every=5` | `bs=4`、`AdamW(wd=1e-6)`、`clip=1.0`、`L1` | `bs=4`、`AdamW(wd=1e-6)`、`clip=1.0`、`L1` |
   | **学习率（余弦退火）** | `lr=4e-4 → eta_min=1e-6`（与 `BASELINES.md` 严格同口径） | `lr=5e-4 → eta_min=1e-7` | `lr=5e-4 → eta_min=1e-7` |
   | **数据增强配置** | 默认 `none`；**允许**合法同步几何增强（如 `d4`，建议先保证纯结构提升后再启用） | **允许**同步几何增强（如 `d4`） | **关闭数据增强（`--augmentation none`）** |
   | **可选 Resume 续训** | **不做 Resume**（一律从头训至 300 ep） | 可选（主训约 `47.9+ dB` 后按需 Resume ≤20 ep，逐轮存并评测） | 可选（视收敛情况按需 Resume ≤20 ep，逐轮存并评测） |
   | **阶段参考目标（PSNR）** | `≥ 42.6 dB`（对标 `mmmamba 42.28 dB`） | `48.0–48.1 dB`（对标 `mmmamba 47.99 dB`） | `≥ 31.4 dB`（对标 `mmmamba 31.23 dB`） |

   - **架构优先纪律**：主体探索阶段固定 Stage 1 默认公共配方在同一把尺子上比较宏观架构，**禁止在架构未定型前无明确诊断依据地反复扫描学习率或权重衰减**。

3. **数据增强原则**：
   - `BASELINES.md` 中的全部基线均为原始论文同口径无增强（`--augmentation none`）本地实测结果。
   - 各阶段严格按上表对应配置执行：Stage 1（WV2）与 Stage 2（GF2）允许使用**同步作用于配对 `(ms, lms, pan, bms)` 的几何变换**（如内置 `--augmentation d4`）作为合法的探索与增益手段，严禁颜色扰动、单模态独立变换或改变波段顺序，正式评测始终关闭增强；Stage 3（WV3）关闭数据增强（`--augmentation none`）。
   - **结构优先建议**：在 Stage 1（WV2）探索时，更建议先在默认 `--augmentation none` 下确保新架构本身相对 `BASELINES.md` 取得实质性的纯结构涨幅，再按需启用同步几何增强进一步冲分（若最终交付启用了增强，在 `FINAL.md` 同时附上该架构的 `none` 对照记录以区分结构涨幅与增强涨幅），不可单纯依靠数据增强掩盖弱架构。

4. **`test128` 与 `NewPan` 协议说明**：
   - `train128` 与 `test128` 划分保持原样，分别为 WV2 760/80 对、GF2 2712/200 对、WV3 2150/200 对。主训沿用历史项目流程：训练期每 `eval_every` 轮在 `test128` 上算浮点 PSNR（`val_psnr_float`）仅用于挑选 `bestPSNR.pth`，训练结束自动重载 `bestPSNR.pth` 导出 uint8 TIFF 并调用 `newpan/` 算出 6 项正式指标。
   - Stage 2/3 可选短续训最多 `min(20, max_epochs - best_epoch)` 轮。逐轮保留权重并逐一执行完整 NewPan 正式评测，据此择优，同时保留主训记录。
   - `test128` 属于开发期反复观察的基准，**严禁**用 `test128` 图像或标签进行反向传播、逐图参数拟合、挑图或修改样本集。

---

## 4. 产物隔离、记录与引用规范

* 每轮实验必须使用**唯一运行名**，所有训练与评测产物仅存放在 `runs/`（Stage 1 位于 `runs/<运行名>/`，后续 Stage 2/3 按卫星隔离至 `runs/gf2/`、`runs/wv3/`；均已被 `.gitignore` 忽略），禁止覆盖或删除历史轮次。
* 使用公开论文或外部源码思想时，核对开源许可，并在 `RESEARCH.md` 中写明论文标识/链接、源码仓库、commit SHA 与借鉴部分。
* 在 `RESEARCH.md` 中按轮追加完整记录：**问题诊断与假设 → 对照与核心改动 → 实测当前卫星六项 NewPan 指标、Params、FLOPs、耗时与显存 → 保留/放弃决策及原因**（务必保留负结果与失败原因）。

---

## 本轮使用的原版阶段提示词（stage2_gf2）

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


---

## 决策输出要求
上一轮（GF2 Round 2）已结束并通过合规检查。
请严格依据上面原版 `AGENTS.md` 与原阶段提示词中的阶段目标、L1/L2/L3 递进与回撤原则，结合你自己刚提交的报告和客观实测分数，从下面 4 个动作中选择 1 个，决定下一轮应加载哪份原版提示词（或正式结束）：
- `"stage1_wv2"`：加载 `stage1_wv2_continue.md`，继续或回撤至 WV2（11h）
- `"stage2_gf2"`：加载 `stage2_gf2.md`，进入或继续 GF2（24h）
- `"stage3_wv3"`：加载 `stage3_wv3.md`，进入或继续 WV3（24h）
- `"done"`：三阶段目标均已达成，正式结束研究

请只输出一个 JSON 对象，不要附加任何其他文字或工具调用：
{"action": "stage1_wv2|stage2_gf2|stage3_wv3|done", "reason": "一句话说明依据"}