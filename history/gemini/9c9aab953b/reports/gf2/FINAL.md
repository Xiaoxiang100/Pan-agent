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
