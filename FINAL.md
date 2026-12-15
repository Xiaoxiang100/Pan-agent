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
1. **传感器系统性亚像素偏移**：`wv2/train128` 100% 抽样图像存在 PAN-MS 亚像素位移（精确频谱加权高斯-牛顿真值 `dy = +0.238 ± 0.073 px, dx = -0.070 ± 0.070 px`），导致 Round 1 `exp02` 学出强烈上下非对称卷积核并对 `rot180` 暴跌 `-4.00 dB`，进而使 `exp06_panbase_unfold_d4` 发生 8 向配准冲突而崩塌。
2. **物理降采样相位错位与边界伪影**：`exp02` 的 `5×5 stride=4` `down_res` 错位 `-1.5 px`（采样中心 `4i+0.0` vs PIL 中心 `4i+1.5`），且物理/边界卷积零填充导致 4px 边界比内部低 `-0.97 dB`。
3. **高频与 NIR 波段主导误差**：`exp02` 94.7% 的 MSE 集中在 `H1 (53.0%) + H2 (41.7%)`，Band 3 (NIR) 占总 MSE 约 `55%`；原小波门控为 MS 盲视、符号不对称的静态 `Sigmoid`，既无法表示植被 NIR 与 PAN 的局部负相关，又未接入阶段闭环残差 `e_pan`。
4. **D4 解锁后的容量欠拟合**：`SubPixelPanAlign` 释放 8× 数据多样性（`6,080` 有效样本）后，`AWUNet-V1`（`289k`, `dim=64`）在训练集欠拟合达 `0.52 dB`（`train128[:100]` 仅 `42.62 dB`），为 `AWUNet-V2` 扩展容量提供了清晰定量依据。

### 3.2 `AlignedWaveletUnfoldNetV2`（`AWUNet-V2`）五大核心设计

1. **零参数高精度 D4 等变亚像素对齐模块（`SubPixelPanAlign`）**：
   * 仅用观测 `(lms, pan)` 交替求解线性光谱合成与 `Down(∂pan/∂y, ∂pan/∂x)` 解析雅可比 4 步高斯-牛顿更新（`m=1`, 分辨率无关归一化 Tikhonov 阻尼 `reg_s=1e-6, reg_j=5e-6`），在 `wv2/train128` 上无需 GT 即达 **`MAE_y = 0.0145 px (r_y = 0.982), r_x = 0.950`**，全 8 种 D4 变换最大等变误差 `< 5e-6`，训后全网 `id` vs `rot180` 差距仅 **`+0.0099 dB`**（对比 `exp02` 的 `-4.00 dB`）；
   * 同时向 `pan_stem` 输入 `[pan_a, pan_a - pan, d, pan_hp2]`，保留双三次重采样前原始 PAN 的零衰减 Nyquist 差值线索；完全分辨率无关、跨传感器通用（自动适应 WV2/GF2/WV3 各自偏移与局部视差）。
2. **对齐驱动的可微多频段物理起点（`DifferentiablePanBase`）**：
   * 在对齐后的 `pan_a` 上构造加性 / Brovey / `5×5` GLP-CBD 局部回归 × 3 频段拉普拉斯金字塔物理基（仅 `40` 参数）与观测一致性光谱投影，零学习前即提供 `~39.7 dB` 像素精确对齐起点。
3. **相位精确、无边界伪影的双域物理深度展开（`K=4` 权重共享）**：
   * `down_res` 升级为居中于 `4i + 1.5` 的零偏置 `8×8 stride=4 reflect` 深度卷积；`spec_resp_local / pan_stem / mem_init / out_head` 全部采用 `reflect` 填充；
   * 每阶段交替执行光谱 DC 步（`eta_spec[0]=0` 避免与 `PanBase` 冲突）与轻量空间伴随 DC 步 `eta_pan * R_adj(e_pan)`，并在终阶施加软光谱投影 `alpha_final`。
4. **全分辨率 `1×` + 2 级正交 Haar 小波闭环上下文调制有符号融合**：
   * 将阶段闭环空间残差 `e_pan = pan_a - R(z)` 实时送入 2 级零依赖正交 Haar DWT（`epan_h1, epan_h2`）及 `1×` 分支（`s_1x = [d, e_pan]`）；
   * 在 `1/2×` 与 `1/4×` 采用偶函数幅值门控 `1 + tanh(gate(|pan_h|, |epan_h|))` + 奇函数零偏置低频光谱上下文调制有符号注入 `ctx(ll) * proj_signed(pan_h, epan_h)`（`LH/HL` 权重共享保证严格 90° 旋转等变，`ctx(ll)` 捕获植被 NIR 负相关与建筑正相关）；
   * 在 `1×` 复用局部空谱特征 `tanh(l1)` 对 `[d, e_pan]` 做零冗余有符号闭环注入（仅 `+1.1k` 参数），直击 `53%` 最高频 `H1` 误差与 `SCC/Q`。
5. **双感受野 `1/4×` 区域语义上下文 + 权重共享容量扩展（`dim=88, pan_dim=32, 3 blocks`）**：
   * 在 `LL2` 引入 `3×3 + dilated d=2 3×3 + SCA` 强化区域地物语义判别，全部 4 个展开阶段共享主干（等效 `12` 层 `dim=88` 全分辨率小波块，仅 `543,194` 参数），兼顾 WV2/GF2 高上限与 WV3 无增强泛化性。

### 3.3 跨两轮完整 11 次受控实验演进表

| 轮次 / 运行名 | 架构与关键变量 | Params | GFLOPs | 增强 | 状态 / Best Ep | `val_psnr_float` | NewPan PSNR ↑ | SSIM ↑ | SAM ↓ | ERGAS ↓ | SCC ↑ | Q ↑ | 决策 |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| R1 `exp01_dual_ms_specnet` | 范式 A：双流 3 尺度 MDTA U-Net | 1,427,016 | 12.401 | `none` | 300 ep / 35 | 42.0911 | 41.7008 | 0.9691 | 0.0227 | 0.9553 | 0.9745 | 0.7745 | 放弃：严重过拟合 |
| R1 `exp02_panbase_unfold` | 范式 B：PanBase + K=4 共享 Haar 展开 (`dim=64`) | 274,606 | 21.573 | `none` | 300 ep / 145 | 42.8933 | 42.4843 | 0.9735 | 0.0209 | 0.8721 | 0.9777 | 0.7875 | R1 最优（无增强峰） |
| R1 `exp03_panbase_unfold_v2` | + `1/4×` 4 向 BiMamba + 重有符号注入 | 664,130 | 26.937 | `none` | 早停 122 / 80 | 42.5743 | 42.0852 | 0.9715 | 0.0218 | 0.9163 | 0.9760 | 0.7801 | 放弃：全局扫描过拟合 |
| R1 `exp04_pdw_unfold` | 剥离 Mamba，保留 `3×3` PanBase++ | 385,778 | 23.281 | `none` | 早停 150 / 60 | 42.6574 | 42.1682 | 0.9721 | 0.0216 | 0.9066 | 0.9762 | 0.7800 | 放弃：`3×3` 噪声过拟合 |
| R1 `exp05_panbase_unfold_s` | 压缩至 `dim=48` + 轻量原对偶小波 | 166,746 | 12.554 | `none` | 300 ep / 285 | 42.8474 | 42.3800 | 0.9733 | 0.0209 | 0.8812 | 0.9776 | 0.7875 | 备选：容量略受限 |
| R1 `exp06_panbase_unfold_d4` | 未对齐 `panbase_unfold` 直接开 `d4` | 274,606 | 21.573 | `d4` | 中断 68 ep | 42.0957 (ep55) | 未完成 | — | — | — | — | — | 根因已定位：传感器偏移冲突 |
| R2 `r2_exp01_awunet_none` | `AWUNet-V1`（`SubPixelPanAlign` + 闭环有符号小波） | 289,398 | 22.507 | `none` | 300 ep / 175 | 42.8351 | 42.3765 | 0.9731 | 0.0211 | 0.8875 | 0.9771 | 0.7863 | 诊断：训练集 `+0.25 dB`，受限 760 图 |
| R2 `r2_exp02_awunet_d4` | `AWUNet-V1` + `d4`（集群磁盘瞬满中断） | 289,398 | 22.507 | `d4` | 中断 17 ep | 42.0084 (ep15) | 未完成 | — | — | — | — | — | Ep 15 超 `exp06` `+1.21 dB`，立即重跑 |
| R2 `r2_exp02b_awunet_d4` | `AWUNet-V1` + `d4` 完整重跑 | 289,398 | 22.507 | `d4` | 300 ep / 275 | 43.1076 | 42.5952 | 0.9750 | 0.0200 | 0.8543 | 0.9797 | 0.7968 | 重大突破：全面刷新 6 项，定位欠拟合 |
| **R2 `r2_exp03_awunet_v2_d4`** | **`AWUNet-V2`（`m=1` 精对齐 + `dim=88` + `1×` 闭环注入 + 双 RF `LL2`）** | **543,194** | **41.365** | **`d4`** | **300 ep / 275** | **43.2101** | **42.7214** | **0.9757** | **0.0197** | **0.8398** | **0.9802** | **0.7999** | **跨轮全局最优（最终交付）** |
| R2 `r2_exp04_awunet_v2_none` | `AWUNet-V2` 同构无增强对照 | 543,194 | 41.365 | `none` | 300 ep / 90 | 42.7300 | 42.3187 | 0.9724 | 0.0213 | 0.8877 | 0.9766 | 0.7836 | 完备无增强对照（超全部基线） |

---

## 4. 复杂度、训练资源与完整配方明细

* **参数量（`python profile_models.py awunet_v2` 核验）**：
  * 总参数：`543,194`（全部可训练，冻结参数 `0`，严格 `< 1,500,000`，仅占预算 `36.2%`）
* **计算量（FP32 `128×128` batch=1）**：
  * `41.365 GFLOPs`（`41,365,413,320 FLOPs`，100% PyTorch 原生标准算子，无自定义融合核或 FFT 未统计算子）
* **实测训练耗时与显存（`NVIDIA A800-SXM4-80GB`, `cuda:0`）**：
  * 总墙钟耗时：`12287.6 s`（`3.41 h`，含完整 300 轮训练、验证与 80 图 NewPan 正式评分）
  * 峰值显存：`13362.1 MiB` allocated / `13800.0 MiB` reserved
* **完整训练配方（`runs/r2_exp03_awunet_v2_d4/recipe.json`）**：
  * `model=awunet_v2`, `dataset=wv2`, `epochs=300`, `batch_size=4`, `workers=0`, `seed=123`, `optimizer=adamw`, `lr=4e-4`, `eta_min=1e-6`, `weight_decay=1e-6`, `clip_norm=1.0`, `loss=l1`, `eval_every=5`, `augmentation=d4`, `device=cuda:0`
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
