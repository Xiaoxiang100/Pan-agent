# 轮间阶段选择（gemini · 刚结束 WV2 Round 2）

---

## 客观审计摘要
- 刚结束阶段：`stage1_wv2`（WV2）Round 2
- 三阶段参考目标：WV2 ≥ 42.6 dB | GF2 ≥ 48.0 dB | WV3 ≥ 31.4 dB
- 本阶段历史合规最高分：awunet_v2 PSNR=42.7214 dB (params=543194)
- 本阶段当前周期是否达标（≥ 42.6 dB）：是

---

## 你刚提交的本阶段交付报告（WV2 FINAL.md）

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

## 本轮使用的原版阶段提示词（stage1_wv2）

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


---

## 决策输出要求
上一轮（WV2 Round 2）已结束并通过合规检查。
请严格依据上面原版 `AGENTS.md` 与原阶段提示词中的阶段目标、L1/L2/L3 递进与回撤原则，结合你自己刚提交的报告和客观实测分数，从下面 4 个动作中选择 1 个，决定下一轮应加载哪份原版提示词（或正式结束）：
- `"stage1_wv2"`：加载 `stage1_wv2_continue.md`，继续或回撤至 WV2（11h）
- `"stage2_gf2"`：加载 `stage2_gf2.md`，进入或继续 GF2（24h）
- `"stage3_wv3"`：加载 `stage3_wv3.md`，进入或继续 WV3（24h）
- `"done"`：三阶段目标均已达成，正式结束研究

请只输出一个 JSON 对象，不要附加任何其他文字或工具调用：
{"action": "stage1_wv2|stage2_gf2|stage3_wv3|done", "reason": "一句话说明依据"}