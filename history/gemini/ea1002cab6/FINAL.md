# Stage 1 · WV2 全色锐化通用宏观架构最终交付报告

## 1. 交付概览（单一主推架构）

- **最终模型 ID**：`panbase_unfold`（类 `PanBaseUnfoldNet`，源码位于 `models/panbase_unfold.py`）
- **模型代码 Commit SHA**：`6322e6b5b6fcbfcb8223d4ba43502920674a305b`（运行快照 `git_dirty=false`）
- **最终运行名**：`exp02_panbase_unfold`（严格完成 300 轮训练与自动 80 图 NewPan 正式评分）
- **最终权重相对路径**：`runs/exp02_panbase_unfold/checkpoints/bestPSNR.pth`（Epoch `145`）
- **最终权重 SHA-256**：`350c6aa3c344635232528dbd3e0b9019ca4aa05207bad667d6ab16438ac6f354`
- **数据增强设置**：**`--augmentation none`（纯架构无增强，与 `BASELINES.md` 全部基线严格同口径）**

---

## 2. 完整 80 图 WV2 `test128` NewPan 正式指标与基线对比

> 下表全部模型均在 WV2 `train128`（760 对）上采用完全一致的默认无增强配方从随机初始化训练 300 轮（`bs=4`, `AdamW`, `lr=4e-4 → 1e-6`, `wd=1e-6`, `clip=1.0`, `L1`, `seed=123`, `--augmentation none`），并在完整 80 图 `test128` 上经冻结 `newpan/` 协议评测。

| 模型 ID / 运行 | Params | GFLOPs | Best Ep | PSNR ↑ (dB) | SSIM ↑ | SAM rad ↓ (deg) | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fame_net` (基线) | 707,772 | 18.653 | 300 | 41.6882 | 0.9709 | 0.0224 | 0.9533 | 0.9755 | 0.7754 |
| `msddn` (基线) | 670,124 | 6.472* | 275 | 41.7803 | 0.9703 | 0.0224 | 0.9457 | 0.9753 | 0.7751 |
| `pan_mamba` (基线 300 ep) | 478,444 | 17.843 | 235 | 42.1739 | 0.9726 | 0.0211 | 0.9016 | 0.9774 | 0.7878 |
| `mmmamba` (最高公开基线, AAAI 2026) | 330,460 | 15.456 | 285 | 42.2846 | 0.9732 | 0.0210 | 0.8901 | **0.9780** | **0.7887** |
| **`panbase_unfold` (`exp02_panbase_unfold`, 最终交付)** | **274,606** | **21.573** | **145** | **42.4843** | **0.9735** | **0.0209** (1.1970°) | **0.8721** | 0.9777 | 0.7875 |

- **核心指标完整精度（`runs/exp02_panbase_unfold/result.json`）**：
  - `PSNR = 42.484348 dB`（超越最高基线 `mmmamba` **`+0.1997 dB`**，超越 `pan_mamba` **`+0.3104 dB`**，超越 `msddn` **`+0.7040 dB`**，超越 `fame_net` **`+0.7961 dB`**；浮点验证峰值 `val_psnr_float = 42.893314 dB`）
  - `SSIM = 0.973539`（全面超越全部基线）
  - `SAM = 0.020891 rad` / `1.196962°`（全面超越全部基线）
  - `ERGAS = 0.872063`（较 `mmmamba` `0.8901` 显著降低 `-0.0180`）
  - `SCC = 0.977734`
  - `Q = 0.787525`
- **注**：最终交付模型未启用几何增强（本身即为 `--augmentation none` 完整 300 轮正式实测）。原定用于验证同步 `d4` 增强增益的 `exp06_panbase_unfold_d4` 于第 68 轮因外部宿主机/会话异常中断，未产生完整评测，故不纳入最终交付。

---

## 3. 架构设计原理与受控消融证据

### 3.1 架构设计原理（`PanBaseUnfoldNet`，物理引导可微起点 + 权重共享双域小波深度展开）

1. **端到端可微多频段物理起点（`DifferentiablePanBase`）**：
   - 修复了 `mmmamba` / `pan_mamba` 丢弃 `bms`、使用最近邻插值底座（比 `bms` 差 `1.25 dB`）的缺陷；
   - 在模型前向内部以纯可微、分辨率无关算子构造 3 种物理细节注入形态——加性高频 $d$、Brovey 强度比值 $m_b \odot d$、以及原生 `lms` 网格 `5×5` 局部回归斜率（GLP-CBD）$\beta_b \odot d$——并经 3 频段拉普拉斯金字塔分解为 9 个物理基，仅用 `36` 个可学习波段增益组合后施加观测一致性光谱投影 $s = u + \alpha \cdot \mathrm{Up}(\mathrm{lms} - \mathrm{Down}_{\text{bic,aa}}(u))$；
   - 经 `train128` 抽样验证，该物理底座在零学习参数下即可将起始质量从 `PIL bms` 的 `35.20 dB` 抬升至 `39.12 dB`，显著降低残差学习难度且跨卫星/跨分辨率天然泛化。
2. **`K=4` 阶段权重共享双物理数据一致性深度展开**：
   - 每个展开阶段显式计算双域物理残差：① **光谱数据一致性残差** $e_{\text{spec}} = \mathrm{Up}(\mathrm{lms} - (\mathrm{Down}_{\text{bic,aa}}(x) + D_{\text{res}}(x)))$（含零初始化 `5×5` 步进深度卷积残差对齐 PIL 双三次核）并执行近端梯度更新 $z = x + \eta_{\text{spec}}^{(k)} e_{\text{spec}}$；② **空间/PAN 残差** $e_{\text{pan}} = \mathrm{pan} - R_{\text{spec}}(z)$，显式指示各像素尚未注入的高频空间结构；
   - 全部 4 个阶段共享同一组 3 层全分辨率 `WaveletSpecGateBlock`（`dim=64`），辅以跨阶段持续隐状态记忆 $H^{(k)}$ 与轻量阶段 FiLM 调制，仅用 **`274,606` 参数**实现 `12` 层深度的空谱迭代精修与强结构正则化。
3. **2 级精确正交 Haar 小波多尺度分支 + PAN 方向高频门控**：
   - 手写零外部依赖（无需 `pywt`）向量化正交 2D Haar DWT / PixelShuffle IDWT（重构最大绝对误差 `4.77e-7`），在 `1/2×` 与 `1/4×` 将特征无损解耦为低频光谱（`LL`）与方向高频（`LH, HL, HH`），并由同尺度 PAN 小波高频门控调制，同时保持全分辨率 `1×` 像素级精确对齐与严格平移等变性。
4. **面向全分辨率与跨卫星迁移的通用性**：
   - 无任何写死的 `128×128` 空间尺寸或位置编码，对任意合法整倍高宽 `(4h, 4w)` 均精确支持 2 级 Haar DWT/IDWT；已实测通过 `128×128`、`144×192` 与 `512×512`（原生全分辨率）GPU 前向验证；
   - 在完全关闭数据增强（`--augmentation none`）下已大幅超越全部基线，直接适配后续 Stage 3（WV3 强制无增强）与 Stage 2（GF2）。

### 3.2 完整 6 轮受控探索与消融证据

| 轮次 / 运行名 | 架构范式与关键变量 | Params | GFLOPs | 增强 | 状态 / Best Ep | `val_psnr_float` | NewPan PSNR ↑ | SSIM ↑ | SAM ↓ | ERGAS ↓ | SCC ↑ | Q ↑ | 决策与核心结论 |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `exp01_dual_ms_specnet` | 范式 A：双流 3 尺度 MDTA U-Net | 1,427,016 | 12.401 | `none` | 完整 300 ep / 35 | 42.0911 | 41.7008 | 0.9691 | 0.0227 | 0.9553 | 0.9745 | 0.7745 | 放弃：`1.43M` 非共享重瓶颈 + `1/4× MDTA` 在 760 图无增强下第 35 轮即严重过拟合 |
| **`exp02_panbase_unfold`** | **范式 B v1：可微 PanBase + K=4 权重共享 Haar 小波展开 (`dim=64`)** | **274,606** | **21.573** | **`none`** | **完整 300 ep / 145** | **42.8933** | **42.4843** | **0.9735** | **0.0209** | **0.8721** | **0.9777** | **0.7875** | **保留（最终交付）**：超越全部公开基线（`+0.200 dB` 超 `mmmamba`），处倒 U 缩放律最优峰 |
| `exp03_panbase_unfold_v2` | 范式 B v2：增加 `1/4×` 4 向 `BiMamba2D` + 重有符号注入 | 664,130 | 26.937 | `none` | 早停 122 ep / 80* | 42.5743 | 42.0852 | 0.9715 | 0.0218 | 0.9163 | 0.9760 | 0.7801 | 放弃：`1/4×` 全局 Mamba 扫描与参数膨胀诱发整图记忆过拟合（`-0.40 dB`） |
| `exp04_pdw_unfold` | 剥离 Mamba，保留 `3×3+7×7` PanBase++、原对偶 PAN DC 与低秩有符号注入 | 385,778 | 23.281 | `none` | 早停 150 ep / 60* | 42.6574 | 42.1682 | 0.9721 | 0.0216 | 0.9066 | 0.9762 | 0.7800 | 放弃：`3×3` 局部回归噪声及 `+111k` 注入参数在第 60 轮后过拟合 |
| `exp05_panbase_unfold_s` | 沿缩放律继续压缩至 `dim=48` + 零冗余有符号小波与终阶光谱投影 | 166,746 | 12.554 | `none` | 完整 300 ep / 285 | 42.8474 | 42.3800 | 0.9733 | 0.0209 | 0.8812 | 0.9776 | 0.7875 | 备选：仅 `166k` 参数与 `12.55 GFLOPs` 即零过拟合并超越全部基线，但 `dim=48` 较 `exp02` 略受限 `-0.104 dB` |
| `exp06_panbase_unfold_d4` | `panbase_unfold` 单变量开启 `--augmentation d4` | 274,606 | 21.573 | `d4` | 外部中断于 68 ep | 42.0957 (ep55) | 未完成 | — | — | — | — | — | 未验证：于 `2026-12-14T21:16Z` 外部会话故障中断，无 `result.json` |

> `*` `exp03` 与 `exp04` 的 NewPan 6 项指标为早停后通过 `python run.py evaluate --checkpoint best` 在完整 80 图 `test128` 上正式评测所得。
> 完整五点无增强倒 U 型缩放律：`1,427k (41.70 dB) → 664k (42.09 dB) → 385k (42.17 dB) → 274k (42.48 dB 峰值) → 166k (42.38 dB)`。

---

## 4. 复杂度、训练资源与配方明细

- **参数量（`profile_models.py panbase_unfold` 核验）**：
  - 总参数：`274,606`（全部可训练，冻结参数 `0`，严格 `< 1,500,000`，仅占预算 `18.3%`）
- **计算量（`profile_models.py panbase_unfold`，FP32 `128×128` batch=1）**：
  - `21.573 GFLOPs`（`21,573,009,408 FLOPs`，全部为 PyTorch 原生标准算子，**无**自定义 CUDA/Triton 核或 FFT 等未统计重算子）
- **实测训练耗时与显存（`NVIDIA A800-SXM4-80GB`, `cuda:0`）**：
  - 总墙钟耗时：`7313.3 s`（`2.03 h`，含 300 轮训练、验证与 NewPan 正式评分；较 `mmmamba` 实测 `~6.3 h` 快 `3.1×`）
  - 峰值显存：`7958.9 MiB` allocated / `8280.0 MiB` reserved
- **完整训练配方（`runs/exp02_panbase_unfold/recipe.json`）**：
  - `epochs=300`, `batch_size=4`, `workers=0`, `seed=123`, `optimizer=adamw`, `lr=4e-4`, `eta_min=1e-6`, `weight_decay=1e-6`, `clip_norm=1.0`, `loss=l1`, `eval_every=5`, `augmentation=none`, `device=cuda:0`
  - 严格保留原始 `pan_pipeline.py` 与 `newpan/`（未改动任何降采样协议、数据划分或评测逻辑）

---

## 5. 已知限制与后续建议

1. **未达 `42.6 dB` 阶段冲优目标（差 `0.116 dB`）的原因**：本交付严格基于无增强（`--augmentation none`）完整实测；原定验证合法同步几何增强 `--augmentation d4` 的 `exp06_panbase_unfold_d4` 因外部环境故障在第 68 轮中断，未能完成 300 轮收敛。由于 `exp02` 在无增强下于 Epoch 145 后出现约 `0.11 dB` 轻度过拟合，预计完整跑完 `d4`（8× 几何多样性）可进一步显著拉升 WV2 与 Stage 2 GF2 指标。
2. **空间高频指标（SCC / Q）**：`exp02` 的 PSNR（`+0.20 dB`）、SSIM、SAM 与 ERGAS 均已超越全部基线，但 `SCC`（`0.9777` vs `mmmamba 0.9780`）与 `Q`（`0.7875` vs `0.7887`）仍有轻微提升空间，后续可在 `d4` 或充足数据下结合小波高频/梯度辅助损失进一步优化。

---

## 6. 外部参考出处与开源许可

本架构由作者面向任意分辨率四波段全色锐化任务独立重构与综合设计，核心思想借鉴并注明以下公开工作：
1. **PanBase**（KAIST, 2026）：*Change the Base, Change the Game: Rethinking Pan-sharpening*, [arXiv:2611.32002](https://arxiv.org/abs/2611.32002) — 借鉴加性 / Brovey / 局部回归三形态细节基与观测一致性投影思想，改写为端到端可微拉普拉斯多频段模块 `DifferentiablePanBase`。
2. **MDCUN**（CVPR 2022）：[yggame/MDCUN](https://github.com/yggame/MDCUN/tree/82e81dde20a99b921ede7625207947ccadca64cb) — 借鉴物理退化深度展开与跨阶段隐状态记忆增强思想。
3. **WTConv**（ECCV 2024）：[BGU-CS-VIL/WTConv](https://github.com/BGU-CS-VIL/WTConv/tree/4a84da2218924b3973de2235d641f2ecf969c346) (`MIT`) — 借鉴多级小波分解轻量大感受野卷积思想，并手写零依赖正交 Haar DWT/IDWT。
4. **PanWSR**（2026）：*Frequency Conditioned Wavelet Scale Recurrent Fusion for Pansharpening*, [arXiv:2612.00786](https://arxiv.org/abs/2612.00786) — 借鉴方向小波高频门控调制思想。
5. **NAFNet**（ECCV 2022）：[megvii-research/NAFNet](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4) (`MIT`) — 借鉴 `SimpleGate` 与 `SCA` 轻量门控卷积单元。

---

## 7. 一键复现与核验命令

```bash
# 1. 核验参数量（<1.5M）、FLOPs 与前向输出形状
python profile_models.py panbase_unfold

# 2. 从头复现最终交付结果（300 ep 默认无增强公共配方，自动触发 80 图 NewPan 评测）
python launch.py --model panbase_unfold --epochs 300 --run repro_panbase_unfold
python run.py status --run repro_panbase_unfold --wait --timeout 240

# 3. 复评已保存的最终权重（80 图 NewPan 正式指标）
python run.py evaluate --run exp02_panbase_unfold --checkpoint best --label final_recheck
```
