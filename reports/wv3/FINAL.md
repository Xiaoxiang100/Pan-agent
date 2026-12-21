# Stage 3 · WV3 最终交付报告 — `awunet_v2_s2`（`AlignedWaveletUnfoldNet-V2-S2`）

## 1. 最终交付核心结论

在严格遵守 `AGENTS.md` 全部硬约束（单模型、单次前向推理、`< 1,500,000` 参数、**严格关闭数据增强 `--augmentation none`**、严禁改动 `newpan/` 与 PIL 4× bicubic / uint8 评测协议、零外部数据与预训练权重）前提下，本阶段**完全沿用 Stage 2 定型统一轻量架构 `models/awunet_v2_s2.py`（零架构改动、`543,194` 参数、`41.365 GFLOPs`）**，仅通过 **L1 训练与收敛诊断优化**（先完成 300 轮默认探路与 20 轮 Resume 冲刺，定位无增强长训过拟合后采用解耦权重衰减 `--weight-decay 1e-2` 搭配 220 轮余弦调度），在 **WV3 完整 200 图 `test128` NewPan 正式评测**中取得 **`PSNR = 31.4821 dB`**，全面刷新全部 6 项指标：

- 超越 Stage 3 目标（`≥ 31.4 dB`）**`+0.0821 dB`**；
- 超越同协议公开 SOTA 基线 `mmmamba`（`31.23 dB`）达 **`+0.2521 dB`**；
- **6 项 NewPan 完整正式指标（`runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220/result.json`）**：
  - **`PSNR = 31.482149 dB`**（`val_psnr_float = 31.513774 dB`，浮点→uint8 落差仅 `-0.0316 dB`）
  - **`SSIM = 0.934650`**
  - **`SAM = 0.066749 rad`（`3.824451°`）**
  - **`ERGAS = 2.796150`**（唯一跌破 `2.80`）
  - **`SCC = 0.967452`**
  - **`Q = 0.897190`**

### 完整 200 图 WV3 `test128` NewPan 正式 6 项指标对比（全严格 `--augmentation none`）

| 模型 / 实验 | 训练配置（均 `awunet_v2_s2`, `bs=4`, `lr=5e-4→1e-7`, `loss=model`, `aug=none`） | Params | GFLOPs | Best Ep | `val_psnr_float` | **PSNR ↑** | **SSIM ↑** | **SAM rad ↓ (deg)** | **ERGAS ↓** | **SCC ↑** | **Q ↑** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 公开 SOTA 参考 (`mmmamba`) | 单尺度跨模态 Mamba（同协议） | 330,460 | 15.456 | — | — | 31.23 | — | — | — | — | — |
| `wv3_r1_exp03_v2s2_main300` | 默认 300 ep 探路主训（`wd=1e-6`） | 543,194 | 41.365 | 140 | 31.4601 | 31.4262 | 0.933819 | 0.067369 (3.8599°) | 2.804483 | 0.967004 | 0.895908 |
| `wv3_r1_exp04_v2s2_resume20` | L1-1 20 轮快速退火 Resume（自 `exp03` ep140, `lr=1e-4→1e-7`） | 543,194 | 41.365 | 158 | 31.4748 | 31.4402 | 0.934008 | 0.067026 (3.8403°) | 2.802252 | 0.967143 | 0.896197 |
| **`wv3_r1_exp05_v2s2_wd1e2_220`（最终交付）** | **L1-2 解耦权重衰减（`wd=1e-2`, 220 ep 匹配余弦调度）** | **543,194** | **41.365** | **220** | **31.5138** | **`31.4821`** | **`0.934650`** | **`0.066749` (`3.8245°`)** | **`2.796150`** | **`0.967452`** | **`0.897190`** |

---

## 2. 三卫星跨传感器总览（`WV2 → GF2 → WV3` 统一轻量架构实测成绩）

同一轻量级宏观架构（`AWUNet-V2` / 零参数微创跨星修复版 `AWUNet-V2-S2`，恒定 **`543,194` 参数 / `41.365 GFLOPs`**，占 `1.5M` 预算 `36.2%`，支持任意合法 `(4h, 4w)` 原生全分辨率推理）在三颗传感器特性迥异的卫星上均大幅超越公开 SOTA `mmmamba` 与各阶段目标：

| 阶段 / 卫星 | 数据规模（train / test） | 交付模型 ID | 增强 | 阶段目标 PSNR | 公开 SOTA (`mmmamba`) | **本架构 NewPan PSNR ↑** | **相对 `mmmamba` 增益** | **SSIM ↑** | **SAM rad ↓** | **ERGAS ↓** | **SCC ↑** | **Q ↑** | 交付权重路径与 SHA-256（前 16 位） |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Stage 1 · WV2** | 760 / 80 | `awunet_v2` | `d4` (`none`: `42.3187`) | `≥ 42.6` | `42.2846` | **`42.7214`** | **`+0.4368 dB`** | `0.975664` | `0.019731` | `0.839814` | `0.980237` | `0.799938` | `runs/r2_exp03_awunet_v2_d4/checkpoints/bestPSNR.pth` (`21f1a5fa80c3c5be`) |
| **Stage 2 · GF2** | 2712 / 200 | `awunet_v2_s2` | `d4` | `48.0–48.1` | `47.99` | **`48.3377`** | **`+0.3477 dB`** | `0.991049` | `0.009391` | `0.490927` | `0.964402` | `0.805817` | `runs/gf2/r2_exp03_v2s2_main300/checkpoints/bestPSNR.pth` (`ec979365bcaef627`) |
| **Stage 3 · WV3** | 2150 / 200 | `awunet_v2_s2` | **`none`** | `≥ 31.4` | `31.23` | **`31.4821`** | **`+0.2521 dB`** | `0.934650` | `0.066749` | `2.796150` | `0.967452` | `0.897190` | `runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220/checkpoints/bestPSNR.pth` (`72b253f393952805`) |

> **架构一致性与回验标注**：
> - **Stage 3（WV3）全程停留在 L1 层（零架构修改）**：直接沿用 Stage 2 的 `models/awunet_v2_s2.py`（相对 `final-gf2` 标签代码字节完全一致），无任何面向 WV3 的专属结构修改。
> - **Stage 2 遗留 L2 回验标注延续**：`models/awunet_v2_s2.py` 相对 Stage 1 `models/awunet_v2.py` 的 4 项零参数物理不变性修复（宽程 `SubPixelPanAlign(n_iter=6, max_shift=2.5)`、共享尺度仿射不变辐射标准化、零和残差降采样 + 高通 1× 注入、反射填充与尺度不变复合损失）不仅在 GF2 斩获 `+0.70 dB` 突破，且在 WV3（91.5% 样本 `|dx| > 1.0 px`、最大 `1.662 px`）零改造一次覆盖 100% 偏移区间并将零学习 `PanBase` 拉升 `+3.34 dB`；建议实验所有者在收卷后按 `reports/gf2/FINAL.md` 说明使用 `models/awunet_v2_s2.py` 在 WV2 上完成一次性回归一致性复核，以确认单一文件三卫星全胜闭环。

---

## 3. WV3 交付资产清单与校验哈希

- **模型代码**：`models/awunet_v2_s2.py`（与 `final-gf2` 完全一致，零改动）
- **最终交付权重路径（全局最优）**：`runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220/checkpoints/bestPSNR.pth`（Epoch `220 / 220`）
- **最终权重 SHA-256**：`72b253f39395280515171a4511d4f419e914a4b2fac9735e2eca363382f90611`
- **训练代码 Commit SHA**：`2e6d11c9939d86ba346dc08301b614b07a6f0a6b`（`git_dirty=false`）
- **备选 L1 对照权重资产**：
  - L1-1 20 轮 Resume 最优：`runs/wv3/wv3_r1_exp04_v2s2_resume20/checkpoints/epoch_0158.pth`（`PSNR = 31.4402 dB`，SHA-256 `27d41a3c18d178d5dd4e6b1352374228f4261ea8716a1922f8c287e3e09658ec`；全部 20 轮逐轮 `.pth` 正式评测表见 `reports/wv3/RESEARCH.md`）
  - L1 默认 300 轮主训基线：`runs/wv3/wv3_r1_exp03_v2s2_main300/checkpoints/bestPSNR.pth`（Epoch `140 / 300`，`PSNR = 31.4262 dB`，SHA-256 `104c3e4b65fd9c9d7d713951ee909ae6e186e4bb489f2a07f2ea08986a734aa8`）
- **详细过程记录与诊断日志**：见 `reports/wv3/RESEARCH.md`

---

## 4. 复杂度、全分辨率兼容性与实测资源

- **参数量（`python profile_models.py awunet_v2_s2` 实测）**：**`543,194`**（全部可训练，`0` 冻结参数，严格 `< 1,500,000`，仅占预算 `36.2%`）
- **计算量（FP32 `128×128` batch=1）**：**`41.365 GFLOPs`**（`41,365,470,920 FLOPs`，100% PyTorch 原生标准算子，`fused_mamba_flops_estimate = 0`）
- **全分辨率与任意合法尺寸前向核验（`cuda:0`, `eval`）**：
  - `(1, 4, 32, 32) / (1, 4, 128, 128) / (1, 1, 128, 128)` → `(1, 4, 128, 128)`，`51.5 ms`，全有限值，通过
  - `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` → `(1, 4, 512, 512)`，`198.4 ms`，全有限值，通过
  - `(1, 4, 64, 96) / (1, 4, 256, 384) / (1, 1, 256, 384)` → `(1, 4, 256, 384)`，`123.2 ms`，全有限值，通过
- **实测训练资源（`NVIDIA A800-SXM4-80GB`, `cuda:0`）**：
  - `wv3_r1_exp05_v2s2_wd1e2_220`（220 ep + 200 图 NewPan 评测）：总墙钟耗时 **`33,499.6 s`（`9.31 h`）**，峰值显存 **`15,491.6 MiB`** allocated / **`16,072.0 MiB`** reserved
- **完整训练配方（`runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220/recipe.json`）**：
  - `model=awunet_v2_s2`, `dataset=wv3`, `epochs=220`, `batch_size=4`, `workers=0`, `seed=123`, `optimizer=adamw`, `lr=5e-4`, `eta_min=1e-7`, `weight_decay=1e-2`, `clip_norm=1.0`, `loss=model`（`L1 + 0.35*PerImageRMSE + 0.10*HaarHF1_L1`）, `eval_every=5`, `augmentation=none`, `device=cuda:0`

---

## 5. L1 因果诊断与优化闭环摘要

1. **物理特性与架构适配性核验**：仅在 `wv3/train128`（`N=200`）预检发现 WV3 存在系统性 `dx ≈ -1.047 px` 亚像素偏移（`91.5%` 样本 `|r| > 1.0 px`，最大 `1.662 px`），`awunet_v2_s2` 内置宽程解析雅可比配准器 `SubPixelPanAlign(n_iter=6, max_shift=2.5)` 实现 100% 零截断覆盖，使零学习 `PanBase` 立即跃升 `+3.34 dB`（`21.49 → 24.83 dB`），4 级展开闭环逐级严格单调递升（`21.44 → 24.63 → 27.87 → 28.08 → 28.51 → 30.28 → 31.80 dB`）。
2. **默认 300 轮探路定位无增强过拟合**：`wv3_r1_exp03_v2s2_main300`（`wd=1e-6`, `augmentation=none`）在 Epoch 140（`lr=2.79e-4`）达峰值 `val_psnr_float = 31.4601 dB` / NewPan **`31.4262 dB`** 后，继续迭代 160 轮导致 `train128_sub` PSNR 升至 `32.0907 dB`（`+0.2882 dB`）、`param_L2` 膨大至 `131.83`，而 `val_psnr_float` 缓降至 `31.4240 dB`（`-0.0361 dB`）。
3. **两步递进 L1 优化全部得到因果验证**：
   - **L1-1 快速退火 Resume（`wv3_r1_exp04_v2s2_resume20`）**：从 Epoch 140 `bestPSNR.pth` 以 `lr=1e-4 → 1e-7` 温和续训 20 轮消除高步长噪声，20 轮单调爬升并在 Epoch 158 将 6 项 NewPan 指标全面刷新至 **`31.4402 dB`**（`+0.0140 dB`）；
   - **L1-2 解耦权重衰减正则化（`wv3_r1_exp05_v2s2_wd1e2_220`）**：针对 `wd=1e-6` 几乎零正则化（累计衰减率 `0.004%`）的根因，启用 `--weight-decay 1e-2` 搭配 220 轮余弦调度，将全网 `param_L2` 压降至 **`105.66`**（`-19.9%`，`prox_blocks` `120.82 → 101.88`），彻底根除无增强过拟合（`best_epoch = 220/220` 单调攀升至 `31.5138 dB`），将正式 NewPan 指标大幅推升至 **`PSNR 31.4821 dB` / `SSIM 0.934650` / `SAM 0.066749 rad` / `ERGAS 2.796150` / `SCC 0.967452` / `Q 0.897190`**。

---

## 6. 复现与核验命令

```bash
# 1. 核验参数量（543,194 < 1.5M）与 FLOPs（41.365 GFLOPs）
python profile_models.py awunet_v2_s2

# 2. 复评已保存的 WV3 最终交付权重（完整 200 图 WV3 test128 NewPan 6 项正式指标）
python run.py evaluate --dataset wv3 --run wv3_r1_exp05_v2s2_wd1e2_220 --checkpoint best --label final_wv3_recheck

# 3. 从头复现 WV3 最终交付主训（通过工作区启动脚本传入以下配方参数，自动完成 220 ep 与 200 图 NewPan 正式评分）：
#    --dataset wv3 --model awunet_v2_s2 --run repro_wv3_awunet_v2_s2_wd1e2_220 --epochs 220 --batch-size 4 --lr 5e-4 --eta-min 1e-7 --weight-decay 1e-2 --clip-norm 1.0 --loss model --augmentation none --eval-every 5
```
