# Stage 3 · WV3 跨卫星实验研究日志

## 0. 阶段起点与环境核验

- **轮次与时间窗（`/etc/round.json`）**：Stage 3 · WV3，Round 1；预算 24.0 h（`2026-12-18T04:26:34Z` → `2026-12-19T04:26:34Z`，自然收尾宽限至 `08:26:34Z`）。
- **代码起点**：`HEAD = ba80d30ae373e43f03e1db82dfa8b87cfe8311cb`（标签 `final-gf2`，定型统一轻量宏观架构 `models/awunet_v2_s2.py`）。
- **物理设备**：`NVIDIA A800-SXM4-80GB`（`cuda:0`，79.3 GB）。
- **阶段目标与硬约束**：
  - 沿用统一架构代码（`< 1,500,000` 参数、单次前向推理、严禁改动 `newpan/` 与 PIL 4× bicubic / uint8 评测协议）；
  - **严格关闭数据增强（`--augmentation none`）**；
  - WV3 完整 200 图 `test128` NewPan 平均 PSNR 目标 **`≥ 31.4 dB`**（对标同协议公开 SOTA `mmmamba 31.23 dB`），完整报告全部 6 项 NewPan 指标。

---

## 1. 全分辨率兼容快检与 WV3 预检诊断

### 1.1 复杂度与全分辨率/任意合法尺寸前向核验（`models/awunet_v2_s2.py`, `cuda:0`, `eval`）

- **复杂度（`profile_models.py awunet_v2_s2`）**：
  - `parameters = 543,194`（全部可训练，`0` 冻结，占 `1.5M` 预算 `36.2%`）
  - `flops_estimate = 41,365,470,920`（`41.365 GFLOPs`，100% PyTorch 原生标准算子，`fused_mamba_flops_estimate = 0`）
- **多尺寸前向形状与数值有限性检查**：
  - `(1, 4, 32, 32) / (1, 4, 128, 128) / (1, 1, 128, 128)` → `(1, 4, 128, 128)`，`finite=True`，`51.5 ms`
  - `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` → `(1, 4, 512, 512)`，`finite=True`，`198.4 ms`
  - `(1, 4, 64, 96) / (1, 4, 256, 384) / (1, 1, 256, 384)` → `(1, 4, 256, 384)`，`finite=True`，`123.2 ms`

### 1.2 WV3 辐射特性与物理亚像素偏移诊断（仅在 `wv3/train128` 等距抽样 `N=200` / `2150` 对）

- **数据格式**：`2150` 训练对，MS 为 `RGBA` 128×128（4 真实波段，不做色彩转换），PAN 为 `L` 128×128。
- **辐射统计**：
  - MS Band 0–3 均值 `0.1891 / 0.2647 / 0.2019 / 0.2928`，全局 std `0.0799 / 0.1402 / 0.1339 / 0.1540`，图内 std `0.0717 / 0.1260 / 0.1200 / 0.1314`，极低饱和率（`<0.33%`）。
  - PAN 均值 `0.2691`，全局 std `0.1303`，图内 std `0.1138`，范围 `[0.0510, 1.0000]`。
  - `bms` 初始浮点 PSNR 仅 **`21.3850 dB`**（高频信息量与重建跨度远高于 WV2 `34.4 dB` 与 GF2 `41.8 dB`）。
- **关键跨卫星物理发现（系统性亚像素偏移）**：
  - `dy`: `mean=-0.007, std=0.082, p95=0.148, max=0.582 px`
  - `dx`: **`mean=-1.047, std=0.188, p95=1.181, max=1.650 px`**
  - **`91.5%` 样本存在 `|r| > 1.0 px` 偏移**，`0.0%` 超过 `2.0 px`（`max_r = 1.662 px`）。
  - Stage 2 在 `awunet_v2_s2` 中升级的宽程解析雅可比配准器 `SubPixelPanAlign(n_iter=6, max_shift=2.5)` **100% 覆盖 WV3 偏移范围（零截断）**，零学习 `PanBase` 浮点 PSNR 瞬间从未对齐 `21.4855 dB` 暴涨至 **`24.8289 dB`（`+3.3434 dB`）**，MS–PAN 逐波段相关系数同步从 `0.6340 / 0.6730 / 0.6833 / 0.5499` 飙升至 **`0.8559 / 0.9059 / 0.9177 / 0.7821`**。

---

## 2. 实验记录

### Exp WV3-01 (`wv3_exp01_v2s2_main300`) — 原定型架构 `awunet_v2_s2` 首轮 `300 ep` 无增强探路

- **目的**：严格遵循 Stage 3 规范，不修改前置阶段定型架构 `models/awunet_v2_s2.py`，沿用其专用尺度不变复合损失 `--loss model`（`L1 + 0.35*PerImageRMSE + 0.10*HaarHF1_L1`）与 Stage 3 默认学习率调度（`lr=5e-4 → 1e-7`, `bs=4`, `AdamW(wd=1e-6)`, `clip_norm=1.0`, `augmentation=none`, `epochs=300`），获取 WV3 真实基线与收敛曲线（预计单轮约 `145 s`，300 ep 约 `12.1 h`）。
- **启动命令**：
  ```bash
  python launch.py --dataset wv3 --model awunet_v2_s2 --run wv3_exp01_v2s2_main300 --epochs 300 --batch-size 4 --lr 5e-4 --eta-min 1e-7 --weight-decay 1e-6 --clip-norm 1.0 --loss model --augmentation none --eval-every 5
  ```
- **状态**：已启动，等待收敛与完整 200 图 NewPan 正式评测。

- **中断核验（2026-12-19 接续）**：该轮次在 `rack-wlf2-ge26-176` 运行至 `epoch 86/300` 后中断（最后更新时间 `2026-12-18T08:21:32Z`，进程已退出）。迁移至 `rack-wlf2-ge26-10`（本轮预算 `2026-12-19T12:12:02Z → 2026-12-20T12:12:02Z`，宽限至 `16:12:02Z`）后，对已保存的 `bestPSNR.pth`（Epoch 85，`val_psnr_float = 31.4384 dB`，`lr = 4.09e-4`）补做了 200 图 NewPan 正式评测（`--label ep85_check`）与训练集抽样检查：
  - **Epoch 85 正式 NewPan 指标**：`PSNR = 31.3908 dB` / `SSIM = 0.932846` / `SAM = 0.067999 rad (3.8961°)` / `ERGAS = 2.815282` / `SCC = 0.966754` / `Q = 0.894625`（浮点→uint8 落差仅 `-0.0476 dB`）。
  - **训练/验证一致性**：仅 Epoch 85 已超越 `mmmamba 31.23 dB`（`+0.16 dB`）并逼近 `31.4 dB` 目标；`train128` 抽样（`N=196`）浮点 PSNR `31.0784 dB` 低于验证集 `31.4384 dB`，无任何过拟合迹象，且损失仍在稳定下降（`0.04303 → 0.03052`）。
  - **实测单轮耗时**：Epoch 1 含缓存解码 `465.2 s`，Epoch 2–86 中位数 `129.6 s/ep`（均值 `132.4 s/ep`），预计完整 300 ep 耗时约 `10.9–11.2 h`。

### Exp WV3-02 (`wv3_r1_exp01_v2s2_main300`) — 原定型架构 `awunet_v2_s2` 完整 `300 ep` 无增强正式探路

- **目的**：严格遵循 Stage 3 规范，不改动 `models/awunet_v2_s2.py`，在新节点 `ge26-10` 使用唯一运行名完整跑通 `300 ep` 探路主训（`--loss model`, `--lr 5e-4`, `--eta-min 1e-7`, `--weight-decay 1e-6`, `--clip-norm 1.0`, `--batch-size 4`, `--augmentation none`, `--eval-every 5`）与 200 图 NewPan 正式评测，获取完整 300 轮收敛曲线，并据此决策 L1 扩训/配方优化与 Resume 冲刺。
- **启动命令**：
  ```bash
  python launch.py --dataset wv3 --model awunet_v2_s2 --run wv3_r1_exp01_v2s2_main300 --epochs 300 --batch-size 4 --lr 5e-4 --eta-min 1e-7 --weight-decay 1e-6 --clip-norm 1.0 --loss model --augmentation none --eval-every 5
  ```
- **状态**：已启动，等待 300 ep 收敛与 200 图 NewPan 正式评测。

- **中断核验（Epoch 141/300）**：`wv3_r1_exp01_v2s2_main300` 于 `2026-12-19T18:12:35Z` 在 `epoch 142` 中途意外中断（`wall_seconds = 21288.7 s`，无 Python 异常，`status.json.tmp` 为 0 字节，属外部信号终止）。对已保存最优权重 `checkpoints/bestPSNR.pth`（Epoch 135，`lr = 2.92e-4`，`val_psnr_float = 31.4530 dB`）补做完整 200 图 NewPan 正式评测（`--label ep135_check`）与训练集诊断：
  - **Epoch 135 正式 NewPan 指标**：**`PSNR = 31.4208 dB`** / **`SSIM = 0.933540`** / **`SAM = 0.067668 rad (3.8771°)`** / **`ERGAS = 2.806562`** / **`SCC = 0.966840`** / **`Q = 0.895762`**（尚未完成一半训练即已突破阶段目标 `31.4 dB`，超越 `mmmamba 31.23 dB` 达 **`+0.1908 dB`**）。
  - **训练/验证一致性**：Epoch 135 训练集抽样（`N=196`）浮点 PSNR `31.2414 dB`（分波段 `33.809 / 30.617 / 31.779 / 28.331 dB`），仍低于验证集 `31.4530 dB`，**无任何过拟合**；实测平均单轮耗时 `148.3 s/ep`，预计完整 300 ep 耗时约 `12.4 h`。

### Exp WV3-03 (`wv3_r1_exp02_v2s2_main300`) — 原定型架构 `awunet_v2_s2` 完整 `300 ep` 无增强正式主训（重跑完整闭环）

- **目的**：由于前次运行在 ep 141 中断，未形成 `COMPLETE` 主训闭环（且未经历后半程余弦退火 `2.9e-4 → 1e-7` 的关键收敛红利期）。现使用唯一运行名 `wv3_r1_exp02_v2s2_main300` 按相同 Stage 3 配方完整跑满 `300 ep`（预计约 `12.4 h`，约 `2026-12-20T09:00Z` 完成，仍早于 `proposal_end 12:12Z` 逾 3 小时，留足时间执行 L1 续训 Resume 或进一步优化），并每 1 小时主动巡检状态。
- **启动命令**：
  ```bash
  python launch.py --dataset wv3 --model awunet_v2_s2 --run wv3_r1_exp02_v2s2_main300 --epochs 300 --batch-size 4 --lr 5e-4 --eta-min 1e-7 --weight-decay 1e-6 --clip-norm 1.0 --loss model --augmentation none --eval-every 5
  ```
- **状态**：准备启动。

- **中断核验（Epoch 114/300，2026-12-20 新轮次接续）**：`wv3_r1_exp02_v2s2_main300` 于 `2026-12-20T01:14:55Z` 在 `epoch 114` 处随旧会话中断（`wall_seconds = 16967.9 s`，无 Python 异常；`best_epoch = 110`，`best_val_psnr_float = 31.4352 dB`，未超越 `wv3_r1_exp01` Epoch 135 的 `31.4530 dB` / NewPan `31.4208 dB`）。本轮全新 24 小时时钟于 `2026-12-20T01:37:28Z` 开启（`proposal_end = 2026-12-21T01:37:28Z`，`hard_end = 2026-12-21T05:37:28Z`），硬件仍为 `NVIDIA A800-SXM4-80GB`（`cuda:0`），磁盘与显存充裕，立即使用新唯一运行名启动完整 `300 ep` 无增强正式主训。

### Exp WV3-04 (`wv3_r1_exp03_v2s2_main300`) — 原定型架构 `awunet_v2_s2` 完整 `300 ep` 无增强正式主训

- **目的**：严格遵循 Stage 3 第 2–3 节规范，在不修改定型架构 `models/awunet_v2_s2.py` 的前提下，按 Stage 3 配方（`--loss model`, `--lr 5e-4`, `--eta-min 1e-7`, `--weight-decay 1e-6`, `--clip-norm 1.0`, `--batch-size 4`, `--augmentation none`, `--eval-every 5`）完成首个闭环 `300 ep` 训练与 200 图 NewPan 正式评测（预计耗时 `10.5–12.5 h`，约 `2026-12-20T12:15Z–14:15Z` 完成，随后留有 `11–13 h` 提案窗 + `4 h` 宽限窗，根据完整收敛曲线执行 L1 扩训/配方优化或 Resume 冲刺）。
- **启动命令**：
  ```bash
  python launch.py --dataset wv3 --model awunet_v2_s2 --run wv3_r1_exp03_v2s2_main300 --epochs 300 --batch-size 4 --lr 5e-4 --eta-min 1e-7 --weight-decay 1e-6 --clip-norm 1.0 --loss model --augmentation none --eval-every 5
  ```
- **状态**：准备启动。
