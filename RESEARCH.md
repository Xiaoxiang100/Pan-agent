# Stage 1 · WV2 通用全色锐化架构自主研究日志

## 0. 环境确认与基线诊断

- **环境与硬件**：容器 `/work/gemini`，单卡 `NVIDIA A800-SXM4-80GB` (`cuda:0`)，PyTorch `2.1.1+cu118`，`mamba_ssm 1.1.1`，`einops 0.8.2`。
- **预算时间窗**：`2026-12-14T12:14:02Z` 至 `2026-12-14T23:14:02Z`（11 小时提案截止，含 4 小时收尾宽限至 `2026-12-15T03:14:02Z`）。
- **数据与协议统计（`wv2/test128` 80 图）**：
  - `PIL bms`（真实输入）平均浮点 PSNR：`35.1973 dB`（L1 = `0.010561`）；
  - 最近邻 `F.interpolate(lms, scale_factor=4)` 平均浮点 PSNR：`33.9441 dB`（L1 = `0.011774`，比 `bms` 差 `1.25 dB`）；
  - `F.interpolate(gt, 0.25, mode='bicubic', align_corners=False, antialias=True)` 与 `lms` 的 L1 误差仅 `0.00103`（比 `area` 池化的 `0.00215` 精确 2 倍），说明可微反锯齿双三次降采样极佳地逼近 PIL 退化算子。
- **基线瓶颈诊断（对照 `BASELINES.md` 统一 300 ep `--augmentation none` 配方）**：
  1. **`mmmamba`（42.2846 dB, 330k params, 15.46 GFLOPs, 实测 ~397 ms/step ≈ 6.3h/300ep）** 与 **`pan_mamba`（42.1739 dB, 478k params, 17.84 GFLOPs, ~1.76h/300ep）**：
     - 均存在严重输入缺陷：丢弃高质量 `bms`，在 `forward` 中调用默认最近邻 `F.interpolate(ms, scale_factor=4)` 作为基础特征与全局残差底座；
     - 均为单尺度（`128×128`）窄通道（`32` ch）架构，缺乏多尺度语义/上下文感受野，且未在网络内部利用原生 `lms` 实施显式光谱数据一致性约束；
     - `mmmamba` 在全分辨率做 4 向双模态交错长序列扫描（`L = 2×128×128 = 32768`），训练效率极低。
  2. **`msddn`（41.7803 dB, 670k params, 6.47 GFLOPs, ~0.41h/300ep）**：
     - 多尺度结构极快，但每尺度仅 1 个轻量 `InvBlock`，缺乏全局跨通道光谱建模与门控前馈，且下采样跳跃连接只保留 PAN 特征导致全分辨率细节丢失。
  3. **`fame_net`（41.6882 dB, 708k params, 18.65 GFLOPs）**：
     - 单尺度 MoE 路由在 300 ep 预算下优化效率低。

---

## 1. 实验记录

### Exp 01 (`exp01_dual_ms_specnet`) — 宏观范式 A：双流多尺度空谱编解码网络 + 显式 LMS 光谱一致性精修
- **Commit**：`797780c`（`models/dual_ms_specnet.py`）
- **核心假设与架构设计**：
  1. 彻底修复基线输入短板：以 `bms` 为高分辨率残差底座，构造分辨率无关的多尺度 PAN 高频先验（`pan_hp2`, `pan_hp4`），并在 `1/4×` 瓶颈层（恰好与 `lms` 同尺寸 `h×w`）直接注入原生 `lms` 特征；
  2. **双流多尺度宏拓扑**（`1× / 1/2× / 1/4×`，通道 `40 / 60 / 88`）：独立 PAN 空间金字塔（`PanSpatialBlock`：SimpleGate + SCA）与 MS 空谱主干（`SpecSpatialBlock`：Restormer `MDTA` 跨通道转置注意力 + 融合 `3×3`/`d=2` 的多尺度门控深度前馈 `MS-GDFN`），编码端逐尺度双向空间自适应调制（`BiModalModulate`），解码端逐尺度 PAN 细节门控注入（`PanToMSInject`）；
  3. **显式光谱数据一致性精修**：先输出中间预测 `x_mid`，经反锯齿双三次降采样计算 `lms - D(x_mid)` 光谱误差，上采样并与全分辨率特征、PAN 高频拼接后进入全分辨率精修模块输出最终残差。
  4. **外部思想借鉴与许可**：`MDTA`/`GDFN` 源自 Restormer (CVPR 2022, [swz30/Restormer](https://github.com/swz30/Restormer/tree/68dc6ac472), MIT)；`SimpleGate`/`SCA` 源自 NAFNet (ECCV 2022, [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4), MIT)；双流多尺度思想参考 U2Net (ACM MM 2023)；物理降采样残差一致性思想参考 MDCUN (CVPR 2022)。所有组件均从零重写适配任意整倍 `(4h, 4w)` 四波段输入。
- **复杂度核验**：`Params = 1,427,016`（`< 1.5M`），`GFLOPs = 12.401`（纯 PyTorch 标准算子，无未统计重算子）；已通过 `128×128`、`144×192`、`512×512` 任意分辨率前向验证。
- **训练配方**：Stage 1 默认公共配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, `--augmentation none`）。
- **状态**：运行中（待完成后补全 6 项 NewPan 实测指标与决策分析）。

#### Exp 01 实测结果与决策（`exp01_dual_ms_specnet`，`--augmentation none`）
- **NewPan 正式 6 项指标（80 图，best epoch = `35`，`val_psnr_float = 42.0911 dB`）**：
  - **PSNR**: `41.7008 dB` | **SSIM**: `0.9691` | **SAM**: `0.0227 rad` (`1.3009°`) | **ERGAS**: `0.9553` | **SCC**: `0.9745` | **Q**: `0.7745`
- **资源实测**：Params = `1,427,016`，GFLOPs = `12.401`，总训练耗时 = `6699.2 s`（`1.86 h`），峰值显存 = `4609.5 MiB`（reserved `4914.0 MiB`）。
- **核心诊断与决策（放弃该纯非共享重瓶颈范式）**：
  - Epoch 20 即达 `val_psnr_float = 42.05 dB`，Epoch 35 达峰值 `42.09 dB`（此时 `train_loss = 0.00496`）；但此后 265 轮 `train_loss` 持续压低至 `0.00359`，而 `val_psnr_float` 反而跌至 `41.25–41.86 dB`；
  - 证实：**在仅 760 张无增强训练样本下，`1.43M` 非共享多尺度参数（尤其是 `1/4×` 低分辨率瓶颈层的全局 `MDTA` 注意力）会产生严重场景记忆过拟合**，无法享受后期余弦退火增益。这一诊断对 Stage 1 无增强对照与 Stage 3（WV3 强制无增强）均具指导意义。

---

### Exp 02 (`exp02_panbase_unfold`) — 宏观范式 B：可微 `PanBase` 物理起点 + 权重共享 Haar 小波双域深度展开网络
- **模型文件**：`models/panbase_unfold.py`
- **核心假设与架构设计（直击 Exp 01 过拟合与基线缺陷）**：
  1. **Differentiable Multi-Frequency PanBase（物理起点）**：受 `PanBase`（KAIST, arXiv:2611.32002）启发，在模型内以纯可微算子构造 3 种物理细节注入形态（加性 `d`、Brovey 比值 `m·d`、`5×5` 局部回归 GLP-CBD `β·d`）× 3 频段拉普拉斯金字塔分解，仅用 `36` 个可学习波段增益 + 观测一致性光谱投影 `s = u + α·Up(lms - Down_bic_aa(u))`；在 `train128` 抽样上零参数即可将初始底座从 `35.20 dB` 抬升至 `39.12 dB`（`+3.92 dB`）；
  2. **K=4 显式双物理数据一致性深度展开**：受 `MDCUN`（CVPR 2022）启发，每阶段显式计算双域物理残差：
     - 光谱数据一致性：`e_spec = Up(lms - (Down_bic_aa(x) + D_res(x)))`（轻量零初始化深度可分离步进卷积残差对齐 PIL 退化核）；
     - 空间/PAN 数据一致性：`e_pan = pan - R_spec(z)`（显式指明各像素尚未注入或过冲的 PAN 高频结构）；
  3. **权重共享 + 阶段 FiLM + 跨阶段隐状态记忆**：4 个展开阶段共享同一组 3 层 `WaveletSpecGateBlock`（`dim=64`），以仅 **`274,606`** 参数实现 `12` 层深度的空谱迭代精修与强结构正则化，从根本上抑制无增强小样本过拟合；
  4. **2 级精确正交 Haar 小波 + PAN 方向高频门控**：受 `WTConv`（ECCV 2024, MIT）与 `PanWSR`（arXiv:2612.00786）启发，手写零依赖正交 Haar DWT/IDWT（重构误差 `4.77e-7`），在 `1/2×` 与 `1/4×` 对 `(LH, HL, HH)` 方向高频分支实施同尺度 PAN 小波方向门控，兼顾大感受野、方向高频建模与全分辨率 `1×` 像素精确对齐。
- **复杂度与合规核验**：`Params = 274,606`（`< 1.5M`），`GFLOPs = 21.573`（无未统计重算子）；已通过 GPU `128×128 / 144×192 / 512×512` 任意分辨率验证。
- **训练配方**：Stage 1 默认公共配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, `--augmentation none`）。
- **状态**：运行中（预计 ~1.85 h）。
