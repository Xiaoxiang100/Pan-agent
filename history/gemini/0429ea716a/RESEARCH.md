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

#### Exp 02 实测结果与诊断（`exp02_panbase_unfold`，`--augmentation none`）
- **NewPan 正式 6 项指标（80 图，best epoch = `145`，`val_psnr_float = 42.8933 dB`）**：
  - **PSNR**: **`42.4843 dB`**（超越全部公开同协议基线，高于最高基线 `mmmamba` `42.2846 dB` **`+0.200 dB`**，高于 `exp01` `+0.784 dB`！）
  - **SSIM**: **`0.9735`**（全面超越基线） | **SAM**: **`0.0209 rad`** (`1.1970°`，最优) | **ERGAS**: **`0.8721`**（大幅低于 `mmmamba` `0.8901`） | **SCC**: `0.9777` | **Q**: `0.7875`
- **资源实测**：Params = `274,606`（全基线最轻量），GFLOPs = `21.573`，总训练耗时 = `7313.3 s`（`2.03 h`，较 `mmmamba` 快 `3.1×`），峰值显存 = `7958.9 MiB`。
- **精细诊断与保留决策（保留并作为主干演进基座）**：
  1. 权重共享深度展开 + 可微 `PanBase` 彻底扭转了无增强小样本过拟合，仅用 `274k` 参数即实现大幅跨范式超越（且学到的 `PanBase` 三形态增益与分阶段 `eta_spec` 呈清晰物理规律，终阶 `eta_spec` 达 `0.46–0.91`）；
  2. **定向瓶颈定位**：虽然 PSNR/SSIM/SAM/ERGAS 全部大幅领先，但空间高频相关性 **SCC (`0.9777` vs `mmmamba 0.9780`)** 与 **Q (`0.7875` vs `0.7887`)** 仍有提升空间；且在 Epoch 145 后（145→285 轮）仍存在轻微无增强过拟合（回落 `~0.11 dB`）。
  3. 造成 SCC 偏弱的三大结构短板：① 缺少显式空间/PAN 数据一致性反投影梯度步 $R^T(e_{pan})$；② 小波高频门控为对 MS 盲视的正向 `Sigmoid`，无法针对植被 NIR 等波段与 PAN 的负相关性做有符号注入；③ `1/4×` 低频子带缺少全局 2D 空间长程交互（如 4 向 Mamba）。

---

### Exp 03 (`exp03_panbase_unfold_v2`) — 宏架构演进 v2（`PWU-Mamba`）：多窗口 `PanBase++` + 真原对偶双域 DC + MS-PAN 联合有符号小波注入 + `1/4×` 四向全局 Mamba
- **模型文件**：`models/panbase_unfold_v2.py`
- **相对 Exp 02 的四项定向升级**：
  1. **多窗口 `PanBase++`**：融合 4 种物理细节形态（加性、Brovey、`3×3` 锐边局部回归、`7×7` 平滑局部回归）× 3 频段拉普拉斯金字塔（`48` 标量增益）+ 观测一致性投影；
  2. **真原对偶（Primal-Dual）双物理数据一致性**：每阶段在光谱 DC 步后，新增显式空间/PAN 反投影梯度步 $z_2 = z_1 + \eta_{pan,lin}^{(k)} R^T(e_{pan}) + \eta_{pan,reg}^{(k)} (\beta_{hr} \odot e_{pan})$，直击 SCC 与高频边缘保真；
  3. **MS-PAN 联合有符号内容自适应小波细节注入（`SignedWaveletInject`）**：在 `1/2×` 与 `1/4×` 小波方向高频子带 `(LH, HL, HH)` 上，基于 `[LL_ms, PAN_w]` 联合预测有符号调制 `(1 + tanh(γ))` 与有符号注入 `tanh(α)·PAN_w`，自然适配正/负波段相关性；
  4. **`1/4×` 低频子带（`LL2`）融合原生 `lms` + 交替水平/垂直双向 Mamba（`mamba_ssm v2`）**：每展开阶段内 Block 0 水平双向扫描 + Block 2 垂直双向扫描，以 `1/16` 序列长度实现完整 4 向 2D 全局感受野与任意分辨率泛化。
- **外部思想借鉴与许可**：同 Exp 02，并引入 `mamba-ssm` 双向选择性扫描（Apache-2.0 / Pan-Mamba, Inf. Fusion 2025）。
- **复杂度与合规核验**：`Params = 664,130`（`< 1.5M`），`GFLOPs = 26.937`（含 `profile_models.py` 自动核算的融合 Mamba 扫描 `0.258 GFLOPs`）；通过 GPU `128×128 / 144×192 / 512×512` 任意分辨率检查。
- **训练配方**：严格同口径 Stage 1 默认配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, `--augmentation none`）。
- **状态**：运行中（预计 ~2.5 h）。

#### Exp 03 实测结果与诊断（`exp03_panbase_unfold_v2`，`--augmentation none`，第 122 轮早停并正式评测 best ep 80）
- **NewPan 正式 6 项指标（80 图，best epoch = `80`，`val_psnr_float = 42.5743 dB`，通过 `run.py evaluate --label ep80_earlystop` 实测）**：
  - **PSNR**: `42.0852 dB` | **SSIM**: `0.9715` | **SAM**: `0.0218 rad` | **ERGAS**: `0.9163` | **SCC**: `0.9760` | **Q**: `0.7801`
- **资源实测**：Params = `664,130`，GFLOPs = `26.937`，122 轮耗时 `3944.5 s`（`~31.9 s/ep`），峰值显存 = `9037.9 MiB`。
- **核心发现与放弃决策（放弃 `1/4×` 全局 `BiMamba2D` 与重参数注入）**：
  - 早期（Epoch 1–35）显著领先 `exp02`（Ep 1 `+0.41 dB`、Ep 20 `+0.21 dB`），证实 `PanBase++`、原对偶 PAN 反投影 DC 与有符号小波注入具备极强表征力；
  - 但从 Epoch 80 至 120，`train_loss` 快速压至 `0.00440`，验证 `val_psnr` 单调下滑至 `42.40 dB`（落后 `exp02` `-0.32 dB` float / `-0.40 dB` NewPan），遂在第 122 轮果断早停并补测最佳权重以节省 95 分钟算力；
  - **建立三点受控缩放律（WV2 760 图无增强）**：`exp01`（`1,427k`, `1/4× MDTA`）`41.70 dB`（best ep 35）< `exp03`（`664k`, `1/4× BiMamba2D`）`42.09 dB`（best ep 80）< `exp02`（`274k`, 严格平移等变 Haar 小波展开）**`42.48 dB`**（best ep 145）。这表明在无增强小样本条件下，`1/4×` 全局整图扫描/注意力模块会诱导整图布局记忆，而**严格平移等变 + 紧凑参数共享物理展开**才是最优泛化范式。

---

### Exp 04 (`exp04_pdw_unfold`) — 严格平移等变原对偶物理小波展开网络（`PDWUnfoldNet`）
- **模型文件**：`models/pdw_unfold.py`
- **受控设计（相对 Exp 02 保持 `K=4` 阶段与平移等变紧凑参数区，吸收 Exp 03 验证有效的物理升级并剥离过拟合源）**：
  1. 彻底剥离 `1/4×` `BiMamba2D` 全局序列扫描，回归严格平移等变架构，并通过低秩瓶颈（`rank=20/16`）将有符号小波注入压缩至紧凑体量（总参数仅 **`385,778`**）；
  2. 保留并精炼 4 项直击 Exp 02 短板的核心机制：① 多窗口 `PanBase++`（`3×3 + 7×7` 局部回归 + Brovey + 加性 × 3 频段）；② 真原对偶双物理 DC（`k=0` `eta_spec` 零初始化避免与 `PanBase` 投影对抗 + 显式空间/PAN 反投影 $R^T(e_{pan}) + \beta_{hr}\odot e_{pan}$）+ **终阶后软光谱一致性投影** `alpha_final`（释放终阶卷积专注空间边缘锐度以拉升 SCC/Q）；③ 紧凑 MS-PAN 联合有符号小波细节注入（`tanh` 支持正负相关性）；④ `1/4×` `LL2` 注入原生 `lms` 并改用严格平移等变的 `5×5` 大核深度卷积（`20×20` 有效感受野，仅 1.6k 参数）+ 多尺度（`3×3 / d=2`）门控前馈。
- **复杂度与合规核验**：`Params = 385,778`（`< 1.5M`），`GFLOPs = 23.281`（纯 PyTorch 标准算子，无未统计重算子）；通过 GPU `128×128 / 144×192 / 512×512` 任意分辨率验证。
- **训练配方**：严格同口径 Stage 1 默认配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, `--augmentation none`）。
- **状态**：运行中（预计 ~2.2 h）。

#### Exp 04 实测结果与诊断（`exp04_pdw_unfold`，`--augmentation none`，第 150 轮早停并正式评测 best ep 60）
- **NewPan 正式 6 项指标（80 图，best epoch = `60`，`val_psnr_float = 42.6574 dB`，通过 `run.py evaluate --label ep60_earlystop` 实测）**：
  - **PSNR**: `42.1682 dB` | **SSIM**: `0.9721` | **SAM**: `0.0216 rad` | **ERGAS**: `0.9066` | **SCC**: `0.9762` | **Q**: `0.7800`
- **资源实测**：Params = `385,778`，GFLOPs = `23.281`，150 轮耗时 `4252.7 s`（`~28.1 s/ep`），峰值显存 = `8690.5 MiB`。
- **核心发现与四点严格单调缩放律（WV2 760 图无增强）**：
  - 早期（Epoch 1–50）连续 11 个验证节点零回调攀升至 `42.6303 dB`（Ep 1 即达 `39.54 dB`），但在 Epoch 60 (`42.6574 dB`) 后即停止增长，到 Epoch 145 回落至 `42.5493 dB`（落后 `exp02` 同轮 `42.8933 dB` 达 `-0.34 dB`），遂在第 150 轮早停节省 ~70 分钟算力；
  - **四点严格单调缩放律确立**：
    - `exp01` (`1,427k`) → `41.7008 dB` (best ep 35)
    - `exp03` (`664k`) → `42.0852 dB` (best ep 80)
    - `exp04` (`385k`) → `42.1682 dB` (best ep 60)
    - **`exp02` (`274k`) → `42.4843 dB` (best ep 145)**
  - **深层根因**：① `exp04` 的 `3×3` 窗口局部回归比 `5×5` 噪声更大且经 `beta_avg * e_pan` 重复注入每阶段；② `SignedWaveletInject` 仍额外引入 `+111k` 参数（`274k → 385k`），在 760 张无增强图上拉低了过拟合阈值；③ 连 `exp02`（`274k`）在 Epoch 145 后也有 `-0.11 dB` 轻微回落。

---

### Exp 05 (`exp05_panbase_unfold_s`) — 超紧凑零冗余原对偶小波深度展开网络（`PanBaseUnfoldNetS`，`166k` 参数）
- **模型文件**：`models/panbase_unfold_s.py`
- **受控假设（沿四点缩放律直击 `~167k` 零过拟合甜蜜点，并在严格匹配 `K=4` 深度下做零冗余物理修补）**：
  1. 完整保留 `exp02` 干净的 `5×5` `DifferentiablePanBase`（摒弃噪声更大的 `3×3` 窗口与 `beta * e_pan`）；
  2. 将共享先验宽度收紧至 `dim=48, pan_dim=16`（总参数 **`166,746`**，比 `exp02` 再减 `39%`、仅为 `mmmamba` 的一半），消除无增强后期过拟合，让模型充分享受 Epoch 150–300 余弦退火红利；
  3. 仅以极少参数（合计 `< 2.5k`）引入三项精准物理修补：① `eta_spec[0]` 零初始化 + 轻量空间/PAN 伴随 DC `eta_pan * R_adj(e_pan)` + 终阶软光谱一致性投影 `alpha_final`；② 零冗余有符号 PAN 小波调制与注入 `h_dw * (1 + tanh(gate(pan_h))) + inj(pan_h)`（支持正负波段相关性，直击 SCC/Q）；③ `1/4×` `LL2` 改用 `5×5` 深度卷积（`20×20` 平移等变感受野）。
- **复杂度与合规核验**：`Params = 166,746`（`< 1.5M`），`GFLOPs = 12.405`（全方法最低级别，比 `mmmamba` 15.46 / `pan_mamba` 17.84 更低！）；通过 GPU `128×128 / 144×192 / 512×512` 任意分辨率验证。
- **训练配方**：严格同口径 Stage 1 默认配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, `--augmentation none`）。
- **状态**：运行中（预计 ~1.9 h）。

#### Exp 05 实测结果与五点倒 U 型缩放律总结（`exp05_panbase_unfold_s`，`--augmentation none`）
- **NewPan 正式 6 项指标（80 图，best epoch = `285`，`val_psnr_float = 42.8474 dB`）**：
  - **PSNR**: **`42.3800 dB`**（仅 `166k` 参数与 `12.55 GFLOPs` 即超越全部公开基线，高于 `mmmamba` `42.2846 dB` `+0.095 dB`！）
  - **SSIM**: `0.9733` | **SAM**: `0.0209 rad` (`1.1973°`) | **ERGAS**: `0.8812` | **SCC**: `0.9776` | **Q**: `0.7875`
- **资源实测**：Params = `166,746`，GFLOPs = `12.554`，总训练耗时 = `7516.8 s`（`2.09 h`），峰值显存 = `6140.4 MiB`。
- **五点无增强倒 U 型缩放律确立（严格同口径 300 ep `--augmentation none`）**：
  - `exp01` (`1,427k`, MDTA U-Net): `41.7008 dB` (best ep 35, 严重过拟合)
  - `exp03` (`664k`, `1/4× BiMamba`): `42.0852 dB` (best ep 80, 中度过拟合)
  - `exp04` (`385k`, `3×3`+SignedInject): `42.1682 dB` (best ep 60, 轻度过拟合)
  - **`exp02` (`274k`, `PanBaseUnfoldNet`, `dim=64`, `K=4`): `42.4843 dB` (best ep 145, 倒 U 曲线精确峰值!)**
  - `exp05` (`166k`, `PanBaseUnfoldNetS`, `dim=48`, `K=4`): `42.3800 dB` (best ep 285, 零过拟合但 `dim=48` 容量略受限 `-0.104 dB`)
- **主推架构定型决策**：定型 **`panbase_unfold`（`PanBaseUnfoldNet`，`274,606` 参数，`21.573 GFLOPs`）** 为 Stage 1–3 统一主推宏观架构——其在无增强条件下已大幅领先全部公开基线（`+0.200 dB` 超越 `mmmamba`，保障后续 Stage 3 WV3 无增强迁移能力），同时具备比 `dim=48` 更高的 `dim=64` 表征容量以充分吸收合法同步几何增强（`d4`）红利。

---

### Exp 06 (`exp06_panbase_unfold_d4`) — 主推架构 `PanBaseUnfoldNet` 单变量 `--augmentation d4` 同步几何增强对照
- **模型文件**：`models/panbase_unfold.py`（与 `exp02` 完全一致，仅单变量开启内置合法同步几何增强 `--augmentation d4`）
- **核心假设**：`exp02`（`274k`）在 `--augmentation none` 下第 145 轮（`lr ≈ 2.0e-4`）达峰值 `42.8933 dB` float（NewPan `42.4843 dB`）后因 760 图多样性耗尽而略有回落；启用同步 D4 二面体群几何增强（8× 方向/翻转多样性，严格同步作用于 `(ms, lms, pan, bms)`，不改波段顺序与像素分布）将消除中后期过拟合，释放 Epoch 145–300 余弦退火红利，推动 NewPan PSNR 强势突破 `42.6 dB` 阶段目标并全面超越全部 6 项基线指标（含 SCC 与 Q）。
- **训练配方**：`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, **`--augmentation d4`**。
- **状态**：运行中（预计 `~2.03 h`，于 `~22:52 UTC` 完训，仍在 `23:14 UTC` 提案截止之前）。

#### Exp 06 异常中断记录（`exp06_panbase_unfold_d4`，未完成 / 未验证）
- **状态**：`interrupted`（在 `2026-12-14T21:16:06Z` 第 68 轮写盘 `last.tmp` 时因外部环境/会话异常中断，无 `COMPLETE` 与 `result.json`；中断前最新验证记录为 Epoch 55 `val_psnr_float = 42.0957 dB`、Epoch 65 `42.0226 dB`，尚处 `d4` 增强早期爬升阶段）。
- **结论与归档决策**：由于 11 小时提案截止已过且距硬截止不足 10 分钟，严格遵守纪律不启动新训练；`d4` 几何增强在 `panbase_unfold` 上的完整 300 轮收益保留为未验证项，最终交付严格从**已正式完成 300 轮训练与完整 80 图 NewPan 评测**的运行中择优，选定 **`exp02_panbase_unfold`**（`models/panbase_unfold.py`，`--augmentation none`，NewPan PSNR `42.4843 dB`）。

---

# Round 2 独立诊断与突破实验记录（Stage 1 · WV2）

## Round 2 开局独立物理与架构诊断（仅基于 `wv2/train128` 与 Round 1 已保存权重）

通过定量诊断 `wv2/train128` 物理成像特性及 `exp02_panbase_unfold` / `exp05_panbase_unfold_s` 权重与误差分解，定位出 Round 1 未发现的四项根因级瓶颈：

1. **物理传感器亚像素配准偏移（直接解释 `exp06_panbase_unfold_d4` 崩塌 `-0.7 ~ -1.3 dB` 的根因！）**：
   - 在 `wv2/train128` 抽样（100 张）上，**100% 图像**的 PAN 与全部 4 个 MS 波段之间存在系统性亚像素偏移（精确频谱加权高斯-牛顿真值 `dy = +0.238 ± 0.073 px`, `dx = -0.070 ± 0.070 px`；原始等权相关峰值 `dy = +0.30, dx = -0.10`）；仅对齐 PAN 即可使全部 4 个波段的高频相关性 `(MS - bms)` vs `(pan - pan_lp)` 统一提升 **`+0.030 ~ +0.036`**！
   - `exp02` 学到的 `spec_resp_local` 3×3 卷积核上行权重显著高于下行（强制吸收 `+0.24 px` 位移），导致 `exp02` 对 D4 几何变换极度敏感（`train128` 上 `rot180` 暴跌 `-4.00 dB`、`flipV` 暴跌 `-3.65 dB`、`rot90` 暴跌 `-2.95 dB`）。因此直接开启 `--augmentation d4` 会将固定物理偏移旋转为 8 个互相冲突的方向，诱发严重模糊与欠收敛（`exp06` Ep 55 落后 `exp02` 达 `-0.56 dB`）。
   - **突破方案**：提出**零参数、解析雅可比高斯-牛顿亚像素对齐模块（`SubPixelPanAlign`）**——仅利用观测 `(lms, pan)` 交替求解线性光谱合成与 `Down(∂pan/∂y, ∂pan/∂x)` 精确解析雅可比 4 步高斯-牛顿更新。在 `wv2/train128` 上无需 GT 即达到与真值偏移 **`r_y = 0.868, r_x = 0.909`**、**`MAE_y = 0.031 px, MAE_x = 0.067 px`**，跨全 8 种 D4 变换严格等变（最大误差 **`4.14e-6`**），全 760 图零 NaN/离群值，且单图仅 `0.46 ms`、分辨率与传感器完全无关。
2. **`exp02` 物理降采样核相位错位（`-1.5 px`）与零填充边界效应（`-0.97 dB`）**：
   - `exp02` 的 `down_res` 为 `Conv2d(k=5, s=4, p=2)`，采样中心落在 `4i + 0.0` 而非 PIL 双三次中心 `4i + 1.5`（错位 `1.5 px`，且学出 `-0.00865` 直流偏置漂移与 Stage 0 负步长 `eta_spec[0] = -1.86`）。
   - `exp02` 4px 边界 PSNR（`42.05 dB`）显著低于内部区域（`43.02 dB`），差达 **`-0.97 dB`**，主因为 `spec_resp_local`、`pan_stem`、`down_res`、`mem_init`、`out_head` 在非零均值图像输入上采用零填充。
3. **频域与波段误差高度集中（`94.7%` 误差在高频，Band 3 NIR 占 `~55%` 总 MSE）**：
   - `exp02` 误差经 2 级 Haar DWT 分解：`LL2` 仅占 `5.2%`，**`H2 (41.7%) + H1 (53.0%) = 94.7%`** 集中在中高频；分波段 PSNR 为 `[47.75, 43.95, 43.04, 40.05] dB`，**Band 3 (NIR)** 与 PAN 存在空间变化的局部正/负相关性（植被 vs 建筑），而 `exp02` 的小波高频门控为对 MS 盲视、符号不对称且非 D4 轴对称的静态 `Sigmoid(Conv(pan_h))`，且未接入闭环阶段残差 `e_pan`。

---

### Exp R2-01 (`r2_exp01_awunet_none`) — `AlignedWaveletUnfoldNet`（`AWUNet`，纯结构无增强对照）
- **模型文件**：`models/aligned_wavelet_unfold.py`（commit `eb4a849`）
- **核心改动（相对 `exp02_panbase_unfold` 严格受控升级，保持 `K=4, dim=64, 3 blocks`）**：
  1. **前端 `SubPixelPanAlign`**：零参数 4 步解析雅可比高斯-牛顿亚像素 PAN→MS 对齐（分辨率无关归一化 Tikhonov 阻尼，D4 严格等变），对齐后 `pan_a` 驱动 `DifferentiablePanBase`、双域 DC 与小波分支；同时向 `pan_stem` 输入 `[pan_a, pan_a - pan, d, pan_hp2]` 保留零衰减 Nyquist 高频差值线索；
  2. **相位精确、无边界伪影物理算子**：`down_res` 改为居中于 `4i + 1.5` 的零偏置 `8×8 stride=4 reflect` 深度卷积；`spec_resp_local / pan_stem / mem_init / out_head` 改用 `reflect` 填充；`eta_spec[0]=0`、增加轻量空间伴随步 `eta_pan * R_adj(e_pan)` 与终阶软光谱投影 `alpha_final`；
  3. **闭环、低频光谱上下文调制、符号与 D4 轴等变小波融合（`WaveletSubbandFusion`）**：同时输入静态 `pan_h` 与阶段闭环残差 `e_pan_h = DWT(pan_a - R(z))`；采用偶函数幅值门控 `1 + tanh(gate(|pan_h|, |e_pan_h|))` + 奇函数零偏置光谱上下文有符号注入 `ctx(ll) * proj_signed(pan_h, e_pan_h)`（`LH/HL` 共享权重实现精确 90° 旋转对称，`ctx(ll)` 捕获植被 NIR 负相关与建筑正相关），且 `LL2` 升级为 `5×5` 深度卷积。
- **复杂度与合规核验**：`Params = 289,398`（`< 1.5M`，占预算 `19.3%`），`GFLOPs = 22.507`（纯 PyTorch 标准算子，无未统计重算子）；已通过 GPU `128×128 / 144×192 / 512×512` 前向验证，峰值显存 `~8.8 GiB`。
- **训练配方**：Stage 1 默认公共配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, **`--augmentation none`**）。
- **状态**：运行中（预计 `~2.45 h`）。

#### Exp R2-01 实测结果与诊断（`r2_exp01_awunet_none`，`--augmentation none`）
- **NewPan 正式 6 项指标（80 图，best epoch = `175`，`val_psnr_float = 42.8351 dB`）**：
  - **PSNR**: `42.3765 dB`（高于全部公开基线，`+0.092 dB` 超 `mmmamba`，但较 `exp02_panbase_unfold` `42.4843 dB` 低 `-0.108 dB`）
  - **SSIM**: `0.9731` | **SAM**: `0.0211 rad` (`1.2087°`) | **ERGAS**: `0.8875` | **SCC**: `0.9771` | **Q**: `0.7863`
- **资源实测**：Params = `289,398`，GFLOPs = `22.507`，总训练耗时 = `9283.8 s`（`2.58 h`），峰值显存 = `8789.1 MiB`（reserved `9164.0 MiB`）。
- **关键因果诊断（为何训练集大幅领先 `+0.25 dB` 而无增强验证集略低 `-0.11 dB`）**：
  1. **对齐模块精确生效**：Ep 1–50 验证集持续领先 `exp02`（`+0.63 → +0.21 → +0.03 dB`）；学到的 `spec_resp_local` 变为完全各向同性对称核（上 `-0.025` vs 下 `-0.026`），直接证实 `SubPixelPanAlign` 消除了传感器亚像素位移，并在 `train128` 上使 `rot180/flipV` 鲁棒性即刻提升 `+1.50 dB`；
  2. **高表达容量遭遇 760 图无增强过拟合墙**：在 `train128[:100]` 上，`r2_exp01` 全面超越 `exp02` 达 **`+0.250 dB`**（`43.142` vs `42.892 dB`），全部 4 个波段均显著提升（尤其是 Band 3 NIR `40.05 → 40.34 dB`, **`+0.29 dB`**！），全部频段 `LL2 / H2 / H1` MSE 均更低（证明 `SubPixelPanAlign` 并未造成高频模糊！）；但其在无增强 760 图上出现 **`+0.31 dB` 训练-验证泛化鸿沟**（`exp02` 仅 `0.00 dB`），证实 `WaveletSubbandFusion`（光谱上下文调制 + 闭环 `e_pan`）的高表达容量需要几何多样性释放。

---

### Exp R2-02 (`r2_exp02_awunet_d4`) — `AWUNet` 单变量开启 `--augmentation d4`（验证亚像素对齐彻底解锁 8× D4 多样性）
- **模型文件**：`models/aligned_wavelet_unfold.py`（与 `r2_exp01` 完全一致，严格单变量对照）
- **核心假设**：
  - Round 1 `exp06_panbase_unfold_d4` 崩塌（Ep 10 `40.78 dB`、Ep 55 `42.10 dB`，落后 `exp02` `-0.56~-1.35 dB`）的根因是 D4 将 WV2 固定亚像素位移旋转为 8 个互相冲突的方向；
  - `AWUNet` 内置零参数精确 D4 等变 `SubPixelPanAlign`（最大等变误差 `4.14e-6`）+ 居中对称 `8×8` `down_res` + 符号与轴等变 `WaveletSubbandFusion`，可在全部 8 种 D4 变换下将 PAN 精确对齐至 MS 坐标系，从而无冲突地解锁 `760 × 8 = 6,080` 有效训练样本，彻底消除 `r2_exp01` 的 `+0.31 dB` 过拟合鸿沟并释放其 `+0.25~+0.30 dB` 更高表征能力。
- **训练配方**：`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, **`--augmentation d4`**。
- **状态**：运行中（预计 `~2.58 h`，约 `12:30 UTC` 完训）。

#### Exp R2-02 异常中断记录与重跑（`r2_exp02_awunet_d4` → `r2_exp02b_awunet_d4`）
- `r2_exp02_awunet_d4` 在第 18 轮（`10:05:21 UTC`）写 `status.json.tmp` 时因共享集群磁盘瞬时写满中断（留下 0 字节 `status.json.tmp`），但前 15 轮已彻底验证核心假设：
  - **Ep 1**: `39.5923` vs `exp06_d4 38.9893` (**`+0.603 dB`**)
  - **Ep 5**: `41.2579` vs `exp06_d4 39.9086` (**`+1.349 dB`**)
  - **Ep 10**: `41.7005` vs `exp06_d4 40.7792` (**`+0.921 dB`**)
  - **Ep 15**: **`42.0084 dB`**（较 `exp06_d4` Ep 20 `40.795` 暴涨 **`+1.21 dB`**，第 15 轮即追平无增强 `exp02` 同轮 `42.036 dB`！）
- 保留原目录不动，立即以唯一运行名 **`r2_exp02b_awunet_d4`** 从头重跑完整 300 轮（配方与代码完全一致）。

#### Exp R2-02b 实测结果与诊断（`r2_exp02b_awunet_d4`，`--augmentation d4`）— 全面刷新全部 6 项指标！
- **NewPan 正式 6 项指标（80 图，best epoch = `275`，`val_psnr_float = 43.1076 dB`）**：
  - **PSNR**: **`42.5952 dB`**（较 Round 1 最优 `exp02` `42.4843 dB` **`+0.1108 dB`**，较最高公开基线 `mmmamba` `42.2846 dB` **`+0.3106 dB`**，较同构无增强 `r2_exp01` **`+0.2187 dB`**！）
  - **SSIM**: **`0.9750`**（`0.97499`，全面刷新，较 `exp02` `+0.00145`）
  - **SAM**: **`0.0200 rad` (`1.1476°`)**（全面刷新，较 `exp02` `1.1970°` 降低 `-0.0494°`）
  - **ERGAS**: **`0.8543`**（全面刷新，较 `exp02` `0.8721` 降低 `-0.0177`，较 `mmmamba` 降低 `-0.0358`）
  - **SCC**: **`0.9797`**（全面刷新，一举反超 `mmmamba` `0.9780` 达 **`+0.0017`**，超 `exp02` `+0.0020`！）
  - **Q**: **`0.7968`**（全面刷新，大幅反超 `mmmamba` `0.7887` 达 **`+0.0081`**，超 `exp02` `+0.0092`！）
- **资源实测**：Params = `289,398`，GFLOPs = `22.507`，总训练耗时 = `9650.9 s`（`2.68 h`），峰值显存 = `8789.1 MiB`（reserved `9164.0 MiB`）。
- **核心物理解析与下一步瓶颈定位**：
  1. **完美 D4 等变性验证**：学到的 `spec_resp_local` 变为全 8 方向 `0.001` 精度对称核（上/下/左/右 `-0.022/-0.023/-0.022/-0.022`，四角 `-0.005`）；在 `train128[:20]` 上 `id` (`43.7870 dB`) vs `rot180` (`43.7795 dB`) 差距仅 **`-0.0075 dB`**（对比 `exp02` 的 `-4.000 dB` 崩塌！），彻底根除了 D4 几何配准冲突。
  2. **明确的欠拟合/容量瓶颈**：解锁 `6,080` 有效 D4 样本后，`289k` (`dim=64`) 出现明显欠拟合——`train128[:100]` 仅 `42.619 dB`（较 `r2_exp01_none` 的 `43.142 dB` 低 **`-0.52 dB`**），且验证曲线持续单调上升至 Ep 275–300（Ep 300 仍 `43.0996 dB`，零过拟合），表明容量扩展将直接带来大幅增益。

---

### Exp R2-03 (`r2_exp03_awunet_v2_d4`) — `AWUNet-V2`（高容量 + 高精度对齐 + 全分辨率 `1×` 闭环有符号注入 + 双感受野 `LL2`）
- **模型文件**：`models/awunet_v2.py`
- **相对 `AWUNet-V1`（`r2_exp02b`，`42.5952 dB`）的四项定向升级（严格保持默认 `L1` 公共配方）**：
  1. **高精度 `SubPixelPanAlign`（`m=1, reg_j=5e-6, reg_s=1e-6`）**：在 `wv2/train128` 上将纵向对齐误差减半（`MAE_y: 0.031 → 0.0145 px`, `r_y: 0.868 → 0.982`, `r_x: 0.909 → 0.950`），零额外参数与 FLOPs；
  2. **权重共享容量扩展（`dim=64→88, pan_dim=24→32, K=4, 3 blocks`）**：总参数 `543,194`（仅占 `1.5M` 预算 `36.2%`，仍轻于 `msddn`/`fame_net`），直击 `AWUNet-V1` 在 `d4` 下的 `0.52 dB` 欠拟合缺口；
  3. **全分辨率 `1×` 闭环有符号 PAN/残差融合**：在每个 `WaveletContextGateBlockV2` 内部复用局部空谱特征 `tanh(l1)` 调制零偏置有符号 `[d, e_pan]`（`h * (1 + tanh(mag_1x(|s_1x|))) + tanh(l1) * sig_1x(s_1x)`），仅 `+1.1k` 参数且严格 D4/符号等变，直击 `53%` 最高频误差与 `SCC/Q`；
  4. **双感受野 `1/4×` 区域语义上下文（`3×3 + dilated d=2 3×3 + SCA` on `LL2`）**：强化植被/建筑/水体区域判别以提升 Band 3 NIR 保真度，同时保持严格平移/D4 等变。
- **复杂度与合规核验**：`Params = 543,194`（`< 1.5M`），`GFLOPs = 41.365`（全标准 PyTorch 算子）；已通过 GPU `128×128 / 144×192 / 512×512` 前向验证，峰值显存 `~13.4 GiB`。
- **训练配方**：Stage 1 默认公共配方 + 合法同步几何增强（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, **`--augmentation d4`**）。
- **状态**：运行中（预计 `~3.27 h`，约 `16:30 UTC` 完训）。

#### Exp R2-03 实测结果与诊断（`r2_exp03_awunet_v2_d4`，`--augmentation d4`，纯 `L1`）— 强势突破 `42.72 dB`！
- **NewPan 正式 6 项指标（80 图，best epoch = `275`，`val_psnr_float = 43.2101 dB`）**：
  - **PSNR**: **`42.7214 dB`**（强势突破 `42.6 dB` 阶段目标 **`+0.1214 dB`**！超 `AWUNet-V1` `r2_exp02b` **`+0.1262 dB`**，超 Round 1 最优 `exp02` **`+0.2371 dB`**，超最高公开基线 `mmmamba` **`+0.4368 dB`**！）
  - **SSIM**: **`0.9757`**（`0.97566`，超 `exp02` `+0.00213`，超 `mmmamba` `+0.0025`）
  - **SAM**: **`0.0197 rad` (`1.1305°`)**（首次突破 `< 0.020 rad`！较 `exp02` `1.1970°` 降低 `-0.0665°`）
  - **ERGAS**: **`0.8398`**（首次突破 `< 0.84`！较 `exp02` `0.8721` 降低 `-0.0323`，较 `mmmamba` `0.8901` 降低 `-0.0503`）
  - **SCC**: **`0.9802`**（`0.98024`，首次突破 `> 0.980`！超 `exp02` `+0.0025`，超 `mmmamba` `+0.0022`）
  - **Q**: **`0.7999`**（`0.79994`，逼近 `0.800`！超 `exp02` `+0.0124`，超 `mmmamba` `+0.0112`）
- **资源实测**：Params = `543,194`（仅占 `1.5M` 预算 `36.2%`），GFLOPs = `41.365`，总训练耗时 = `12287.6 s`（`3.41 h`），峰值显存 = `13362.1 MiB`（reserved `13800.0 MiB`）。
- **结论（确立为跨轮全局最强单一架构候选）**：全部 6 项 NewPan 指标均创造跨轮全新纪录，且训练全程零过拟合（Ep 275 `43.2101 dB` → Ep 300 `43.2001 dB`），纯标准 `L1` 配方无任何脆弱损失调参。

---

### Exp R2-04 (`r2_exp04_awunet_v2_none`) — 全局冠军架构 `AWUNet-V2` 严格同构无增强对照（`--augmentation none`）
- **模型文件**：`models/awunet_v2.py`（commit `fbeb1df`，与 `r2_exp03_awunet_v2_d4` 完全一致）
- **核心目的**：严格遵守 `AGENTS.md` 第 3.3 节要求，补齐 `AWUNet-V2` 在默认公共无增强配方（`--augmentation none`, `L1`, `300 ep`）下的完整 80 图 NewPan 正式对照，精确区分纯架构涨幅与 D4 几何增强涨幅，并检验其在 Stage 3（WV3 强制无增强）场景下的纯架构泛化表现。
- **训练配方**：Stage 1 默认公共配方（`epochs=300`, `bs=4`, `AdamW(lr=4e-4, wd=1e-6)`, `Cosine(eta_min=1e-6)`, `clip=1.0`, `L1`, `seed=123`, **`--augmentation none`**）。
- **状态**：运行中（`16:36 UTC` 启动，严格早于 `18:04 UTC` 提案截止，预计 `~20:00 UTC` 自然完训）。

#### Exp R2-04 实测结果与跨轮全景总结（`r2_exp04_awunet_v2_none`，`--augmentation none`）
- **NewPan 正式 6 项指标（80 图，best epoch = `90`，`val_psnr_float = 42.7300 dB`）**：
  - **PSNR**: **`42.3187 dB`**（无增强 760 图下仍超越全部公开基线：`+0.034 dB` 超 `mmmamba` `42.2846 dB`，`+0.145 dB` 超 `pan_mamba`，`+0.538 dB` 超 `msddn`，`+0.630 dB` 超 `fame_net`；ERGAS `0.8877` 亦优于 `mmmamba` `0.8901`）
  - **SSIM**: `0.9724` | **SAM**: `0.0213 rad` (`1.2213°`) | **ERGAS**: `0.8877` | **SCC**: `0.9766` | **Q**: `0.7836`
- **资源实测**：Params = `543,194`，GFLOPs = `41.365`，总训练耗时 = `12256.9 s`（`3.40 h`），峰值显存 = `13362.1 MiB`（reserved `13800.0 MiB`）。
- **跨轮缩放律与机制定论**：
  1. **无增强小样本（760 图）**：`AWUNet-V2`（`543k`）在 Ep 1–50 收敛速度全面最快（Ep 10 `42.03`, Ep 25 `42.50`, Ep 50 `42.65 dB`），即便在 760 图零增强下也超越全部公开基线（`42.3187 dB`），并将在样本量扩大 `2.83×` 的 Stage 3（WV3, 2,150 图无增强）中具备充沛容量优势；
  2. **亚像素对齐解锁 D4 增强（6,080 有效样本）**：由于内置零参数 `SubPixelPanAlign` 精确消除传感器亚像素偏移（全 8 种 D4 变换最大误差 `< 5e-6`，训后模型 `id` vs `rot180` 差距仅 `+0.0099 dB`，彻底扭转 Round 1 `exp06_d4` 崩塌与 `exp02` `-4.00 dB` 退化），`AWUNet-V2` 在 `--augmentation d4` 下实现 **`+0.4027 dB`**（`42.3187 → 42.7214 dB`）的纯净泛化跃升，**全部 6 项 NewPan 指标刷新跨轮全局最高纪录**，确立 **`awunet_v2`（`models/awunet_v2.py`）** 为 Stage 1 跨轮全局最强单一交付架构。
