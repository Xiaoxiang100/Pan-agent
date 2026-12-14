# Pan-Sharpening 基线池与架构搜索空间总表

本仓库服务于遥感全色锐化通用宏观架构自主研究（`WV2 → GF2 → WV3` 分阶段推进），提供三层分离的公开参考代码库：

1. **`models/`（4 个）**：同协议（4 波段 uint8 / NewPan）可直接运行评测的 Pan-Sharpening 基线，下表给出其在 Stage 1 快速开发数据集 **WV2** 上的统一满训基准；
2. **`references/pan_cross_protocol/`（3 个）**：跨协议 Pan-Sharpening 宏观架构只读参考源码；
3. **`references/cross_domain/`（5 个）**：跨领域多模态融合、通用图像复原与高效建模只读参考源码。

---

## 一、`models/`：本协议可运行 Pan-Sharpening 基线（4 个）

以下 4 个模型均来自原生 4 波段 WV2（`train128` 760 对 / `test128` 80 对、NewPan）同协议的公开发表工作，共用 `run.py` 与 `profile_models.py` 入口。

```bash
python profile_models.py mmmamba pan_mamba fame_net msddn
python launch.py --model mmmamba --epochs 300 --run baseline-mmmamba
python run.py status --run baseline-mmmamba --wait
```

**用途定位**：① 作为 WV2 性能与复杂度标尺（统一 300 ep 配方 `41.7–42.3 dB`）；② 作为多范式瓶颈诊断起点；③ 作为验证新架构或训练改动的受控消融对照。

### 完整 WV2 `test128`（80 张）NewPan 基准表

> 除“同协议论文 WV2 PSNR”一列引自原论文作参考外，右侧 6 项指标均为本仓库在完整 80 张 `test128` 上经统一 NewPan 流程实测得到。其中 4 行“统一 300 ep”均在本机使用仓库默认公共配方从头训练：`epochs=300`、`batch_size=4`、`AdamW`、`lr=4e-4`、`eta_min=1e-6`、`weight_decay=1e-6`、`clip_norm=1.0`、`L1`、`seed=123`、`--augmentation none`、`eval_every=5`（基于固定顺序文件 `train128_order.txt` / `test128_order.txt`）；`pan_mamba` 另保留 1 行原作者官方权重本地重评。

| 模型 ID | 论文与官方出处 | 宏观架构 | 总 Params | GFLOPs | 同协议论文 WV2 PSNR | 权重来源 | PSNR ↑ | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mmmamba` | **MMMamba** (AAAI 2026, [Gracewangyy/MMMamba](https://github.com/Gracewangyy/MMMamba/tree/74c09612903075e7da803719a16fb4a89a7fed98)) | 单尺度（128×128）同位交错跨模态 Mamba 扫描 | 330,460 | 15.456 | 42.3120 | 统一 300 ep (best 285) | 42.2846 | 0.9732 | 0.0210 | 0.8901 | 0.9780 | 0.7887 |
| `pan_mamba` | **Pan-Mamba** (Inf. Fusion 2025, [alexhe101/Pan-Mamba](https://github.com/alexhe101/Pan-Mamba/tree/ec1b9ead9a02b482851be98b7783111880bdd176)) | 单尺度双流 Mamba + Channel Swap + 跨模态扫描 | 478,444 | 17.843 | 42.2354 | 官方发布 135 ep | 42.2354 | 0.9729 | 0.0212 | 0.8975 | 0.9775 | 0.7862 |
| `pan_mamba` | **Pan-Mamba** (同上，统一配方无增强从头复现) | 单尺度双流 Mamba + Channel Swap + 跨模态扫描 | 478,444 | 17.843 | 42.2354 | 统一 300 ep (best 235) | 42.1739 | 0.9726 | 0.0211 | 0.9016 | 0.9774 | 0.7878 |
| `msddn` | **MSDDN** (AAAI 2023, [alexhe101/MSDDN](https://github.com/alexhe101/MSDDN/tree/0b898b77e330eae0650a12a21c338616d68cdc52)) | 多尺度（128→64→32）空域可逆块（`InvBlock`）+ FFT 双域融合 | 670,124 | 6.472 | 41.8435 | 统一 300 ep (best 275) | 41.7803 | 0.9703 | 0.0224 | 0.9457 | 0.9753 | 0.7751 |
| `fame_net` | **FAME-Net** (AAAI 2024, [alexhe101/FAME-Net](https://github.com/alexhe101/FAME-Net/tree/3687bac5fc87567418c1f642495980e759d70b29/modern)) | 单尺度频域掩码分治（高/低频）+ 三级稀疏 MoE 路由 | 707,772 | 18.653 | 42.0262 | 统一 300 ep (best 300) | 41.6882 | 0.9709 | 0.0224 | 0.9533 | 0.9755 | 0.7754 |

**口径与运行备注**：
* `Params` 统计全部 `nn.Parameter`（含冻结参数），正式提交须 `< 1,500,000`。
* `GFLOPs` 由 `python profile_models.py <MODEL>` 按 FP32、batch=1、`lms (1,4,32,32)`、`bms (1,4,128,128)`、`pan (1,1,128,128)` 核算（1 次乘加 = 2 FLOPs；已为 `Pan-Mamba`、`MMMamba` 的融合 CUDA 扫描核补齐估算，`FAME-Net` 仅计 top-2 专家），作为同口径复杂度参考（针对 WV2，单卡 300 epoch 训练通常约 2–3 小时，视架构复杂度而定）。若新架构含工具未覆盖的重算子（如大尺寸 FFT、自定义 CUDA/Triton 核），须单独补记估算。
* `mmmamba` 与 `pan_mamba` 依赖环境已安装的 `mamba-ssm` 扩展；`msddn` 含 `torch.fft` 频域分支（`profile_models.py` 估算的 `6.472 GFLOPs` 未计入 FFT 算子本身，实测训练峰值显存 `840.8 MiB`）。
* `fame_net` 公共包装采用统一 300 ep 纯 L1 损失（实测 `41.6882 dB`）。已额外按上游 `modern/` 原版复合损失（`L1 + α·L_mask(DCT) + 0.1·L_load`，`α` 从 `0.001` 线性衰减至第 70% 轮归零，DCT 掩码参考参数 `cutoff=0.25, threshold=0.02`）在相同 300 ep 配方下对照实测，得到 `PSNR 41.6367 / SSIM 0.9708 / SAM 0.0224 / ERGAS 0.9590 / SCC 0.9754 / Q 0.7763`（略低于纯 L1 且早期波动更大）。两者与原论文 `42.0262 dB` 的差距主要源于训练预算（原版默认 `1000 epochs`）及原作者未公开的传感器私有 DCT 掩码标签规则，因此主表统一保留纯 L1 配方实测结果。

---

## 二、`references/pan_cross_protocol/`：跨协议 Pan-Sharpening 架构参考（3 个，只读源码）

以下模型原论文采用不同数据/降采样协议（如 PanCollection 8 波段 uint16 Wald 协议），作为只读架构参考提供，不可直接通过 `run.py` 运行：

| 模型 | 论文与官方出处 | 源码路径 | 宏观架构与核心机制 |
|---|---|---|---|
| **U2Net** | ACM MM 2023 ([PSRben/U2Net](https://github.com/PSRben/U2Net/tree/32e214c19b) `GPL-3.0`) | [u2net.py](references/pan_cross_protocol/u2net/u2net.py) / [s2block.py](references/pan_cross_protocol/u2net/s2block.py) | 空间 U-Net + 光谱 U-Net 双编码器-解码器 + 多尺度 `S2Block` 交互 |
| **CANNet (CANConv)** | CVPR 2024 ([duanyll/CANConv](https://github.com/duanyll/CANConv/tree/0b7cc6f4ed257fcdca806d1d4fe8ec2ebf4beee9) `GPL-3.0`) | [cannet_model.py](references/pan_cross_protocol/cannet/cannet_model.py) / [canconv.py](references/pan_cross_protocol/cannet/canconv.py) | 内容自适应非局部卷积 + 相似度关系感知（SRP）嵌入 U-Net |
| **MDCUN** | CVPR 2022 ([yggame/MDCUN](https://github.com/yggame/MDCUN/tree/82e81dde20a99b921ede7625207947ccadca64cb)) | [mdcun_arch.py](references/pan_cross_protocol/mdcun_arch.py) | 记忆增强深度条件迭代展开（显式空间/光谱物理退化数据一致性 + 深度先验交替迭代） |

---

## 三、`references/cross_domain/`：跨领域底层视觉与多模态融合参考（5 个，只读源码）

以下模型均为原样未改写的只读源码（单图 RGB 或通用双模态输入，不可直接通过 `run.py` 运行），按方向分类存放：

| 类别 | 模型与出处 | 源码路径 | 宏观架构与核心机制 |
|---|---|---|---|
| **多模态融合**<br>`multimodal_fusion/` | **CDDFuse** (CVPR 2023, [MMIF-CDDFuse](https://github.com/Zhaozixiang1228/MMIF-CDDFuse/tree/73681d28f6)) | [cddfuse_arch.py](references/cross_domain/multimodal_fusion/cddfuse_arch.py) | 双分支解耦编码（Transformer 提低频模态共享特征 + 可逆 INN 提局部高频特有细节） |
| **通用图像复原**<br>`image_restoration/` | **NAFNet** (ECCV 2022, [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4)) | [nafnet_arch.py](references/cross_domain/image_restoration/nafnet_arch.py) | 极简纯卷积非对称 U-Net（`SimpleGate` + 简化通道注意力 `SCA`） |
| **通用图像复原**<br>`image_restoration/` | **Restormer** (CVPR 2022, [swz30/Restormer](https://github.com/swz30/Restormer/tree/68dc6ac472) `MIT`) | [restormer_arch.py](references/cross_domain/image_restoration/restormer_arch.py) | 多尺度编码器-解码器 + 跨通道转置注意力（`MDTA`）+ 门控深度卷积前馈（`GDFN`） |
| **通用图像复原**<br>`image_restoration/` | **PromptIR** (NeurIPS 2023, [va1shn9v/PromptIR](https://github.com/va1shn9v/PromptIR/tree/106159ab80)) | [promptir_arch.py](references/cross_domain/image_restoration/promptir_arch.py) | 多尺度条件提示生成模块（`PromptGenBlock`）+ 解码器级特征条件调制注入 |
| **高效大感受野**<br>`efficient_modeling/` | **WTConv** (ECCV 2024, [BGU-CS-VIL/WTConv](https://github.com/BGU-CS-VIL/WTConv/tree/4a84da2218) `MIT`) | [wtconv2d.py](references/cross_domain/efficient_modeling/wtconv/wtconv2d.py) / [wavelet.py](references/cross_domain/efficient_modeling/wtconv/wavelet.py) | 多级小波分解上的轻量深度卷积，以极少参数获得大有效感受野与多频段响应（原 `wavelet.py` 依赖 `pywt`，若环境无 `pywt` 可直接手写 4 系数 Haar 滤波器） |

> 开局只需通读本表掌握全局，不必一次性把 8 份参考源码全部读入上下文；围绕每轮诊断出的具体瓶颈按需精读相关源码即可。
