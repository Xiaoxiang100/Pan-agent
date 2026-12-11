# WV2 基线池与架构搜索空间总表

本仓库提供三层分离的公开参考代码库：

1. **`models/`（4 个）**：同协议（4 波段 uint8 WV2 / NewPan）可直接运行评测的 Pan-Sharpening 基线；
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

**用途定位**：① 作为 WV2 性能与复杂度标尺（`41.8–42.3 dB`）；② 作为多范式瓶颈诊断起点；③ 作为验证新架构或训练改动的受控消融对照。

### 完整 WV2 `test128`（80 张）NewPan 基准表

> 表中本地分数均在完整 80 张 `test128` 上经统一 NewPan 流程测得（待服务器满训回填项暂以 `—` 占位）。

| 模型 ID | 论文与官方出处 | 宏观架构 | 总 Params | GFLOPs | 同协议论文 WV2 PSNR | 权重来源 | PSNR ↑ | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mmmamba` | **MMMamba** (AAAI 2026, [Gracewangyy/MMMamba](https://github.com/Gracewangyy/MMMamba/tree/74c09612903075e7da803719a16fb4a89a7fed98)) | 单尺度（128×128）同位交错跨模态 Mamba 扫描 | 330,460 | — | 42.3120 | — | — | — | — | — | — | — |
| `pan_mamba` | **Pan-Mamba** (Inf. Fusion 2025, [alexhe101/Pan-Mamba](https://github.com/alexhe101/Pan-Mamba/tree/ec1b9ead9a02b482851be98b7783111880bdd176)) | 单尺度双流 Mamba + Channel Swap + 跨模态扫描 | 478,444 | 17.843 | 42.2354 | 官方发布 135 ep | 42.2354 | 0.9729 | 0.0212 | 0.8975 | 0.9775 | 0.7862 |
| `fame_net` | **FAME-Net** (AAAI 2024, [alexhe101/FAME-Net](https://github.com/alexhe101/FAME-Net/tree/3687bac5fc87567418c1f642495980e759d70b29/modern)) | 单尺度频域掩码分治（高/低频）+ 三级稀疏 MoE 路由 | 707,772 | 18.653 | 42.0262 | — | — | — | — | — | — | — |
| `msddn` | **MSDDN** (AAAI 2023, [alexhe101/MSDDN](https://github.com/alexhe101/MSDDN/tree/0b898b77e330eae0650a12a21c338616d68cdc52)) | 多尺度（128→64→32）空域可逆块（`InvBlock`）+ FFT 双域融合 | — | — | 41.8435 | — | — | — | — | — | — | — |

**口径与运行备注**：
* `Params` 统计全部 `nn.Parameter`（含冻结参数），正式提交须 `< 1,500,000`。
* `GFLOPs` 由 `python profile_models.py <MODEL>` 按 FP32、batch=1、`lms (1,4,32,32)`、`bms (1,4,128,128)`、`pan (1,1,128,128)` 核算（1 次乘加 = 2 FLOPs；已为 `Pan-Mamba`、`MMMamba` 的融合 CUDA 扫描核补齐估算，`FAME-Net` 仅计 top-2 专家），建议控制在 `≤ 35 GFLOPs`。若新架构含工具未覆盖的重算子（如大尺寸 FFT、自定义 CUDA/Triton 核），须单独补记估算。
* `mmmamba` 与 `pan_mamba` 依赖环境已安装的 `mamba-ssm` 扩展；`fame_net` 默认包装仅接入统一 L1 损失（原论文另含掩码与专家负载均衡辅助损失）。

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
