# WV2 参考基线

这些模型共用 `run.py` 的训练和 NewPan 评测入口。运行名用于保存该轮的源码、日志、配置、权重和分数。

```bash
python profile_models.py conv_baseline plain_conv_u pan_mamba faformer_small fame_net
python run.py train --model conv_baseline --epochs 1 --run baseline-check
python run.py status --run baseline-check
```

## 可离线阅读的 MMMamba

MMMamba 的官方扫描与融合实现已放在 [本地源码](references/mmmamba/mmmamba.py)，出处和比较口径见 [参考说明](references/mmmamba/README.md)。它是可选阅读材料，当前未接入 `run.py`，也未用本地 NewPan 复测。

| 模型 | 论文 WV2 PSNR | 论文 Params | 论文 FLOPs | 本地总 Params |
|---|---:|---:|---:|---:|
| MMMamba | 42.3120 dB | 0.2453 M | 5.0616 G | 330,460 |
| Pan-Mamba | 42.2354 dB | 0.1827 M | 3.0088 G | 478,444 |

论文表 1 报告 WV2 PSNR，表 5 报告 Params 和 FLOPs。本地总 Params 统计全部登记的 `nn.Parameter`，论文报告与本地全量参数计数给出的模型排序相反，差异来源尚未确认。MMMamba 的本地 FLOPs 暂无统一口径的本地估算。[论文表 1](https://ojs.aaai.org/index.php/AAAI/article/download/38933/42895#page=6) · [论文表 5](https://ojs.aaai.org/index.php/AAAI/article/download/38933/42895#page=7)

## 完整 WV2 test128 的 NewPan 分数

全部分数都经过同一条 80 张 TIFF 评分流程。成熟权重行注明 checkpoint 的轮次。统一短训行使用从头训练 1 epoch、760 对样本、190 步、seed 123、batch 4、AdamW、学习率 0.0004、L1、关闭增强。短训分数供检查流程和估计训练起点，成型架构的比较应采用匹配的训练预算。

| 模型 | 核心结构 | 总 Params | GFLOPs | 权重 | PSNR ↑ | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `conv_baseline` | 双路卷积与残差融合 | 652,044 | 20.318 | 历史 300 ep | 42.4607 | 0.9741 | 0.0205 | 0.8716 | 0.9787 | 0.7909 |
| `panmamba_wavelet_injection` | 五尺度 U 形卷积与 Haar 条件注入 | 15,214,291 | 58.605 | 短训 1 ep | 34.5731 | 0.9246 | 0.0462 | 2.4065 | 0.8558 | 0.6417 |
| `waveu_baseline` | 四尺度 Haar 细节与多尺度条件融合 | 968,564 | 18.907 | 短训 1 ep | 35.5693 | 0.9339 | 0.0423 | 2.1352 | 0.8527 | 0.6648 |
| `plain_conv_u` | 五尺度 U 形残差卷积 | 1,038,260 | 23.926 | 固定 200 ep | 42.4074 | 0.9736 | 0.0207 | 0.8753 | 0.9783 | 0.7885 |
| `plain_conv_u` | 五尺度 U 形残差卷积 | 1,038,260 | 23.926 | 固定 300 ep | 42.5313 | 0.9744 | 0.0204 | 0.8648 | 0.9790 | 0.7928 |
| `pan_mamba` | Mamba 状态空间、token 交换与跨模态扫描 | 478,444 | 17.843 | 发布 135 ep | 42.2354 | 0.9729 | 0.0212 | 0.8975 | 0.9775 | 0.7862 |
| `faformer` | Haar 频段分解与 Swin 自/交叉注意力 | 2,337,468 | 19.570 | 短训 1 ep | 16.2748 | 0.0729 | 0.5758 | 17.2769 | 0.0296 | 0.0007 |
| `faformer_small` | FAFormer 的每头宽度减半版 | 835,260 | 6.924 | 短训 1 ep | 12.6772 | 0.0471 | 0.8533 | 31.7900 | 0.0062 | 0.0002 |
| `fame_net` | 学习频率掩码与稀疏专家混合 | 707,772 | 18.653 | 短训 1 ep | 33.0759 | 0.9241 | 0.0670 | 2.4514 | 0.8601 | 0.6089 |

Params 统计模型全部 `nn.Parameter`，含冻结参数。FAFormer 的窗口掩码在上游以冻结参数登记。正式提交的总参数须严格小于 1,500,000。原版小波注入和官方配置 FAFormer 超出该上限，作为历史和规模参考。

GFLOPs 按 FP32、batch 1、32×32 四波段低分 MS、128×128 四波段 bicubic MS 和 128×128 单波段 PAN 估算。一次乘加为 2 FLOPs。计入卷积、线性层、矩阵乘法及可识别的注意力点积，FAME-Net 只计实际执行的 top-2 专家。Pan-Mamba 的短卷积和选择性扫描用解析估算补齐。归一化、激活、逐元素算术、Haar、插值和索引未纳入，因而这些数字适用于同口径对照。若加入 FFT、自定义 CUDA 算子或其他遗漏的大计算量操作，报告其输入形状并单独补记估算。

## 代码来源与适配

- `conv_baseline`、`panmamba_wavelet_injection` 和 `waveu_baseline` 来自课题组交付。原版小波注入保留五尺度原始宽度，移除固定设备编号，改用同设备 Haar 并保持子带顺序。WaveU 使用交付配置。
- `conv_baseline` 使用 seed 124 的第 300 轮 WV2 固定权重重评，全部指标均复现历史记录。
- `plain_conv_u` 来自已留档的普通卷积 U 实验。表中两个固定权重来自同一条 300 轮从头训练，使用 seed 124、760 对样本、固定样本顺序、batch 4、同步 D4、AdamW、L1 mean、梯度裁剪 1.0、weight decay `1e-6`。学习率按 300 轮余弦计划从 `4e-4` 降至 `1e-6`。两行分数均为历史 NewPan 全 80 图结果。模板使用相同模型核心，两个权重已通过严格加载并与原实现逐元素核对 CPU 前向。
- `pan_mamba` 使用官方发布的 WV2 权重。保留本地复现版按输入高宽动态整理 token 的兼容改动。该模型需要环境已安装的定制 Mamba CUDA 扩展。[Pan-Mamba 源码](https://github.com/alexhe101/Pan-Mamba/tree/ec1b9ead9a02b482851be98b7783111880bdd176)
- `fame_net` 使用作者仓库 modern 的 paper 配置与稀疏 expert routing。短训采用统一 L1 配方，论文配方另有掩码和专家均衡损失。[FAME-Net 源码](https://github.com/alexhe101/FAME-Net/tree/3687bac5fc87567418c1f642495980e759d70b29/modern)
- `faformer` 使用作者配置的 16 通道核心、自注意力和交叉注意力，适配现有 [0,1] 输入和同设备 Haar。`faformer_small` 保留拓扑，把每头维度从 16 缩至 8。[FAFormer 源码](https://github.com/Xidian-AIGroup190726/FAFormer/tree/188f1b4cda5400f2b61c3866043aeb7a2f58fd6b)
- 其余已核对的可选文献包括随机打乱 token 的 Shuffle-Mamba和高频特征增强与对齐的 HFEAN。Shuffle-Mamba 发布推理默认对多个随机扫描结果平均。下列链接为阅读入口，统一入口的实测范围见上表。[Shuffle-Mamba](https://github.com/caoke-963/Shuffle-Mamba/tree/bbf9331ad80c2057c4d81bafe50fdff95cc6f33b) · [HFEAN](https://github.com/Gracewangyy/HFEAN/tree/fe3e487471f717e88ff063a8f02d1b89c8f10ba8)
