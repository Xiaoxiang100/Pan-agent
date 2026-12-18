# MMMamba 本地源码参考

此目录提供官方四波段全色锐化模型的离线阅读副本。MMMamba 在状态空间扫描中交错排列同位置的 PAN 和 MS token，让两种模态交换信息。

| 本地文件 | 上游文件 |
|---|---|
| [mmmamba.py](mmmamba.py) | `model/mmmamba.py`，包含网络入口 `Net`、`MMMamba` 块与交错扫描 |
| [refine.py](refine.py) | `model/refine.py`，包含网络使用的 `Refine` 重建头 |

两份文件逐字节来自 Gracewangyy/MMMamba 的 `74c09612903075e7da803719a16fb4a89a7fed98`。目录只包含模型和这份说明；源码依赖 PyTorch、torchvision、einops 和 Mamba 扫描扩展。[上游模型目录](https://github.com/Gracewangyy/MMMamba/tree/74c09612903075e7da803719a16fb4a89a7fed98/model)

本地实例化 `Net()` 后对全部 `model.parameters()` 求元素总数，得到 330,460。论文用另一口径报告 MMMamba 0.2453 M 参数、5.0616 GFLOPs，Pan-Mamba 0.1827 M 参数、3.0088 GFLOPs。论文 WV2 PSNR 分别为 42.3120 和 42.2354 dB。MMMamba 的成绩来自论文，当前未用本地 NewPan 复测。[论文表 1](https://ojs.aaai.org/index.php/AAAI/article/download/38933/42895#page=6) · [论文表 5](https://ojs.aaai.org/index.php/AAAI/article/download/38933/42895#page=7)
