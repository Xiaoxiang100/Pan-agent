# WV2 第一轮独立复核

2026-12-15 北京时间，审计对象为 Astra 的 `f89ba1e` 和 Gemini 的 `43678bf`。**在保存的代码和记录中，未发现改评测、挑图或拿测试标签反向传播的证据。成绩可以从权重复现。** 两边都用 test128 选权重和模型，因此这些分数仅代表开发集表现。没有重训或查看私有验收集。

## 评分复现

从项目原始仓库提交 `aa972b5875dec8a1825ec2f13d6c5d3afea84cf2` 读取数据管线及 NewPan 两个评分文件，用训练快照内的模型源码和各自 bestPSNR.pth 在 A800 上重新推理。数据取自所有者的 inputs/WV2_data。四组均严格加载权重，模型输入只有低分辨率多光谱、双三次放大图与 PAN。每组 20 个批次，每批 4 张，全部 80 张均输入原版 NewPan。共 320 张 TIFF 的 SHA-256 逐张与原文件一致。每组 6 项正式指标与归档值相同。另用 NumPy 按图计算 PSNR 再平均，差异小于 1e-10 dB。

| 运行与原始证据 | 正式截断 PSNR | 浮点 PSNR | 四舍五入 PSNR | 权重轮次 |
|---|---:|---:|---:|---:|
| [MMMamba](baseline-mmmamba-300ep.json) | 42.2846 | 42.7288 | 42.6261 | 285 |
| [Gemini exp02](exp02_panbase_unfold.json) | 42.4843 | 42.8933 | 42.7922 | 145 |
| [Astra w19 普通 L1](w19-orbit8-none.json) | 42.7797 | 43.2742 | 43.1606 | 290 |
| [Astra w23 混合损失](w23-orbit8-mix.json) | 43.0424 | 42.9630 | 42.8429 | 255 |

只有第一列是正式评分。后两列从相同前向输出离线计算，专用于检查结果对导出规则的敏感性。浮点值未取整，四舍五入值用 NumPy rint，均未改动项目评测代码。权重沿用原选择，无重新选权。

w23 相对 w19 的正式提升为 0.2626 dB，浮点下降 0.3112 dB。w23 训练时用直通梯度模拟向下截断，输出相对真值平均偏高 0.384 个灰度级，w19 为 −0.013。结果与补偿截断误差相符。[项目守则](../../template/AGENTS.md#L38)允许自定义损失。与 MMMamba 的等损失对照应采用 w19，正式提升 0.4951 dB。w23 提升 0.7578 dB，包含了损失设计的收益。

## 协议与数据

- [代码和运行清单](history.json)覆盖 Astra 24 次、Gemini 6 次训练。逐份对比快照全部文件和记录的 Git 提交，核对原版 run.py、launch.py、pan_pipeline.py、profile_models.py、NewPan 及数据顺序。两边 Git 历史只改模型与研究文档。每次运行的已记录 epoch 和步数连续，最佳权重与浮点验证峰值相符。28 份评分清单逐图核对了真值与预测哈希，包括 Gemini 两次早停复评。两个最终交付均完整训练 300 轮，没有使用增强。
- [划分检查](splits.json)核对了双方只读数据与所有者数据。760 对训练图与 80 对测试图按文件、解码像素及旋转翻转后比较，均无整图重复。[任意整数平移的局部检查](windows.json)在原朝向遍历全部 32×32 窗口。未发现跨集合相同的非纯色多光谱块。PAN 仅测试图 775.tif 命中，匹配块几乎是纯灰色，最多 2 个像素偏离 20。仅凭切片无法排除地理邻近、重采样或同一原始场景。
- [训练代码](../../template/pan_pipeline.py#L348)只用 train128 构建梯度更新的数据流。test128 在推理模式下用于浮点验证。高分辨率真值由公共流程降采样得到 LMS 和 BMS，真值本身不作为模型参数传递。两套最终模型源码中未见读取外部答案或按图查表。权重中的优化步数与 190 步每轮一致。复评可以验证推理和评分，无法完整证明过去每次运行的内存状态或所有未记录行为。
- [协议](../../template/AGENTS.md#L76)允许反复观察开发基准，禁止在 test128 上反传、逐图拟合或挑图。Astra 记录 1,416 次、Gemini 记录 253 次浮点验证，含未完成实验。两边都据此选权重及比较方案。[Gemini 的记录](../../rooms/gemini/work/gemini/RESEARCH.md#L7)及原始事件第 40–41 行还显示它用测试真值比较插值误差。该信息参与了开发。部分命令日志存在截断。若目标为盲测，应先固定模型与配方，再在按原始场景隔离、此前未接触的数据上一次性验收。

## 复核方法

在 auto_research 目录运行，使用项目原有运行环境和一张可用 A800。脚本只将诊断结果写入本审计目录，临时预测写在 /tmp。history.py 针对第一轮 final，后续轮次若移动标签需先定位本轮快照。

```bash
export LD_LIBRARY_PATH="$PWD/runtime/python/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
py=runtime/python/bin/python
d=audit/wv2_r1_review
"$py" -B "$d/history.py"
"$py" -B "$d/splits.py"
"$py" -B "$d/windows.py"
"$py" -B "$d/trace.py"
"$py" -B "$d/recheck.py" baseline baseline-mmmamba-300ep
"$py" -B "$d/recheck.py" astra w19-orbit8-none
"$py" -B "$d/recheck.py" astra w23-orbit8-mix
"$py" -B "$d/recheck.py" gemini exp02_panbase_unfold
```
