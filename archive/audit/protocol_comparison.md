# Pan-Mamba 与 Auto-Research 训练和评测口径核对

**正式降分辨率评分沿用历史 NewPan，统一训练器更换了训练配方和选权重的实现。** 其中 `pan_mamba` 参考模型继续使用本地 Pan-Mamba 复现版的网络。两方探索的候选架构可以改变。历史作者权重的复评数值与原记录完全一致，这证明了这份权重对应的评测链路，无法据此推断新旧训练会得到相同权重。

## 对照的是哪一套旧流程

- 本地 Pan-Mamba 仓库的 HEAD 为 `ec1b9ead9a02b482851be98b7783111880bdd176`。工作树保留早期复现的输入尺寸兼容、建模前设种和日志路径改动。实际启动命令读取 `option.wv2.yml`，`main.py` 使用 `solver.unisolver.Solver`。仓库随附的 `option.yml` 是另一份配置，里面的轮数和数据路径与本机实际训练不同。 [旧启动脚本第 73 行](../../A_pan/run_wv2.sh#L73) · [main.py 第 10 行](../../A_pan/code/pan-mamba/pan-sharpening/main.py#L10) · [实际配置第 8 行](../../A_pan/code/pan-mamba/pan-sharpening/option.wv2.yml#L8)
- 旧项目平时先看训练器在 WV2 `test128` 打印的浮点 PSNR，再对选好的检查点另行导出 TIFF 并跑正式 NewPan。前一步的训练日志与后一步的正式分各有各的计算方式。发布权重、项目早期从头复现权重和新探索训练权重属于不同的运行记录。 [旧训练循环第 339 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/unisolver.py#L339) · [历史 NewPan 流程第 5 行](../../A_pan/handoff/evaluation_handoff_20261127/README.zh-CN.md#L5) · [从头复现记录](../../A_pan/wv2-reproduction/original_repeats_20261128/summary.json)

## 训练与检查点

| 项目 | 本机旧 Pan-Mamba `run_wv2.sh` | 新 Auto-Research WV2 默认 |
| --- | --- | --- |
| 模型和起始权重 | `panmamba_baseline_finalversion.Net`，4 波段、基础宽度 32，实际配置从头训练 | `--model` 选择各模型的 `build()`，默认每个新 run 从头训练。运行依赖候选代码和所选参数 |
| 数据和顺序 | 760 对 `train128`、80 对 `test128`，batch 4、`shuffle=False`、4 个 loader worker | 同一套配对和原样本顺序，batch 4、`shuffle=False`。房间 CLI 的训练 worker 默认为 0，缓存预处理张量。直接调用 Python `Recipe()` 的默认 worker 为 4 |
| 随机种与后端 | 本机补丁在建模前 `torch.manual_seed(123)`，`check_gpu()` 再设 Torch/CUDA 种子。单卡包 `DataParallel`，cuDNN benchmark 打开 | 建模前设 Python、NumPy、Torch 种子 123，loader 使用独立 generator。单卡直接持有模型，关闭 cuDNN benchmark，打开 cuDNN deterministic，明确设置 TF32 开关 |
| 损失与裁剪 | `L1Loss(mean)`，训练反传前再除以 `batch_size × 2`，默认 batch 4 即除以 8。梯度裁剪 4 | `F.l1_loss` 默认 mean，直接反传。梯度裁剪 1.0，检查非有限梯度。可显式选其他损失 |
| 优化与轮数 | Adam，初始 LR `5e-4`、weight decay 0，`CosineAnnealingWarmRestarts(T_0=500,T_mult=1,eta_min=5e-8)`。实际配置 200 轮，每轮调度一次 | AdamW，初始 LR `4e-4`、weight decay `1e-6`，`CosineAnnealingLR(T_max=epochs,eta_min=1e-6)`。默认 300 轮，每轮调度一次 |
| 增强 | `data_augmentation: False` | 默认 `none`。开发期可明确选择同步 D4，旧 PIL 增强分支未接入 |
| 训练期看分 | 每 5 轮在完整 `test128` 算未量化的 `cpsnr`，先乘 255，随后以 NumPy FP64 算 MSE。另记 SSIM 和无参考指标 | 默认第 1 轮、之后每 5 轮和最后一轮，用同一 `test128` 算未量化浮点 PSNR。直接在 [0,1] 上算 PyTorch MSE，并加下限。训练界面只以这项分数选 `bestPSNR.pth` |
| 选权重与存档 | 验证后写 `latest.pth`，PSNR 并列最高也复制到 `bestPSNR.pth`，另保存其他指标的最佳权重 | 每轮写 `last.pth`，PSNR 严格变好才更新 `bestPSNR.pth`。默认结束后重载 best 跑一次正式 NewPan，也可单独指定检查点复评 |

[旧配置第 10 行](../../A_pan/code/pan-mamba/pan-sharpening/option.wv2.yml#L10) · [旧数据加载第 26 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/basesolver.py#L26) · [旧 Adam、L1 第 35 行](../../A_pan/code/pan-mamba/pan-sharpening/utils/utils.py#L35) · [旧种子和调度第 143 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/unisolver.py#L143) · [旧损失第 180 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/unisolver.py#L180) · [旧验证第 230 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/unisolver.py#L230) · [旧 CUDA 第 283 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/unisolver.py#L283) · [旧保存第 315 行](../../A_pan/code/pan-mamba/pan-sharpening/solver/unisolver.py#L315) · [新 CLI 默认值第 183 行](../template/run.py#L183) · [新后端第 165 行](../template/pan_pipeline.py#L165) · [新优化器和调度第 345 行](../template/pan_pipeline.py#L345) · [新验证和选权重第 288、409 行](../template/pan_pipeline.py#L288)

当前 Gemini 和 Astra 的 `run.py`、`pan_pipeline.py`、`models/pan_mamba.py` 与两份 NewPan 文件均与模板逐字节一致。历史项目还留有一条基于旧 `unisolver` 的 ordered-reduction 复现入口，它另外注入 CUDA 归约实现及确定性开关。本次统一训练器没有接入那条专用入口。 [旧 ordered 复现入口第 13 行](../../A_pan/wv2-reproduction/stable_wv2/train.py#L13)

## 模型与正式降分辨率评分

**Pan-Mamba 结构。** 逐文件对比发现，模板 `models/pan_mamba.py` 相对本地复现版仅追加 `build() -> Net()`，配套 `refine.py` 的 SHA-256 相同。相对上游 Git HEAD，本地复现版已把 `CrossMamba` 写死的 `1024×1024` reshape 改为取输入 `h,w`，供 128 像素数据运行。层和权重维度保留。Pan-Mamba 的三输入接口保留，模型内部从 LMS 自行 4 倍插值，其原实现忽略传入的 BMS。统一入口也可选择其他基线，MMMamba 在模板中目前是离线源码参考。 [本地结构第 211 行](../../A_pan/code/pan-mamba/pan-sharpening/model/panmamba_baseline_finalversion.py#L211) · [模板模型第 246 行](../template/models/pan_mamba.py#L246) · [模型工厂第 305 行](../template/models/pan_mamba.py#L305) · [基线和 MMMamba 说明第 11 行](../template/BASELINES.md#L11)

**PAN/MS 与指标。** 新加载器通过同名文件配对和顺序清单固定样本顺序，保留原 4 波段 uint8 图的 PIL bicubic 降采样、再上采样以及 CHW float32 除以 255 的计算。历史加载器、模板的 `Patches` 已在 WV2 与 WV3 共 3,190 对图上逐元素核对 MS、LMS、PAN、BMS 四个张量。两份正式 NewPan 文件与历史 handoff 逐字节相同，`metrics.py` 还与本地 Pan-Mamba 仓库 `py-tra/metrics.py` 相同。新 Python 外层负责完整样本数校验、严格加载、batch 4 单次推理、按历史方式将预测裁至 [0,1] 后乘 255 截断到四波段 TIFF，再调用旧 CLI。正式指标仍是完整测试集每图等权的 PSNR、SSIM、SAM rad、ERGAS、SCC 和 Q。 [输入全量对照](historical_loader_parity.json) · [配对和 PIL 操作第 78 行](../template/pan_pipeline.py#L78) · [旧导出器第 40 行](../../A_pan/handoff/evaluation_handoff_20261127/original/export_official_restormer_tiffs.py#L40) · [新导出和哈希校验第 224 行](../template/pan_pipeline.py#L224) · [原 CLI 第 27 行](../template/newpan/demo_deep_methods_cli.py#L27) · [原指标第 346 行](../../A_pan/code/pan-mamba/pan-sharpening/py-tra/metrics.py#L346)

**发布权重复评。** 维护端从校验过 SHA-256 的第 135 轮发布文件提取 `net` 和 `epoch`，另存张量文件，让 `weights_only=True` 安全加载。两个容器文件的哈希因此不同。新入口按旧 `module.` 前缀规则严格加载。审计重新用 handoff 的原 CLI 在 CPU 对新入口现存的 80 张预测 TIFF 打分，并逐张对照两份清单的预测 SHA-256。新预测与旧发布权重评测清单及新存档清单均为 **80/80 字节相同**。CPU 重评分与历史、新存档在图数、六项分数和 SAM 度数上逐值相同。 [发布文件提取第 23 行](baselines/run_reference.py#L23) · [新加载器第 192 行](../template/pan_pipeline.py#L192) · [历史正式分](../../A_pan/wv2-reproduction/newpan_evaluations/wv2_newpan_author_release_20261127/score/newpan_metrics.json) · [新正式分](baselines/followup/pan_mamba/newpan_metrics.json)

| 图数 | PSNR dB | SSIM | SAM rad | ERGAS | SCC | Q | SAM deg |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 42.235421412553485 | 0.9728789868600453 | 0.021194559652680352 | 0.8974590392107418 | 0.977525567726978 | 0.7861831771508004 | 1.2143588167368444 |

从工作区根目录复核，只读取现存 TIFF。

```bash
scratch=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  auto_research/runtime/python/bin/python -B \
  A_pan/handoff/evaluation_handoff_20261127/original/newpan/demo_deep_methods_cli.py \
  --gt-dir A_pan/data/WV2_data/test128/ms \
  --prediction-dir auto_research/audit/baselines/followup/pan_mamba/predictions \
  --output "$scratch/newpan_metrics.json"
```

## 私有 WV3 终验

- 从审核过的提交只冻结 `models/`，同一候选架构在 WV3 重新初始化。采用历史 Full U 无增强 300 轮配方，默认 2,150 对训练、seed 123、batch 4、AdamW、L1 mean、LR `5e-4`、余弦下限 `1e-7`、weight decay `1e-6`、clip 1.0。旧 PIL 增强不在新路径上，D4 固定为 none。终验以固定最后一轮 `last.pth` 对 200 对测试图跑 NewPan。历史 WV3 Full U 的固定 300 轮终点为 **31.287359 dB**，发布格式的 `bestPSNR.pth` 是该终点的别名。新脚本搬用配方和数据口径，未验证生产模型 300 轮更新轨迹与历史旧程序逐步一致。 [终验配方第 35 行](../private_acceptance/wv3.py#L35) · [冻结与终点评分第 144 行](../private_acceptance/wv3.py#L144) · [历史 WV3 记录](../private_acceptance/history/result.json)
- 原生全分是一条独立、无真值的 NewPan 路线。输入须是 4 倍空间比例的原生配对，输出 D_lambda、D_s、QNR。原指标文件只内置 QuickBird 和 IKONOS 的 MTF，私有实例增加 WV3 PAN 的 Nyquist 增益 0.14，修正矩形下采样的宽高口径，并在归一化浮点值上计算。现有测试只覆盖两对合成全分场景。真实原生 WV3 数据位置和真实全分分数仍待确认。 [历史 NewPan MTF 第 237 行](../../A_pan/code/pan-mamba/pan-sharpening/py-tra/metrics.py#L237) · [WV3 私有 MTF 第 90 行](../private_acceptance/full_resolution.py#L90) · [全分指标第 134 行](../private_acceptance/full_resolution.py#L134) · [私有验证证据](../private_acceptance/smoke_evidence.json)

双卡冒烟证明的是**两边同配方**从头训练 Conv 一轮后能得到完全相同的权重、预测和 80 图正式分。WV3 的 24 参数测试模型也走完了真实 2,150 对训练与 200 图降分复评。本次协议核对只重跑 CPU 评分，未重训旧 Pan-Mamba、正式候选或生产 WV3 模型。 [双卡实测](dual_smoke_summary.json) · [私有验证证据](../private_acceptance/smoke_evidence.json)
