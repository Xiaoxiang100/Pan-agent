# Pan-agent：遥感全色锐化通用架构自主科研环境

本项目面向**遥感图像全色锐化（Pan-Sharpening）**开展多模型自主科研（Auto-Research）：核心目标是设计出一个**统一的轻量级（`< 1.5M` 参数）四波段全色锐化宏观架构**，在 **WV2、GF2、WV3** 多卫星基准（含降分辨率与原生全分辨率场景）上均具备超越现有公开 SOTA 的竞争力与跨卫星泛化能力。

整个科研按 **`WV2 → GF2 → WV3`** 分阶段推进：
* **Stage 1（当前仓库执行阶段 · WV2）**：以 `11 小时/轮` 利用 WV2 数据量小、迭代快（单卡 300 ep 通常约 2–3 小时）的优势，在纯公开 **4 + 3 + 5** 三层 Search Space 上探索并定型 1 个最强且通用的宏观架构（目标 `≥ 42.6 dB`）；
* **Stage 2（后续 · GF2）**：在同一工作区沿用同一架构推进 GF2（`24 小时/轮`，先 `300 ep` 探路、可按需扩至 `500–600 ep`，`lr=5e-4 → 1e-7`，允许 `d4` 增强，目标冲 `48.0–48.1 dB`，视情况可选 Resume；记录与产物隔离至 `reports/gf2/` 与 `runs/gf2/`）；
* **Stage 3（后续 · WV3）**：在同一工作区沿用同一架构推进 WV3（`24 小时/轮`，先 `300 ep` 探路、可按需扩至 `500–600 ep`，`lr=5e-4 → 1e-7`，关闭数据增强，目标冲 `≥ 31.4 dB`，视情况可选 Resume；记录与产物隔离至 `reports/wv3/` 与 `runs/wv3/`）。

## 核心文件导航

- [基线池与搜索空间总表（BASELINES.md）](BASELINES.md) — `models/` 4 个同协议公开 Pan 基线 + `references/` 3 个跨协议 Pan + 5 个跨领域参考
- [硬性守则与技术口径（AGENTS.md）](AGENTS.md) — 研究全貌、红线约束、代码修改禁区与数据/评测口径
- [Gemini Stage 1 启动提示词（prompts/gemini.md）](prompts/gemini.md)
- [GPT Astra Stage 1 启动提示词（prompts/astra.md）](prompts/astra.md)
- [Stage 1 · WV2 续跑提示词模板（prompts/stage1_wv2_continue.md）](prompts/stage1_wv2_continue.md)
- [Stage 2 · GF2 推进与续跑模板（prompts/stage2_gf2.md）](prompts/stage2_gf2.md)
- [Stage 3 · WV3 推进与续跑模板（prompts/stage3_wv3.md）](prompts/stage3_wv3.md)
- [所有者人工复核清单（VERIFY.md）](VERIFY.md)

## 目录结构

```text
models/                         # 同协议纯公开可运行 Pan 基线（mmmamba / pan_mamba / fame_net / msddn）
references/
├── pan_cross_protocol/         # 跨协议 Pan 大架构（u2net / cannet / mdcun）
└── cross_domain/               # 跨领域底层视觉经典
    ├── multimodal_fusion/      # cddfuse
    ├── image_restoration/      # nafnet / restormer / promptir
    └── efficient_modeling/     # wtconv
newpan/                         # 冻结防篡改的官方 NewPan 评测脚本（SHA-256 校验）
prompts/                        # 严格对称的 Gemini / GPT Astra 启动提示词
pan_pipeline.py                 # 共享训练与 NewPan 评测核心流水线
run.py / launch.py              # 后台训练、单任务锁与状态监控入口
profile_models.py               # 参数量与 FLOPs（含 Mamba/MMMamba 融合算子补算）统计脚本
```

> 数据集、模型权重、实验产物（`runs/`）、主机隔离脚本及后续阶段资源均由实验所有者在服务器端独立管理，不包含在本仓库中。

## 分卫星训练与短续训

在考场内默认使用当前阶段的卫星。独立运行时默认 WV2，也可显式指定 `--dataset`。以下命令按阶段分别使用，将 `MODEL` 换成对应工作区定型模型的模块名。模型使用专用损失时在主训命令中加 `--loss model`。

```bash
python launch.py --dataset gf2 --run main300 --model MODEL --epochs 300 --augmentation d4
python run.py status --run gf2/main300 --wait --timeout 86400
python launch.py --dataset gf2 --run short01 --resume main300
python run.py status --run gf2/short01
python run.py evaluate --run gf2/short01 --checkpoint best --label verify01

python launch.py --dataset wv3 --run main300 --model MODEL --epochs 300 --augmentation none
python run.py status --run wv3/main300
python launch.py --dataset wv3 --run short01 --resume main300
```

每个考场同时只运行一个训练或评测任务。等前一项结束再启动下一项。主训从零开始。可选短续训使用同一卫星、已完成主训的 `bestPSNR.pth`，恢复模型及优化器状态，继承损失和增强。默认从最佳轮实际学习率余弦降至原 `eta_min`。仅剩一轮时使用起始学习率。可用 `--lr` 指定原范围内的小学习率，用 `--resume-epochs N` 缩短默认的 `min(20, 主训轮数 - 最佳轮次)`。续训结果不能继续作为续训来源。

`runs/<卫星>/<续训名>/checkpoints/epoch_XXXX.pth` 按主训绝对轮次编号。续训结束后逐个重载并在完整测试集运行 NewPan，六项指标和权重哈希写入 `resume_scores.jsonl`，详细记录在 `epoch_scores/`。本次续训内 PSNR 最高的权重复制为 `bestPSNR.pth`，同分取较早轮次，`score/` 指向该轮。提交前还要与主训成绩比较。
