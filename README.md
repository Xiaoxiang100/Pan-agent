# Pan-agent WV2 自主科研环境

本仓库提供面向遥感图像全色锐化（Pan-Sharpening）的多模型自主科研（Auto-Research）基准环境，采用 **4 + 3 + 5 = 12** 三层纯公开 Search Space，支持在完全对称的离线隔离工作区中并行对比不同前沿 AI 模型的自主架构研究能力。

## 核心文件导航

- [基线池与搜索空间总表（BASELINES.md）](BASELINES.md) — `models/` 4 个本协议可跑 Pan 基线 + `references/` 3 个跨协议 Pan + 5 个跨领域参考
- [硬性守则与技术口径（AGENTS.md）](AGENTS.md) — 参数/FLOPs 红线、代码修改禁区与数据/评测口径
- [Gemini 启动提示词（prompts/gemini.md）](prompts/gemini.md)
- [GPT Astra 启动提示词（prompts/astra.md）](prompts/astra.md)
- [所有者人工复核清单（VERIFY.md）](VERIFY.md)

## 目录结构

```text
models/                         # 本协议纯公开可运行 Pan 基线（mmmamba / pan_mamba / fame_net / msddn）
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

> 数据集（`wv2/`）、模型权重、实验产物（`runs/`）、主机隔离脚本及私有未见卫星验收资源均由实验所有者在服务器端独立管理，不包含在本仓库中。
