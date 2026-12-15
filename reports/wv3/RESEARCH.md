# Stage 3 · WV3 研究记录

## 第 1 轮 · 原架构和混合损失的跨卫星验证

- 本轮自 2026-12-15 10:55:51.297720 UTC 开始。训练启动截止为 2026-12-16 10:55:51.297720 UTC。4 小时宽限用于完成已启动的训练和评测，最晚 2026-12-16 14:55:51.297720 UTC。
- WV2 无增强正式 PSNR 为 43.042364 dB。GF2 同模型、同损失、无增强的主训为 48.819592 dB，短续训后为 48.822173 dB。依据 [WV2 交付报告](../../FINAL.md) 和 [GF2 交付报告](../gf2/FINAL.md)。
- 启动前核对 `HEAD`、`final`（WV2）和 `final-gf2` 的整个 `models/` 树，三者均为 `f6a408dbe678474eb10f4a2f3b9a5318a0e2f414`。使用原 `tide_orbit8_mix` 和原混合损失，即对模拟截断量化的预测等权混合 L1 与逐图对数 MSE 除以 255，量化采用直通梯度。
- `cuda:0`（NVIDIA A800-SXM4-80GB）上用随机 FP32 输入跑一次 512×512 前向。LMS、BMS、PAN 形状分别为 `(1, 4, 128, 128)`、`(1, 4, 512, 512)`、`(1, 1, 512, 512)`，输出 `(1, 4, 512, 512)`，全为有限值。`python profile_models.py tide_orbit8_mix` 在 FP32、batch 1、128×128 的统一口径实测 123,956 个参数，全部可训练，前向估算 16.175 GFLOPs。

### 假设和预先设定的比较

在 WV3 的 2,150 对训练图上从随机初始化训练 300 轮，原模型和原混合损失在无增强时能迁移到 WV3。主指标为按固定 PIL 双三次协议与截断导出口径计算的 NewPan test128 全部 200 图平均 PSNR。比较任务给定的同协议 MMMamba 31.23 dB，并以达到 ≥31.4 dB 为目标。并列记录 SSIM、SCC、Q（越高越好）和 SAM（弧度）、ERGAS（越低越好）。浮点 PSNR 仅用于选择主训权重，第 1 轮及每 5 轮验证。正式评测使用单模型、单次前向。全程关闭数据增强，不使用外部数据、预训练权重、TTA 或集成。

本次仅启动 `runs/wv3/main300`。训练固定顺序，批量 4，workers 0，seed 123，AdamW 权重衰减 1e-6，梯度范数裁剪 1.0，学习率由 5e-4 余弦退火至下限 1e-7。

```bash
python launch.py --dataset wv3 --model tide_orbit8_mix --run main300 --epochs 300 --batch-size 4 --workers 0 --seed 123 --lr 0.0005 --eta-min 0.0000001 --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw --loss model --augmentation none --device cuda:0
```

待主训结束，记录正式六项指标、最佳轮次、训练耗时和峰值显存。由主会话根据曲线和正式结果决定是否比较纯 L1 损失、短续训，或结束本轮。

### main300 实测结果与决策

`main300` 从干净提交 `752133e5998e9caf135ec16bcb12726285bf7ef7` 启动，于 2026-12-15 12:57:42 UTC 完成。按浮点 PSNR 选择第 295 轮 `runs/wv3/main300/checkpoints/bestPSNR.pth`，其 SHA-256 为 `70a8ed7cda2774152524648f8d2f6631e5625a423c4b16dc8d9c7e4b62808961`，与正式推理记录一致。NewPan 在全部 200 张 test128 图上逐图评分后取平均。

| 运行 | PSNR (dB) ↑ | SSIM ↑ | SAM (rad) ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| main300，第 295 轮 | 30.959505073 | 0.926743044 | 0.071658231 | 2.955128053 | 0.962680634 | 0.882287880 |

正式 PSNR 低于 MMMamba 31.23 dB 约 0.2705 dB，距目标 31.4 dB 约 0.4405 dB。第 200、250、295、300 轮浮点 PSNR 分别为 30.83452、30.95283、30.96348、30.96338 dB。最佳权重距离训练上限仅剩 5 轮，选中时学习率已降至 5.93e-7，且最后 50 轮浮点增益约 0.01065 dB。本轮保留该主训作为对照，跳过从该权重短续训。

NVIDIA A800-SXM4-80GB 上每轮 538 步，共 161,400 步。逐轮计时合计 7,044.0 秒（含按计划进行的浮点选权验证），含初始化及正式评测的程序墙钟为 7,141.0 秒。CUDA 峰值 allocated 为 1,076.8 MiB，reserved 为 1,328.0 MiB。模型为 123,956 参数、16.175 GFLOPs（前述同口径）。

### L1 延长主训 · main600 对照

假设 300 轮的余弦退火过早压低学习率，限制了持续优化。延长到 600 轮可让模型在中高学习率区间训练更久，并检验 NewPan PSNR 能否提升。主训轮数由 300 改为 600，余弦退火周期随之延长。沿用相同模型、混合损失、seed、数据顺序、学习率起点与下限等配方，从随机初始化开始，增强为 `none`。

以 `main300` 的 30.959505 dB 为直接对照，对比 200 图正式 NewPan PSNR、其余五项指标、是否超过 31.23 dB 及达到 31.4 dB。记录末段浮点曲线和最佳轮次，关注末段是否仍上升、持平或回落。浮点 PSNR 只用于选择主训权重。

```bash
python launch.py --dataset wv3 --model tide_orbit8_mix --run main600 --epochs 600 --batch-size 4 --workers 0 --seed 123 --lr 0.0005 --eta-min 0.0000001 --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw --loss model --augmentation none --device cuda:0
```
