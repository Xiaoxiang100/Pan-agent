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
