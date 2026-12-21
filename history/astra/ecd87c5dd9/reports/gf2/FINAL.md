# Stage 2 · GF2 交付报告

**沿用 WV2 的 `tide_orbit8_mix`，GF2 NewPan 平均 PSNR 达到 48.822173 dB。** 相比任务给定的同协议 MMMamba 47.99 dB 高约 0.83 dB，超过目标上沿 48.1 dB 约 0.72 dB。主训已达标。短续训第 4 轮（绝对第 229 轮）再提高 0.002582 dB，选为交付权重。两次训练均未使用数据增强。

## 200 图正式成绩

在 GF2 test128 全集上逐图计算后取平均。箭头表示更优方向。SAM 用弧度表示，交付值相当于 0.532375°。MMMamba 的 GF2 参考值来自任务说明，本轮未重跑该基线。

| 运行与权重 | PSNR (dB) ↑ | SSIM ↑ | SAM (rad) ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---:|---:|---:|---:|---:|---:|
| main300 第 225 轮 | 48.819591694 | 0.989772216 | 0.009294443 | 0.459685575 | 0.962115429 | 0.803119773 |
| **short01 第 229 轮** | **48.822173391** | **0.989776087** | **0.009291700** | **0.459547337** | **0.962143338** | **0.803249031** |

主训依浮点 PSNR 选权，最佳为第 225 轮的 48.450253 dB。第 300 轮训练损失更低，浮点 PSNR 却回落到 48.312041 dB。短续训在第 229 轮取得 48.449195 dB 浮点分，稍低于主训峰值，但经正式截断导出后六项均略好于主训。第 245 轮正式 PSNR 回落至 48.699708 dB。在主训最佳和 20 个续训权重之间按正式 PSNR 择优。鉴于目标已达成且两个训练末段均有回落，停止在 L1，不再扩至 500–600 轮。未触发 L2 或 L3。

## 交付文件与核验

以下路径相对于 `/work/astra`。本地标签为 `final-gf2`。权重和打分保存在工作区的 `runs/gf2/`，由 Git 忽略，标签只定位代码和报告。

| 内容 | 位置或校验值 |
|---|---|
| 交付权重 | `runs/gf2/short01/checkpoints/bestPSNR.pth`，与同目录 `epoch_0229.pth` 字节相同 |
| 权重 SHA-256 | `5343a60bdf3dcafe77c0346066a002c8a1d78dd345e9cbb5635cb33e7b32ec7e` |
| 正式成绩与清单 | `runs/gf2/short01/result.json` 及 `runs/gf2/short01/epoch_scores/epoch_0229/` |
| 独立重载复评 | `runs/gf2/short01/rescoring/verify-gf2-229/`，六项分数和全部 200 张预测文件的 SHA-256 与原评测一致 |
| 逐轮记录 | [研究记录和全部 20 轮分数与哈希](RESEARCH.md) 及 `runs/gf2/short01/resume_scores.jsonl` |
| 主训与续训的训练前提交 | `d968c5cd4243633753ab0b14389b4c31b2107fe4` 和 `737d280fe8df9e68d7dc2558e1896f62ca5abaae`，均为干净快照 |
| 训练快照 | `runs/gf2/main300/` 与 `runs/gf2/short01/` 各自的 `source.tar.gz`、`recipe.json` 和 `epochs.jsonl` |

## 跨卫星一致性与适用范围

- WV2 的 `final` 指向 `f89ba1e8143a2b2300e7ad2e11710ac465888c3f`。该标签与本次交付的 `models/` Git 树均为 `f6a408dbe678474eb10f4a2f3b9a5318a0e2f414`。入口为 `models/tide_orbit8_mix.py`，沿用四向共享卷积、八段观测反馈以及原有量化混合损失。模型和依赖均未修改，未引入外部代码、权重或数据。未做 L2 修复，没有新增 WV2 回归回验项。WV2 的 [定型记录](../../FINAL.md) 保持原样。
- GF2 从随机初始化独立训练。使用 2,712 对 train128 样本，保留四个原始波段、PIL 4× 双三次降采样和上采样。评测采用单模型单次前向，裁剪至 [0,1] 后乘 255，直接截断至 uint8，写入四波段 CMYK TIFF，再运行冻结的 NewPan。全程无 TTA、集成或测试图反向传播。
- 交付权重经严格加载，在 512×512 及 320×448 随机输入上输出形状正确且数值有限。快检只确认尺寸兼容性。尚未评估原生全分辨率的 Dλ、Ds、QNR 或 WV3 质量。test128 用于多次选权，且仅一个种子。短续训的微小收益仍需独立数据验证。

## 训练及开销

主训 300 轮，每轮 678 步，固定顺序，seed 123，batch 4，workers 0。使用 AdamW，权重衰减 1e-6，梯度范数裁剪 1.0，学习率从 5e-4 按余弦退火调度至下限 1e-7。损失沿用 WV2 的模拟截断量化与直通梯度，等权混合 L1 和逐图对数 MSE 除以 255。第 1 轮及每 5 轮验证。续训恢复第 225 轮权重和优化器状态，以该轮学习率 7.516914803868419e-5 为起点，20 轮余弦降至 1e-7。保留第 226 至 245 轮所有权重并逐一正式评测。

在 ge26-176 GPU 1 的 NVIDIA A800-SXM4-80GB 上使用容器内 cuda:0、Python 3.10.13、PyTorch 2.1.1+cu118。两次运行均在 2026-12-16 07:04:20.858932 UTC 的新训截止时间之前完成。

| 运行 | 训练合计 (s) | 含验证及正式评测的程序墙钟 (s) | 峰值 allocated / reserved (MiB) |
|---|---:|---:|---:|
| main300 | 8,711.10 | 8,792.5 | 1,076.8 / 1,328.0 |
| short01 | 662.30 | 845.5 | 1,077.2 / 1,328.0 |

两次运行模型均为 **123,956 参数、16.175 GFLOPs**。统一工具以 FP32、batch 1、32×32 LMS 和 128×128 BMS/PAN 测量，1 MAC 计 2 FLOPs。按 [BASELINES.md](../../BASELINES.md)，MMMamba 为 330,460 参数、15.456 GFLOPs。四向展开卷积已计入。沿用 WV2 的额外估计，均值池化约 0.00664 GFLOPs，抗混叠缩小约 0.00524 GFLOPs，单列于统一计数之外。

## 复现

在原离线工作区使用 `final-gf2` 对应代码和已保留的权重，可直接复评。使用新标签避免覆盖。

```bash
cd /work/astra
git diff --exit-code final final-gf2 -- models/
sha256sum runs/gf2/short01/checkpoints/bestPSNR.pth
python profile_models.py tide_orbit8_mix
python run.py evaluate --run gf2/short01 --checkpoint best --label "verify-$(date +%s)" --device cuda:0
```

若在获准的新训练窗口重新实验，以下命令按顺序前台运行。每次启动前分别创建本地提交，运行名带时间戳。续训从新主训的实际最佳轮恢复，若最佳轮已在上限则无可续训轮次。

```bash
set -e
cd /work/astra
stamp=$(date +%s)
main="repro-main-$stamp"
short="repro-short-$stamp"
git commit --allow-empty -m "GF2: reproduce $main"
python run.py train --dataset gf2 --model tide_orbit8_mix --run "$main" --epochs 300 --batch-size 4 --workers 0 --seed 123 --lr 0.0005 --eta-min 0.0000001 --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw --loss model --augmentation none --device cuda:0
git commit --allow-empty -m "GF2: reproduce $short"
python run.py train --dataset gf2 --run "$short" --resume "$main"
```
