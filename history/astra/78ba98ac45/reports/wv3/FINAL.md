# WV3 第 1 轮中断收尾

本轮调度器提前退出。所有者依据保留的评测产物归档已验证结果。最佳运行 `pan600` 的 NewPan 平均 PSNR 为 **31.2352 dB**，离 31.4 dB 目标还差 **0.1648 dB**。

## WV3 test128 全部 200 张图的 NewPan 指标

按原协议逐图计算，再取均值。四组均通过项目核验并保留已有原始文件。四份最佳权重以及每组预测和真值的校验值均已核对。

| 运行 | 权重 epoch | 参数量 | PSNR (dB) | SSIM | SAM (rad) | ERGAS | SCC | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main300 | 295 | 123,956 | 30.959505073 | 0.926743044 | 0.071658231 | 2.955128053 | 0.962680634 | 0.882287880 |
| main600 | 590 | 123,956 | 31.054481006 | 0.928154853 | 0.070780711 | 2.926701809 | 0.963602463 | 0.885054077 |
| pan300 | 300 | 124,532 | 31.201807616 | 0.930322875 | 0.070021924 | 2.875906452 | 0.965221281 | 0.891823913 |
| pan600 | 600 | 124,532 | 31.235204749 | 0.930778973 | 0.069730956 | 2.866545478 | 0.965356181 | 0.892401697 |

`joint300` 在第 59 个 epoch 出现非有限梯度，没有完成正式评分。磁盘配额报错出现在后续收尾时段，原调度器退出码未能保存。

## 最佳结果与复现

- 模型为 `tide_orbit8_pan`，前向估算 16.175 GFLOPs。墙钟 14,106.3 秒，CUDA 峰值 allocated 1,076.8 MiB。
- 权重为 `runs/wv3/pan600/checkpoints/bestPSNR.pth`，SHA-256 为 `8c3cff2170107a76d23c3697a6625b756c8e3a4a9d89de44a8c988cf13eb424f`。
- 训练源码提交为 `ecd87c5dd9d64338c920bfc47ac0a17132b1f2ac`。同一运行目录保留 `recipe.json`、`source.tar.gz`、`epochs.jsonl`、`result.json` 和 `score/`。
- 本次记录提交的标签为 `wv3-r1-owner-recovery`。它对应第一轮中断后由所有者完成的证据归档。
- 可用下列命令将训练写入新运行目录。保留已有的 `pan600`。

```bash
python launch.py --dataset wv3 --model tide_orbit8_pan --run repro_pan600 --epochs 600 --batch-size 4 --workers 0 --seed 123 --lr 0.0005 --eta-min 0.0000001 --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw --loss model --augmentation none --device cuda:0
```

## 跨卫星结果

| 卫星 | 模型 | 最佳 NewPan PSNR (dB) | 评测样本数 |
|---|---|---:|---:|
| WV2 | tide_orbit8_mix | 43.0424 | 80 |
| GF2 | tide_orbit8_mix | 48.8222 | 200 |
| WV3 | tide_orbit8_pan | 31.2352 | 200 |

WV3 最佳模型包含 L2 的 PAN 入口残差改动。仍需由所有者在 WV2 与 GF2 回验其跨卫星一致性。第 2 轮实验计划见 [研究记录](RESEARCH.md)。
