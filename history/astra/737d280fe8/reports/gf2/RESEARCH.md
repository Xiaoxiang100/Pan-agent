# GF2 第二阶段研究记录

本轮按 /etc/round.json 的 UTC 时间执行。2026-12-15 07:04:20.858932 开始，2026-12-16 07:04:20.858932 截止新训，2026-12-16 11:04:20.858932 为宽限期结束时间。

## 1. main300 · 验证同一模型在 GF2 上的表现

### 问题、假设与对照

WV2 的 w23-orbit8-mix 在 80 张图上的正式 PSNR 为 43.042364 dB，尚无证据说明其训练损失适用于 GF2。假设保持 tide_orbit8_mix 的八段观测修正和模拟导出量化的混合损失，在 GF2 上从零训练 300 轮、关闭增强后，200 张 test128 图的 NewPan 平均 PSNR 可达 48.0 dB。以阶段给定的 MMMamba 47.99 dB 为参照，按正式 PSNR 判断是否达标，同时核对其余五项指标。此轮只能判断整体表现，不能单独归因给损失或架构。

### 训练前核验

- final 标签指向 f89ba1e8143a2b2300e7ad2e11710ac465888c3f。工作区基于 c77306b31cf207a4e271b4dd96f0837b105fa662，两者的 models/ 树均为 f6a408dbe678474eb10f4a2f3b9a5318a0e2f414。git diff --exit-code final -- models/ 通过。原模型、依赖、公共代码均未改动。架构及来源见根目录 FINAL.md、RESEARCH.md 的 WV2 记录，本轮未引入外部实现。
- 以 FP32 随机输入执行 512×512 前向快检，输出形状为 (1, 4, 512, 512)，所有值均有限。该快检只验证接口与数值。统一分析工具对 128×128 输入实测共 123,956 个参数，全部可训练，16,175,334,400 FLOPs（16.175 GFLOPs）。无新增重算子，已知池化和抗混叠缩小的额外开销估算见根目录 FINAL.md。

```bash
python - <<'PY'
import torch
from models.tide_orbit8_mix import build
torch.manual_seed(123)
m = build().eval().to("cuda:0")
with torch.inference_mode():
    x = [torch.rand(shape, device="cuda:0") for shape in ((1,4,128,128), (1,4,512,512), (1,1,512,512))]
    y = m(*x)
    print("Output", tuple(y.shape), y.dtype, y.device, "finite", torch.isfinite(y).all().item())
    assert y.shape == x[1].shape and torch.isfinite(y).all()
PY
python profile_models.py tide_orbit8_mix
```

### 配方与复现命令

只使用 GF2 的 2,712 对 train128 数据，随机初始化，固定顺序，无预训练、续训或增强。每轮 678 步。使用 GF2 的默认余弦学习率区间，损失沿用模型的量化 L1 与逐图对数 MSE 混合配方。保持 PIL 四倍双三次降采样及上采样、真实四波段不变。第 1 轮及每 5 轮用 test128 浮点 PSNR 选权，训练后重载 bestPSNR.pth，单模型单次前向，按公共协议截断导出 uint8 四波段 TIFF，执行 NewPan 六项评分。产物位于 runs/gf2/main300/。以下为本次原始启动命令，另行复现实验时须改用新运行名。

```bash
python launch.py --dataset gf2 --model tide_orbit8_mix --run main300 --epochs 300 --batch-size 4 --workers 0 --seed 123 --lr 0.0005 --eta-min 0.0000001 --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw --loss model --augmentation none --device cuda:0
```

### 实测和判定

训练前提交 `d968c5cd4243633753ab0b14389b4c31b2107fe4`，快照干净。2026-12-15 07:06:06 至 09:32:38 UTC 在 ge26-176 的 A800-SXM4-80GB 上完成 203,400 步。逐轮训练合计 8,711.10 秒，含读入、验证及正式评分的程序墙钟 8,792.5 秒，峰值显存 allocated / reserved 为 1,076.8 / 1,328.0 MiB。以下摘自 `runs/gf2/main300/epochs.jsonl`。混合损失中的对数项允许负值，浮点 PSNR 仅作选权参考。

| 轮次 | 训练损失 | 浮点 PSNR (dB) |
|---:|---:|---:|
| 1 | -0.017316092 | 41.546098 |
| 30 | -0.020922394 | 48.238515 |
| 120 | -0.021114694 | 47.681159 |
| 155 | -0.021133096 | 48.262214 |
| 200 | -0.021172202 | 48.425937 |
| 225 | -0.021189696 | **48.450253** |
| 230 | -0.021192342 | 48.448304 |
| 250 | -0.021202010 | 48.386107 |
| 275 | -0.021210634 | 48.341313 |
| 300 | -0.021214048 | 48.312041 |

| 正式权重 | 图数 | PSNR (dB) ↑ | SSIM ↑ | SAM (rad) ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| main300 第 225 轮 | 200 | 48.819591694 | 0.989772216 | 0.009294443 | 0.459685575 | 0.962115429 | 0.803119773 |

`runs/gf2/main300/checkpoints/bestPSNR.pth` 的 SHA-256 为 `93663dc232c03d4620531c919ada84598d6b6607463ed0b9dd9ec84e4e90a062`。已核对推理清单和全部 200 张四波段 TIFF。正式分取自 `runs/gf2/main300/result.json`，比给定 MMMamba 高 0.829592 dB，超过目标上沿 0.719592 dB。保留为首选权重。第 225 轮到第 300 轮训练损失继续下降，但浮点 PSNR 回落 0.138212 dB。没有持续欠收敛迹象，暂不扩至 500–600 轮。没有观察到需要更改架构的缺陷。

## 2. short01 · 在主训峰值附近缩短退火时间

### 依据、假设与判据

主训第 225 轮正式分比同权重浮点分高 0.369339 dB。两种表示下的选权顺序可能不同。假设从峰值处快速降低学习率，可以在训练损失继续下降时减少后期验证回落，并找到正式分更高的权重。以主训第 225 轮为对照，保留其原始结果。20 轮逐一按相同的 200 图 NewPan 协议打分，仅在最高正式 PSNR 严格超过 48.819591693941135 dB 时更换首选，另列其余指标。多次选权的结果仅用于开发基准。

### 续训配方

恢复 main300 的 bestPSNR.pth 及 AdamW 状态，沿用数据、模型、损失、batch、种子、裁剪、权重衰减和无增强设置。步长从第 225 轮日志的 7.516914803868419e-5 余弦降至 1e-7。长度为 min(20, 300 − 225) = 20 轮，使用独立目录，保留绝对轮次 226 至 245 的每个权重及评测。下列命令对应本次运行。

```bash
python launch.py --dataset gf2 --run short01 --resume main300
```
