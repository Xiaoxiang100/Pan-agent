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
