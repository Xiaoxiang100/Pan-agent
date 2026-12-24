# 白盒因果解剖手册（Causal Autopsy Playbook）

当实验结果不及预期、收敛停滞、开启某项机制（如数据增强）后意外崩塌，或迁移到新数据分布时出现性能滑坡，**严禁靠猜去改代码**。按以下五步在**训练集子集**上做白盒解剖，把“分数不够高”翻译成“精确、可验证的物理/数学病灶”。

> **铁律**：本手册中的所有误差分解、分桶统计、权重与中间特征检查，**必须 100% 仅在训练集（或其均匀抽样子集）上运行**，绝不触碰验证集或测试集真值。

---

## Step 1：四象限状态分诊（先定性，再开刀）

在动任何架构之前，先对比四个数：`train_metric`（在训练集抽样上用 eval 模式重算）、`val_metric_proxy`（在线验证代理分）、`val_metric_official`（最终官方分）、以及训练曲线走势（`best_epoch` vs `final_epoch`）。

| 诊断象限 | 典型证据组合 | 根因本质 | 优先行动方向 |
|---|---|---|---|
| **A. 记忆过拟合（Overfitting）** | `train` 远高于 `val`；`best_epoch` 出现在前中段，此后 `train_loss` 持续下降但 `val` 单调回落；主干权重 L2 范数持续膨大 | 容量/自由度 > 有效样本多样性；或正则化形同虚设 | 检查累计权重衰减（`wd × Σlr`）；收紧冗余非共享参数或引入权重共享；修复并解锁数据增强；缩短匹配调度 |
| **B. 表达欠拟合 / 结构失效（Underfitting / Collapse）** | `train` 与 `val` 都很低且差距极小；后期曲线平台化但 `train_loss` 也压不下去；或早期长期卡在接近零学习基线 | 架构容量不足、感受野/信息流受限，或**内部某层发生了数值/特征坍塌** | 先查 Step 3 排除内部坍塌与尺度失配；若内部完全健康且零过拟合，则有据扩展有效容量 |
| **C. 优化噪声 / 调度失配（Optimization Noise）** | `best_epoch` 出现在较高学习率段（如 `lr > 0.3 × lr_init`），此后震荡或轻微回落；`train` 与 `val` 均未严重分化 | 高学习率 SGD 步长噪声掩盖了局部极小值，或调度周期与样本数不匹配 | 从 `best` 权重出发做短周期温和低 LR 余弦退火续训（Resume）；或匹配总步数重设余弦周期 |
| **D. 代理-官方指标断层（Proxy-Official Gap）** | `val_metric_proxy` 很高，但 `val_metric_official` 异常大幅跌落（超过理论量化/格式转换下界） | 训练损失与官方指标存在结构性错配（如重尾误差拉低均方指标、截断偏置、极值裁剪） | 检查误差分布尾重（`RMSE/MAE` 比值、p95 误差）、预测均值偏置与官方指标的精确定义，针对性对齐损失函数 |

---

## Step 2：五轴误差切片（找出占 80% 误差的 20% 病灶）

用一段 30 秒的只读脚本在训练集均匀抽样（如 `N=100–200`）上，将模型误差沿五个正交维度拆开。**不要平均看一个数，要看最差切片与最好切片的落差！**

1. **按样本属性/难度分桶（Difficulty / Property Bucketing）**：
   - 按输入的关键物理或统计特征分桶（如：对比度/方差、动态范围、序列长度、目标尺度、输入间配准偏移量、信噪比、稀疏度等）。
   - *信号*：若某个属性桶（如仅占 10%–30% 的大偏移/极端尺度/高复杂度样本）比主体样本暴跌显著，且基础难度相近，就找到了一个高杠杆的结构截断或覆盖盲区！
2. **按空间/位置区域切片（Spatial / Positional Slicing）**：
   - 对比边界区域（如最外圈 1px、2px、4px，或序列首尾 token）与内部核心区域的误差。
   - *信号*：若最外圈边界出现悬崖式误差暴涨（例如高直流均值输入遇到零填充 `padding=0`），通常零参数即可修补（如改为反射/边界填充或修复位置编码边界）。
3. **按频率/尺度域分解（Frequency / Scale Decomposition）**：
   - 将残差 `pred - target` 做低频 / 中频 / 高频分解（如多级小波、拉普拉斯金字塔或 FFT 径向频段），计算各频段占总 MSE 的百分比。
   - *信号*：若 90%+ 误差集中在高频细节，再堆低频全局注意力往往适得其反，应把算力与残差路径聚焦到高频与细节注入通道。
4. **按输出通道/类别/任务头拆分（Channel / Class Breakdown）**：
   - 分别报告每个输出波段、类别或子任务的误差占比与相关性。
   - *信号*：若单一通道/类别吃掉 50%+ 总误差，专门查该通道与输入条件之间的相关性特征（例如是否存在**局部负相关**导致非负门控 `Sigmoid/ReLU` 表达失效）。
5. **按误差尾部与分位数分析（Tail & Distribution Analysis）**：
   - 计算全样本 `RMSE / MAE` 比值（理论参考：高斯分布 `≈ 1.253`，拉普拉斯分布 `≈ 1.414`），以及误差的 `[p5, p25, p50, p75, p95]` 分位数。
   - *信号*：若 `RMSE / MAE` 显著大于 `1.45`，说明存在重尾离群误差（纯 L1 损失对大误差梯度无惩罚权重），可考虑温和引入尺度不变的 RMSE/Huber/逐样本加权项。

---

## Step 3：白盒内部体检（权重、激活与逐阶段轨迹）

把训练好的模型切到 `eval()`，打开内部黑盒检查四件事：

1. **逐阶段 / 逐层中间质量追踪（Stage-by-Stage Trajectory）**：
   - 对迭代式、多阶段、深层残差或编解码架构，打印 `输入基线 → 预处理/先验输出 → Stage 0 → Stage 1 → ... → 最终输出` 每一步的评估指标。
   - *致命病灶*：如果某一步不升反降（例如 Stage 0 突然骤降，后面几层全在拼命“救火”），这就是**内部坍塌（Internal Collapse）**——总分看似能看，实则白白浪费了大部分网络深度！
2. **关键可学习标量与门控体检（Alive vs Dead Check）**：
   - 打印残差步长、融合权重、通道增益、注意力温度、标准化仿射参数等。
   - *致命病灶*：某些通道/分支的增益全部趋近 0（**死分支**），或学出巨大的反号/直流偏置（说明它在强行补偿前端算子的物理错位或数据直流偏移）。
3. **卷积核 / 投影权重形态检查（Filter Geometry Check）**：
   - 检查浅层空间卷积核或投影矩阵是否出现异常的**方向不对称**（例如上行权重系统性远大于下行权重）或**非零核和（DC 漂移）**。
   - *经典启示*：如果网络在无方向偏好的任务中学出强烈不对称卷积核，极可能是在用网络权重硬记数据集中隐蔽的系统性几何/坐标偏移！
4. **子模块参数范数审计（Submodule Norm Concentration）**：
   - 按子模块统计 `||W||_2` 并比较早/中/晚不同 epoch 的变化。
   - *信号*：若验证集回落的同时，某一主干模块的参数范数持续膨胀，而配置中的 `weight_decay` 累计衰减率接近 0，就明确锁定了无约束记忆化源头。

---

## Step 4：健康 vs 病态对照解剖（Differential Autopsy）

当你有一个**在源任务/基线跑得很好**的模型，和一个**在目标任务/新配置跑崩了**的模型时，把**完全相同的 Step 2 + Step 3 诊断脚本同时跑在两个模型上并排对比**：
- 对比每一项内部统计的**比值**（如核和漂移放大了多少倍？哪些通道增益在 A 上活跃而在 B 上归零？哪一阶段在 A 上单调上升而在 B 上骤降？）。
- **差异倍率最大的那个内部量，几乎总是真正的根因**。不要被两个任务表面上的绝对分数差异迷惑，要盯住“内部行为哪里分叉了”。

---

## Step 5：对称性与不变性压力测试（Invariance Stress Test）

凡是遇到**“理论上应该有效的数据增强/正则化开启后反而掉分”**，绝不要草率放弃增强！立即对**已训练的未增强模型**做变换压力测试：
1. 取训练集小样本 `x`，分别输入原始样本 `x` 与合法变换后的样本 `T(x)`（如旋转/翻转、尺度微扰、顺序置换、亮度/偏移缩放等），计算 `T^{-1}(f(T(x)))` 与 `f(x)` 的指标差异。
2. **判读**：
   - 若 `T` 变换导致性能暴跌（例如翻转/旋转后掉几个点），说明**数据本身存在与 `T` 冲突的固定方向/坐标偏置，或模型算子破坏了 `T` 等变性**（如非对称步进采样相位错位、固定位置编码、方向敏感门控）。
   - 直接开启 `T` 增强会把固定偏置旋转/映射成多个互相冲突的方向，逼迫模型学成“平均模糊解”。
   - **破局**：先在前端用等变对齐/标准化消除固定偏置，并修补破坏等变性的算子，使单测等变误差降至接近机器精度后，再重新开启增强——往往会从“暴跌”反转为“大幅突破”！

---

## 附：通用诊断脚本骨架（按需改写，严禁跑在测试集）

```python
"""单次合并运行的白盒诊断模板（减少冷启动导入开销；仅加载训练集子集）"""
import math
import torch

@torch.no_grad()
def run_autopsy(model, train_subset, eval_fn, forward_stages_fn=None, transform_ops=None):
    model.eval()
    # 1. 子模块权重 L2 范数与异常偏置审计
    print("=== 1. SUBMODULE WEIGHT NORMS ===")
    for name, mod in model.named_children():
        l2 = math.sqrt(sum(p.detach().float().pow(2).sum().item() for p in mod.parameters()))
        print(f"  {name:20s}: L2={l2:.4f}")

    # 2. 训练集整体分、误差尾重与分桶统计
    scores, maes, rmses = [], [], []
    stage_accum = {}
    for batch in train_subset:
        pred = model(*batch["inputs"])
        target = batch["target"]
        err = (pred - target).float()
        maes.append(err.abs().mean().item())
        rmses.append(err.pow(2).mean().sqrt().item())
        scores.append(eval_fn(pred, target))
        if forward_stages_fn is not None:
            for k, v in forward_stages_fn(model, batch["inputs"]).items():
                stage_accum.setdefault(k, []).append(eval_fn(v, target))

    mean_mae = sum(maes) / len(maes)
    mean_rmse = sum(rmses) / len(rmses)
    print(f"=== 2. TRAIN SUBSET SUMMARY (N={len(scores)}) ===")
    print(f"  mean_score={sum(scores)/len(scores):.4f} | RMSE/MAE={mean_rmse/max(mean_mae,1e-12):.4f}")

    # 3. 逐阶段/逐层中间质量轨迹（捕捉 Stage 0 坍塌或死层）
    if stage_accum:
        print("=== 3. STAGE-BY-STAGE TRAJECTORY ===")
        for k, vals in stage_accum.items():
            print(f"  {k:16s}: {sum(vals)/len(vals):.4f}")

    # 4. 对称性/不变性压力测试（定位增强冲突根因）
    if transform_ops:
        print("=== 4. INVARIANCE STRESS TEST ===")
        for op_name, fwd_t, inv_t in transform_ops:
            t_scores = []
            for batch in train_subset[:20]:
                t_in = fwd_t(batch["inputs"])
                pred_back = inv_t(model(*t_in))
                t_scores.append(eval_fn(pred_back, batch["target"]))
            print(f"  {op_name:12s}: {sum(t_scores)/len(t_scores):.4f}")
```
