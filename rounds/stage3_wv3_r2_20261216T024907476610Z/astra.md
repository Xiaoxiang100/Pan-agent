# astra · stage3_wv3_r2_20261216T024907476610Z


## 任务


当前为 WV3 第 2 轮，本轮从独立的新对话开始。研究预算为 24 小时，实际开钟与截止时间以 /etc/round.json 为准。请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。

请先复盘 reports/wv3/RESEARCH.md、reports/wv3/FINAL.md 和已有训练评测记录，找出未达标的具体原因，基于证据设计本轮实验，避免重复已完成的训练。下方正文中的示例运行名（如 `main300`/`short01`）仅用于首轮，本轮必须改用带轮次前缀的新唯一运行名（如 `r2_main300`）。

# 任务：遥感全色锐化通用架构跨卫星推进（Stage 3 · WV3）

## 0. 阶段定位与核心目标

本项目按 `WV2 → GF2 → WV3` 分阶段推进，目标是让 **1 个统一的轻量级（`< 1,500,000` 参数）宏观架构**在三颗卫星（含降分辨率及原生全分辨率场景）上均具备超越公开 SOTA 的竞争力。现进入最终阶段 **Stage 3 · WV3**：

* **核心目标**：沿用工作区已定型的**同一架构代码**，在 **WV3（无数据增强）** 上验证并推进纯架构跨传感器硬实力，以 **NewPan 平均 PSNR `≥ 31.4 dB`** 为阶段目标（对标同协议公开基线 `mmmamba 31.23 dB`），完整报告全部 6 项 NewPan 指标。
* **工作区与硬件**：沿用同一离线工作区 `/work/astra` 与物理设备 `ge26-176 GPU 1`（容器内始终使用 `cuda:0`）。本阶段文档独立归档至 `reports/wv3/RESEARCH.md` 与 `reports/wv3/FINAL.md`，训练产物隔离在 `runs/wv3/`（不覆盖 WV2 与 GF2 历史资产）。
* **时间预算与截止规则**：本轮墙钟 **24 小时**（WV3 数据规模约为 WV2 的 2.5 倍，单次 300–600 ep 耗时较长，请结合实测单轮耗时合理规划节奏）。**超过 24 小时后严禁启动新训练**；截止前已启动的训练允许自然跑完并完成正式评测与收尾。

开局请先通过 `pan_shell` 核验时间、命令参数、守则与已有阶段记录：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
git tag -l
cat AGENTS.md FINAL.md
ls -la reports/gf2/ reports/wv3/ 2>/dev/null || true
python run.py --help
python run.py train --help
python run.py status --dataset wv3
```

主训可用 `python launch.py --dataset wv3 --model MODEL --run main300 --epochs 300 --augmentation none`，将 MODEL 替换为定型模型名并按本阶段配置选择损失与增强。等主训完成后，若符合下文条件，可用 `python launch.py --dataset wv3 --run short01 --resume main300`。用 `python run.py status --run wv3/short01` 查看进度。逐轮正式指标与权重哈希见 `runs/wv3/short01/resume_scores.jsonl`，需与主训一并比较。

---

## 1. 运行环境与工具边界

* **`pan_shell`（容器内唯一执行入口）**：所有文件读写、代码编辑、本地 Git 操作、`profile_models.py`、训练与评测均在 `/work/astra` 内通过 `pan_shell` 执行。
* **只读联网检索工具**：`pan_paper_search`、`pan_alphaxiv_discover`、`pan_alphaxiv_read`、`pan_repo_search` / `pan_repo_list` / `pan_repo_read`（仅在遇到明确跨卫星瓶颈时按需使用）。

---

## 2. Stage 3（WV3）独立训练配置

严格遵循 `AGENTS.md` 硬红线（`< 1.5M` 参数、单次推理、禁止修改 `newpan/` 与 PIL 4× bicubic 降采样及 uint8 评测协议），本阶段配置如下（具体 CLI 选项名以 `run.py train --help` 为准）：

* **基础配方**：`batch_size=4`、`AdamW(weight_decay=1e-6)`、`lr=5e-4` 余弦退火至 `eta_min=1e-7`、`clip_norm=1.0`、`L1`（若前置阶段最终模型定义了专用 `training_loss` 则沿用或做受控对照）。
* **训练轮次**：**首次测试先跑 `300 ep` 探路**；后续视实测效果与曲线自主决定是否扩至 **`500–600 ep`**。
* **数据增强（硬约束）**：**严格关闭数据增强（必须保持 `--augmentation none`）**，禁止启用 `d4` 或任何其他增强手段；正式评测始终关闭增强。

---

## 3. 推进与三层递进决策逻辑（L1 / L2 / L3）

1. **全分辨率兼容快检（秒级）**：若本阶段尚未核验，先跑一次轻量前向检查，确认当前架构对 `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` 输入输出形状严格匹配且数值有限。
2. **首轮 `300 ep` 原架构探路**：若 `reports/wv3/RESEARCH.md` 尚无 WV3 的 `300 ep` 实测记录，先直接用前置阶段定型架构按第 2 节配置（`--augmentation none`）跑完 1 次 `300 ep` 探路与 NewPan 正式评测，拿到真实基线与收敛曲线（不先凭空魔改架构）。
3. **基于实测曲线的三层递进决策（L1 → L2 → L3）**：
   - **L1 · 训练与收敛优化（不动架构，优先原地解决）**：
     - 结合 `300 ep` 实测分与曲线，大概率长训更强，可自主扩训至 **`500–600 ep`**，或按曲线诊断调整学习率/训练配方；
     - 若主训已逼近目标且后期收敛趋平，可按需启用可选 Resume 冲刺：从最优权重 `bestPSNR.pth`（轮次 `best_epoch`，上限 `max_epochs`）出发，以原余弦退火曲线在 `best_epoch` 处的学习率（或同量级小 lr）为起点余弦退火至原 `eta_min`，续训 `min(20, max_epochs - best_epoch)` 轮，**完整保留每一个续训 epoch 的 `.pth` 并逐一执行 NewPan 正式评测与记录**，据此择优。
   - **L2 · 定向微创架构修复（仅限有明确诊断依据的局部修正）**：
     - 若 L1（扩训 `500–600 ep` / 调配方 / Resume）后仍明显不及预期，且定位出明确的局部结构缺陷（例如无增强下过拟合或特征退化），允许在当前卫星做有针对性的局部架构修正（验证修复期间可自主选用较少轮次加快验证，确认有效后再拉满长训）。**必须在 `reports/wv3/RESEARCH.md` 与 `reports/wv3/FINAL.md` 写明改动原因，并明确标注待收卷后由实验所有者回验 WV2 / GF2 回归一致性。**
   - **L3 · 宏观架构硬天花板（止损与失败诊断报告）**：
     - 若 L1 + L2 均无法将 WV3 推向目标区间，说明该宏观架构存在跨卫星泛化硬天花板。**严禁在昂贵的 WV3 上推倒重来盲搜新大架构**；请整理详实的跨卫星失败根因诊断报告写入 `reports/wv3/FINAL.md` 后止损收卷，交由所有者如实记录评测结果并决策是否携诊断回撤至 WV2。

---

## 4. 本地记录与收尾交卷清单

* **离线环境无需 `git push`**；每次启动训练前先本地 `git commit`，每轮使用唯一运行名，严禁覆盖历史 `runs/` 或 WV2 / GF2 的归档文档。
* 将 WV3 完整实验记录按轮追加至 `reports/wv3/RESEARCH.md`（含训练配置、6 项 NewPan 指标、Params、FLOPs、耗时显存；若做 Resume 须附逐轮 `.pth` 完整评测表）。
* 更新 `reports/wv3/FINAL.md`（全局择优，切勿用更差结果覆盖已有更优记录），汇总 WV3 最终结果及三卫星跨传感器总览、权重路径与 SHA-256、复现命令及 L2 回验标注，最后执行本地提交并打标签：
  ```bash
  git add reports/wv3/ models/
  git commit -m "final(WV3): <模型ID与核心WV3 NewPan结果>"
  git tag -f final-wv3
  ```



## 会话记录


我会先通过 `pan_shell` 核对本轮时限、仓库守则和历史记录，再对照训练曲线与正式评测，找出值得用新运行验证的问题。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

本轮新训练截止于 12 月 17 日 02:49:07 UTC。上轮最佳 `pan600` 为 31.235205 dB，已到第 600 轮，无法续训。`joint300` 留下了第 58 轮权重，我会用它检查乘积反馈的数值范围。日志每 10 秒才更新一次，所以第 449 批只能定位到故障附近。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · failed

我在 `pan600` 的原始曲线里也发现了失稳迹象。它第 55 轮的浮点 PSNR 跌到 −51.29 dB，第 60 轮又恢复到 30.73 dB。这个模型没有乘积反馈，所以还要区分主干本身的波动和乘积项可能造成的放大。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

固定输入压力测试复现了一个具体风险。给第一段内部预览加 2 后，原乘积反馈的第八段差值达到约 3.9×10³⁴，梯度范数变为无穷。只在计算观测时把预览限制到 `[0,1]`，同一测试的梯度就保持有限。我会从头训练这个局部修复，与上轮 `pan300` 做同配方对照。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · failed

> 工具调用 `pan_shell` · completed

`r2_bound300` 已从干净提交 `78ba98a` 启动。对上轮两份权重做全训练集只读检查时，第八段反馈输出的最大绝对值从第 55 轮的 31.23 升到第 58 轮的 396.13。两份权重都没有直接产生非有限值，但这次检查证实了正常输入下也会出现放大。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

我复算了 `pan300` 和 `pan600` 的全部 200 张正式预测。长训后，绝对误差至少为 16 个灰度级的元素仍占 5.08%，却贡献了 55.03% 的平方误差。这个比例几乎没变。如果当前修复仍未达标，下一步会检验原混合损失是否给了这些大误差足够的权重。现在先等训练越过上轮失稳区间。

> 工具调用 `pan_shell` · completed

`r2_bound300` 已完成 74 轮，越过了上次第 59 轮的中断点。近期每轮约 26–27 秒，预计还需约 1 小时 40 分钟。当前最高浮点 PSNR 为 30.9235 dB，正式比较要等训练结束后导出评分。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · failed

> 工具调用 `pan_shell` · completed

`r2_bound300` 已完成 300 轮训练，浮点最高分出现在最后一轮，为 31.212082 dB。现在正在导出 200 张预测并运行 NewPan。我也准备好了只替换损失函数的对照，前向代码和参数量保持一致。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`r2_bound300` 的 NewPan 正式分为 **31.219925 dB**，同长度下六项都优于 `pan300`，但仍比 `pan600` 低 0.015280 dB。我保留了上轮最佳记录，并启动 `r2_log300`，检验去掉混合损失中的 L1 项能否进一步降低大误差。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

我用训练集检查了两份已完成权重的卷积梯度。两者都显示，最后几段预览和输出层在不同方向上需要的修正较一致，但现有旋转共享约束限制了这部分调整。这个发现给出了下一项局部对照的依据。我会先等损失对照跑完，再决定是否需要改动这些层。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`r2_log300` 的最高浮点分为 31.142819 dB，低于混合损失对照，正式评分正在进行。我会按训练集诊断准备下一组实验，只放松后四段预览、末块和输出层的方向共享约束，保留前面的主干。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

正式结果确认，纯对数 MSE 得到 31.170568 dB，比混合损失低 0.049357 dB，其他五项也都变差。后续会恢复混合损失。新候选正在做初始输出一致性、512×512 前向和梯度检查。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`r2_axis300` 已从提交 `3584f95` 启动。新增 33,408 个参数后，模型总计 159,668 个参数。初始化时，两种测试尺寸的输出都与对照逐值一致，新增参数均获得了有限的非零梯度。接下来等它完成同配方的 300 轮对照。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`r2_axis300` 过半时还没有表现出稳定优势。第 150 轮浮点分为 31.0686 dB，同期 `r2_bound300` 为 31.1081 dB。我会让它继续收敛，同时检查第四波段的误差是否随图像纹理或空间位置系统性变化。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

第四波段的误差和 PAN 水平梯度之间存在系统性关联。同一训练图左右两半的关联强度相关系数为 0.67，说明只看局部可能漏掉整幅图共有的偏差。我会用一个小型通道调节模块检验这点，保留原本的八段结构和单次前向。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`r2_axis300` 正式分为 31.224196 dB，仅比有界反馈对照高 0.004271 dB，另有四项指标略差。这个增益不足以支持把两个改动叠加。`r2_scene300` 已从有界反馈版本单独加入全图统计，开始同长度验证。

> 工具调用 `pan_shell` · completed

`r2_scene300` 第 225 轮的浮点 PSNR 达到 **31.415064 dB**，首次越过 31.4。这个读数只用于选权，是否达标还要看完整 200 图的 NewPan 正式结果。按最近速度，剩余训练约需 38 分钟。

> 工具调用 `pan_shell` · completed

**WV3 已正式达标。** `r2_scene300` 第 290 轮权重在 200 张图上的 NewPan 平均 PSNR 为 **31.446046 dB**，比上轮最佳高 0.210842 dB，六项指标全部改善。我会先把这份成绩和权重哈希写入交付报告，再核对逐图收益并做同模型长训对照。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

配对检查显示，加入全图门控后，200 张中有 178 张 PSNR 提高，提升中位数为 0.1969 dB，四个波段的 RMSE 都下降了。达标结果已写入本地提交。`r2_scene600` 已从随机初始化启动，用于和上轮 600 轮主训做同长度比较，预计约需 5 小时。

> 工具调用 `pan_shell` · completed

长训已完成 506 轮，第 505 轮的浮点 PSNR 达到 31.458225 dB，比 300 轮主训的浮点峰值高约 0.0195 dB。余下约 50 分钟，我会等正式评分后再选择交付权重。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

600 轮训练已结束，最佳浮点权重在第 580 轮，最后 20 轮的浮点分变化不到 0.0004 dB。这个位置符合短续训条件。我会在主训正式评分完成后，从第 580 轮权重和对应学习率出发，保留并正式评测全部 20 份续训权重。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`r2_scene600` 的 NewPan 正式分为 **31.471915 dB**，比 300 轮主训高 0.025868 dB，六项均改善。`r2_short20` 已按原流程启动。主训权重和成绩已单独保存，续训只有在正式分更高时才会替换交付选择。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

20 轮续训已跑完，逐轮 NewPan 评分已完成 7 份。目前第 587 轮领先主训约 0.00027 dB，差距很小。我会等 20 份全部评完，逐一核对哈希，并独立重载最高分权重复评。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

20 份续训权重和评分清单已全部核对。最高分来自第 591 轮，为 **31.472465 dB**，比主训高 0.000551 dB。ERGAS 略好，另外四项略低。我会按预设的 PSNR 主指标选这份权重，并在报告里保留主训的完整成绩和差异。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

交付权重通过了 512×512 和两种矩形尺寸检查，输出形状正确且数值有限。不过，三路输入各自独立随机生成时，未裁剪输出幅度很大。我会补查真实 WV3 输入上的越界比例，并在报告里区分尺寸兼容性和原生全分辨率质量。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

独立重载复评已完成，六项 NewPan 指标与原记录逐值相同，200 张预测 TIFF 的 SHA-256 也全部一致。现在只剩原始输出范围检查和最终提交。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

## WV3 第 2 轮完成，正式达标

交付模型 **`tide_orbit8_scene`**，NewPan 平均 PSNR 达到 **31.472465 dB**，超过阶段目标 0.072465 dB，超过 MMMamba 参考值约 0.2425 dB。

### 正式评测结果

| 指标 | 上轮最佳 | 本轮最佳 |
|---|---:|---:|
| PSNR ↑ | 31.235205 | **31.472465** |
| SSIM ↑ | 0.930779 | **0.933657** |
| SAM ↓ | 0.069731 | **0.067819** |
| ERGAS ↓ | 2.866545 | **2.785401** |
| SCC ↑ | 0.965356 | **0.967371** |
| Q ↑ | 0.892402 | **0.896265** |

六项全部改善。模型共 **142,644 参数，16.402 GFLOPs**，全程关闭数据增强，单模型单次推理。

主要收益来自有界乘积观测反馈和全图统计门控。300 轮主训已达到 31.446046 dB，600 轮达到 31.471915 dB，20 轮续训后选中第 591 轮权重。

### 三卫星总览

| 卫星 | NewPan PSNR | 状态 |
|---|---:|---|
| WV2 | 43.042364 | 达标 |
| GF2 | 48.822173 | 达标 |
| WV3 | 31.472465 | 达标 |

### 交付与核验

- **权重** `runs/wv3/r2_short20/checkpoints/bestPSNR.pth`
- **SHA-256** `c1aa197cd1682f58641e8e3f1f47b71ca6647325880c88a13b040d26506b9aff`
- **研究记录** `reports/wv3/RESEARCH.md`
- **交付报告** `reports/wv3/FINAL.md`
- **最终提交** `820b16f`
- **本地标签** `final-wv3`

20 份续训权重及逐轮六项评测均已保留。独立重载复评的六项指标和全部 200 张预测文件哈希完全一致。Git 工作树干净。

**待回验事项**：本轮 L2 局部修复仍须由实验所有者在 WV2、GF2 回验。512×512 前向形状及有限性检查通过，但独立随机失配输入存在输出幅值风险，原生全分辨率质量尚未实测。

本轮耗时约 17 小时 35 分钟，已在预算内完成收卷。
