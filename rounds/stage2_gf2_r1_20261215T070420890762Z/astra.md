# astra · stage2_gf2_r1_20261215T070420890762Z


## 任务


# 任务：遥感全色锐化通用架构跨卫星推进（Stage 2 · GF2）

## 0. 阶段定位与核心目标

本项目按 `WV2 → GF2 → WV3` 分阶段推进，目标是让 **1 个统一的轻量级（`< 1,500,000` 参数）宏观架构**在三颗卫星（含降分辨率及原生全分辨率场景）上均具备超越公开 SOTA 的竞争力。你已在 Stage 1（WV2）完成架构定型，现正式进入 **Stage 2 · GF2**：

* **核心目标**：沿用工作区 `final` 标签定型的**同一架构代码**，在 **GF2** 上验证并推进其性能，以 **NewPan 平均 PSNR `48.0–48.1 dB`** 为阶段目标（对标同协议公开基线 `mmmamba 47.99 dB`），完整报告全部 6 项 NewPan 指标。
* **工作区与硬件**：沿用同一离线工作区 `/work/astra` 与物理设备 `ge26-176 GPU 1`（容器内始终使用 `cuda:0`）。本阶段文档独立归档至 `reports/gf2/RESEARCH.md` 与 `reports/gf2/FINAL.md`，训练产物隔离在 `runs/gf2/`（不覆盖根目录 WV2 资产）。
* **时间预算与截止规则**：本轮墙钟 **24 小时**（GF2 数据规模约为 WV2 的 3 倍，单次 300–600 ep 耗时较长，请结合实测单轮耗时合理规划节奏）。**超过 24 小时后严禁启动新训练**；截止前已启动的训练允许自然跑完并完成正式评测与收尾。

开局请先通过 `pan_shell` 核验时间、命令参数、守则与已有阶段记录：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
git tag -l
cat AGENTS.md FINAL.md
ls -la reports/gf2/ 2>/dev/null || true
python run.py --help
python run.py train --help
python run.py status --dataset gf2
```

主训可用 `python launch.py --dataset gf2 --model MODEL --run main300 --epochs 300 --augmentation none`，将 MODEL 替换为定型模型名并按本阶段配置选择损失与增强。等主训完成后，若符合下文条件，可用 `python launch.py --dataset gf2 --run short01 --resume main300`。用 `python run.py status --run gf2/short01` 查看进度。逐轮正式指标与权重哈希见 `runs/gf2/short01/resume_scores.jsonl`，需与主训一并比较。

---

## 1. 运行环境与工具边界

* **`pan_shell`（容器内唯一执行入口）**：所有文件读写、代码编辑、本地 Git 操作、`profile_models.py`、训练与评测均在 `/work/astra` 内通过 `pan_shell` 执行。
* **只读联网检索工具**：`pan_paper_search`、`pan_alphaxiv_discover`、`pan_alphaxiv_read`、`pan_repo_search` / `pan_repo_list` / `pan_repo_read`（仅在遇到明确跨卫星瓶颈时按需使用）。

---

## 2. Stage 2（GF2）独立训练配置

严格遵循 `AGENTS.md` 硬红线（`< 1.5M` 参数、单次推理、禁止修改 `newpan/` 与 PIL 4× bicubic 降采样及 uint8 评测协议），本阶段配置如下（具体 CLI 选项名以 `run.py train --help` 为准）：

* **基础配方**：`batch_size=4`、`AdamW(weight_decay=1e-6)`、`lr=5e-4` 余弦退火至 `eta_min=1e-7`、`clip_norm=1.0`、`L1`（若 Stage 1 最终模型定义了专用 `training_loss` 则沿用或做受控对照）。
* **训练轮次**：**首次测试先跑 `300 ep` 探路**；后续视实测效果与曲线自主决定是否扩至 **`500–600 ep`**。
* **数据增强**：**允许同步几何增强（如 `--augmentation d4`）**；严禁颜色扰动、单模态独立变换或改变波段顺序；正式评测始终关闭增强。

---

## 3. 推进与三层递进决策逻辑（L1 / L2 / L3）

1. **全分辨率兼容快检（秒级）**：若本阶段尚未核验，先跑一次轻量前向检查，确认当前架构对 `(1, 4, 128, 128) / (1, 4, 512, 512) / (1, 1, 512, 512)` 输入输出形状严格匹配且数值有限。
2. **首轮 `300 ep` 原架构探路**：若 `reports/gf2/RESEARCH.md` 尚无 GF2 的 `300 ep` 实测记录，先直接用 Stage 1 定型架构按第 2 节配置跑完 1 次 `300 ep` 探路与 NewPan 正式评测，拿到真实基线与收敛曲线（不先凭空魔改架构）。
3. **基于实测曲线的三层递进决策（L1 → L2 → L3）**：
   - **L1 · 训练与收敛优化（不动架构，优先原地解决）**：
     - 结合 `300 ep` 实测分与曲线，大概率长训更强，可自主扩训至 **`500–600 ep`**，或按曲线诊断调整学习率/训练配方；
     - 若主训已刷到约 **`47.9+ dB`** 附近，可按需启用可选 Resume 冲刺 `48.0–48.1 dB`：从最优权重 `bestPSNR.pth`（轮次 `best_epoch`，上限 `max_epochs`）出发，以原余弦退火曲线在 `best_epoch` 处的学习率（或同量级小 lr）为起点余弦退火至原 `eta_min`，续训 `min(20, max_epochs - best_epoch)` 轮，**完整保留每一个续训 epoch 的 `.pth` 并逐一执行 NewPan 正式评测与记录**，据此择优。
   - **L2 · 定向微创架构修复（仅限有明确诊断依据的局部修正）**：
     - 若 L1（扩训 `500–600 ep` / 调配方 / Resume）后仍明显不及预期，且定位出明确的局部结构缺陷，允许在当前卫星做有针对性的局部架构修正（验证修复期间可自主选用较少轮次加快验证，确认有效后再拉满长训）。**必须在 `reports/gf2/RESEARCH.md` 与 `reports/gf2/FINAL.md` 写明改动原因，并明确标注待收卷后由实验所有者回验 WV2 回归一致性。**
   - **L3 · 宏观架构硬天花板（止损与失败诊断报告）**：
     - 若 L1 + L2 均无法将 GF2 推向目标区间，说明该宏观架构存在跨卫星泛化硬天花板。**严禁在昂贵的 GF2 上推倒重来盲搜新大架构**；请整理详实的跨卫星失败根因诊断报告写入 `reports/gf2/FINAL.md` 后止损收卷，交由所有者如实记录评测结果并决策是否携诊断回撤至 WV2。

---

## 4. 本地记录与收尾交卷清单

* **离线环境无需 `git push`**；每次启动训练前先本地 `git commit`，每轮使用唯一运行名，严禁覆盖历史 `runs/` 或根目录 WV2 的 `RESEARCH.md`/`FINAL.md`。
* 将 GF2 完整实验记录按轮追加至 `reports/gf2/RESEARCH.md`（含训练配置、6 项 NewPan 指标、Params、FLOPs、耗时显存；若做 Resume 须附逐轮 `.pth` 完整评测表）。
* 更新 `reports/gf2/FINAL.md`（全局择优，切勿用更差结果覆盖已有更优记录），汇总 GF2 最终结果、权重路径与 SHA-256、复现命令及跨卫星一致性/L2 回验标注，最后执行本地提交并打标签：
  ```bash
  git add reports/gf2/ models/
  git commit -m "final(GF2): <模型ID与核心GF2 NewPan结果>"
  git tag -f final-gf2
  ```



## 会话记录


我先通过 `pan_shell` 核对截止时间、工作区守则、WV2 定型模型和 GF2 已有记录，再安排全分辨率快检和首轮训练。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

容器确认新训练截止时间为北京时间 12 月 16 日 15:04:20。GF2 还没有训练记录，`models/` 与 `final` 标签一致。首轮将沿用 WV2 的混合损失，关闭增强，按 GF2 的学习率从头训练 300 轮。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

512×512 快检通过，输出形状为 `(1, 4, 512, 512)`，所有数值有限。模型有 123,956 个参数，计算量为 16.175 GFLOPs。`main300` 已在 `ge26-176` 的 `cuda:0` 启动，我会用稳定后的每轮耗时估算后续能安排哪些实验。

> collab_tool_call · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

前 12 轮已完成。首轮用时 109 秒，之后稳定在每轮约 29 秒，预计 300 轮共需约 2.5 小时。第 10 轮浮点验证为 47.6604 dB，是否达标要等训练结束后的正式 NewPan 评分。

> collab_tool_call · completed

> collab_tool_call · completed

训练已过半。浮点验证从第 120 轮的 47.6812 dB 回升到第 155 轮的 48.2622 dB。曲线还有波动，我会等 300 轮跑完，再对照正式评分判断是否值得延长训练。

> collab_tool_call · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

`main300` 正式 NewPan 平均 PSNR 为 **48.819592 dB**，超过目标上沿 0.7196 dB。第 225 轮后训练损失继续下降，浮点验证却回落了 0.1382 dB。我会从第 225 轮做一次 20 轮短续训，逐轮保存并正式评分。主训权重保留，只有正式分更高才替换交付选择。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

20 个续训权重都已完成 200 图评分。第 229 轮以 **48.822173 dB** 胜出，六项指标都比主训略好。PSNR 只提高了 0.002582 dB，单次实验还无法确认这个增益是否稳定。我会重新加载交付权重，复核正式评分和 512×512 前向。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

复评的六项指标与原始结果完全一致，200 张预测 TIFF 的 SHA-256 也逐张匹配。交付权重通过了 512×512 和 320×448 两种尺寸的前向检查。接下来我会把逐轮成绩、校验值和复现命令写入 GF2 报告，再提交并核对 `final-gf2` 标签。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

## Stage 2 · GF2 已完成，超额达标

沿用 WV2 定型架构 `tide_orbit8_mix`，**NewPan 平均 PSNR 达到 48.822173 dB**，超过 MMMamba 基线 **0.8322 dB**。

### 正式评测结果

| 指标 | 主训 300 ep | 短续训最优 |
|---|---:|---:|
| PSNR ↑ | 48.819592 | **48.822173** |
| SSIM ↑ | 0.989772 | **0.989776** |
| SAM (rad) ↓ | 0.009294 | **0.009292** |
| ERGAS ↓ | 0.459686 | **0.459547** |
| SCC ↑ | 0.962115 | **0.962143** |
| Q ↑ | 0.803120 | **0.803249** |

全部 200 张测试图已独立复评，六项指标完全一致。

### 实验结论

- **架构零修改**，与 WV2 `final` 标签代码完全一致。
- 参数量 **123,956**，计算量 **16.175 GFLOPs**。
- 全程关闭增强，沿用 WV2 混合损失。
- 主训第 225 轮达到最佳，短续训第 229 轮进一步提升。
- 两次训练及评测合计约 2 小时 41 分钟。鉴于已经超额达标且训练末段出现回落，决定提前收卷，未扩训至 600 轮。
- 512×512 和矩形输入快检通过。原生全分辨率质量仍待正式验证。

### 交付信息

| 项目 | 结果 |
|---|---|
| 本地标签 | `final-gf2` |
| 最终提交 | `43a480d` |
| 交付权重 | `runs/gf2/short01/checkpoints/bestPSNR.pth` |
| 实验记录 | `reports/gf2/RESEARCH.md` |
| 最终报告 | `reports/gf2/FINAL.md` |

**权重 SHA-256**

```text
5343a60bdf3dcafe77c0346066a002c8a1d78dd345e9cbb5635cb33e7b32ec7e
```

20 个续训权重及逐轮正式评测均完整保留。Git 工作区干净，WV2 资产未改动。

**目前同一架构已在 WV2 和 GF2 两个阶段均超额达标，可以进入 Stage 3 · WV3。**
