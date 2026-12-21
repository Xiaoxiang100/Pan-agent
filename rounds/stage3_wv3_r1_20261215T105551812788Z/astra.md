# astra · stage3_wv3_r1_20261215T105551812788Z


## 任务


当前为 WV3 第 1 轮，本轮从独立的新对话开始。研究预算为 24 小时，实际开钟与截止时间以 /etc/round.json 为准。请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。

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


我会先通过 `pan_shell` 核对本轮时钟、工作区守则和前两阶段记录，确认定型模型和训练参数。随后先做全分辨率快检，再启动关闭增强的 300 轮基线。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

本轮新训练截止时间是 12 月 16 日 10:55:51 UTC。WV3 还没有运行记录。WV2 和 GF2 都用了 `tide_orbit8_mix`，所以首训会保留它的专用混合损失，从随机初始化开始。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

`main300` 已启动。三个阶段的模型代码完全一致，实测 123,956 个参数、16.175 GFLOPs。512×512 快检通过，输出尺寸正确、数值全部有限。这个检查只能确认大图能跑，原生全分辨率画质还没有评分。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

训练已跑完 7 轮，实际配置确认是 `augmentation=none`，每轮 538 步。最近几轮稳定在约 23 秒，预计 13:00 UTC 左右完成主训。我会等 200 张图的 NewPan 正式结果，再决定是否续训。

> 工具调用 `pan_shell` · completed

主训已完成 98/300 轮。目前最高浮点 PSNR 是第 90 轮的 30.7103 dB。这个分数只用于选权，最终成绩还要看按规定截断到 uint8 后的正式评测。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

已完成 207/300 轮。第 195、200、205 轮的浮点 PSNR 依次为 30.8206、30.8345、30.8463 dB，仍在改善。我会重点看最后 95 轮的变化，判断延长训练是否有用。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

300 轮主训的正式 PSNR 为 **30.9595 dB**，比 MMMamba 低 0.2705 dB，距目标差 0.4405 dB。最佳权重出现在第 295 轮，只剩 5 轮可续训，且学习率已很低。我会保持模型、损失和其他设置不变，从头跑 600 轮，单独检验延长训练能补多少差距。

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

`main600` 已从头启动。训练期间，我会用现有预测排查误差集中在哪些波段和区域，并用训练集检查 PAN 与多光谱细节是否存在固定方向的偏移。这能帮助判断四向共享卷积是否限制了 WV3 的表现。

> collab_tool_call · completed

> collab_tool_call · completed

> collab_tool_call · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

在全部 2,150 张训练图上，四个波段都出现了同一规律。多光谱细节与左侧一像素 PAN 细节的相关系数为 0.69–0.75，同位置只有 0.30–0.34。这个方向差异可能让四向共享卷积吃亏。我会等 600 轮结果，再判断是否需要局部修正。

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

600 轮对照已完成 574 轮，当前最高浮点 PSNR 为 31.0522 dB，比 300 轮主训的浮点峰值高约 0.09 dB。提升还不足以填平差距，等正式评测完成后，我会按预设条件决定是否进入 L2。

> 工具调用 `pan_shell` · completed

600 轮正式成绩是 **31.0545 dB**，六项指标都改善了，但仍比目标低 0.3455 dB。最后 10 轮浮点分几乎没变。我会进入 L2，只让输入层的 PAN 卷积按方向学习不同的修正，保留八段反馈和其余共享结构。先跑 300 轮，与原版同轮数对照。这个改动需要收卷后由实验所有者回验 WV2 和 GF2。

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

局部修正只增加了 576 个参数，总计 124,532 个，计算量仍为 16.175 GFLOPs。新增参数从零开始，初始输出在矩形和 512×512 输入上都与原版逐值一致。梯度检查也确认了这 576 个参数都能学习。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

局部修正版在第 150 轮的浮点 PSNR 为 31.0899 dB，原版同一轮为 30.7637 dB。这个差距支持继续验证方向修正，最终收益仍以两次 300 轮训练的正式成绩为准。

> 工具调用 `pan_shell` · completed

`pan300` 的正式 PSNR 达到 **31.2018 dB**，比原版同轮数高 0.2423 dB，六项指标都改善了。最佳权重在第 300 轮，已没有可续训轮次。我会从头跑 600 轮做同长度对照，同时检查八段反馈能否准确反映 WV3 的四波段观测。

> 工具调用 `pan_shell` · completed

> collab_tool_call · completed

> collab_tool_call · completed

> collab_tool_call · completed

> collab_tool_call · completed

200 张测试图中，方向修正让 195 张的均方根误差下降。另一个线索来自四波段缩放。用正式预测模拟内部预览时，把第四波段参与前三带的加权计算，观测误差从 0.03255 降到 0.00689。第四带很暗时直接相除会放大误差，所以还需要受控实验验证。原始数据和评分流程保持不变。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

> 工具调用 `pan_shell` · completed

`pan600` 正式成绩为 **31.2352 dB**，比给定基线高 0.0052 dB，距目标还差 0.1648 dB。这个领先很小，单个种子无法证明稳定优势。下一次对照只改内部反馈，保留原来的四带误差，再加入前三带与第四带的乘积误差，避免在暗区做除法。

> collab_tool_call · completed

> 工具调用 `pan_shell` · completed

新增的三个反馈通道通过了形状和梯度检查。它们从零权重开始，初始输出与 `pan300` 的模型逐值一致。新版共有 126,260 个参数、16.402 GFLOPs，仍远低于参数上限。

> collab_tool_call · completed

> collab_tool_call · completed

> collab_tool_call · completed
