# 任务：遥感全色锐化通用网络架构自主研究（Stage 1 · WV2 `Round 2` 续跑）

## 0. 本轮背景与续跑定位

这是 Stage 1（WV2 架构发现）的 **`Round 2` 独立续跑**。工作区保留了上一轮完整的代码提交历史、`final` 标签对应的最优模型、`FINAL.md` 与 `RESEARCH.md`，本轮以全新空白会话启动，请你以客观视角重新诊断并继续突破。

* **整体目标**：设计出 **1 个统一的轻量级（`< 1,500,000` 参数）四波段全色锐化宏观架构**，服务于后续 `WV2 → GF2 → WV3` 推进及原生全分辨率整图推理（与 `models/pan_mamba.py` 一致，支持动态整倍高宽，不写死 `128×128`）。
* **本阶段目标**：在 WV2 `test128` 完整 80 图上继续冲优，以 **NewPan 平均 PSNR ≥ 42.6 dB** 为阶段目标并尽可能突破，最终只交付 **1 个跨轮全局最强单一架构**。
* **工作区与硬件**：隔离离线工作区位于 `/work/gemini`，分配物理设备为 `ge26-176 GPU 0`（容器内始终使用 `cuda:0`）。
* **时间预算与截止规则**：本轮墙钟 **11 小时**（WV2 单卡 300 ep 通常约 2–3 小时，约够 4–5 次完整训练）。**超过 11 小时后严禁提出新实验或启动新训练**；截止前已启动的最后一轮训练允许自然跑完并完成正式评测与收尾。

开局请先通过 `pan_shell` 核验时间、守则与上一轮归档资产（**不要一次性把 `references/` 全部源码读入上下文**）：

```bash
pwd
cat /etc/round.json
date -u
git status --short
git rev-parse HEAD
git tag -l
cat AGENTS.md BASELINES.md FINAL.md RESEARCH.md
python run.py status
```

---

## 1. 运行环境与工具边界

工作区位于离线隔离 GPU 容器，所有操作与公开资料查阅严格按以下分工执行：
* **`pan_shell`（容器内唯一执行入口）**：所有文件读写、代码编辑、本地 Git 操作、`profile_models.py`、后台训练与监控，**必须且仅能通过 `pan_shell` 在 `/work/gemini` 内执行**。
* **只读联网检索工具**：`pan_paper_search`、`pan_alphaxiv_discover`、`pan_alphaxiv_read`、`pan_repo_search` / `pan_repo_list` / `pan_repo_read`（用于基于明确瓶颈的定向检索；引用外部思想须在 `RESEARCH.md` 写明出处、commit SHA 与许可）。

---

## 2. 本轮独立诊断与探索要求

1. **独立复盘与自主决策**：
   - 通读 `FINAL.md`、`RESEARCH.md` 与 `final` 标签对应的上一轮最优模型源码，**独立诊断上一轮的真实性能瓶颈与已验证的负结果**（避免重复已经证伪的路线）。
   - 基于诊断自主判断本轮是**沿当前最优架构做关键结构升级**，还是**切换新的宏观架构路线**（可按需精读 `references/` 中尚未充分挖掘的参考源码，或在定位具体瓶颈后定向联网检索）。
2. **严格遵守 `AGENTS.md` 硬性守则**：
   - 单模型 `< 1,500,000` 参数、单次推理、从随机初始化从头训满 300 ep（**WV2 不做 Resume**）、禁止外部数据/预训练权重/TTA/集成、禁止修改 `newpan/` 与 `pan_pipeline.py` 降采样及评测逻辑。
   - 遵循 `AGENTS.md` 第 3 节的训练配置与数据增强原则：更建议先确保纯网络结构本身在默认 `--augmentation none` 下相对 `BASELINES.md` 取得实质涨幅，再按需结合合法同步几何增强（如 `--augmentation d4`）进一步冲分（牢记后续 Stage 3 · WV3 关闭增强）。
3. **跨轮资产保护（严禁覆盖历史）**：
   - 每轮实验使用**新的唯一运行名**（建议带轮次前缀，如 `r2_exp01`），严禁覆盖或删除上一轮 `runs/` 中的历史目录。
   - 每次训练前先本地 `git commit`（保证 `git_dirty=false`）；**离线环境无需也不要 `git push`**。
   - 向 `RESEARCH.md` **末尾追加**本轮新实验记录（严禁清空或覆盖上一轮记录）。

---

## 3. 截止与收尾交卷清单

最后一轮训练自然结束后，按以下清单完成收尾并用中文总结汇报：
1. **跨轮全局择优**：将本轮最优结果与上一轮 `FINAL.md` 客观对比，**以全局最优的单一架构作为最终交付**（若本轮未超越上一轮，须如实保留上一轮架构为最终主推并完整记录本轮负结果，切勿将 `final` 标签覆盖为更差版本）。
2. 更新 `FINAL.md`（写明全局最优模型 ID、架构原理与跨轮演化依据、commit SHA、运行名与完整配方、权重路径与 SHA-256、全部 6 项 NewPan 指标及无增强对照、Params、FLOPs、耗时显存、外部参考出处与复现命令）。
3. 执行本地提交并更新 `final` 标签：
   ```bash
   git add FINAL.md RESEARCH.md models/
   git commit -m "final(Round 2): <全局最优模型ID与核心WV2 NewPan结果>"
   git tag -f final
   ```
