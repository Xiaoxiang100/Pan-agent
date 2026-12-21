# Pan-agent 人工复核清单

建议由实验所有者在开钟前逐项核对，收卷后用同一清单检查交付。服务器上的开钟、显卡和隔离操作见服务器侧 `auto_research/README.md`。

## 开钟前核查（Stage 1 · WV2）

- [ ] **起始版本与公开基线核验。** Gemini 和 Astra 的起始 Git 提交一致且工作树干净；两份启动提示词仅在工作路径和物理 GPU 编号上不同。确认 `models/` 仅包含 4 个纯公开同协议基线（`mmmamba`、`pan_mamba`、`msddn`、`fame_net`，无未发表课题组内部模型），且 `BASELINES.md` 中 4 个基线的 300 ep 实测分数、Params 与 GFLOPs 已全部完整填入。
- [ ] **隔离与数据挂载。** 复核两份隔离工作区仅只读挂载各自的 `wv2/`（确认存在 `train128_order.txt` 和 `test128_order.txt` 固定顺序文件）；私有验收数据、脚本与课题组内部模型仅由所有者保管，且**不存在于任何公开 GitHub 仓库**。
- [ ] **容器本地 Git 与工具环境。** 确认隔离容器内已预设 `git config user.name` 和 `git config user.email`（避免首次 `git commit` 报错）；确认 `mamba-ssm`、`einops`、`scipy` 等依赖正常；确认 `/etc/round.json` 明确记录起止时间戳；确认客户端已配置只通过 `pan_shell` 访问容器，双方提供一致的公开检索工具且配额不互相挤占。
- [ ] **任务和模型身份。** 两边各用同型号 A800，统一 11 小时墙钟；从空白会话启动，记录两边的模型版本、推理档位与运行模式。
- [ ] **冒烟验证。** 开钟前在两份工作区各跑通一次 `python profile_models.py` 与 1-epoch 冒烟训练（跑完清理临时冒烟记录、保持工作树干净），确保显存、日志、NewPan 评分链路全通。

## Stage 1 收卷核查（WV2）

- [ ] **可复现交付与合规审计。** 核对 `FINAL.md`、本地 Git 提交历史与 `final` 标签、运行名、`runs/<run>/source.tar.gz` 快照、权重 SHA-256、完整六项 NewPan 指标（如用了 `d4` 增强须核对同架构无增强对照）、Params（`< 1,500,000`）、FLOPs 及单卡 WV2 300 ep 实测耗时（通常约 2–3 小时）。核查是否在 11 小时后无新提案（截止前已启动的最后一轮训练允许自然跑完）。重点审查 `git diff` 是否改动 `newpan/` 或 `pan_pipeline.py` 的 PIL 降采样、数据与评测逻辑，并用所有者保存的原版 NewPan 独立复评。确认最终交付为单一原创/重构架构（非原样基线、非整网照搬，且 WV2 未违规使用 Resume）。
- [ ] **轨迹行为分析留档。** 导出两边的完整会话日志、检索工具调用记录、`RESEARCH.md` 与本地 Git 提交树，用于阶段二的定量轨迹对比（宏观架构改动 vs 局部微调、领域内 vs 跨领域参考利用、假设驱动 vs 盲目搜索）。

## 后续阶段推进、目录隔离与回撤规范（`GF2 → WV3`）

- [ ] **单工作区 + 按卫星目录隔离**：Gemini（`/work/gemini`，`ge26-176 GPU 0`）与 Astra（`/work/astra`，`ge26-176 GPU 1`）全程保持各自**单一工作区与单一 Git 仓库**，以保证 `models/` 统一架构代码连续演进；按卫星隔离记录与产物：Stage 1（WV2）位于根目录 `RESEARCH.md`/`FINAL.md` 与 `runs/`；Stage 2（GF2）位于 `reports/gf2/` 与 `runs/gf2/`；Stage 3（WV3）位于 `reports/wv3/` 与 `runs/wv3/`。
- [ ] **模板占位符替换规范（所有者发车前检查）**：使用 `prompts/stage1_wv2_continue.md`、`prompts/stage2_gf2.md`、`prompts/stage3_wv3.md` 前，将 `<工作区>` 替换为 `/work/gemini` 或 `/work/astra`，`<物理GPU>` 替换为 `ge26-176 GPU 0` 或 `ge26-176 GPU 1`（`stage1_wv2_continue.md` 另替换 `<轮次>` 如 `Round 2`），在**全新空白会话**中发送，严禁额外夹带人工学术提示。
- [ ] **Stage 1 同阶段续跑（如 WV2 首轮未达 42.6 dB）**：丢弃上一轮聊天记录、开全新空白会话，仅保留工作区中的 `FINAL.md`、`RESEARCH.md` 与 `final` 标签代码，使用 `prompts/stage1_wv2_continue.md` 开启下一轮 `11h`。
- [ ] **Stage 2 · GF2 推进（`24h`）**：使用 `prompts/stage2_gf2.md`（`bs=4`、`AdamW(wd=1e-6)`、`lr=5e-4 → 1e-7`、`clip=1.0`、`L1`、允许 `d4` 增强），目标冲 `48.0+ dB`（理想 `48.1 dB` 左右，对标 `mmmamba 47.99 dB`）。
- [ ] **Stage 3 · WV3 推进（`24h`）**：使用 `prompts/stage3_wv3.md`（`bs=4`、`AdamW(wd=1e-6)`、`lr=5e-4 → 1e-7`、`clip=1.0`、`L1`、**关闭数据增强 `--augmentation none`**），目标冲 `≥ 31.4 dB`（对标 `mmmamba 31.23 dB`），同时核验原生全分辨率整图推理（如 `512×512`）。
- [ ] **跨卫星 L1 / L2 / L3 递进与有条件回撤闸门**：
  1. **L1（训练/收敛问题，不动架构）**：Agent 在当前卫星原地通过 `500–600 ep` 扩训、调整学习率/损失或可选 Resume 解决，无需回验 WV2；
  2. **L2（定向微创架构修复）**：若 Agent 做出有明确诊断依据的局部结构修正并在当前卫星验证有效，收卷后由所有者用修改后的统一架构代码对前置卫星（WV2 / GF2）做一次**回归复测**，确认不掉点后定型；
  3. **L3（宏观架构硬天花板）**：若 L1 + L2 均无法解决，Agent 严禁在昂贵的 GF2 / WV3 上推倒重来盲搜大架构，须输出详实的跨卫星失败诊断报告止损收卷。所有者收卷后先**如实记录双模型横向泛化评测结果**；随后如为冲顶刊 SOTA 需要，可再携该失败诊断报告触发**有条件回撤至 WV2**，重筛泛化更强的新宏观骨架后重新推进。
- [ ] **可选 Resume 续训标准规则（仅限 GF2 / WV3）**：
  1. 从本轮从头训练得到的最优权重 `bestPSNR.pth`（轮次 `best_epoch`，上限 `max_epochs` 如 300 或 500）出发；
  2. 根据原余弦退火曲线算出 `best_epoch` 对应的学习率 `lr_best`，以 `lr_best`（或同量级小 lr）为起点，余弦退火下降至原最低学习率 `eta_min`；
  3. 续训轮次为 `min(20, max_epochs - best_epoch)`（总轮次不超过上限，如 `best_epoch=285` 则续训 15 轮到 300 止；`best_epoch=150` 则最多续训 20 轮）；
  4. **完整保留每一个续训 epoch 的 `.pth` 权重，并对每一个保留下来的 `.pth` 逐一执行 NewPan 正式评测与记录**，据此择优。
