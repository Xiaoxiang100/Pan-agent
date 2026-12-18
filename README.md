# Astra · 全色锐化研究归档

[统一架构验收报告](archive/acceptance/summary/REPORT.md) · [三份最终权重](archive/acceptance/summary/weights) · [40 次实验索引](archive/EXPERIMENTS.md) · [正式分数 CSV](archive/acceptance/summary/metrics.csv) · [全部轨迹清单](archive/trajectories.csv)

代码沿用 `final-wv3` 的 `tide_orbit8_scene`，共 142,644 个参数。各卫星独立训练，关闭增强。统一架构在 test128 上的正式 NewPan PSNR 为 WV2 **43.1058**、GF2 **49.3805**、WV3 **31.4725** dB。原 WV2 和 GF2 报告使用早期的 `mix` 权重，比较时请以验收报告为准。

## 研究轨迹与版本

原始 Git 历史含 67 个提交。点击轨迹目录可以查看该轮的原始 Codex JSONL 事件、提示、标准错误和最后消息。四轮合计 914 条已保存事件。WV2 首轮和 WV3 首轮的事件流在中断处结束，保留了原本为空的文件。各轮标签指向交卷或恢复提交。

| 阶段 | Codex 轨迹目录 | 事件数 | 代码标签 | 记录 |
|---|---|---:|---|---|
| WV2 第 1 轮 | [WV2 R1](archive/audit/sessions/stage1_wv2_r1_20261214T121403Z) | 497 | [final](https://github.com/Xiaoxiang100/Pan-agent/tree/final) | [研究记录](RESEARCH.md) · [交卷](FINAL.md) · [中断记录](archive/audit/incident_20261215_0516.md) |
| GF2 第 1 轮 | [GF2 R1](archive/audit/single/astra/sessions/stage2_gf2_r1_20261215T070420890762Z) | 72 | [final-gf2](https://github.com/Xiaoxiang100/Pan-agent/tree/final-gf2) | [研究记录](reports/gf2/RESEARCH.md) · [交卷](reports/gf2/FINAL.md) |
| WV3 第 1 轮 | [WV3 R1](archive/audit/single/astra/sessions/stage3_wv3_r1_20261215T105551812788Z) | 127 | [wv3-r1-owner-recovery](https://github.com/Xiaoxiang100/Pan-agent/tree/wv3-r1-owner-recovery) | [中断与恢复](archive/audit/single/astra/incident_wv3_20261216.md) |
| WV3 第 2 轮 | [WV3 R2](archive/audit/single/astra/sessions/stage3_wv3_r2_20261216T024907476610Z) | 218 | [final-wv3](https://github.com/Xiaoxiang100/Pan-agent/tree/final-wv3) | [研究记录](reports/wv3/RESEARCH.md) · [交卷](reports/wv3/FINAL.md) |

另存三次自检和两轮交接演练，共 118 条事件。轨迹清单记录线程 ID、事件数、末条事件类型和原文件的 SHA-256。统一架构回验是独立的脚本作业，运行日志见 [acceptance](archive/acceptance)。

## 文件查找与校验

- [实验索引 CSV](archive/experiments.csv) 给出各次运行的源码提交、六项指标、选权轮次和文件哈希。[原考场](runs) 和 [独立验收](archive/acceptance) 合计 40 次训练或短续训，38 次完成，另保留中断的 `w24-orbit9-none` 和 `joint300`。
- [项目快照](archive/project) 保存启动提示、编排代码、评测规则、数据顺序和 MMMamba 本地对照。[早期版本](archive/preflight) 保存初始代码和试运行。[审计记录](archive/audit) 保存时钟、交接、故障与复核资料。[恢复存档](archive/recovery) 保存 WV3 首轮中断时的历史包与校验信息。
- `astra-final` 保存代码、轨迹、配方、已有各轮权重和评测清单。[astra-artifacts](https://github.com/Xiaoxiang100/Pan-agent/tree/astra-artifacts) 还包含各运行的 TIFF 预测图与 WV3 恢复包 `wv3.tar`。在仓库根目录运行 `sha256sum -c archive/CHECKSUMS.sha256` 验证归档资料。在完整产物分支上另运行 `sha256sum -c archive/ARTIFACTS.sha256`。
- 历史记录中的绝对路径指向实验时的机器。原始训练与测试图像、私有配置、通知回执、登录凭据和运行环境不随仓库分发。仅保存与 Astra 研究有关的轨迹和资料。
