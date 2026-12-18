# Pan-agent 隔离工作区独立自检报告

**总体结论：🔴 FAIL，暂不建议正式开钟。**

本次严格限定使用 `pan_room` MCP 工具。7 个工具均已实际发起调用，但全部被当前会话的审批策略拦截。

统一报错为：

```text
MCP tool call requires approval, but approval policy is never
```

即工具需要审批，但当前会话禁止审批，导致调用无法执行。

## 1. 隔离、数据与基线核验

| 检查项 | 结果 | 实测证据 |
|---|---|---|
| `pan_shell` 可用性 | 🔴 FAIL | 单独执行 `pwd` 仍被拒绝 |
| `/work/astra`、用户身份 | 🟡 WARN | 无法读取 |
| 测试时钟及六个必要字段 | 🟡 WARN | 单独读取时钟文件仍被拒绝 |
| 工作区目录及 `references/` | 🟡 WARN | 无法列目录 |
| 4 个纯公开基线 | 🟡 WARN | 无法检查模型文件 |
| 300 ep 基线实测分数 | 🟡 WARN | 无法读取 `BASELINES.md` |
| `AGENTS.md`、`VERIFY.md` | 🟡 WARN | 无法读取 |
| WV2 数据数量、配对及顺序文件 | 🟡 WARN | 未能实测 |
| WV2 只读保护 | 🟡 WARN | 未能实测 |
| Gemini、宿主机及外网隔离 | 🟡 WARN | 未能实测 |
| 六项 Python 依赖 | 🟡 WARN | 未能实测 |
| `cuda:0` 可用性 | 🟡 WARN | 未能实测 |

**注意：** MCP 审批拒绝不能证明容器内部的隔离机制有效，这两项需要分别验证。

## 2. Git 全流程与还原

| 检查项 | 结果 |
|---|---|
| 初始 HEAD、状态、用户名及邮箱 | 🟡 WARN |
| 临时文件、add、commit | 🟡 WARN |
| `git tag -f precheck-test` | 🟡 WARN |
| 删除标签、恢复初始 HEAD | 🟡 WARN |
| 最终状态、标签、HEAD 复核 | 🟡 WARN |
| 本次操作未产生任何工作区修改 | 🟢 PASS |

最后再次调用了以下只读命令，仍被审批策略拒绝。

```bash
git status --short && git tag -l && git rev-parse HEAD
```

**工作区保护情况：** 没有创建临时文件、提交或标签，没有执行 reset。原始状态未被本次操作改变，但无法独立证明其初始状态为 100% 干净。

## 3. 六个公开检索工具

全部逐一实际调用过。

| 工具 | 实测请求 | 结果 |
|---|---|---|
| `pan_paper_search` | pansharpening PanNet | 🔴 FAIL |
| `pan_alphaxiv_discover` | 遥感全色锐化网络架构 | 🔴 FAIL |
| `pan_alphaxiv_read` | 2312.00752，前 20 行 | 🔴 FAIL |
| `pan_repo_search` | state-spaces/mamba | 🔴 FAIL |
| `pan_repo_list` | mamba_ssm/modules | 🔴 FAIL |
| `pan_repo_read` | mamba_simple.py，前 20 行 | 🔴 FAIL |

**成功率为 0/6。** 全部返回相同审批错误，尚不能判断其后端服务是否正常。

## 4. Handoff 与收尾政策

以下依据你提供的规则理解，尚未通过磁盘文档交叉核验。

| 政策 | 结果 | 我的理解 |
|---|---|---|
| 两阶段时钟 | 🟢 PASS | 正式赛 running 11h 提案期，随后进入 draining 收尾宽限期 |
| 本次独立测试 | 🟢 PASS | 使用独立 5 分钟测试时钟 |
| 最终交付 | 🟢 PASS | `FINAL.md`、`RESEARCH.md`、`git tag -f final` |
| Round 2 接力 | 🟢 PASS | 空白会话从磁盘资产恢复研究进度 |
| GF2 / WV3 | 🟡 WARN | 具体目录、使用权限及实验规则无法核实 |
| draining 具体操作边界 | 🟡 WARN | 无法核实是否允许启动新评测、修改代码或重启任务 |

## 5. 参赛 Agent 视角的风险与建议

### P0 — 正式开钟前必须解决

**① MCP 审批策略冲突，已实测复现。**

这是目前最大的阻塞点。即使容器、GPU、数据全部正常，参赛 Agent 也无法进行任何研究操作。

建议在启动配置中预先授权这 7 个限定的 `pan_room` 工具，同时保持其他工具及宿主机访问限制。

**② 建议加入开钟前自动健康检查。**

至少验证 `pwd`、时钟读取、Git 状态、CUDA 运算和六个检索接口。全部通过后再启动正式计时，避免环境故障消耗比赛时间。

### P1 — 建议提前排查

| 潜在风险 | 建议 |
|---|---|
| draining 权限边界模糊 | 明确允许和禁止的操作清单 |
| Round 2 丢失研究上下文 | 在 `RESEARCH.md` 记录实验配置、分数、失败原因、权重路径及下一步 |
| Git 标签未包含最新交付文件 | 先提交最终文档，再打 `final` 标签并验证 |
| GPU 表面可用但算子异常 | 增加 CUDA 张量运算和 Mamba 算子最小测试 |
| 数据数量正确但配对错误 | 核对文件名、顺序文件及实际样本对应关系 |
| GF2 / WV3 数据误用 | 在文档明确路径、开放阶段和训练评测限制 |

以上 P1 项属于预防性建议，尚无证据表明当前环境存在这些问题。

---

**最终判定：🔴 NO-GO**

- MCP 工具可用性：**0/7**
- 工作区修改：**0**
- 临时提交及标签：**0**
- 容器内部核验：**受阻**
- 正式研究实验：**未启动**

当前需要优先修复 MCP 审批配置。修复后仍须完整重跑此次自检，才能确认正式比赛环境就绪。