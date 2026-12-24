# Auto Research Skill（面向 Claude Code / DeepSeek 等自主科研 Agent）

一套**零题目答案泄漏、跨任务通用、可直接执行**的自主科研方法论 Skill 包，提炼自多轮端到端自主架构与算法科研实战，专为**在有限算力与时间预算下显著提升较弱模型（如 DeepSeek）的独立科研能力**而设计。

---

## 目录结构

```text
.
├── README.md                                        # 本说明文档与 Claude Code 接入指南
├── auto-research-prompt.md                          # 单文件精简注入版（适配 claude --bare / 系统提示词直接注入）
└── .claude/
    └── skills/
        └── auto-research/                           # Claude Code 原生 Skill 目录（支持渐进按需加载）
            ├── SKILL.md                             # 核心执行闭环（5 心法 / 4 红线 / 6 步循环 / 决策矩阵 / 7 陷阱）
            ├── references/
            │   ├── causal-autopsy.md                # 白盒因果解剖（状态分诊 / 5 轴训练集误差切片 / 逐层追踪 / 对称压测）
            │   ├── hypothesis-and-innovation.md     # 创新挖掘（三句话假设门控 / 6 大高杠杆源 / 定向检索 / 4 逃逸探针）
            │   ├── experiment-economics.md          # 实验经济学（4 级低成本验证阶梯 / 量化早停 / 算力-大脑重叠 / 故障恢复）
            │   └── knowledge-and-reflection.md      # 长期科研记忆（4 类活资产 / 反确认偏误反思 / 交付审计清单）
            ├── templates/
            │   ├── hypothesis_card.md               # 开训前三句话假设与预检卡
            │   ├── research_log_template.md         # 跨会话可继承 RESEARCH.md 模板
            │   └── final_report_template.md         # 审计级 FINAL.md 交付模板
            └── scripts/
                └── research_helper.py               # 纯标准库 CLI 工具（budget / diagnose-curve / compare）
```

---

## 快速获取

仅克隆本独立分支（不混入其他业务分支文件）：

```bash
git clone -b gemini-auto-research-skill --single-branch \
  https://github.com/Xiaoxiang100/Pan-agent.git auto-research-skill
cd auto-research-skill
```

---

## 在 Claude Code 壳子（运行 DeepSeek）中的三种用法

### 用法 1：标准 Claude Code Skill 自动加载（常规模式）

将 `.claude/skills/auto-research` 复制到目标项目的 `.claude/skills/`（项目级）或 `~/.claude/skills/`（全局级）：

```bash
# 项目级安装（推荐）
mkdir -p /path/to/your/project/.claude/skills
cp -r .claude/skills/auto-research /path/to/your/project/.claude/skills/

# 或全局安装
mkdir -p ~/.claude/skills
cp -r .claude/skills/auto-research ~/.claude/skills/
```

启动 Claude Code 后，模型会自动发现 `auto-research` Skill，并按需渐进加载 `SKILL.md` 与 `references/`（节省上下文 token）。

---

### 用法 2：Claude Code `--bare` 隔离模式（单文件直接注入，最省心）

若你的 DeepSeek 启动脚本使用 `--bare --setting-sources "" --disable-slash-commands`（此时 Claude Code 不会自动扫描 `.claude/skills/`），直接通过 `--append-system-prompt-file` 注入根目录下的单文件精简版 [`auto-research-prompt.md`](./auto-research-prompt.md)：

```bash
claude --bare -p \
  --append-system-prompt-file /path/to/auto-research-skill/auto-research-prompt.md \
  ...
```

> 也可以把 `auto-research-prompt.md` 直接拼接在每轮任务提示词开头，无需改动 CLI 参数。

---

### 用法 3：`--bare` 隔离模式 + 完整模块与辅助脚本（最强效果）

如果容器/沙箱内允许以只读方式挂载辅助目录：
1. 将 `.claude/skills/auto-research/` 只读挂载到工作区（例如 `/work/skill/auto-research/`）；
2. 用 `--append-system-prompt-file` 注入 `.claude/skills/auto-research/SKILL.md`；
3. 在提示词末尾附一句说明：*“完整诊断/创新/消融手册与辅助脚本位于 `/work/skill/auto-research/`，按需阅读 `references/` 并在算预算、诊断曲线、做早停对照时调用 `scripts/research_helper.py`。”*

---

## 内置零依赖辅助脚本：`research_helper.py`

纯 Python 3 标准库实现，支持任意项目的 `.jsonl` 或 `.csv` 训练日志：

```bash
HELPER=.claude/skills/auto-research/scripts/research_helper.py

# 1. 预算与 ETA 核算（开训前必跑，防超时/少算余量）
python3 "$HELPER" budget \
  --deadline-utc "2026-12-25T12:00:00Z" \
  --sec-per-epoch 150 --epochs 300 --eval-minutes 10

# 2. 训练曲线自动分诊（识别过拟合拐点、高 LR 峰值噪声、名义 wd 累计衰减失效）
python3 "$HELPER" diagnose-curve \
  --log runs/exp01/epochs.jsonl \
  --wd 1e-6 --steps-per-epoch 500

# 3. 候选 vs 冠军同轮精确对齐比较（量化早停决策）
python3 "$HELPER" compare \
  --base runs/champion/epochs.jsonl \
  --cand runs/candidate/epochs.jsonl
```

---

## 核心设计原则

1. **零任务答案泄漏**：所有方法论均完全去领域化，不含特定任务的模型名、数据集名或超参答案，可公平迁移至任意 ML / 算法 / 架构自主研究基准。
2. **可执行优先于空泛口号**：把资深研究者的隐性习惯（白盒解剖、离线零训练反事实、合并预检门控、算力-大脑重叠、量化早停抢救评分、反确认偏误反思）拆成明确步骤与判别表，降低弱模型决策门槛同时保留自主探索空间。
