# 多卫星考场

编排器默认按 **WV2 → GF2 → WV3** 推进。每轮都启动全新的对话，模型通过房间中的代码、报告、权重和 Git 标签接手研究。两个房间各自保留 WV2 的 `final` 标签。GF2 和 WV3 分别使用 `runs/gf2/`、`runs/wv3/`，报告写在同名的 `reports/` 子目录。以下命令在 `auto_research/` 执行。

```bash
# 仅在准备或复核输入时使用。新房间由 provision.sh、finalize_runtime.sh 和 seed_rooms.py 建立。
python3 -B operator/prepare_data.py
# 以下只读检查不启动研究
python3 -B operator/handoff.py audit --stage stage2_gf2
python3 -B operator/handoff.py audit --stage stage3_wv3
```

`operator/prepare_data.py --room gemini` 和 `--room astra` 安装或校验只读硬链接。数据拷贝来源是 `A_pan/data/`，不挂载私有目录。WV3 的训练与测试图像与此前的私有验收副本逐文件相同，Stage 3 使用后仅能作为开发基准。若需独立盲测，应另备未参与选模的数据。

审计中 `pipeline_or_newpan_modified` 仍与初始提交比较，会体现此次训练入口升级。`matches_operator_template` 单独检查当前训练入口与模板是否一致并包含 NewPan 哈希验证。WV2 原交卷请按 `final` 标签查看。

## 独立阶段编排

Gemini 研究会话、轮间决策和额度查询默认通过 `operator/agy` 启动。专用目录为 `/m2v_model/shengyu03/.syx-auto-research/gemini-home`，其中包含登录信息，请勿提交或共享。检查该客户端的额度可运行 `operator/agy usage --json`。只有 `pan_room` 工具进程沿用原来的 HOME 读取 SSH 密钥。直接运行系统 `agy` 仍使用原目录，显式设置 `AGY_BIN` 会覆盖项目入口。

当两边进度不同时，编排器通过 `PAN_ROOM_SCOPE=astra` 或 `PAN_ROOM_SCOPE=gemini` 为单个房间开钟。每个进程只预留本房间的 GPU，收尾时也只停止该房间的进程。独立时钟与原双人时钟互斥。每侧的状态、日志、会话和归档位于 `audit/single/<房间名>/`。2026-12-15 15:04 启动的两个编排进程设置了 `PAN_LOCAL_ONLY=1`，先写本地事件日志。15:14 经授权由 `operator/relay_round.py` 补发启动消息并转发本轮后续事件到原飞书机器人。独立发送回执见各自 `audit/single/<房间名>/feishu_<启动秒>.jsonl`。用 `tmux -L pan-notify list-sessions` 查看转发进程。转发绑定本轮启动时间，收卷后自动退出。

- 同时查看两边用 `operator/panctl status --jobs`。单独查看用 `operator/panctl --room astra status --jobs` 或 `operator/panctl --room gemini status --jobs`。
- 查看独立实时看板可打开 [Astra](PROGRESS-astra.md) 或 [Gemini](PROGRESS-gemini.md)。旧的 `audit/orchestrator.json` 是上次双人编排的历史记录。
- 独立阶段运行时 `operator/panctl exec astra ...` 等命令按房间路由。手动管理独立时钟时必须明确指定 `--room`，未指定的停止命令只针对合并时钟。

## 编排器续接与验收

同一房间同一时间只能有一个编排器。两个 Agent 要独立推进时，分别用 `PAN_ROOM_SCOPE=astra` 和 `PAN_ROOM_SCOPE=gemini`。不指定房间时，两个 Agent 共用一套阶段和时钟，默认都达标后才跨阶段。

| 数据集 | 目标 PSNR | 每轮研究时间 | 交卷标签 |
|---|---:|---:|---|
| WV2 | 42.6 dB | 11 小时 | `final` |
| GF2 | 48.0 dB | 24 小时 | `final-gf2` |
| WV3 | 31.4 dB | 24 小时 | `final-wv3` |

**整个研究和各数据集均不限制迭代轮数。** 每轮默认另有 4 小时收尾时间。上一轮客户端退出、训练和评测结束、时钟归档、硬红线验收通过后，由**同一模型**在轮间执行一次无工具纯文本路由决策（仅读取原版 `AGENTS.md`、本轮原版阶段提示词、模型自己提交的 `FINAL.md` 与客观实测分数），决定下一轮加载哪份原版提示词或结束：

1. **自主推进 / 留级 / 全自动回撤**：模型可决定继续当前卫星、推进到下一卫星、在 GF2/WV3 触发 L3 或 L2 回归时**全自动回撤至 WV2**（自动分配新轮号，开新对话时客观注明回撤来源与已有 `reports/<ds>/FINAL.md` 路径，并按回撤切点隔离新旧周期达标分数），或在 WV3 达标后结束。原版阶段提示词文件保持一字不改。
2. **双层兜底保障**：
   - **防乱跳级兜底**：当前阶段未达标时拦截越级前进或提前结束（自动纠偏为继续当前阶段）；达标后留级、正常推进、以及全自动回撤均直接放行。
   - **调用故障降级兜底**：轮间路由调用超时、报错或 JSON 无法解析时重试 1 次，仍失败则自动降级回默认规则（达标进下一星、未达标继续当前星）并发飞书通知，绝不中断通宵运行。
   - **可选无进展熔断**：如需防止单阶段长期原地踏步，可显式加 `--max-stagnant-rounds N`（默认 `0` 不熔断），连续 `N` 轮无 PSNR 提升时暂停（`stop_stagnant_rounds`）。
3. 新一轮重新生成提示词、目录和时钟，Astra 启动新的 `codex exec --ephemeral`，Gemini 启动新的 `agy --print`。会话 ID 见各轮 `sessions/<轮次>/<agent>.events.jsonl` 首条初始化事件。训练命令中的 `--resume` 只负责加载权重。
4. 验收自动拦截参数量 `>= 1,500,000` 或 WV3 开启增强的运行结果（不计入达标）。`adopt_round.py` 过渡接管同样调用轮间模型决策并支持全自动回撤与失败飞书告警。

以下两条是互斥的正式启动示例。第一条从 GF2 开始，达标后自动转入 WV3。第二条从 WV2 第 2 轮开始，只在 WV2 上迭代到达标。

```bash
PAN_ROOM_SCOPE=astra python3 -B operator/launch_auto.py run --stage stage2_gf2 --start-round 1
PAN_ROOM_SCOPE=astra python3 -B operator/launch_auto.py run --stage stage1_wv2 --start-round 2 --single-stage
```

- 每次收卷查看对应审计目录下的 `handoff/*_summary.json`，重点看 `handoff_decision`、`next_stage`、`next_round` 和 `submission_errors`。运行中会自动执行下一步，无需重复执行 `next_command`。显式指定 `--start-round` 表示有意指定起点。
- 若进程在写完汇总后、下轮开钟前退出，使用相同的房间范围重新执行 `python3 -B operator/launch_auto.py run` 即可读取待执行计划。若已开钟却缺少汇总，先核对时钟和会话目录，避免重复占卡或覆盖已有交卷。会话 ID 缺失或重复时，收卷验收会阻止继续推进。
- `--continue-policy both` 是默认策略。双人模式下，`either` 允许任一方达标就推进。旧配置的 `always` 按全员达标推进。`--hours` 仅覆盖起始阶段，进入后续阶段时自动采用该阶段预算。`--single-stage` 将本次执行限制在起始数据集。
- 旧版单房间进程无法热加载新逻辑。仅在迁移这类进程时，使用 `python3 -B operator/adopt_round.py --room 房间名 --start 原时钟start值 --check` 检查绑定。移除 `--check` 后会等待原编排器退出，核对同一个时钟的归档、验收记录、提交和正式得分，再由新编排器接手。新版进程自行续接，无需再挂等待进程。
- 额度不足时，检查对应审计目录的 `handoff/*_paused_low_quota.json` 中的 `resume_command`。该命令保留客户端选择、阈值、阶段、轮号和每轮时间预算。后台状态见同一目录下的 `orchestrator.json`，进程已启动不代表开钟成功。用 `operator/panctl status --jobs` 查看真实时钟和房间 PID。
- 客户端异常、缺少完整训练结果、模板不一致、报告缺失、工作树未提交或标签未覆盖报告和模型时会记录 `stop_incomplete_round`，查看汇总中的 `submission_errors`。归档未确认也会停止续接。各阶段达标判定仍使用历史已完成训练中的最高 PSNR，需人工核对交卷选择。
- 收尾期可评测和写报告。启动器和训练入口均检查提案截止时间。硬截止仍会停止房间进程，长训需留够评测和归档时间。
- [完整检查及演练记录](audit/system_check_20261215/README.md)

## 原 WV2 对照实验说明

两个 Agent 从同一个 Git 提交出发，各用 ge26-176 的一张 A800 80GB，各有 11 小时。开发集保持原项目的 760 对 train128 和 80 对 test128。沿用原来在 test128 看分、选权重并运行 NewPan 的流程。正式探索由实验所有者手动开钟。

在服务器上，从 [work/gemini](work/gemini/) 和 [work/astra](work/astra/) 可以直接打开两份独立 Git 仓库。Agent 在自己的隔离环境内看到对应的 `/work/gemini` 或 `/work/astra`。每个入口都指向实际训练使用的仓库，模型文件在 `models/`，每轮产物在 `runs/`。

两个仓库的正式共同起点均为 `c4c7c531ba33256f6acc7abae372bc52ed886c60`。房间从该提交浅克隆，旧快照由所有者归档。它沿用原始搭建提交 `b110f9710ba9316476aab294785ea9e6057f1aef` 的训练与评测入口，并加入共同实验守则与相同的离线参考。实验 Git 仓库与 GitHub 查询独立，查看本地历史无需 GitHub 账户。[离线源码索引](template/references/mmmamba/README.md)

| 参与方 | 物理 GPU | 环境内路径 | 所有者在共享盘查看的仓库 | 直接复制的提示词 |
|---|---:|---|---|---|
| Gemini | 0 | `/work/gemini` | [work/gemini](work/gemini/) | [Gemini](prompts/gemini.md) |
| GPT Astra | 1 | `/work/astra` | [work/astra](work/astra/) | [GPT Astra](prompts/astra.md) |

三张卡的分工、占用查询与单卡命令见[三张 GPU 使用说明](GPU使用说明.md)。

## 正式启动

1. 先准备两个全新、空上下文的客户端会话，分别接入同一个 `pan_room` stdio MCP 的对应房间。Gemini 使用 [JSON 配置片段](operator/clients/gemini.json)，GPT Astra 使用 [TOML 配置片段](operator/clients/astra.toml)。保留各自已有的模型登录，Astra 会话选择 GPT-6.2 Astra High。工具桥进程需在当前能访问本项目和现有 SSH 连接的服务器环境启动。按客户端实际工具列表关闭宿主原生 shell、文件工具、浏览器和其他 MCP，并禁用旧会话记忆和共享盘挂载。
2. 核对两边都能列出下方同一套工具后，在主控终端执行启动命令。它先检查两张卡和实验锁，两张都可用才开始共同的 11 小时倒计时。返回 running 后，立即将表中两份提示词分别发给对应会话。从这一步才开始计时。
3. 训练期间可从主控终端查看每个运行的短摘要。到期后时钟会关闭两方命令入口、终止各自身份下仍在运行的进程并释放 GPU。若所有者要同时停止两边，可执行 `operator/panctl stop`。研究输出保存在共享盘。已存在的正式时钟记录可防止重复开钟。

```bash
cd /m2v_intern/shengyu03/syx/auto_research
operator/panctl start
operator/panctl status
```

参与方的命令在一套独立 chroot 中运行，使用独立非 root UID 和一张物理 GPU 的设备节点。进程内逻辑卡号均为 `cuda:0`。训练数据和解释器由 root 管理，模型客户端的凭据留在房间外。房间保留 WV2、公共模板、自己的代码与产物，GF2 与 WV3 仅向对应阶段进程授予只读权限。模型服务的推理和登录由房间外的客户端负责。工程命令保持断网，公开资料由同一个 MCP 桥提供。已用两侧真实运行身份验证目录、只读数据、设备绑定和 GPU 反向传播。[Gemini 验证](audit/gemini_isolation.json) · [Astra 验证](audit/astra_isolation.json)

## 相同的研究工具

| MCP 工具 | 用法 |
|---|---|
| `pan_shell(command)` | 在自己的工作区执行工程命令，改代码、训练和查看监控。 |
| `pan_paper_search(query, limit=5)` | 检索公开论文，返回题名、年份、作者、可用的摘要和来源链接。 |
| `pan_alphaxiv_discover(question, keywords, difficulty)` | 用英文研究问题、关键词数组和 1–10 的难度偏好检索公开论文。可选 `published_after`、`published_before` 和 `prioritize`。 |
| `pan_alphaxiv_read(arxiv_id, start_line=1, max_lines=120)` | 读取公开 arXiv 论文正文。用返回的 `next_start_line` 继续翻页。 |
| `pan_repo_search(query, limit=5)` | 按关键词检索公开 GitHub 仓库。 |
| `pan_repo_list(repo, path="")` | 列出公开仓库中的目录，`repo` 采用 `owner/name` 格式，可用 `ref` 指定版本。 |
| `pan_repo_read(repo, path, start_line=1, max_lines=120)` | 按行读公开仓库的文本源码。引用或移植时用可选的 `ref` 指定提交。 |

检索工具通过固定的公共服务接口查询，两边使用相同的参数规则和返回范围。alphaXiv 与 GitHub 公共查询经同一套 MCP 桥实现，服务凭据由房间外管理。alphaXiv 服务商账号额度由双方共享。计时前可核对工具清单，计时开始后才使用检索。alphaXiv 服务暂不可用时，`pan_paper_search` 仍可用于公开论文目录查询。源码工具只返回有界文本，数据文件、模型权重、二进制和任意 URL 均不经此入口传递。

双方可查库外公开论文和源码，自选基线与探索路线。基线原样评分或复现可作为对照，自主候选使用提供的 WV2 从头训练。每轮根据问题、可比对照和实测证据决定取舍，登记负结果及时间预算。数据划分、历史 test128 选权重方式和 NewPan 正式评分口径继续适用。[共同实验守则](template/AGENTS.md)

## 查进度和版本

```bash
cd /m2v_intern/shengyu03/syx/auto_research
operator/panctl exec gemini python run.py status
operator/panctl exec astra python run.py status
# 选择自己的 RUN 名；--wait 只在终态打印摘要
operator/panctl exec gemini python run.py status --run R01 --wait
```

仓库里的 `models/` 存模型，`runs/<运行名>/` 存配方、源码快照、权重、日志、评分与每图哈希。独立后台启动入口为 `python launch.py --model 模型名 --epochs 轮数 --run 运行名`。最终由参与者在仓库中提交 `RESEARCH.md`、`FINAL.md` 和 `final` 标签。所有者在时钟结束后仍能直接查看两份仓库及运行目录。例如可以这样检查 Gemini 的全部已提交改动。

```bash
repo=$(realpath work/gemini)
git -c safe.directory="$repo" -C "$repo" log --oneline
git -c safe.directory="$repo" -C "$repo" diff c4c7c531ba33256f6acc7abae372bc52ed886c60 final --stat
```

## 基线与搭建验收

[公共守则](template/AGENTS.md) · [八个配置的基线表](template/BASELINES.md) · [基线测量证据](audit/baselines/summary.json) · [初始 Git 版本](audit/initial.json)

[人工复核清单](VERIFY.md) · [训练与评测协议对照](audit/protocol_comparison.md)

- 两房间在各自的 GPU 跑满一个 epoch，760 对、190 次参数更新、80 张完整 NewPan。两边 PSNR 都是 35.153340 dB，六项指标相同；保存的权重以及 80 张预测逐文件 SHA-256 完全一致。峰值显存分配均为 1239.8 MiB，峰值预留 1384 MiB。[双卡结果](audit/dual_smoke_summary.json)
- 历史成熟权重复评得到 Conv 42.4607、Pan-Mamba 42.2354 dB。普通卷积 U 在历史固定第 200 和 300 轮分别得到 42.4074、42.5313 dB。其余五项使用统一 1 epoch 短训口径。参考表注明超过参数上限的配置。FLOPs 采用统一估算口径。[实测说明](audit/baselines/README.md)
- 公共 NewPan 核心按历史文件哈希检查，四个输入张量逐元素对齐旧加载器。[加载器验证](audit/historical_loader_parity.json)
- 两个 MCP 入口已通过独立的 25 秒测试时钟，分别执行了各自的 `pwd`、Git 查询和监控。这次测试独立于正式时钟。[MCP 验证](audit/bridge_canary.json) · [测试时钟](audit/setup_clock.json)

## 所有者的私有验收

两边完成并冻结模型提交后，使用[私有 WV3 验收说明](private_acceptance/README.md)。统一从头训练，默认 300 epoch，关闭数据加载器和训练器的两层增强；完整 200 图的降分辨率 NewPan 目标为 31.4 dB。完整真实训练集的一轮验收测试及 200 图评分、复评已经通过。原生全分脚本输出 D_lambda、D_s、QNR，已用合成配对验证。真实原生 WV3 高分 PAN 与低分四波段 MS 的位置仍需确认。[私有测试证据](private_acceptance/smoke_evidence.json)

重建用脚本位于 `operator/`。在已核验的 ge26-176 上，依次是 `provision.sh`、`finalize_runtime.sh`、`seed_rooms.py`。最后一项仅接受尚无 Git 和实验产物的房间。现有环境已建好，直接使用“正式启动”一节即可。

## 初始条件的位置

`template/` 存放公共起始代码和守则，`inputs/` 保存 WV2、GF2、WV3、固定顺序清单及三份成熟的参考权重，`runtime/python/` 保存项目解释器和依赖。私有降分数据在 `private_acceptance/data/WV3_data/`。两间房间内绑定的路径由自身根目录解析。历史证据里的绝对路径记录的是当时的运行位置。宿主机的 NVIDIA 驱动、GPU 守护程序与 SSH 身份继续由服务器提供。

迁移后的两份仓库均重新完成一个 epoch 并复现原检查点和 80 张预测，私有验收用新路径完成 200 图复评。旧的 `A_pan/paired_research` 是兼容入口。[迁移核验](audit/relocation.json)
