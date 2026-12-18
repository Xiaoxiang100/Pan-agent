# 两台节点的 A800 守护

2026-12-15 更新，启用 `training-first-v2`。按卡计算，目标是 GPU 利用率高于 10%，已用显存占总显存高于 5%。统计使用严格大于，计算利用率取 NVML 采样，显存按已使用字节计算。

- 空闲连续 3 秒后，守护开始短时计算，反馈目标约 20%–24%，总显存目标约 6.25%。每次计算前检查 GPU 进程。本机驱动查询偶有阻塞，空闲预热完成后使用独立线程采样；一旦发现其他进程、采样错误或样本年龄达到 350 毫秒，就暂停补算。训练交接确认及业务显存分配仍同步检查。检测到训练或评测的 CUDA 进程时停算，归还空闲占用。
- GPU 业务 PID 稳定 5 秒后，仅补足总显存到约 5.5%，保持至少 16 GiB 空闲余量。按 64 MiB 块调节，业务显存已达目标时退出守护 CUDA 上下文。大显存任务需要独享整张卡时继续使用 `keeperctl run`。
- 两个考场通过 `panctl start` 先独占检查，再持有每卡的 `.cooperative.lock`。整轮继续保留调度锁，空闲期间能自动补算，训练期间只补显存。普通 `panctl smoke` 仍全程独占。
- 数据加载、业务刚启动、预留切换、训练进程存在但 GPU 空闲时可能短暂不达标。业务期间没有额外计算，算力利用率取决于训练本身。额外分配显存有开销，无法承诺零影响或绝对不会关机。进程重启会重置内存内小时统计。

| 节点 | GPU | UUID |
| --- | --- | --- |
| ge26-26（本机） | 0 | `GPU-128e9136-5685-fbee-591e-7fcec03710d2` |
| ge26-176（KML 100004920） | 0 | `GPU-d8bbd066-af6a-9ee7-8eff-1de1b53ddc25` |
| ge26-176（KML 100004920） | 1 | `GPU-03a7f4c9-6842-03e3-6c34-e3a3115dde08` |

## 查询和管理

在相应节点执行。命令可以带单卡完整 UUID，省略即查看或暂停本机所有卡。

```bash
keeper=/var/tmp/syx-a800-keeper/keeperctl
"$keeper" status
"$keeper" pause GPU-128e9136-5685-fbee-591e-7fcec03710d2
"$keeper" resume GPU-128e9136-5685-fbee-591e-7fcec03710d2
"$keeper" stop
"$keeper" start
```

`status` 是只读查询。重点看 `mode`、`util_percent`、`used_mib`、`keeper_total_mib` 和 `kernel_count`。`keeper_total_mib` 含 CUDA 上下文，`padding_mib` 只计额外分配。`business_nvml_pids` 和 `keeper_nvml_pid` 是 NVIDIA 驱动报告的 PID，`worker_pid` 是容器内的守护进程 PID。`hourly` 用北京时间整点及实际采样覆盖统计两项同时达标的时间比例。

`pause` 等到指定卡上的守护 CUDA 上下文退出再返回，之后保持暂停，直到明确执行 `resume`。`stop` 停整个节点的守护，`start` 可以重新开启；手动单卡暂停会保留。

当前每个节点的安装脚本、配置和锁均保存在本机，状态从进程内存读取。更新前的静态代码备份位于各节点的 `/var/tmp/syx-a800-keeper/keeper.before-20261215.py`。旧版不支持协作锁，不能与新版编排器混用。

远端可直接复用同一路径。

```bash
remote=/m2v_intern/shengyu03/syx/auto_research/operator/ssh/scripts/remote
"$remote" '/var/tmp/syx-a800-keeper/keeperctl status'
```

## 下次启动训练

现有 `run.sh launch` 会在 tmux 中启动训练。直接执行时，它的 GPU 空闲检查会把守护的 CUDA 上下文算作占用。用以下单条命令启动。把 GPU UUID 和实验名换成新任务配置中的值，在对应节点运行。

```bash
keeper=/var/tmp/syx-a800-keeper/keeperctl
experiment=/m2v_intern/shengyu03/syx/A_pan/wv2-reproduction/full_u_wv3_300_500_gf2_500_20261206
"$keeper" launch GPU-128e9136-5685-fbee-591e-7fcec03710d2 -- bash "$experiment/run.sh" launch WV3_300
```

`launch` 专门配合有每卡训练锁的 tmux 启动器。它先等守护完全释放该卡，再执行启动器，确认训练锁和业务 GPU PID 出现后结束交接，守护随后恢复按业务缺口补显存。启动器失败，或 45 秒内未确认 GPU 业务时，临时交接锁会自动释放。手动暂停单独保留。本机普通前台训练推荐 `"$keeper" train GPU-UUID -- command [args]`，守护首次交接后自动补显存。需独占时可用 `"$keeper" run GPU-UUID -- command [args]`，守护会把卡让到该命令退出。其他后台启动方式用 `pause`、启动任务、确认 GPU 进程后再 `resume`。

## 安装和验证

运行目录位于每台节点自己的 `/var/tmp/syx-a800-keeper`。安装脚本核验主机名、完整容器 ID 和 GPU UUID。每台一个独立 tmux 会话守护本地 Python 监督进程，监督进程重启退出或没有新鲜状态的逐卡 worker。状态留在内存，使用 Linux 抽象 Unix 套接字查询。容器重建后需核对新容器与 GPU 授权后再安装。

初次安装或停止后的升级，在对应节点运行 `bash auto_research/operator/gpu_keeper/install.sh`，再执行节点本地的 `keeperctl start`。

策略测试和 CUDA 汇编检查从项目根目录执行。

```bash
/usr/bin/python3 -B auto_research/operator/gpu_keeper/test_keeper.py
PYTHONPATH=auto_research/operator/gpu_keeper /usr/bin/python3 -B -c 'import sys, keeper; sys.stdout.buffer.write(keeper.PTX)' |
    /usr/local/cuda/bin/ptxas -arch=sm_80 -o /dev/null /dev/stdin
```

2026-12-15 三卡实测，使用临时卷积和反向传播负载。本机及远端两卡分别采集到 99、97、97 次业务采样。三张卡的守护 `kernel_count` 在业务期间均没有增加。小负载时总显存约 4524、4568、4568 MiB，负载升到 8265、8311、8311 MiB 时守护上下文全部释放。负载回落后自动补差，退出后重新进入空闲守护。平台采样可能与本地采样不同。

新版空闲稳定后每秒取 1 个样本。北京时间 14:37:49 起采本机、14:38:28 起采两张远端卡。每卡 60 次，严格按 GPU 利用率 >10%、显存占比 >5% 统计。切换服务后小时计数会重置，这组采样仅覆盖稳定空闲窗口。

| 节点 | GPU 利用率范围 | 平均利用率 | 总显存占用 | 同时达标 |
|---|---|---|---|---|
| ge26-26 GPU 0 | 22%–24% | 23.23% | 5161 MiB | 60/60 |
| ge26-176 GPU 0 | 21%–25% | 23.58% | 5159 MiB | 60/60 |
| ge26-176 GPU 1 | 22%–24% | 23.50% | 5159 MiB | 60/60 |

### 旧版记录

2026-12-06 13:18:33–13:19:13（北京时间）以 1 秒间隔做了验收。每卡 40 次采样同时满足 GPU 利用率 ≥10% 和显存 ≥5%。三张卡都处于 `memory_only`，守护提交的计算内核数为 0，原训练进程持续推进。以下为每卡总显存和守护自身显存，均为实际采样值。

| 节点 / 训练 | 利用率范围 | 显存占用（总容量 81920 MiB） | 守护自身显存 | 训练 PID（容器 / NVML） |
| --- | ---: | ---: | ---: | --- |
| ge26-26 / WV3_300 | 28–66% | 4546 MiB | 1440 MiB | 71343 / 1181610 |
| ge26-176 GPU 0 / WV3_500 | 58–68% | 4542 MiB | 1438 MiB | 20466 / 1058434 |
| ge26-176 GPU 1 / GF2_500 | 58–67% | 4532 MiB | 1438 MiB | 20470 / 1058438 |

远端实测暂停 GF2_500 所在卡的守护，NVML 中该守护上下文消失，WV3_500 的显存填充继续。本机实测监督进程恢复退出的守护 worker。两端验证了停止和重启，最终均处于运行状态。
