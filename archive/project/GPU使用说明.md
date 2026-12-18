# Auto Research 三张 GPU 使用说明

三张卡都是 NVIDIA A800 80GB，分布在两台机器。Gemini 和 Astra 固定使用远端两卡；本机单卡可供所有者做独立对照，或在候选冻结后做私有验收。

| 主机 | 物理编号 | 用途 | GPU UUID |
|---|---:|---|---|
| ge26-176 | 0 | Gemini，房间内用 `cuda:0` | `GPU-d8bbd066-af6a-9ee7-8eff-1de1b53ddc25` |
| ge26-176 | 1 | GPT Astra，房间内也用 `cuda:0` | `GPU-03a7f4c9-6842-03e3-6c34-e3a3115dde08` |
| ge26-26（主控本机） | 0 | 所有者独立作业 | `GPU-128e9136-5685-fbee-591e-7fcec03710d2` |

北京时间 2026-12-12 00:00 实查，远端两卡只有守护进程，均无业务 PID、训练锁或错误，正式时钟尚未启动。本机卡有业务 PID 962062。占用会变化，启动前以实时查询为准。

2026-12-15 已启用[三卡训练优先守护](operator/gpu_keeper/README.md)。通过编排器启动的考场自动交接，不必手动暂停占卡。

## 1. 在主控机查看三张卡

```bash
cd /m2v_intern/shengyu03/syx/auto_research
/var/tmp/syx-a800-keeper/keeperctl status
operator/ssh/scripts/remote '/var/tmp/syx-a800-keeper/keeperctl status'
operator/panctl status
```

前两条分别查询本机和远端。按 UUID 找卡，看 `business_nvml_pids` 是否为空、`training_lock_held` 是否为 false，以及 `block`、`error` 是否为空。有业务 PID 或训练锁时等该任务结束。单独的 `keeper_nvml_pid` 是守护进程；启动器会自动交接它占用的显存。最后一条只查看双方的 11 小时实验时钟。

## 2. 启动 Gemini 和 Astra 的双卡探索

1. 各开一个空白会话，在各自客户端加载对应的 [Gemini 配置](operator/clients/gemini.json) 和 [Astra 配置](operator/clients/astra.toml)。核对双方均有 `pan_shell` 和同样的六个公开检索工具。准备好 [Gemini 提示词](prompts/gemini.md) 和 [Astra 提示词](prompts/astra.md)。
2. 双方都准备好后，在主控机的 `auto_research` 目录执行下面的启动命令。它预检远端两张卡并同时预留。看到 `running` 后立即向两个会话发送对应提示词。执行一次就会开始正式计时。

```bash
operator/panctl start
```

3. 在主控机查看每边的运行名与训练进度。单次查询立即返回，适合手动查看。

```bash
operator/panctl exec gemini python run.py status
operator/panctl exec astra python run.py status
```

Agent 在自己的房间中运行后台训练，程序监控状态。例如 Gemini 可运行以下命令，Astra 的用法相同。将模型、轮数和唯一运行名换成本轮的值。文件保存在各自 `runs/<运行名>/`。

```bash
python launch.py --model plain_conv_u --epochs 300 --run plain-u-r01
python run.py status --run plain-u-r01 --wait --timeout 240
```

等待超时后训练仍继续。正式时钟到期后自动关闭两方入口并释放卡。需要提前结束整轮时，所有者可执行 `operator/panctl stop`，这会终止两个房间内的作业。

## 3. 本机单卡由所有者独立使用

等本机业务结束后，在 ge26-26 执行。前台任务推荐 `keeperctl train`，训练时仅按需补显存。大显存任务需完全独占时，将 `train` 换为 `run`。下面是用已冻结的 Gemini 候选进行私有训练的示例。先把提交和模型名替换成实际值。长作业可在 tmux 窗口内运行整条命令，让训练进程在锁内前台执行。

```bash
cd /m2v_intern/shengyu03/syx/auto_research
gpu=GPU-128e9136-5685-fbee-591e-7fcec03710d2
revision='替换为已审阅的完整提交SHA'
model='替换为最终模型模块名'
/var/tmp/syx-a800-keeper/keeperctl status "$gpu"
# 确认无业务、无锁后执行
/var/tmp/syx-a800-keeper/keeperctl train "$gpu" -- \
  flock -n "/tmp/syx-pan-gpu-${gpu}.lock" \
  env CUDA_VISIBLE_DEVICES="$gpu" runtime/python/bin/python -B private_acceptance/wv3.py train \
  --repo work/gemini --revision "$revision" --model "$model" --run gemini-final
```

独立 WV2 对照也使用同样的 `keeperctl train → flock → CUDA_VISIBLE_DEVICES` 命令前缀，把 Python 命令换成自己的前台训练入口，输出写入独立实验目录。Astra 候选验收用 `work/astra` 和新的运行名。完整配方、降分与全分评测见[所有者验收说明](private_acceptance/README.md)。
