# Pan-agent 实验进度

## 独立阶段

2026-12-15 15:04（北京时间）两边开始独立运行。请点开对应的实时看板查看最新进展。

| 考场 | 阶段 | 提案截止（北京时间） | 收尾硬截止 |
|---|---|---|---|
| [Astra](PROGRESS-astra.md) | GF2 第 1 轮 | 12-16 15:04 | 12-16 19:04 |
| [Gemini](PROGRESS-gemini.md) | WV2 第 2 轮 | 12-16 02:04 | 12-16 06:04 |

## 以下为先前 WV2 第 1 轮历史快照

- **最后更新**：2026-12-15 11:34:33 CST
- **当前阶段 / 轮次**：`stage1_wv2` / `Round 1`
- **时钟状态**：`finished`
- **AGY (Gemini) 配额**：周余量 **`39.56%`**（阈值 `2.0%`，重置 `2026-12-17 00:30 CST`）；5h 余量 `93.61%`
- **当前编排决策**：`auto_handoff_next_round（原计划，调度器退出，第二轮未启动）`

## 双边房间实时状态

| 参与方 | 当前运行 / 轮次 | 已完成实验数 | 历史最佳 NewPan PSNR | 最佳运行 / 模型 | FINAL.md / `final` 标签 |
|---|---|---:|---:|---|---|
| `gemini` | 已收卷 | 3 | **42.4843 dB** | `exp02_panbase_unfold` / `panbase_unfold` | ✅ / ✅ |
| `astra` | 已收卷 | 23 | **43.0424 dB** | `w23-orbit8-mix` / `tide_orbit8_mix` | ✅ / ✅ |

## 最近里程碑

- `2026-12-14 20:14:03 CST` **🚀 启动 WV2 R1 (gemini/astra)**：截止 2026-12-15 07:14 CST | AGY周余量 42.67%
- `2026-12-14 20:29:10 CST` **🔥 astra | WV2 R1 | tide | 新高 PSNR 41.7926**
- `2026-12-15 11:14:26 CST` **🏁 WV2 R1 收卷（auto_handoff_next_round）**：gemini: panbase_unfold 42.4843 | astra: tide_orbit8_mix 43.0424 | AGY周余量 39.56%
- `2026-12-15 11:14:27 CST` **🚨 编排器异常中止**：错误类型：IndexError
- `2026-12-15 11:14:27 CST` **🚨 自动编排器进程异常退出 (rc=1)**：IndexError: list index out of range
