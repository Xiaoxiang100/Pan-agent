# Pan-agent 实时实验进度看板

- **最后更新**：2026-12-21 11:42:50 CST
- **当前阶段 / 轮次**：`stage3_wv3` / `Round 1`
- **时钟状态**：`finished`
- **AGY (Gemini) 配额**：周余量 **`42.32%`**（阈值 `2.0%`，重置 `2026-12-24 00:30 CST`）；5h 余量 `93.85%`
- **当前编排决策**：`target_reached_all`

## 房间实时状态

| 参与方 | 当前运行 / 轮次 | 已完成实验数 | 历史最佳 NewPan PSNR | 最佳运行 / 模型 | FINAL.md / 阶段标签 |
|---|---|---:|---:|---|---|
| `gemini` | 已收卷 | 3 | **31.4821 dB** | `wv3_r1_exp05_v2s2_wd1e2_220` / `awunet_v2_s2` | ✅ / ✅ |

## 最近里程碑

- `2026-12-18 12:08:14 CST` **✅ gemini | GF2 R2 | awunet_v2_s2 | PSNR 48.3353**
- `2026-12-18 12:26:26 CST` **🏁 GF2 R2 收卷（auto_handoff_next_stage）**：gemini: awunet_v2_s2 48.3377 | AGY周余量 68.5% | 下一轮 WV3 R1
- `2026-12-18 12:26:35 CST` **🚀 启动 WV3 R1 (gemini)**：截止 2026-12-19 12:26 CST | AGY周余量 68.5%
- `2026-12-19 20:07:10 CST` **🚨 编排器异常中止**：错误类型：FileNotFoundError
- `2026-12-19 20:07:11 CST` **🚨 自动编排器进程异常退出 (rc=1)**：FileNotFoundError: [Errno 2] No such file or directory: '/m2v_intern/shengyu03/auto_research_ge26_10/rooms/gemini/data/wv3'
- `2026-12-19 20:12:03 CST` **🚀 启动 WV3 R1 (gemini)**：截止 2026-12-20 20:12 CST | AGY周余量 55.72%
- `2026-12-20 09:37:28 CST` **🚀 启动 WV3 R1 (gemini)**：截止 2026-12-21 09:37 CST | AGY周余量 52.44%
- `2026-12-20 22:10:06 CST` **🎉 gemini | WV3 R1 | awunet_v2_s2 | 达标 PSNR 31.4262 (≥31.4)**
- `2026-12-20 23:14:00 CST` **🔥 gemini | WV3 R1 | awunet_v2_s2 | 新高 PSNR 31.4402 (+0.0140)**
- `2026-12-21 11:42:50 CST` **🏁 WV3 R1 收卷（target_reached_all）**：gemini: awunet_v2_s2 31.4821 dB (≥31.4) | AGY周余量 42.32% | 三星全通！
