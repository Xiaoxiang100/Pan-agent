# 在新机器上恢复研究资料

只看对话和报告时，打开[备份首页](README.md)即可。训练文件和原始数据放在 [Release 附件](https://github.com/Xiaoxiang100/Pan-agent/releases/tag/auto-research-20261221)。网页自动生成的源码包只对应创建标签时的版本。请使用下面的备份分支获取恢复脚本、补充记录和校验表。

## 一次恢复全部研究文件

在能访问该私有仓库的 Linux 环境中，准备 Bash、Git、Python 3、GNU tar、sha256sum、zstd，以及已登录的 GitHub CLI。建议留出 35 GB 空间。

```bash
git clone --single-branch --branch auto-research-backup-20261221 https://github.com/Xiaoxiang100/Pan-agent.git pan-backup
cd pan-backup
bash restore.sh
```

脚本把下载文件放到 pan-download，在新建的 pan-restored 目录还原数据。已有的目标目录会保留并停止恢复。如果已经下载全部 50 个附件，可跳过 GitHub CLI，执行 `bash restore.sh pan-restored /path/to/downloads`。下载中断时可先用 `gh release download auto-research-20261221 --repo Xiaoxiang100/Pan-agent --dir pan-download --skip-existing` 补齐附件。

脚本先比对分卷的 SHA-256，再按顺序解压、核对文件、拆开为节省空间而建立的硬链接、修复旧盘路径并检查两份实验 Git 历史。105 个软链接中，迁移时缺失的 WV2 和 GF2 输入指向主副本。脚本只还原资料，不启动训练、回调或通知。

## 文件位置

| 恢复后的目录 | 内容 |
|---|---|
| auto_research/work/astra 和 auto_research/work/gemini | 交卷工作树和 Git 历史，含 runs 下的训练配方、源码快照、日志、权重、预测及评分 |
| auto_research/audit | 主控记录、时钟、会话、路由、交卷和异常记录 |
| auto_research/inputs、acceptance、private_acceptance | 训练与测试输入、基线权重、验收数据和复评证据 |
| migration/intermediate、control、final | Gemini 迁移中间盘、控制目录和最后工作盘。中断的 WV3 实验见 intermediate/rooms/gemini/work/gemini/runs/wv3 |
| sessions/agy、sessions/agy_legacy | Gemini 专用会话库、已有的 brain 附件和四份早期路由库，共 18 个对话数据库，另有专用摘要索引 |
| A_pan、intern2/A_pan | 早期 IsoWave 等实验、论文资料、手册、日志和跨盘结果 |
| Pan-agent、Pan-agent-parallel、recovery | 基线工作文件、对照实验、Astra 中断恢复包和迁移记录 |

## 覆盖范围

- 这是 2026 年 12 月 21 日两方收卷后的历史快照。后续另开的补跑及之后产生的对话不自动加入。
- paired 的 15 个分卷对应 95,550 个文件，isowave 的 31 个分卷对应 35,830 个文件。另有各自的文件校验表和软链接表。按路径计数，包含不同目录中的相同副本。
- Astra 启动时使用临时会话。日志保留当时写出的消息和工具事件。Gemini 附有原始会话库和可读记录。中断时没有写入磁盘的内容无法补回。原应用能否继续对话取决于其版本和登录状态。
- 附加的管理对话保留可见消息和工具名，过滤凭据及长编码串。部分早期研究调用另有脱敏记录。登录文件、私钥、通知密钥、无关聊天、系统镜像、可重装的 Python 环境和缓存未打包。依赖版本见 [provenance](provenance)。部分脚本正文沿用原机绝对路径，在其他机器运行前须按实际环境调整。
- 此处包含私有研究数据和未公开实验。对外提供论文附件时请另选需要公开的内容，复核数据许可及隐私。
