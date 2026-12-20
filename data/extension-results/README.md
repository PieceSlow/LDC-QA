# MuSiQue 与压缩消融归档

`musique-and-negation.tar.gz` 包含 MuSiQue 三组正式结果、Qasper 单词保护与短语恢复的诊断和两轮正式实验，以及跨数据集的离线汇总。归档保留实际输入、预测、指标、服务端用量与运行脚本。模型权重、凭证、缓存与进程号不在其中。`musique-and-negation.manifest.json` 保存归档及逐文件的 SHA-256 校验值。

在仓库根目录解压。已有同名运行目录时可指定另一个解压目录。

~~~powershell
New-Item -ItemType Directory -Force outputs/recovered
tar -xzf data/extension-results/musique-and-negation.tar.gz -C outputs/recovered
python -m ldcqa.evaluate_musique --experiment outputs/recovered/musique-dev48-formal --gold data/musique/processed/protocol-v1/gold.jsonl
~~~

Qasper 原版结果仍在 [Qasper 结果目录](../qasper/results/README.md)。使用 [跨数据集证据分析](../../docs/实验记录/跨数据集证据分析.md) 中的命令可重算汇总，`--musique` 传入恢复后的 MuSiQue 目录。
