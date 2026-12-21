# 正式结果归档

| 逐题语义评分归档 | 参考版本 |
|---|---|
| [formal50-semantic-original.json.gz](formal50-semantic-original.json.gz) | Qasper 原始人工参考 |
| [formal50-semantic-revised.json.gz](formal50-semantic-revised.json.gz) | 161 道题中替换 [v2 修订表](../processed/protocol-v1/reference-revisions-v2.json)覆盖的 18 题 |

两个 gzip 文件解压后都是 JSON，各含七组、每组 161 条记录。组内保存 Accuracy、平均语义得分及逐题结果。阅读汇总或离线重画成本图，见[全量语义评分与成本](../../../docs/实验记录/Qasper全量语义评分与成本.md)。v1 三题修订表用于早期试评。

`formal50-v4-output2048.tar.gz`保存正式50篇、161题、七组共1127项的原始运行目录。包含失败、实际输入、模型usage、配置、成本、官方评分和离线统计，供组员复核，不需要重新调用模型。

逐文件SHA-256与归档SHA-256在同名manifest中。`formal50-v4-output2048.log.gz`为运行日志。权重、API密钥和`.env`未包含。

恢复方法及固定设置见[阶段交接说明](../../../docs/实验记录/阶段交接说明.md)。归档保留当时的原始文件，后续重新生成图表或统计应与原始结果区分；不要覆盖原始失败预测。
