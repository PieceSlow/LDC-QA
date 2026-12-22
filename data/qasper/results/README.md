# 正式结果归档-Slow

| 逐题语义评分归档 | 参考版本 |
|---|---|
| [formal50-semantic-original.json.gz](formal50-semantic-original.json.gz) | Qasper 原始人工参考 |
| [formal50-semantic-revised.json.gz](formal50-semantic-revised.json.gz) | 161 道题中替换 [v2 修订表](../processed/protocol-v1/reference-revisions-v2.json)覆盖的 18 题 |

两个 gzip 文件解压后都是 JSON，各含七组、每组 161 条记录。组内保存 Accuracy、平均语义得分及逐题结果。阅读汇总或离线重画成本图，见[全量语义评分与成本](../../../docs/实验记录/Qasper全量语义评分与成本-Slow.md)。v1 三题修订表用于早期试评。

`formal50-v4-output2048.tar.gz`保存正式50篇、161题、七组共1127项的原始运行目录。包含失败、实际输入、模型usage、配置、成本、官方评分和离线统计，供组员复核，不需要重新调用模型。

逐文件SHA-256与归档SHA-256在同名manifest中。`formal50-v4-output2048.log.gz`为运行日志。权重、API密钥和`.env`未包含。

恢复方法及固定设置见[阶段交接说明](../../../docs/实验记录/阶段交接说明.md)。归档保留当时的原始文件，后续重新生成图表或统计应与原始结果区分；不要覆盖原始失败预测。

## 查询感知压缩扩展归档

`formal50-query-aware.tar.gz` 包含新增 LongLLMLingua 三档预算的 483 份上下文、初始及重试后的问答、官方评分、校验与逐题成本。归档内以 formal50-query-aware 为顶层目录，恢复后可放在 outputs 下。文件清单和 SHA-256 见 `formal50-query-aware.tar.manifest.json`。

`formal50-query-aware-semantic-original.json.gz` 和 `formal50-query-aware-semantic-revised.json.gz` 分别保存三组新增答案在两套参考下的评分。完整设置、图表和恢复后相应输出位置见[查询感知压缩正式实验](../../../docs/实验记录/查询感知压缩正式实验-Slow.md)。
