# 正式实验运行记录-Slow

用户确认启动50篇正式基线实验，使用固定样本161题，LC每题一次，RAG和LLMLingua-2各使用1024、2048、4096本地token预算，共最多1127次请求。配置为`configs/matpool-deepseek.json`，三个方法统一输出上限2048，选择版本`fixed-cap-whole-document-compression-v4`。

结果目录：`outputs/formal-qasper-50-v4-output2048/`。

日志：`outputs/formal-qasper-50-v4-output2048.log`。

正式入口按LC、RAG各预算、压缩各预算的顺序运行；各组逐题立即写入结果。运行期间不修改配置、不覆盖已有题目，也不自动启动补跑。本地模型离线从固定快照加载，问答通过已配置的MatPool DeepSeek接口执行。

启动检查时LC前6题均正常。此条为启动记录，不代表全部完成，最终状态以运行目录的各组manifest和汇总为准。失败与截断保留原始记录，结束后独立运行官方评测。

## 完成状态

本批已完成1127项、七组各161题；1099项正常完成，27项截断、1项格式错误，全部保留。官方评分、成本图和原因分析已完成，未补跑或覆盖失败。正式结果归档在`data/qasper/results/`，阅读入口为[阶段交接说明](阶段交接说明.md)。
