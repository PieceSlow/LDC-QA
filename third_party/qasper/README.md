# Qasper 官方评测脚本

`qasper_evaluator.py` 和 `README-upstream.md` 来自 Qasper 官方 v0.3 test-and-evaluator 发布包，原样保存。下载地址和 SHA-256 在 `source.json`。仅使用其中的评测代码；本次未提取或使用测试集。

- [数据发布页](https://allenai.org/data/qasper)
- [正式论文](https://aclanthology.org/2021.naacl-main.365/)
- [官方发布包](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz)
- [数据集元信息及 CC BY 4.0 声明](https://huggingface.co/datasets/allenai/qasper/blob/main/qasper.py)

作者：Pradeep Dasigi、Kyle Lo、Iz Beltagy、Arman Cohan、Noah A. Smith、Matt Gardner。发布包的原脚本没有单独的许可证头，本目录保留原文和来源说明。

项目适配在 `ldcqa/evaluate_qasper.py`，不修改官方算法。answer-evidence-v3 将模型选中的段落编号映射回原文，报告 Answer F1 和 Evidence F1。旧版只回答实验继续只报告 Answer F1，不将占位空证据的分数报告为 Evidence F1。原始 EM/F1 继续保留作为调试指标。
