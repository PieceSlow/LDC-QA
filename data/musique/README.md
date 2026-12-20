# MuSiQue-Ans 开发集与固定抽样

第二数据集检验同一 1,024 文档 token 上限下，稠密 RAG 相对查询无关 LLMLingua-2 的表现是否能迁移到多跳问答。全文 LC 作为同题参照。MuSiQue 的文档是由多篇来源的段落组成的候选段落集合，Qasper 的文档是单篇论文。

## 来源

使用 MuSiQue-Ans v1.0 dev，共 2,417 道可回答题，其中 2、3、4 跳分别为 1,252、760、405 题。原始文件从固定版本的镜像下载，30,439,728 字节，SHA-256 为 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`，与该镜像版本的 Git LFS 对象记录一致。官方项目以 CC BY 4.0 发布 MuSiQue。评测代码和许可证取自官方仓库提交 `922ac98f19a201998dbdae6d7f2887a5258dbdeb`，原始文件及哈希见 [third_party/musique](../../third_party/musique/source.json)。[官方项目](https://github.com/StonyBrookNLP/musique/tree/922ac98f19a201998dbdae6d7f2887a5258dbdeb) · [论文](https://aclanthology.org/2022.tacl-1.31/) · [固定版本数据](https://huggingface.co/datasets/dgslibisey/MuSiQue/blob/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl)

## 抽样口径

- 每题保留官方段落顺序，段落标题和正文组成一个块。统一接口的 `P0000` 等标签按位置映射到原始 `idx`。答案别名、支持标注和拆解问题用于抽样核对或评测，与问答输入分开。
- 固定种子 42。对能全文进入模型窗口且带编号的文档超过 1,024 token 的题目，按 2、3、4 跳分组。各组按实际长度与题号排序，等分为长短两层，每层随机取 8 题，跳过与之前入样题目共享单跳子问题 ID 的候选。共 48 题，每种跳数各 16 题。
- 计量使用现有 MatPool 配置的 `cl100k_base`。开发集带编号的全文范围为 1,101–4,620 token，中位数 2,412，2,417 题均符合抽样条件。抽中样本范围为 1,300–3,530 token，中位数 2,392。当前样本按跳数均衡，主表各题等权，结果代表这一固定样本。
- [固定样本](processed/protocol-v1/sample.jsonl)、[同序官方金标](processed/protocol-v1/gold.jsonl)和[样本清单与哈希](processed/protocol-v1/manifest.json)已保存。全文开发集原始文件可从上述固定版本重新下载。

## 运行与评分

从仓库根目录执行。真实运行的三组共计划 144 次问答请求。若使用 GPU，在配置副本中设置 `rag.device` 和 `compression.device`。

~~~powershell
python -m ldcqa.run --config configs/matpool-deepseek.json --data data/musique/processed/protocol-v1/sample.jsonl --output outputs/musique-dev48 --methods full rag llmlingua2 --token-budgets 1024
python -m ldcqa.evaluate_musique --experiment outputs/musique-dev48 --gold data/musique/processed/protocol-v1/gold.jsonl
~~~

评分使用官方 Answer EM、Answer F1 和 Support F1。适配器按清单原顺序导出官方预测 JSONL，缺失预测与生成失败传入空答案、空支持列表。逐题分数保留原精度，官方汇总沿用脚本的三位小数。另报告各跳数得分、进模型输入的金标段落召回、全部支持段落均可见的题目比例。只要一个段落的任一片段进入输入，就计该段落编号可见。该指标用于定位证据进入输入的情况，段落内部可能仍有内容缺失。

重新生成抽样时使用上方数据地址下载原始 JSONL，再传入新的输出目录。

~~~powershell
python -m ldcqa.datasets.musique --source outputs/musique_ans_v1.0_dev.upstream.jsonl --output outputs/musique-sample-recheck
~~~
