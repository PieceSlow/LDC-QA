# 预算上限与实际长度的比较方式-Slow

## 结论

可以继续采用相同文档token上限的比较：LC作为完整输入参照，RAG与LLMLingua-2使用1024、2048、4096三个上限。结果需同时报告实际长度和质量，回答“给定输入上限，各方法能取得什么质量和成本”。

本次重新核对仓库保存的两篇正式发表版全文及表格。新的LongLLMLingua PDF网络请求未成功，本次不以未读到的正文为依据。

## LLMLingua-2：相同约束，实际长度分列

**正式发表**：Findings of ACL 2024，963–981页。

[论文发表页](https://aclanthology.org/2024.findings-acl.57/) · [正式PDF](https://aclanthology.org/2024.findings-acl.57.pdf)。

第5节表2（969页）在LongBench的“2,000-token constraint”下，同时比较问题相关的SBERT/OpenAI片段选择、LongLLMLingua与查询无关压缩，列出实际Tokens：

| 方法 | 实际Tokens |
| --- | --- |
| SBERT | 1947 |
| OpenAI | 1991 |
| LongLLMLingua | 1809 |
| Selective-Context | 1925 |
| LLMLingua | 1950 |
| LLMLingua-2 | 1954 |

SBERT等带†的结果来自被引用工作。表2的3000设置甚至出现3278、3392等用量，说明论文中的约束设置与严格逐题上限应区别理解。附录表13（981页）在Mistral-7B的LongBench-SingleDoc 2000设置下，三种压缩方法实际Tokens为1829、1862、1889。

第4.2节按词数定义保留比例，并保留多子词词语的完整性；词级比例与下游token长度需要区分。可以直接借鉴的是：预算设置与实际Tokens同时报告，而非只给目标比例。

## DOS RAG：最大预算与实际消耗分列

**正式发表**：EMNLP 2025主会。

[Stronger Baselines for Retrieval-Augmented Generation with Long-Context Language Models](https://aclanthology.org/2025.emnlp-main.1656/) · [正式PDF](https://aclanthology.org/2025.emnlp-main.1656.pdf)。

附录C表4使用“Maximum Retrieval Token Budget”；表5（32569页）明确列“Avg Spent / Budget”：

| 方法 | 平均实际消耗 / 预算 |
| --- | --- |
| Vanilla RAG | 19K / 20K |
| DOS RAG | 19K / 20K |
| Vanilla RAG | 35K / 40K |
| RAPTOR | 37K / 40K |

表注明确说短文档会让实际用量低于预算。ReadAgent使用默认配置，另列实际平均用量作为参照。这篇并非直接的词级压缩与检索比较，但提供了清楚的上限及实际消耗报告范例。

## 我们当前的实际偏差

根据50篇本地压缩检查，使用极低比例修复后的受影响文档结果，其余沿用此前输出，得到下表。这是预检查长度统计，不是新跑的问答实验。

| 上限 | 实际文档token中位数 | 利用率中位数 | 低于上限80%的文档 |
| --- | --- | --- | --- |
| 1024 | 856 | 83.59% | 13/50 |
| 2048 | 1853 | 90.48% | 1/50 |
| 4096 | 3775 | 92.16% | 11/50 |

4096档包含原文已能完整装下的短文档，应与需要削减的文档分开分析。1024档全部需要削减，预留编号开销和词级筛选均会影响实际用量。600/1024为58.59%，不是整个样本的典型用量。

## 对实验的建议

主表同时列官方Answer F1、实际长度均值及中位数、预算利用率、失败率和分阶段耗时。服务端usage单列。画实际平均输入长度与质量的关系，为每种方法标出三个预算点。

如果正式结果显示同预算下RAG实际输入明显更长且质量更好，再增加实际长度接近的比较来研究信息选择差异。相同上限的系统比较与固定实际长度的比较回答不同问题，可以互补；当前无需为精确填满预算恢复反复压缩。

核对来源：`sources/deep_reading/LLMLingua2.pdf`第4.2节、表2、表13；`DOS_RAG.pdf`表4、表5。长度记录：本机`outputs/compression-alignment-50-v3/`和`outputs/compression-low-rate-v4/`。
