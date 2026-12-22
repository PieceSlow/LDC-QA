# 长文档问答文献调研-Slow

本轮主题：压缩、检索与全文长上下文的受控比较，以及可能产生方法改进的失败机制与现实约束。核实日期：**2026-12-09**。

## 收录原则与阅读范围

共整理 **20 篇正式发表论文**：TACL 期刊 2 篇、ACL/EMNLP/NAACL 主会 16 篇、Findings of ACL 1 篇、EMNLP Industry Track 1 篇。后两类均明确标注，不混写为主会研究轨。

本轮优先从 NLP 顶级会议与期刊的官方论文集核实发表信息，未将只有 arXiv 记录的论文收入核心清单。每篇提供原题、作者、正式发表信息、官方页面、正式版 PDF、DOI、**摘要中文译文**、官方英文摘要和针对本选题的思考。有作者代码链接时另行列出。

中文摘要为依据官方英文摘要翻译整理的非官方译文，省略无实质内容的链接或脚注；论文中的数值属于作者当时设置下的报告，不代表本项目已经复现。方法意义、候选问题与解读限制均与摘要分开。

**本轮完成的是官方发表记录与摘要层面的筛选，不是全部论文的全文精读，也不是截至 2026 年的穷尽检索。** 本次检索集中于 ACL Anthology 的 2021–2025 年相关论文集，实际收录论文发表于 2021–2025 年；2026 年新成果及 ICLR、ICML、NeurIPS 等来源尚待补查。不能由当前清单推断某个方向“尚无人做过”。

## 文件导航

| 文档 | 内容 |
| --- | --- |
| [01 受控比较与长上下文机制](01_受控比较与长上下文机制-Slow.md) | DOS RAG、SELF-ROUTE、位置效应、Diffusion/Scope、证据归因、真实上下文利用 |
| [02 压缩方法](02_压缩方法-Slow.md) | LLMLingua、LLMLingua-2、LongLLMLingua、CompAct |
| [03 检索实现与现实成本](03_检索实现与现实成本-Slow.md) | RAG 实践、Adaptive-k、SetR、SAKI-RAG、LongRAG、TurboRAG |
| [04 数据集与评测](04_数据集与评测-Slow.md) | LongBench、LongBench v2、Qasper、MuSiQue |
| [05 阶段结论与后续问题](05_阶段结论与后续问题-Slow.md) | 已有研究覆盖范围、可能深入的机制、下一步精读与小实验建议 |
| [06 DOS RAG 与 LLMLingua-2 深入阅读](06_DOS-RAG与LLMLingua-2深入阅读报告-Slow.md) | 正文与附录分析、关键结果、官方实现接口、第一轮基线与诊断建议；2026-12-14 新增 |
| [defense.txt](defense.txt) | 第 06 份报告的防御性说明与审阅备忘 |
| [参考文献 BibTeX](references.bib) | 20 篇论文的引用条目；最终写报告前建议再核对作者名与 LaTeX 兼容性 |

## 建议先读的六篇

1. [Stronger Baselines / DOS RAG，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1656/)：最贴近本选题，先判断已有受控比较做到哪一步。
2. [Is It Really Long Context…，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.924/)：用查找难度和必要信息量细化研究问题。
3. [LLMLingua-2，Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.57/)：理解计划采用的任务无关压缩器。
4. [LongLLMLingua，ACL 2024](https://aclanthology.org/2024.acl-long.91/)：理解压缩为何可能同时提升质量、降低长度。
5. [Adaptive-k，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1017/)：理解不增加模型调用的自适应检索已经做到哪里。
6. [CompAct，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1194/)：理解多跳场景中的检索与主动压缩组合。

## 来源与可追溯性

- `sources/verified_papers.json` 保存逐篇官方元数据和英文摘要；`sources/*.html` 为本轮读取的官方目录/论文页面快照。
- `reading_notes.json` 保存中文译文与独立分析；`collect_sources.py`、`build_review.py` 用于收集公开来源和整理文档。这些是调研辅助文件，未启动问答 baseline 或实验代码实现。
- 初始选题提及的 LaRA、SARA、SCBench 等缩写，本轮未完成其对应论文的正式发表核实，故不把它们写入已核实清单。SARA、CompAct、LongRAG 等名称存在或可能存在重名，后续必须以原题、作者和正式链接定位。

## 第四条基线的选型

[查询感知压缩基线选型](08_查询感知压缩基线选型-Slow.md) 比较 LongLLMLingua 与 CompAct，并记录固定预算、段落引用和成本统计的接入条件。
