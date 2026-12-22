# 数据集与评测-Slow

核实日期：2026-12-09。以下摘要为依据官方英文摘要整理的中文译文，非作者官方中文版；数值属于原论文报告。全文尚待精读，分析与待验证问题另行标注。

## 17. LongBench

**原题**：LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding

**作者**：Yushi Bai；Xin Lv；Jiajie Zhang；Hongchang Lyu；Jiankai Tang；Zhidian Huang；Zhengxiao Du；Xiao Liu；Aohan Zeng；Lei Hou；Yuxiao Dong；Jie Tang；Juanzi Li

**正式发表**：Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)，2024/8；主会正式论文集。页码 3119–3137。  
**阅读优先级**：数据选择时阅读。  
**链接**：[官方发表页](https://aclanthology.org/2024.acl-long.172/) · [正式版 PDF](https://aclanthology.org/2024.acl-long.172.pdf) · [DOI](https://doi.org/10.18653/v1/2024.acl-long.172)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

尽管大语言模型在许多语言任务上表现突出，但多数模型只能处理几千 token 的文本，限制了它们在书籍、报告和代码库等长序列输入上的应用。近期研究通过扩展上下文窗口和更复杂的记忆机制提升长上下文能力，但仍缺少全面的长上下文理解基准。本文提出 LongBench，这是首个双语、多任务长上下文理解基准，以支持更严格的能力评估。LongBench 包含英中两种语言、六类任务中的 21 个数据集，平均长度为英文 6,711 个词和中文 13,386 个字符。任务覆盖单文档问答、多文档问答、摘要、少样本学习、合成任务与代码补全。所有数据统一格式，便于自动评测。对八个模型的全面评估发现：（一）商业模型 GPT-3.5-Turbo-16k 优于其他开源模型，但处理更长上下文仍然困难；（二）缩放位置嵌入和使用更长序列微调能够明显改善长上下文理解；（三）检索等上下文压缩技术可以改善长上下文能力较弱的模型，但其表现仍落后于长上下文理解能力较强的模型。

### 对当前选题的意义（调研者判断）

适合建立统一实验入口，但包含非 QA 任务，子任务也与外部数据存在来源重叠风险。

**可以追问的问题，尚未证实为创新点**：哪些 QA 子任务具有可追溯证据标注，适合做覆盖与机制分析？固定子集是否覆盖真正需要多处证据的题目？

**解读边界/待精读项**：摘要中的模型排名属于发表时设置；不能据此代表当前模型性能。英文词数、中文字符数和 tokenizer token 数不可混用。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Although large language models (LLMs) demonstrate impressive performance for many language tasks, most of them can only handle texts a few thousand tokens long, limiting their applications on longer sequence inputs, such as books, reports, and codebases. Recent works have proposed methods to improve LLMs’ long context capabilities by extending context windows and more sophisticated memory mechanisms. However, comprehensive benchmarks tailored for evaluating long context understanding are lacking. In this paper, we introduce LongBench, the first bilingual, multi-task benchmark for long context understanding, enabling a more rigorous evaluation of long context understanding. LongBench comprises 21 datasets across 6 task categories in both English and Chinese, with an average length of 6,711 words (English) and 13,386 characters (Chinese). These tasks cover key long-text application areas including single-doc QA, multi-doc QA, summarization, few-shot learning, synthetic tasks, and code completion. All datasets in LongBench are standardized into a unified format, allowing for effortless automatic evaluation of LLMs. Upon comprehensive evaluation of 8 LLMs on LongBench, we find that: (1) Commercial model (GPT-3.5-Turbo-16k) outperforms other open-sourced models, but still struggles on longer contexts. (2) Scaled position embedding and fine-tuning on longer sequences lead to substantial improvement on long context understanding. (3) Context compression technique such as retrieval brings improvement for model with weak ability on long contexts, but the performance still lags behind models that have strong long context understanding capability.

</details>


## 18. LongBench v2

**原题**：LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks

**作者**：Yushi Bai；Shangqing Tu；Jiajie Zhang；Hao Peng；Xiaozhi Wang；Xin Lv；Shulin Cao；Jiazheng Xu；Lei Hou；Yuxiao Dong；Jie Tang；Juanzi Li

**正式发表**：Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)，2025/7；主会正式论文集。页码 3639–3664。  
**阅读优先级**：数据选择时阅读。  
**链接**：[官方发表页](https://aclanthology.org/2025.acl-long.183/) · [正式版 PDF](https://aclanthology.org/2025.acl-long.183.pdf) · [DOI](https://doi.org/10.18653/v1/2025.acl-long.183)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

本文提出 LongBench v2，用于评估大语言模型在真实世界多任务中，处理需要深度理解与推理的长上下文问题的能力。该基准包含 503 道具有挑战性的多项选择题，上下文长度从 8 千到 200 万词，覆盖六大任务：单文档问答、多文档问答、长上下文学习、长对话历史理解、代码仓库理解和长结构化数据理解。为保证广泛性与实用性，我们从近百名具有不同专业背景的高学历参与者处收集数据，并结合自动与人工审核保障质量和难度。在每题 15 分钟限制下，人类专家准确率仅为 53.7%。评测显示，直接回答时最好的模型准确率为 50.1%；采用更长推理的 o1-preview 达到 57.7%，比人类基线高 4 个百分点。这些结果凸显增强推理能力和扩展推理阶段计算，对解决该基准长上下文挑战的重要性。

### 对当前选题的意义（调研者判断）

可检查结论是否只适用于较易检索的旧基准，也提醒输入预算之外还存在输出/推理计算预算。

**可以追问的问题，尚未证实为创新点**：是否能在模型窗口和预算允许的 QA 子集上补充验证？选择题与生成式 QA 的指标差异如何分别报告？

**解读边界/待精读项**：上下文长度单位是词而不是 token；最难样本可能超出本项目资源。不能把有时间限制的人类基线理解为人类能力上限。

<details>
<summary>官方英文摘要，供逐句核对</summary>

This paper introduces LongBench v2, a benchmark designed to assess the ability of LLMs to handle long-context problems requiring deep understanding and reasoning across real-world multitasks. LongBench v2 consists of 503 challenging multiple-choice questions, with contexts ranging from 8k to 2M words, across six major task categories: single-document QA, multi-document QA, long in-context learning, long-dialogue history understanding, code repository understanding, and long structured data understanding. To ensure the breadth and the practicality, we collect data from nearly 100 highly educated individuals with diverse professional backgrounds. We employ both automated and manual review processes to maintain high quality and difficulty, resulting in human experts achieving only 53.7% accuracy under a 15-minute time constraint. Our evaluation reveals that the best-performing model, when directly answers the questions, achieves only 50.1% accuracy. In contrast, the o1-preview model, which includes longer reasoning, achieves 57.7%, surpassing the human baseline by 4%. These results highlight the importance of enhanced reasoning ability and scaling inference-time compute to tackle the long-context challenges in LongBench v2.

</details>


## 19. Qasper

**原题**：A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers

**作者**：Pradeep Dasigi；Kyle Lo；Iz Beltagy；Arman Cohan；Noah A. Smith；Matt Gardner

**正式发表**：Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies，2021/6；主会正式论文集。页码 4599–4610。  
**阅读优先级**：数据选择时阅读。  
**链接**：[官方发表页](https://aclanthology.org/2021.naacl-main.365/) · [正式版 PDF](https://aclanthology.org/2021.naacl-main.365.pdf) · [DOI](https://doi.org/10.18653/v1/2021.naacl-main.365)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

读者阅读学术论文时，常常希望回答具体问题。能够回答这些问题的问答系统可以大幅提高获取论文内容的效率。然而，构建这样的工具需要能体现任务难度的数据，而这些难度来自对论文多个部分所述主张进行复杂推理。相比之下，已有信息寻求问答数据集通常只包含一般事实型问题。为此，我们提出 Qasper，包含针对 1,585 篇自然语言处理论文的 5,049 个问题。每个问题由只读过对应论文标题与摘要的 NLP 从业者提出，所问信息应存在于全文。另一组 NLP 从业者负责回答并提供支持证据。我们发现，在其他 QA 任务上表现良好的现有模型，在回答这些问题时表现不佳：基于全文回答时，至少落后人类 27 个 F1 分数点。这表明需要进一步研究基于文档的信息寻求问答，而本数据集旨在支持这一研究。

### 对当前选题的意义（调研者判断）

学术文档、真实提问和支持证据适合做可核查失败分析；可作为首轮小实验的数据候选。

**可以追问的问题，尚未证实为创新点**：条件、限定词、跨章节证据在压缩和分块检索中如何被破坏？这些失败能否与答案类型联系起来？

**解读边界/待精读项**：需先核实具体版本的答案类型、证据标注结构与评测方式；使用 LongBench 的 Qasper 子集后，不能再把重叠样本当作外部验证。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Readers of academic research papers often read with the goal of answering specific questions. Question Answering systems that can answer those questions can make consumption of the content much more efficient. However, building such tools requires data that reflect the difficulty of the task arising from complex reasoning about claims made in multiple parts of a paper. In contrast, existing information-seeking question answering datasets usually contain questions about generic factoid-type information. We therefore present Qasper, a dataset of 5049 questions over 1585 Natural Language Processing papers. Each question is written by an NLP practitioner who read only the title and abstract of the corresponding paper, and the question seeks information present in the full text. The questions are then answered by a separate set of NLP practitioners who also provide supporting evidence to answers. We find that existing models that do well on other QA tasks do not perform well on answering these questions, underperforming humans by at least 27 F1 points when answering them from entire papers, motivating further research in document-grounded, information-seeking QA, which our dataset is designed to facilitate.

</details>


## 20. MuSiQue

**原题**：♫ MuSiQue: Multihop Questions via Single-hop Question Composition

**作者**：Harsh Trivedi；Niranjan Balasubramanian；Tushar Khot；Ashish Sabharwal

**正式发表**：Transactions of the Association for Computational Linguistics，2022；TACL 期刊。页码 539–554。  
**阅读优先级**：数据选择时阅读。  
**链接**：[官方发表页](https://aclanthology.org/2022.tacl-1.31/) · [正式版 PDF](https://aclanthology.org/2022.tacl-1.31.pdf) · [DOI](https://doi.org/10.1162/tacl_a_00475)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

多跳推理仍是难以实现的目标，因为已有多跳基准在很大程度上可通过捷径求解。能否构造一种从设计上就需要真正多跳推理的问答数据集？为此，我们提出自下而上的构建方法，系统选择可以组合、且相互连接的单跳问题对，使一个推理步骤关键地依赖另一步的信息。该方法允许探索广泛的问题空间，并施加严格过滤及其他促进连接推理的机制，还能精细控制构造过程和所得 k 跳问题的性质。我们据此构建 MuSiQue-Ans，一个包含 2.5 万道二至四跳问题的新多跳 QA 数据集。与已有数据集相比，它整体更难，人机差距扩大三倍，也更难通过不连接各步的推理取巧，例如单跳模型的 F1 下降 30 个分数点。我们进一步加入不可回答的对照问题，得到更严格的 MuSiQue-Full。我们希望这些数据能帮助研究社区开发真正进行多跳推理的模型。

### 对当前选题的意义（调研者判断）

适合检查必要证据链是否完整进入上下文，比只看答案字符串是否出现更贴近机制问题。

**可以追问的问题，尚未证实为创新点**：检索或压缩更容易丢掉最终答案证据还是中间桥接证据？各跳证据覆盖与最终正确率之间有何关系？

**解读边界/待精读项**：MuSiQue-Ans 和 MuSiQue-Full 不能混用；多跳也不自动意味着输入文档很长，应记录真实长度与证据位置。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Multihop reasoning remains an elusive goal as existing multihop benchmarks are known to be largely solvable via shortcuts. Can we create a question answering (QA) dataset that, by construction, requires proper multihop reasoning? To this end, we introduce a bottom–up approach that systematically selects composable pairs of single-hop questions that are connected, that is, where one reasoning step critically relies on information from another. This bottom–up methodology lets us explore a vast space of questions and add stringent filters as well as other mechanisms targeting connected reasoning. It provides fine-grained control over the construction process and the properties of the resulting k-hop questions. We use this methodology to create MuSiQue-Ans, a new multihop QA dataset with 25K 2–4 hop questions. Relative to existing datasets, MuSiQue-Ans is more difficult overall (3× increase in human–machine gap), and harder to cheat via disconnected reasoning (e.g., a single-hop model has a 30-point drop in F1). We further add unanswerable contrast questions to produce a more stringent dataset, MuSiQue-Full. We hope our datasets will help the NLP community develop models that perform genuine multihop reasoning.1

</details>

