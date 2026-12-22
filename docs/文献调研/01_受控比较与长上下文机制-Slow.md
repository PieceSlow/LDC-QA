# 受控比较与长上下文机制-Slow

核实日期：2026-12-09。以下摘要为依据官方英文摘要整理的中文译文，非作者官方中文版；数值属于原论文报告。全文尚待精读，分析与待验证问题另行标注。

## 01. Stronger Baselines / DOS RAG

**原题**：Stronger Baselines for Retrieval-Augmented Generation with Long-Context Language Models

**作者**：Alex Laitenberger；Christopher D. Manning；Nelson F. Liu

**正式发表**：Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing，2025/11；主会正式论文集。页码 32559–32569。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2025.emnlp-main.1656/) · [正式版 PDF](https://aclanthology.org/2025.emnlp-main.1656.pdf) · [DOI](https://doi.org/10.18653/v1/2025.emnlp-main.1656)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

随着能够在单个上下文窗口中处理数万 token 的长上下文语言模型兴起，多阶段检索增强生成（RAG）流程相较于更简单的单阶段方法，是否仍有可测量的收益？为回答这一问题，我们在系统变化的 token 预算下，对问答任务开展受控评估，将两个近期的多阶段流程 ReadAgent 和 RAPTOR 与三个基线比较，其中包括 DOS RAG（保留文档原始结构的 RAG），这是一种保持原始段落顺序的简单先检索后阅读方法。尽管设计简单，DOS RAG 在多个长上下文问答基准上持续达到或超过更复杂方法的表现。我们将其优势归结为保持原文忠实性与文档结构、在有效上下文窗口内优先保证召回，以及采用简单流程而非增加流程复杂度的共同作用。我们建议后续 RAG 评估采用 DOS RAG 作为简单而强的基线，搭配先进的嵌入模型与语言模型，并在匹配的 token 预算下评测，以确保随着模型进步，额外流程复杂度确实带来明确收益。

### 对当前选题的意义（调研者判断）

与当前选题高度重叠：受控 token 预算、复杂方法与简单方法的比较、结构保留机制都已进入正式研究。原选题不能再把“统一预算比较”本身当作充分的新颖性依据。

**可以追问的问题，尚未证实为创新点**：在同一批被选中的片段上，仅改变原文顺序/相关性顺序，收益是否随证据跨段程度变化？进一步比较抽取压缩与摘要压缩，结构破坏和事实丢失能否被分开诊断？

**解读边界/待精读项**：摘要报告多个基准上的结论，但未在本轮核验其具体分块、预算和模型设置；不能据此断言 DOS RAG 在所有条件下最优。

<details>
<summary>官方英文摘要，供逐句核对</summary>

With the rise of long-context language models (LMs) capable of processing tens of thousands of tokens in a single context window, do multi-stage retrieval-augmented generation (RAG) pipelines still offer measurable benefits over simpler, single-stage approaches? To assess this question, we conduct a controlled evaluation for QA tasks under systematically scaled token budgets, comparing two recent multi-stage pipelines, ReadAgent and RAPTOR, against three baselines, including DOS RAG (Document’s Original Structure RAG), a simple retrieve-then-read method that preserves original passage order. Despite its straightforward design, DOS RAG consistently matches or outperforms more intricate methods on multiple long-context QA benchmarks. We trace this strength to a combination of maintaining source fidelity and document structure, prioritizing recall within effective context windows, and favoring simplicity over added pipeline complexity. We recommend establishing DOS RAG as a simple yet strong baseline for future RAG evaluations, paired with state-of-the-art embedding and language models, and benchmarked under matched token budgets, to ensure that added pipeline complexity is justified by clear performance gains as models continue to improve.

</details>


## 02. SELF-ROUTE

**原题**：Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach

**作者**：Zhuowan Li；Cheng Li；Mingyang Zhang；Qiaozhu Mei；Michael Bendersky

**正式发表**：Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track，2024/11；Industry Track，非主会研究轨。页码 881–893。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2024.emnlp-industry.66/) · [正式版 PDF](https://aclanthology.org/2024.emnlp-industry.66.pdf) · [DOI](https://doi.org/10.18653/v1/2024.emnlp-industry.66)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

检索增强生成（RAG）一直是帮助大语言模型高效处理过长上下文的有力工具。然而，Gemini-1.5、GPT-4 等近期模型展现了直接理解长上下文的突出能力。我们对 RAG 与长上下文（LC）语言模型进行全面比较，希望结合两者的优势。我们使用三个近期大语言模型，在多个公开数据集上评测 RAG 与 LC。结果表明，在资源足够时，LC 的平均表现持续优于 RAG；不过，RAG 显著更低的成本仍是鲜明优势。基于这一观察，我们提出 Self-Route，这是一种简单而有效的方法，根据模型的自我反思将问题路由到 RAG 或 LC。Self-Route 显著减少计算成本，同时维持与 LC 接近的表现。研究结果为在大语言模型长上下文应用中使用 RAG 和 LC 提供指导。

### 对当前选题的意义（调研者判断）

提供 RAG 与 LC 的直接比较，也说明依据问题选择策略已经有成熟的研究先例。正式发表在 Industry Track，应与 EMNLP 主会论文区分。

**可以追问的问题，尚未证实为创新点**：自反思失败和检索证据不足是否能区分？若后续做路由，能否利用更便宜且可解释的观测量，并把路由的额外调用计入成本？

**解读边界/待精读项**：“LC 平均更好”限定于作者的模型、数据和资源条件，不能用来预设本项目 LC 是性能上限。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Retrieval Augmented Generation (RAG) has been a powerful tool for Large Language Models (LLMs) to efficiently process overly lengthy contexts. However, recent LLMs like Gemini-1.5 and GPT-4 show exceptional capabilities to understand long contexts directly. We conduct a comprehensive comparison between RAG and long-context (LC) LLMs, aiming to leverage the strengths of both. We benchmark RAG and LC across various public datasets using three latest LLMs. Results reveal that when resourced sufficiently, LC consistently outperforms RAG in terms of average performance. However, RAG’s significantly lower cost remains a distinct advantage. Based on this observation, we propose Self-Route, a simple yet effective method that routes queries to RAG or LC based on model self-reflection. Self-Route significantly reduces the computation cost while maintaining a comparable performance to LC. Our findings provide a guideline for long-context applications of LLMs using RAG and LC.

</details>


## 03. Lost in the Middle

**原题**：Lost in the Middle: How Language Models Use Long Contexts

**作者**：Nelson F. Liu；Kevin Lin；John Hewitt；Ashwin Paranjape；Michele Bevilacqua；Fabio Petroni；Percy Liang

**正式发表**：Transactions of the Association for Computational Linguistics，2024；TACL 期刊。页码 157–173。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2024.tacl-1.9/) · [正式版 PDF](https://aclanthology.org/2024.tacl-1.9.pdf) · [DOI](https://doi.org/10.1162/tacl_a_00638)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

近期语言模型已经能够接收长上下文，但人们对它们能否有效利用更长上下文仍缺乏了解。我们在两项需要从输入上下文中识别相关信息的任务上分析语言模型：多文档问答和键值检索。我们发现，仅改变相关信息的位置，性能就可能显著下降，这表明当前语言模型并不能稳健利用长输入上下文中的信息。具体而言，当相关信息出现在上下文开头或末尾时，表现通常最好；当模型必须访问长上下文中间的相关信息时，表现会显著下降，即使是专门支持长上下文的模型也是如此。本研究增进了对语言模型如何利用输入上下文的理解，并为未来长上下文语言模型提供了新的评估方案。

### 对当前选题的意义（调研者判断）

为“证据已经进入上下文，但仍未被正确使用”提供经典依据；位置应是受控变量。

**可以追问的问题，尚未证实为创新点**：压缩或检索的收益有多少来自把证据移到更有利的位置，而非挑选了更好的信息？可在内容集合不变时改变排列来检验。

**解读边界/待精读项**：是特定模型和任务上的经验发现；新模型是否存在同样幅度的位置效应，需要重新测量。

<details>
<summary>官方英文摘要，供逐句核对</summary>

While recent language models have the ability to take long contexts as input, relatively little is known about how well they use longer context. We analyze the performance of language models on two tasks that require identifying relevant information in their input contexts: multi-document question answering and key-value retrieval. We find that performance can degrade significantly when changing the position of relevant information, indicating that current language models do not robustly make use of information in long input contexts. In particular, we observe that performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts, even for explicitly long-context models. Our analysis provides a better understanding of how language models use their input context and provides new evaluation protocols for future long-context language models.

</details>


## 04. Diffusion / Scope 长上下文分类

**原题**：Is It Really Long Context if All You Need Is Retrieval? Towards Genuinely Difficult Long Context NLP

**作者**：Omer Goldman；Alon Jacovi；Aviv Slobodkin；Aviya Maimon；Ido Dagan；Reut Tsarfaty

**正式发表**：Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing，2024/11；主会正式论文集。页码 16576–16586。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2024.emnlp-main.924/) · [正式版 PDF](https://aclanthology.org/2024.emnlp-main.924.pdf) · [DOI](https://doi.org/10.18653/v1/2024.emnlp-main.924)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

语言模型能力的提升使其应用走向更长上下文，长上下文评测与模型开发因此成为活跃研究领域。然而，许多不同的用途都被归入仅按模型输入总长度定义的“长上下文”，例如大海捞针、书籍摘要和信息聚合。考虑到这些任务的难度不同，本文作为一篇立场论文认为，以上下文长度混同不同任务并无益处。研究社区需要更精确的术语，理解长上下文任务之间的异同。我们建议根据任务随上下文变长而变难的性质，细化长上下文分类，并提出两个正交难度轴：（一）分散性（Diffusion）：在上下文中找到必要信息有多难？（二）范围（Scope）：需要找到的必要信息有多少？我们综述长上下文文献，说明这一分类作为描述工具的价值，并据此定位已有研究。我们认为，必要信息本身很长且高度分散的设置最困难、也最值得研究，却严重缺乏探索。通过明确的描述术语和难度属性，可以开展更有依据的研究。我们呼吁在设计任务与基准时，认真考虑使长上下文在性质上区别于短上下文的特点。

### 对当前选题的意义（调研者判断）

比仅按“单跳/多跳”分层更贴近当前机制问题。应区分必要信息量、查找难度与物理位置间隔。

**可以追问的问题，尚未证实为创新点**：能否在较可靠的证据标注子集上，分别操作化必要证据量和证据分散程度，分析质量—预算曲线？

**解读边界/待精读项**：这是正式发表的立场/分类论文，不能把其分类建议写成某种压缩方法已经获胜的实验结论。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Improvements in language models’ capabilities have pushed their applications towards longer contexts, making long-context evaluation and development an active research area. However, many disparate use-cases are grouped together under the umbrella term of “long-context”, defined simply by the total length of the model’s input, including - for example - Needle-in-a-Haystack tasks, book summarization, and information aggregation. Given their varied difficulty, in this position paper we argue that conflating different tasks by their context length is unproductive. As a community, we require a more precise vocabulary to understand what makes long-context tasks similar or different. We propose to unpack the taxonomy of long-context based on the properties that make them more difficult with longer contexts. We propose two orthogonal axes of difficulty: (I) Diffusion: How hard is it to find the necessary information in the context? (II) Scope: How much necessary information is there to find? We survey the literature on long-context, provide justification for this taxonomy as an informative descriptor, and situate the literature with respect to it. We conclude that the most difficult and interesting settings, whose necessary information is very long and highly diffused within the input, is severely under-explored. By using a descriptive vocabulary and discussing the relevant properties of difficulty in long-context, we can implement more informed research in this area. We call for a careful design of tasks and benchmarks with distinctly long context, taking into account the characteristics that make it qualitatively different from shorter context.

</details>


## 05. Attribute or Abstain / LAB

**原题**：Attribute or Abstain: Large Language Models as Long Document Assistants

**作者**：Jan Buchmann；Xiao Liu；Iryna Gurevych

**正式发表**：Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing，2024/11；主会正式论文集。页码 8113–8140。  
**阅读优先级**：按机制需求阅读。  
**链接**：[官方发表页](https://aclanthology.org/2024.emnlp-main.463/) · [正式版 PDF](https://aclanthology.org/2024.emnlp-main.463.pdf) · [DOI](https://doi.org/10.18653/v1/2024.emnlp-main.463) · [作者提供的代码链接](https://github.com/UKPLab/arxiv2024-attribute-or-abstain)

### 摘要中文译文

大语言模型能够帮助人们处理长文档，但也会产生幻觉。归因可以增强对模型回答的信任：模型给出支持回答的证据，使回答更容易核验。已有归因方法只在 RAG 设置下得到评估，其中初始检索会混杂模型表现；这与不必检索、但检索可能有帮助的长文档设置存在关键差别，因此仍缺乏面向长文档的归因评测。为弥补这一缺口，我们提出 LAB，包含六项不同的、带归因要求的长文档任务，并在五个不同规模的大语言模型上实验比较归因方法。我们发现，对于大模型和经过微调的模型，将回答生成与证据提取一步完成的引用方式表现最好；对小型提示模型，增加检索可能有帮助。我们还研究了归因是否存在“迷失在中间”现象，但未观察到。对于答案简单的数据集，证据质量能够预测回答质量；但复杂回答并非如此，因为模型难以为复杂主张提供证据。我们发布代码和数据以支持进一步研究。

### 对当前选题的意义（调研者判断）

提醒我们，答案质量、证据质量和证据位置效应不能简单画等号；小模型与大模型结论也可能不同。

**可以追问的问题，尚未证实为创新点**：在证据已覆盖的样本中，回答失败是否集中在复杂答案？能否将证据是否足够与引用是否正确分别评测？

**解读边界/待精读项**：原文摘要没有观察到归因的位置效应，不能把 Lost in the Middle 的结论无条件迁移到所有证据指标。

<details>
<summary>官方英文摘要，供逐句核对</summary>

LLMs can help humans working with long documents, but are known to hallucinate. Attribution can increase trust in LLM responses: The LLM provides evidence that supports its response, which enhances verifiability. Existing approaches to attribution have only been evaluated in RAG settings, where the initial retrieval confounds LLM performance. This is crucially different from the long document setting, where retrieval is not needed, but could help. Thus, a long document specific evaluation of attribution is missing. To fill this gap, we present LAB, a benchmark of 6 diverse long document tasks with attribution, and experiments with different approaches to attribution on 5 LLMs of different sizes. We find that citation, i.e. response generation and evidence extraction in one step, performs best for large and fine-tuned models, while additional retrieval can help for small, prompted models. We investigate whether the “Lost in the Middle” phenomenon exists for attribution, but do not find this. We also find that evidence quality can predict response quality on datasets with simple responses, but not so for complex responses, as models struggle with providing evidence for complex claims. We release code and data for further investigation. Link

</details>


## 06. Reality Check / DRUID

**原题**：A Reality Check on Context Utilisation for Retrieval-Augmented Generation

**作者**：Lovisa Hagström；Sara Vera Marjanovic；Haeun Yu；Arnav Arora；Christina Lioma；Maria Maistro；Pepa Atanasova；Isabelle Augenstein

**正式发表**：Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)，2025/7；主会正式论文集。页码 19691–19730。  
**阅读优先级**：按机制需求阅读。  
**链接**：[官方发表页](https://aclanthology.org/2025.acl-long.968/) · [正式版 PDF](https://aclanthology.org/2025.acl-long.968.pdf) · [DOI](https://doi.org/10.18653/v1/2025.acl-long.968)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

检索增强生成有助于弥补语言模型参数知识的限制。在真实场景中，检索信息的复杂程度各不相同，但多数关于模型如何利用上下文的研究仍局限于合成文本。我们提出 DRUID，即包含不可靠、不充分和难理解的检索上下文的数据集，使用真实问题和经过人工立场标注的上下文。该数据集基于自动主张核验这一典型任务，该任务尤其依赖真实证据的自动检索。我们将 DRUID 与 CounterFact、ConflictQA 等合成数据集比较，发现人工构造的数据往往不能体现实际检索上下文的复杂性和多样性。合成数据过度强调真实检索数据中少见的上下文特征，从而使我们提出的 ACU 指标所衡量的上下文利用结果偏高。此外，先前研究主要用单一上下文属性解释利用情况；然而在 DRUID 上，这些属性与 ACU 的相关性，相比与上下文来源有关的属性，低得出乎意料。研究强调，需要开展贴近真实场景的上下文利用研究，以反映并改善真实 RAG 表现。

### 对当前选题的意义（调研者判断）

支持将自然数据上的失败分析与受控扰动实验结合，避免只根据人工插入证据得出普遍机制结论。

**可以追问的问题，尚未证实为创新点**：在自然检索结果和人为构造的等覆盖上下文中，同一规律是否仍成立？哪些差异来自证据来源和语义复杂性？

**解读边界/待精读项**：任务是主张核验，不是当前的文档 QA；可借鉴评估思路，不能直接引用为 QA 上的性能结论。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Retrieval-augmented generation (RAG) helps address the limitations of parametric knowledge embedded within a language model (LM). In real world settings, retrieved information can vary in complexity, yet most investigations of LM utilisation of context has been limited to synthetic text. We introduce DRUID (Dataset of Retrieved Unreliable, Insufficient and Difficult-to-understand contexts) with real-world queries and contexts manually annotated for stance. The dataset is based on the prototypical task of automated claim verification, for which automated retrieval of real-world evidence is crucial. We compare DRUID to synthetic datasets (CounterFact, ConflictQA) and find that artificial datasets often fail to represent the complexity and diversity of realistically retrieved context. We show that synthetic datasets exaggerate context characteristics rare in real retrieved data, which leads to inflated context utilisation results, as measured by our novel ACU score. Moreover, while previous work has mainly focused on singleton context characteristics to explain context utilisation, correlations between singleton context properties and ACU on DRUID are surprisingly small compared to other properties related to context source. Overall, our work underscores the need for real-world aligned context utilisation studies to represent and improve performance in real-world RAG settings.

</details>

