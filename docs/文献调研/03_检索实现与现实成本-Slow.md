# 检索实现与现实成本-Slow

核实日期：2026-12-09。以下摘要为依据官方英文摘要整理的中文译文，非作者官方中文版；数值属于原论文报告。全文尚待精读，分析与待验证问题另行标注。

## 11. Searching for Best Practices in RAG

**原题**：Searching for Best Practices in Retrieval-Augmented Generation

**作者**：Xiaohua Wang；Zhenghua Wang；Xuan Gao；Feiran Zhang；Yixin Wu；Zhibo Xu；Tianyuan Shi；Zhengyuan Wang；Shizheng Li；Qi Qian；Ruicheng Yin；Changze Lv；Xiaoqing Zheng；Xuan-Jing Huang (黄萱菁)

**正式发表**：Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing，2024/11；主会正式论文集。页码 17716–17736。  
**阅读优先级**：实现前阅读。  
**链接**：[官方发表页](https://aclanthology.org/2024.emnlp-main.981/) · [正式版 PDF](https://aclanthology.org/2024.emnlp-main.981.pdf) · [DOI](https://doi.org/10.18653/v1/2024.emnlp-main.981)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

检索增强生成已被证明能有效整合最新信息、减轻幻觉并改善回答质量，尤其是在专业领域。虽然已有许多通过查询相关检索增强大语言模型的方法，但这些方法仍面临实现复杂和响应时间过长的问题。典型 RAG 流程包含多个处理步骤，每一步都存在不同实现方式。本文研究现有 RAG 方法及其潜在组合，以寻找较优实践。通过广泛实验，我们提出若干部署策略，平衡性能与效率。此外，我们展示多模态检索能够显著提升针对视觉输入的问答能力，并通过“检索即生成”的策略加快多模态内容生成。

### 对当前选题的意义（调研者判断）

作为实现审查清单，防止把分块、检索、重排和生成配置混在一起，误判为策略类别的差异。

**可以追问的问题，尚未证实为创新点**：在有限硬件预算下，哪些流程设置对本项目结论最敏感？应优先固定或小规模验证这些设置。

**解读边界/待精读项**：正文覆盖面较广；本轮没有核验其每项最佳实践，不应直接把某个默认分块长度写成论文公认最优值。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Retrieval-augmented generation (RAG) techniques have proven to be effective in integrating up-to-date information, mitigating hallucinations, and enhancing response quality, particularly in specialized domains. While many RAG approaches have been proposed to enhance large language models through query-dependent retrievals, these approaches still suffer from their complex implementation and prolonged response times. Typically, a RAG workflow involves multiple processing steps, each of which can be executed in various ways. Here, we investigate existing RAG approaches and their potential combinations to identify optimal RAG practices. Through extensive experiments, we suggest several strategies for deploying RAG that balance both performance and efficiency. Moreover, we demonstrate that multimodal retrieval techniques can significantly enhance question-answering capabilities about visual inputs and accelerate the generation of multimodal content using a “retrieval as generation” strategy.

</details>


## 12. Adaptive-k

**原题**：Efficient Context Selection for Long-Context QA: No Tuning, No Iteration, Just Adaptive‐k

**作者**：Chihiro Taguchi；Seiji Maekawa；Nikita Bhutani

**正式发表**：Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing，2025/11；主会正式论文集。页码 20105–20130。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2025.emnlp-main.1017/) · [正式版 PDF](https://aclanthology.org/2025.emnlp-main.1017.pdf) · [DOI](https://doi.org/10.18653/v1/2025.emnlp-main.1017)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

RAG 与长上下文语言模型都试图解决开放域问答中的上下文限制。然而，应检索多少外部上下文仍未解决：固定检索预算可能浪费 token，也可能遗漏关键证据。Self-RAG、Self-Route 等已有自适应方法依赖迭代调用语言模型，在事实型问答上表现良好，但在所需上下文大小未知且变化的聚合问答中存在困难。我们提出 Adaptive-k，一种简单有效的单遍方法，通过对问题与候选段落之间的相似度分数施加阈值，为每个问题选择不同数量的段落。它无需模型微调、额外大模型调用，也无需改变现有检索器—阅读器流程。在事实型和聚合型问答基准上，Adaptive-k 的表现达到或超过固定 k 基线，使用的 token 最多比全文输入少 10 倍，同时仍可检索到 70% 的相关段落。该方法在五个长上下文模型和两个嵌入模型上改善准确率，表明动态调整上下文大小可以提升问答的效率和准确性。

### 对当前选题的意义（调研者判断）

直接否定“把固定 top-k 换成自适应数量就足够新”的预期，也为低成本方法提供可参考基线。

**可以追问的问题，尚未证实为创新点**：相似度阈值在证据分散、分数尺度变化和跨模型/数据集条件下如何失效？是否存在高相关但冗余、低相关却必要的片段？

**解读边界/待精读项**：正式复现前还需查清阈值选择和归一化方案；自适应方法实际用量不同，应以实际预算进行比较。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Retrieval-augmented generation (RAG) and long-context language models (LCLMs) both address context limitations of LLMs in open-domain QA. However, optimal external context to retrieve remains an open problem: fixed retrieval budgets risk wasting tokens or omitting key evidence. Existing adaptive methods like Self-RAG and Self-Route rely on iterative LLM prompting and perform well on factoid QA, but struggle with aggregation QA where optimal context size is unknown and variable. We present Adaptive‐k retrieval, a simple and effective single-pass method that selects a query-specific number of passages by applying a threshold to the similarity scores between the query and candidate passages. It does not require model fine-tuning, extra LLM calls or changes to existing retriever–reader pipelines. On both factoid and aggregation QA benchmarks, Adaptive‐k matches or outperforms fixed‐k baselines while using up to 10x fewer tokens than full-context input, and still retrieves 70% of relevant passages. It improves accuracy across five LCLMs and two embedding models, highlighting that dynamically adjusting context size leads to more efficient and accurate QA.

</details>


## 13. SetR

**原题**：Shifting from Ranking to Set Selection for Retrieval Augmented Generation

**作者**：Dahyun Lee；Yongrae Jo；Haeju Park；Moontae Lee

**正式发表**：Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)，2025/7；主会正式论文集。页码 17606–17619。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2025.acl-long.861/) · [正式版 PDF](https://aclanthology.org/2025.acl-long.861.pdf) · [DOI](https://doi.org/10.18653/v1/2025.acl-long.861) · [作者提供的代码链接](https://github.com/LGAI-Research/SetR)

### 摘要中文译文

RAG 中的检索不仅要保证每个段落各自相关，还应保证它们共同构成完整的信息集合。现有方法主要根据单个段落的相关性，对 top-k 段落重新排序，往往不能满足多跳问答中复杂问题的信息需求。本文提出按集合选择段落的方法 SetR：通过思维链推理显式识别问题的信息需求，再选择能够共同满足这些需求的最优段落集合。在多跳 RAG 基准上，SetR 的回答正确性与检索质量均优于基于专有大语言模型的重排器以及开源基线，为传统 RAG 重排器提供了有效且高效的替代方案。代码已公开。

### 对当前选题的意义（调研者判断）

“单段相关性不等于证据集合充分性”已经有直接的方法研究；做覆盖、多样性或集合选择前应认真对照。

**可以追问的问题，尚未证实为创新点**：在更紧 token 预算下，集合完整性与片段长度如何冲突？能否通过可解释的诊断先确认必要证据集合缺失，而非直接增加复杂选择器？

**解读边界/待精读项**：SetR 包含思维链选择，不能与无额外调用的检索器只比较最终问答输入 token，忽略选择成本。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Retrieval in Retrieval-Augmented Generation (RAG) must ensure that retrieved passages are not only individually relevant but also collectively form a comprehensive set.Existing approaches primarily rerank top-k passages based on their individual relevance, often failing to meet the information needs of complex queries in multi-hop question answering.In this work, we propose a set-wise passage selection approach and introduce SetR, which explicitly identifies the information requirements of a query through Chain-of-Thought reasoning and selects an optimal set of passages that collectively satisfy those requirements.Experiments on multi-hop RAG benchmarks show that SetR outperforms both proprietary LLM-based rerankers and open-source baselines in terms of answer correctness and retrieval quality, providing an effective and efficient alternative to traditional rerankers in RAG systems.The code is available at https://github.com/LGAI-Research/SetR

</details>


## 14. SAKI-RAG

**原题**：SAKI-RAG: Mitigating Context Fragmentation in Long-Document RAG via Sentence-level Attention Knowledge Integration

**作者**：Wenyu Tao；Xiaofen Xing；Zeliang Li；Xiangmin Xu

**正式发表**：Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing，2025/11；主会正式论文集。页码 1195–1213。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2025.emnlp-main.63/) · [正式版 PDF](https://aclanthology.org/2025.emnlp-main.63.pdf) · [DOI](https://doi.org/10.18653/v1/2025.emnlp-main.63)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

传统 RAG 通常将文档切成较大片段，以保留上下文连贯性，却也引入冗余噪声。近期方法转向细粒度分块来提高精确性，但在长文档场景下，这可能造成上下文碎片化、片段语义孤立和片段间关系断裂，使跨段检索尤其困难。为在保留细粒度分块的同时恢复内在语义联系，我们提出 SAKI-RAG，即句子级注意力知识整合检索增强生成。框架包含两个核心组件：SentenceAttnLinker 通过建模句间注意力关系构建语义增强知识库；Dual-Axis Retriever 从语义相似性与上下文相关性两个维度扩展并过滤候选片段。在 Dragonball、SQUAD、NFCORPUS 和 SCI-DOCS 四个数据集上，SAKI-RAG 在长文档检索中的召回率和精确率优于其他 RAG 框架，同时展现出更高的信息效率。

### 对当前选题的意义（调研者判断）

与最容易想到的“补邻段、恢复上下文”方向直接相关。任何类似改进都需要解释与该研究在机制、实现或适用条件上的差异。

**可以追问的问题，尚未证实为创新点**：在固定 token 预算下，局部邻接恢复是否已足够？复杂语义连接相对简单邻段补全的收益来自什么样的文档和问题？

**解读边界/待精读项**：摘要主要报告检索指标，不能改写为已证明端到端 QA 全面更好；其建库计算也需另外核算。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Traditional Retrieval-Augmented Generation (RAG) frameworks often segment documents into larger chunks to preserve contextual coherence, inadvertently introducing redundant noise. Recent advanced RAG frameworks have shifted toward finer-grained chunking to improve precision. However, in long-document scenarios, such chunking methods lead to fragmented contexts, isolated chunk semantics, and broken inter-chunk relationships, making cross-paragraph retrieval particularly challenging. To address this challenge, maintaining granular chunks while recovering their intrinsic semantic connections, we propose SAKI-RAG (Sentence-level Attention Knowledge Integration Retrieval-Augmented Generation). Our framework introduces two core components: (1) the SentenceAttnLinker, which constructs a semantically enriched knowledge repository by modeling inter-sentence attention relationships, and (2) the Dual-Axis Retriever, which is designed to expand and filter the candidate chunks from the dual dimensions of semantic similarity and contextual relevance. Experimental results across four datasets—Dragonball, SQUAD, NFCORPUS, and SCI-DOCS demonstrate that SAKI-RAG achieves better recall and precision compared to other RAG frameworks in long-document retrieval scenarios, while also exhibiting higher information efficiency.

</details>


## 15. LongRAG（EMNLP 2024 版本）

**原题**：LongRAG: A Dual-Perspective Retrieval-Augmented Generation Paradigm for Long-Context Question Answering

**作者**：Qingfei Zhao；Ruobing Wang；Yukuo Cen；Daren Zha；Shicheng Tan；Yuxiao Dong；Jie Tang

**正式发表**：Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing，2024/11；主会正式论文集。页码 22600–22632。  
**阅读优先级**：按实现需求阅读。  
**链接**：[官方发表页](https://aclanthology.org/2024.emnlp-main.1259/) · [正式版 PDF](https://aclanthology.org/2024.emnlp-main.1259.pdf) · [DOI](https://doi.org/10.18653/v1/2024.emnlp-main.1259) · [作者提供的代码链接](https://github.com/QingFei1/LongRAG)

### 摘要中文译文

长上下文问答是一项具有挑战性的任务，目标是对长文档进行推理，准确回答问题。已有长上下文大语言模型常受到“迷失在中间”问题影响。RAG 通过提供外部事实证据缓解该问题，但其分块策略破坏了长上下文的全局信息；长上下文中的低质量检索又带来大量噪声，妨碍模型识别有效事实细节。为此，我们提出 LongRAG，一种通用、双视角、稳健的基于大语言模型的 RAG 系统范式，以增强对复杂长上下文知识的理解，包括全局信息和事实细节。LongRAG 采用即插即用设计，便于适配不同领域和模型。在三个多跳数据集上的广泛实验表明，它显著优于长上下文模型、先进 RAG 和普通 RAG，作者分别报告了 6.94%、6.16% 和 17.25% 的提升。我们进一步开展定量消融和多维分析，展示系统组件及微调策略的有效性。数据与代码已公开。

### 对当前选题的意义（调研者判断）

用于了解面向长上下文 QA 的检索与阅读协作设计，帮助界定检索和压缩之间并非严格互斥的关系。

**可以追问的问题，尚未证实为创新点**：局部证据选择与全局文档信息保留是否互补？若组合方法更好，收益来自额外信息、额外调用还是组织方式？

**解读边界/待精读项**：LongRAG 存在同名研究，本条只指此页面列出的论文，不能混用其他同名论文的作者、代码和结论。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Long-Context Question Answering (LCQA), a challenging task, aims to reason over long-context documents to yield accurate answers to questions. Existing long-context Large Language Models (LLMs) for LCQA often struggle with the “lost in the middle” issue. Retrieval-Augmented Generation (RAG) mitigates this issue by providing external factual evidence. However, its chunking strategy disrupts the global long-context information, and its low-quality retrieval in long contexts hinders LLMs from identifying effective factual details due to substantial noise. To this end, we propose LongRAG, a general, dual-perspective, and robust LLM-based RAG system paradigm for LCQA to enhance RAG’s understanding of complex long-context knowledge (i.e., global information and factual details). We design LongRAG as a plug-and-play paradigm, facilitating adaptation to various domains and LLMs. Extensive experiments on three multi-hop datasets demonstrate that LongRAG significantly outperforms long-context LLMs (up by 6.94%), advanced RAG (up by 6.16%), and Vanilla RAG (up by 17.25%). Furthermore, we conduct quantitative ablation studies and multi-dimensional analyses, highlighting the effectiveness of the system’s components and fine-tuning strategies.Data and code are available at https://github.com/QingFei1/LongRAG.

</details>


## 16. TurboRAG

**原题**：TurboRAG: Accelerating Retrieval-Augmented Generation with Precomputed KV Caches for Chunked Text

**作者**：Songshuo Lu；Hua Wang；Yutian Rong；Zhi Chen；Yaohua Tang

**正式发表**：Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing，2025/11；主会正式论文集。页码 6588–6601。  
**阅读优先级**：成本分析时阅读。  
**链接**：[官方发表页](https://aclanthology.org/2025.emnlp-main.334/) · [正式版 PDF](https://aclanthology.org/2025.emnlp-main.334.pdf) · [DOI](https://doi.org/10.18653/v1/2025.emnlp-main.334)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

当前 RAG 系统会拼接并处理许多检索文档片段以完成预填充，这需要大量计算，导致较高的首 token 延迟（TTFT）。为降低计算开销和首 token 延迟，我们提出 TurboRAG，一种离线与在线结合的方案：（一）预计算片段级键值缓存；（二）推理时使用独立注意力和重排 RoPE 技术拼接这些缓存；（三）在不改变模型架构的情况下保持回答质量。由此，推理阶段不再需要在线计算这些键值缓存。该方法适用于多数现有大语言模型及应用，不要求修改模型和推理系统。在一组 RAG 基准上的实验表明，相比常规 RAG，TurboRAG 的首 token 延迟最高降低 9.4 倍，平均为 8.6 倍，同时保持与标准 RAG 接近的表现。

### 对当前选题的意义（调研者判断）

说明相同输入 token 数可能对应不同在线推理成本，文档复用与缓存状态是现实成本分析的重要条件。

**可以追问的问题，尚未证实为创新点**：单问题冷启动与同文档多问题复用时，三类策略的成本排序是否会改变？缓存可用性如何影响结论？

**解读边界/待精读项**：TTFT 加速不等于总耗时或费用按相同比例下降；摘要中的系统兼容性主张仍需结合实际推理框架验证。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Current Retrieval-Augmented Generation (RAG) systems concatenate and process numerous retrieved document chunks for prefill which requires a large volume of computation, therefore leading to significant latency in time-to-first-token (TTFT). To reduce the computation overhead as well as TTFT, we introduce TurboRAG, a hybrid offline–online paradigm that (i) pre‐computes chunk‐level key-value (KV) caches, (ii) stitches them together at inference time using independent–attention and reordered‐RoPE techniques, and (iii) preserves answer quality without changing the model architecture. Hence, online computation of KV caches is eliminated during inference. Our approach is applicable to most existing large language models and their applications without any requirement in modification of models and inference systems. Experimental results across a suite of RAG benchmarks demonstrate that TurboRAG reduces TTFT by up to 9.4x compared to the conventional RAG systems (on an average of 8.6x), but reserving comparable performance to the standard RAG systems.

</details>

