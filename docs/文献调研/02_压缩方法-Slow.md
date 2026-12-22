# 压缩方法-Slow

核实日期：2026-12-09。以下摘要为依据官方英文摘要整理的中文译文，非作者官方中文版；数值属于原论文报告。全文尚待精读，分析与待验证问题另行标注。

## 07. LLMLingua

**原题**：LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models

**作者**：Huiqiang Jiang；Qianhui Wu；Chin-Yew Lin；Yuqing Yang；Lili Qiu

**正式发表**：Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing，2023/12；主会正式论文集。页码 13358–13376。  
**阅读优先级**：背景阅读。  
**链接**：[官方发表页](https://aclanthology.org/2023.emnlp-main.825/) · [正式版 PDF](https://aclanthology.org/2023.emnlp-main.825.pdf) · [DOI](https://doi.org/10.18653/v1/2023.emnlp-main.825)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

大语言模型凭借突出能力被用于多种应用。随着思维链提示、上下文学习等技术发展，输入模型的提示越来越长，甚至超过数万 token。为了加快推理并降低成本，本文提出 LLMLingua，一种由粗到细的提示压缩方法。它包括：在高压缩比下保持语义完整性的预算控制器；更好建模压缩内容之间相互依赖的 token 级迭代压缩算法；以及基于指令微调、实现语言模型之间分布对齐的方法。我们在 GSM8K、BBH、ShareGPT 和 Arxiv-March23 四个不同场景的数据集上开展实验与分析。结果表明，该方法取得当时领先的表现，并可在性能损失较小的情况下实现最高 20 倍压缩。

### 对当前选题的意义（调研者判断）

理解硬提示压缩与预算分配的起点，但不是专为当前长文档 QA 比较设计。

**可以追问的问题，尚未证实为创新点**：token 级删除是否保留了答案片段，却破坏否定、条件或指代关系？这类问题在不同预算下能否稳定复现？

**解读边界/待精读项**：不能把摘要中的最高压缩比和低损失迁移到任意 QA 任务；LLMLingua 与 LLMLingua-2 的算法和成本也不能混写。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Large language models (LLMs) have been applied in various applications due to their astonishing capabilities. With advancements in technologies such as chain-of-thought (CoT) prompting and in-context learning (ICL), the prompts fed to LLMs are becoming increasingly lengthy, even exceeding tens of thousands of tokens. To accelerate model inference and reduce cost, this paper presents LLMLingua, a coarse-to-fine prompt compression method that involves a budget controller to maintain semantic integrity under high compression ratios, a token-level iterative compression algorithm to better model the interdependence between compressed contents, and an instruction tuning based method for distribution alignment between language models. We conduct experiments and analysis over four datasets from different scenarios, i.e., GSM8K, BBH, ShareGPT, and Arxiv-March23; showing that the proposed approach yields state-of-the-art performance and allows for up to 20x compression with little performance loss.

</details>


## 08. LLMLingua-2

**原题**：LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression

**作者**：Zhuoshi Pan；Qianhui Wu；Huiqiang Jiang；Menglin Xia；Xufang Luo；Jue Zhang；Qingwei Lin；Victor Rühle；Yuqing Yang；Chin-Yew Lin；H. Vicky Zhao；Lili Qiu；Dongmei Zhang

**正式发表**：Findings of the Association for Computational Linguistics: ACL 2024，2024/8；Findings 正式论文集，非主会。页码 963–981。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2024.findings-acl.57/) · [正式版 PDF](https://aclanthology.org/2024.findings-acl.57.pdf) · [DOI](https://doi.org/10.18653/v1/2024.findings-acl.57)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

本文关注任务无关的提示压缩，以提高泛化能力与效率。考虑到自然语言中的冗余，已有方法根据 LLaMa-7B 等因果语言模型得到的信息熵，删除 token 或词汇单元来压缩提示。但信息熵可能不是最优压缩指标：（一）它只利用单向上下文，可能无法捕捉压缩所需的全部关键信息；（二）它与提示压缩目标并不对齐。为此，我们提出数据蒸馏流程，从大语言模型中提取知识，使压缩不丢失关键信息，同时提出抽取式文本压缩数据集。我们将提示压缩建模为 token 分类问题，以保证压缩提示对原文的忠实性，并采用 Transformer 编码器，通过完整双向上下文捕捉必要信息。通过 XLM-RoBERTa-large、mBERT 等较小模型显式学习压缩目标，该方法降低了延迟。我们在 MeetingBank、LongBench、ZeroScrolls、GSM8K、BBH 等域内和域外数据集上评测。尽管模型较小，它仍显著优于强基线，并展现出跨不同大语言模型的稳健泛化。相较于已有提示压缩方法，压缩模型快 3–6 倍；在 2–5 倍压缩比下，端到端延迟加速 1.6–2.9 倍。

### 对当前选题的意义（调研者判断）

与当前计划的查询无关、可复用文本压缩最直接相关。正式发表在 Findings of ACL 2024，不应标成 ACL 主会。

**可以追问的问题，尚未证实为创新点**：同一文档压缩一次供多个问题使用时，质量损失与摊销成本如何变化？证据完整性与纯长度压缩率是否存在稳定关系？

**解读边界/待精读项**：任务无关不代表不可能被配置为查询感知；实验必须检查实际 API 参数、输入和模型版本。

<details>
<summary>官方英文摘要，供逐句核对</summary>

This paper focuses on task-agnostic prompt compression for better generalizability and efficiency. Considering the redundancy in natural language, existing approaches compress prompts by removing tokens or lexical units according to their information entropy obtained from a causal language model such as LLaMa-7B. The challenge is that information entropy may be a suboptimal compression metric: (i) it only leverages unidirectional context and may fail to capture all essential information needed for prompt compression; (ii) it is not aligned with the prompt compression objective.To address these issues, we propose a data distillation procedure to derive knowledge from an LLM to compress prompts without losing crucial information, and meantime, introduce an extractive text compression dataset. We formulate prompt compression as a token classification problem to guarantee the faithfulness of the compressed prompt to the original one, and use a Transformer encoder as the base architecture to capture all essential information for prompt compression from the full bidirectional context. Our approach leads to lower latency by explicitly learning the compression objective with smaller models such as XLM-RoBERTa-large and mBERT.We evaluate our method on both in-domain and out-of-domain datasets, including MeetingBank, LongBench, ZeroScrolls, GSM8K, and BBH. Despite its small size, our model shows significant performance gains over strong baselines and demonstrates robust generalization ability across different LLMs. Additionally, our model is 3x-6x faster than existing prompt compression methods, while accelerating the end-to-end latency by 1.6x-2.9x with compression ratios of 2x-5x.

</details>


## 09. LongLLMLingua

**原题**：LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression

**作者**：Huiqiang Jiang；Qianhui Wu；Xufang Luo；Dongsheng Li；Chin-Yew Lin；Yuqing Yang；Lili Qiu

**正式发表**：Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)，2024/8；主会正式论文集。页码 1658–1677。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2024.acl-long.91/) · [正式版 PDF](https://aclanthology.org/2024.acl-long.91.pdf) · [DOI](https://doi.org/10.18653/v1/2024.acl-long.91)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

在长上下文场景下，大语言模型面临三个主要挑战：更高的计算成本、性能下降和位置偏差。研究表明，模型表现取决于输入提示中关键信息的密度和位置。受这些发现启发，我们提出提示压缩方法 LongLLMLingua，改善模型对关键信息的感知，同时应对上述三个挑战。在多种长上下文场景上的广泛评估表明，LongLLMLingua 不仅提升性能，还显著降低成本与延迟。例如，在 NaturalQuestions 基准上，使用 GPT-3.5-Turbo 时，该方法用约四分之一的 token，使表现最多提升 21.4%；在 LooGLE 上实现 94.0% 的成本降低。此外，对约 10k token 的提示进行 2–6 倍压缩时，端到端延迟可加速 1.4–2.6 倍。

### 对当前选题的意义（调研者判断）

说明压缩还可能通过提高关键信息密度和调整位置提升质量，因此“压缩必然比全文差”不成立。应优先核对其问题感知设计。

**可以追问的问题，尚未证实为创新点**：若相同证据被保留，进一步删去噪声和改变证据位置分别贡献多少？能否在同一压缩框架中对照是否使用问题？

**解读边界/待精读项**：数字按官方摘要原文的百分比表述保留，不擅自改写为百分点；必须查正文指标和设置才能与新实验直接比较。

<details>
<summary>官方英文摘要，供逐句核对</summary>

In long context scenarios, large language models (LLMs) face three main challenges: higher computational cost, performance reduction, and position bias. Research indicates that LLM performance hinges on the density and position of key information in the input prompt. Inspired by these findings, we propose LongLLMLingua for prompt compression towards improving LLMs’ perception of the key information to simultaneously address the three challenges. Our extensive evaluation across various long context scenarios demonstrates that LongLLMLingua not only enhances performance but also significantly reduces costs and latency. For instance, in the NaturalQuestions benchmark, LongLLMLingua boosts performance by up to 21.4% with around 4x fewer tokens in GPT-3.5-Turbo, leading to substantial cost savings. It achieves a 94.0% cost reduction in the LooGLE benchmark. Moreover, when compressing prompts of about 10k tokens at ratios of 2x-6x, LongLLMLingua can accelerate end-to-end latency by 1.4x-2.6x.

</details>


## 10. CompAct

**原题**：CompAct: Compressing Retrieved Documents Actively for Question Answering

**作者**：Chanwoong Yoon；Taewhoo Lee；Hyeon Hwang；Minbyul Jeong；Jaewoo Kang

**正式发表**：Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing，2024/11；主会正式论文集。页码 21424–21439。  
**阅读优先级**：优先精读。  
**链接**：[官方发表页](https://aclanthology.org/2024.emnlp-main.1194/) · [正式版 PDF](https://aclanthology.org/2024.emnlp-main.1194.pdf) · [DOI](https://doi.org/10.18653/v1/2024.emnlp-main.1194)。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。

### 摘要中文译文

检索增强生成通过提供外部上下文，帮助语言模型增强事实依据。然而，当输入信息量很大时，语言模型常面临困难，回答问题的效果随之下降。上下文压缩通过过滤无关信息缓解这一问题，但现有方法在真实场景中仍存在不足，因为单步方法未必能够捕捉关键信息。为克服这一局限，我们提出 CompAct，一种采用主动策略压缩大量文档、同时避免丢失关键信息的新框架。实验表明，在多跳问答基准上，CompAct 在任务表现和压缩率方面均有显著提升。它能够作为具备成本效益的插件，灵活搭配不同的现成检索器或阅读器，并达到很高的压缩率（47 倍）。

### 对当前选题的意义（调研者判断）

将检索与压缩组合起来，而非把两者看作互斥类别；直接涉及多跳信息不能被单步压缩完整保留的问题。

**可以追问的问题，尚未证实为创新点**：单步失败究竟来自证据遗漏还是聚合不充分？主动压缩的额外模型调用在多问题复用条件下是否仍划算？

**解读边界/待精读项**：不能直接将 CompAct 当成查询无关摘要基线；在检查正文和输入接口前，不能声称它只改变了压缩形式而保持其他条件一致。

<details>
<summary>官方英文摘要，供逐句核对</summary>

Retrieval-augmented generation supports language models to strengthen their factual groundings by providing external contexts. However, language models often face challenges when given extensive information, diminishing their effectiveness in solving questions. Context compression tackles this issue by filtering out irrelevant information, but current methods still struggle in realistic scenarios where crucial information cannot be captured with a single-step approach. To overcome this limitation, we introduce CompAct, a novel framework that employs an active strategy to condense extensive documents without losing key information. Our experiments demonstrate that CompAct brings significant improvements in both performance and compression rate on multi-hop question-answering benchmarks. CompAct flexibly operates as a cost-efficient plug-in module with various off-the-shelf retrievers or readers, achieving exceptionally high compression rates (47x).

</details>

