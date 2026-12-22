# 正式实验原因分析-Slow

## 主要发现

当前已核对的案例支持三条解释：紧预算词级压缩会删掉答案细节或改变否定关系；RAG增加预算既会带来新证据，也会改变回答范围和措辞；输入中存在必要信息时，模型仍可能拒答或误判。下一步应区分信息保留与回答利用，而不直接把所有错误归因于块大小、顺序或预算不足。

本次只读取已有161题、七组结果、原文和官方多标注，未发问答请求、未修改模型或基线设置。完成全样本跨配置得分统计，并人工核查8个案例。可复核原文片段、各方法实际输入和输出保存在[案例材料](原因分析材料/case_snapshots.json)。

## 1. 预算变化发生在哪些题上

以下“提高/降低”指官方Answer F1变化，包含内容变化、输出失败和措辞差异，不能直接视为语义正确率变化。

| 比较方向 | 得分提高 | 得分降低 | 不变 |
| --- | --- | --- | --- |
| RAG1024 → 压缩1024 | 36 | 75 | 50 |
| 压缩1024 → 压缩2048 | 67 | 35 | 59 |
| 压缩1024 → 压缩4096 | 77 | 29 | 55 |
| RAG1024 → RAG2048 | 49 | 43 | 69 |
| RAG1024 → RAG4096 | 47 | 48 | 66 |

压缩的预算增长确实帮助更多题；RAG总均分近似不变，但同题输出并非稳定不动。它同时存在受益题和退步题。

## 2. 原因一：关键事实或关系在词级删除中丢失

### 案例A：否定词被删，回答反向

文档1910.03634，题目`58ee0cbf1d8e3711c617b1cd3d7aca8620e26187`，问模型有哪些局限。

原文P0028：

> This happens when the style transfer dataset **does not have similar words** in the training set of sentences.

压缩1024同段：

> ... low content score transfer dataset **similar words** expand dataset better representation ...

模型回答中出现“the style-transfer dataset **contains similar words**”。否定在实际输入中已消失，输出又把关系补成肯定。RAG1024保留完整句子，回答“training set lacks similar words”。压缩4096原文可完整保留，回答也恢复为缺少相似词。

这不是段落没有覆盖：三种输入都有P0028。损失发生在段落内部的语义关系。对应Answer F1为压缩1024的0.28、RAG1024的0.5818；具体反向错误由原文与输出核对确认，不只是由分数推测。

### 案例B：保留部分数字，漏掉另一计量单位

文档1911.01371，题目`33554065284110859a8ea3ca7346474ab2cab100`，问Twitter数据集有多大。

原文P0040：

> 1,873 Twitter conversation threads, roughly **14k tweets**

压缩1024同段只剩：

> downloaded **1,873 threads** 4 less therapeutic conversations

输出为“1,873 threads”，遗漏约14k条推文；Answer F1=0.4444。RAG1024保留两种计量信息，输出与参考完全一致，F1=1。压缩4096保留并答出两种数量，F1也恢复为1。

这类问题不仅是“数字有没有保留”，还包括数字所属单位、集合层级和关系有没有同时保留。

### 案例C：训练过程被删，回答混到另一实验

文档1912.03804，题目`6bbbb9933aab97ce2342200447c6322527427061`，问DepecheMood如何训练。

原文P0045包含23.5K新闻文档、阅读者报告情绪，以及document-emotion矩阵与word-document矩阵相乘的过程。压缩1024的P0045主要剩：

> emotion detection crowd news emotions categories ... dictionaries

关键矩阵操作与训练数据规模消失。模型最终回答成“using emotions from **100 Reuters articles**”，引用P0053。它转用了其他实验上下文，没有回答原来的构建过程。RAG1024保留矩阵操作并正确解释；压缩4096也保留并回答这一过程。

此例支持“答案所需过程丢失后，模型可能借用相邻主题补答案”，而不是简单的所有相关主题词都没保留。

### 案例D：功能性描述被删，引发拒答

文档1811.00147，题目`b06512c17d99f9339ffdab12cedbc63501ff527e`，问是否必须fine-tune才能把嵌入加入已有模型。

原文P0039描述“drop-in replacement”和“initialize the corresponding embedding layer”。压缩1024只剩：

> models models embedding initializemodels Dolores

压缩1024和2048均拒答；4096保留drop-in replacement后回答no。RAG1024保留原句，也回答no。原文并非直接写出一个“no”，而是要求从使用方式推断，因此关系描述比仅保留embedding等主题词更重要。

## 3. 原因二：更大的检索预算能够补充决定性的句子

### 案例E：同一段命中，却漏掉了段内关键结果

文档1603.01514，题目`111afb77cfbf4c98e0458606378fa63a0e965e36`，问平行数据是否总体改善多语言语义角色归纳。

P0066的关键结论是：

> Adding word alignments in parallel sentences results in **small, non significant improvements** ...

RAG1024虽然带有P0066编号，但只选到了该段的方法概述和末尾讨论，未选中这条结果句；输出yes。RAG4096补入中间结果句，回答变成no，符合该题金标。

压缩4096也保留P0066，但关键句变成：

> ... results in **small significant improvements** ...

其中non被删，模型继续回答yes。这个例子同时说明RAG片段选择可能漏掉段内决定性句子，词级压缩也可能破坏其极性。

LC也在这一题回答yes，因此不能把所有yes都归为输入损坏：全文条件下模型仍可能没有准确理解“总体改善”与“不显著”的对应。此题是有用的复合案例，不是某一个单一修改一定能解决的证据。

### 案例F：检索选到第一个基线，漏掉第二个

文档1907.09369，题目`de3b1145cb4111ea2d4e113f816b537d052d9814`，问使用什么baseline。

原文P0012引出两个比较对象，P0013是Wang等人的方法，P0014说明另一个最大熵加bag-of-words方法。

RAG1024选到了P0012和P0013的一部分，却没有P0014。输出介绍Wang的方法和CrowdFlower数据集，没有说出第二个分类器。压缩1024从P0014保留了maximum entropy classifier等词，能回答这部分；RAG4096后来也选入P0014，输出两个方法。

这一例显示查询无关的全篇分布式压缩也有潜在好处：能留下相似度排序截断掉的另一处信息。它不意味着压缩输出在该题完整无缺，低预算压缩也漏掉了另一个基线。

## 4. 原因三：信息已经存在，模型仍然没有利用好

### 案例G：超参数已在检索输入里，模型仍拒答

文档1907.09369，题目`6b6d498546f856ac20958f666fc3fd55811347e2`，问bi-GRU的超参数。

RAG1024的实际输入已经包括：

- P0024：35 terms、bidirectional GRU、dense layer with 70 nodes、dropout rate 50%。
- P0023：ConceptNet Numberbatch和fastText均为300维。
- P0026：batch size 250、20 epochs、binary cross-entropy。

RAG仍返回UNANSWERABLE，2048和4096也拒答。压缩1024保留这些参数并给出一个基本覆盖参考内容的列表，获得非零分。

因此这题不能归类为“切片没覆盖超参数”。可能涉及模型如何理解“bi-GRU的超参数”——例如它是否期待明确的GRU hidden size、是否接受整套架构参数——但现有输出没有说明拒答理由。此案例不能作为立即加chunk重叠或恢复段落顺序的充分依据。

## 5. 原因四：一部分得分变化来自表达，不是事实损失

### 案例H：同样的核心数量，措辞不同导致F1不同

文档2002.02070，题目`899ed05c460bf2aa0aa65101cad1986d4f622652`，问car-speak数据集规模。

RAG1024：

> 3,209 reviews about 553 different cars from 49 different car manufacturers

压缩1024：

> 3,209 reviews covering 553 cars from 49 manufacturers

核心数量一致，官方Answer F1却为1.0与0.7368。差别主要来自different、car等词与参考的重合。这类得分下降不能解释成数字没有保留。

另有RAG预算增大后输出“CNN-based sentence classifier”而不是参考“CNN”，F1下降到0，但名称本身并非事实反向。所有跨预算变化都必须结合实际文本理解。

这不要求更换主指标：保留官方评分，人工案例补充语义判断即可。

## 6. 为什么不能仅看段落Evidence F1解释答案

我们额外核对“至少一套金标证据的全部段落编号是否在输入中出现”。135题至少有一套非空、全部能映射到原文的文本证据标注，以这135题为固定分析范围：

| 输入 | 全套证据段落编号可见的题数 | 其中Answer F1=0 |
| --- | --- | --- |
| LC | 135 | 13 |
| RAG1024 | 102 | 9 |
| 压缩1024 | 128 | 35 |
| RAG4096 | 129 | 10 |
| 压缩4096 | 135 | 13 |

这是输入段落可见性统计，不是官方模型预测Evidence F1，也不是答案事实的覆盖率。某段只剩一个词也会出现编号，RAG某段只有一块被检索到也会出现编号。

压缩1024的证据段落编号可见范围比RAG广，但零分题更多，结合上述案例可以看出：广泛留下段落痕迹，不等于完整留下回答依据。该统计支持继续做内容层面分析，不能直接把35题都标成同一种压缩错误。

## 7. 目前可以提出的研究方向

最清晰的候选问题是：**紧预算压缩时，保留主题内容与保留可回答的事实关系是否存在差别？**目前已见否定、数量单位、方法步骤和替换关系的丢失，且有反例提醒我们不能只看词汇或段落覆盖。

下一步优先用现有数据扩大人工核对，建立“事实缺失、关系受损、信息可见但回答失败、措辞评分差异、输出截断”分类。当前8例是机制实例，不是这些类型的总体占比。

只有分类显示某种损失反复出现时，再选择一项改进验证。例如研究句子或局部结构保护，检验是否减少否定和条件关系损失；不应仅强制保留not，因为保留否定词却删除其修饰对象同样可能出错。相应扩展仍需控制实际输入成本，不能靠放宽长度取得表面收益。

对RAG暂不急于加入DOS或重叠块：现有材料同时存在漏选内容、信息已在但拒答、以及纯措辞变化，需要先分清它们各自的影响。

## 复核入口

[统计数据](原因分析材料/cause_statistics.json) · [8例原文与输入快照](原因分析材料/case_snapshots.json)。

```powershell
.venv\Scripts\python.exe -m ldcqa.analyze_causes --experiment outputs/formal-qasper-50-v4-output2048 --gold data/qasper/raw/qasper-dev-v0.3.json --output docs/实验记录/原因分析材料
```

程序只导出和统计已有结果，人工原因判断写在本报告中。当前不启动新增实验。
