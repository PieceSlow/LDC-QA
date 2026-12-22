# 基线与分析阶段交接说明

## 当前状态与入口

当前选题是“长文档问答中压缩、检索与长上下文的受控比较”。文献调研、三个基线、Qasper第一批正式实验、统计分析、成本图及原因案例已完成，可以进入聚焦扩展的设计阶段。

阅读顺序：

1. [结果与重跑判断](正式50篇实验结果分析.md)：完整主表、置信区间、失败及成本。
2. [成本图与分析主线](结果分析主线与成本图.md)：项目核心问题与图表。
3. [原因分析](正式实验原因分析.md)：8道题的原文、输入与回答对照。
4. [错误分类收尾](错误分类与分析收尾.md)：已确认、未确定内容及1127项审阅表。
5. [预算文献核对](../文献调研/07_预算上限与实际长度的比较方式.md)及[两种方法精读](../文献调研/06_DOS-RAG与LLMLingua-2深入阅读报告.md)。

## 固定实验设置

| 项目 | 本批设置 |
| --- | --- |
| 数据 | Qasper v0.3 dev固定分层50篇，161题；可回答文本任务 |
| 数据文件 | `data/qasper/processed/protocol-v1/qasper-dev-50-evidence.jsonl` |
| 问答 | MatPool `DeepSeek-V4.1-Flash`，返回模型`deepseek/deepseek-v4.1-flash-1214` |
| 生成 | temperature=0，输出上限2048（含推理），不发送seed |
| 提示 | `answer-evidence-v3`，JSON字符串答案与原段落编号 |
| LC | 全文加编号；不截断 |
| RAG | Snowflake固定版本、段内100本地token无重叠块、余弦相似度顺序，首个装不下时停止 |
| 压缩 | 官方LLMLingua-2固定版本、整篇单context、问题无关、编号后加 |
| 预算 | RAG/压缩各1024、2048、4096个cl100k_base文档token，含编号；严格上限 |
| 压缩适配 | 先扣编号估计开销再按比例计算，留5%余量；比例最低2%；只超限才重试，最多共4次 |
| 评分 | 原始多标注Qasper官方Answer F1及text-evidence-only Evidence F1 |
| 选择版本 | `fixed-cap-whole-document-compression-v4` |
| 实际运行 | CPU本地检索/压缩＋远程问答；预算组独立运行 |

配置入口是`configs/matpool-deepseek.json`；`configs/pilot.json`为旧Qwen示例，不是正式实验配置。原运行配置、环境、模型来源和实际提示也在结果归档内。

## 当前结论

紧预算1024档，RAG的Answer F1为48.09%，压缩为38.09%，差约9.99个百分点，按文档配对区间不包含0。4096档压缩为50.30%，RAG48.43%，LC47.54%；目前不能据此声称压缩稳定最好。

具体案例确认：词级压缩可丢掉否定、数量单位、方法过程；RAG也可漏掉段内决定性内容。同时存在输入信息已在却拒答，以及事实接近但措辞影响评分的例子。1127项的运行与评分均已核对；内容层面核查了8道题的9个配置，其余审阅状态见CSV，不把代表案例当成总体类型占比。

27项截断和1项格式错误是固定配置的真实失败，主表已计入。不建议为了取得无失败结果全部重跑。压缩1024还有一次1550秒异常处理，保留原始成本并单列说明；GPU或稳定CPU计时可以单独进行，无需重新消耗问答token。

## 结果怎样拿到

`outputs/`继续被Git忽略，完整正式结果已压缩为：

- `data/qasper/results/formal50-v4-output2048.tar.gz`：全部逐题预测、实际输入、词标签、官方评分、配置、依赖与成本记录。
- 同目录`.manifest.json`：归档及逐文件SHA-256。
- 同目录`.log.gz`：原始运行日志。

模型权重和API密钥不在归档中。无需密钥即可离线复核已有结果。在仓库根目录恢复：

```powershell
New-Item -ItemType Directory -Force outputs
tar -xzf data/qasper/results/formal50-v4-output2048.tar.gz -C outputs
```

解压前确认该目录尚不存在，避免覆盖本机已有运行。归档恢复后的路径与报告一致。

离线命令，不调用问答API：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe -m ldcqa.evaluate_qasper --experiment outputs/formal-qasper-50-v4-output2048 --gold data/qasper/raw/qasper-dev-v0.3.json --text-evidence-only
.venv\Scripts\python.exe -m ldcqa.analyze_results --experiment outputs/formal-qasper-50-v4-output2048
.venv\Scripts\python.exe -m ldcqa.analyze_causes --experiment outputs/formal-qasper-50-v4-output2048 --gold data/qasper/raw/qasper-dev-v0.3.json --output docs/实验记录/原因分析材料
.venv\Scripts\python.exe -m ldcqa.plot_results --experiment outputs/formal-qasper-50-v4-output2048 --output docs/实验记录/figures/formal50
```

运行环境见根README，绘图额外依赖`requirements-analysis.txt`。`run.py`和`start_pilot`是问答实验入口，复核已有数据时不需要执行。

## 下一阶段建议

两名成员先共同确认一个假设，再由接手成员负责实现和扩展实验。最有证据的候选是“紧预算下保护局部语义关系，能否比纯词级删除保留更完整的回答依据”。具体方式尚未确定，需要结合已有文献避免把成熟方法说成新发明。

| 下一步 | 要交付的内容 |
| --- | --- |
| 选定假设 | 一段说明：针对哪类现象、改哪里、预期改善什么、如何判失败 |
| 聚焦扩展 | 一项明确改动，与原压缩基线比较，保持样本、提示、预算和评测口径一致 |
| 消融 | 移除该改动或其关键部分，确认收益来源；不能仅把预算加大当成改进 |
| 第二数据集 | 选择公开长文档QA数据，核对许可、输入与评分，检验主要发现是否可迁移 |
| 报告 | 统一主结果、案例、成本、方法与适用范围，补中文LaTeX和展示材料 |

实际长度需同时报告，防止扩展靠更多输入取得收益。若改为GPU服务器，设备和耗时分别标明；不必因此重跑已有CPU问答结果。新实验使用新目录，旧失败记录不覆盖。

## 分工建议

当前成员主负责文献调研、基线设计与实测、主结果和原因分析；接手成员主负责扩展方法、消融、第二数据集与相应结果。两人共同决定假设、交叉审阅案例和代码、完成报告。以上是阶段安排建议，实际提交时按各成员真实完成事项登记，不能提前写成已完成贡献。

AI使用记录按用户要求保存在被忽略的`docs/AI使用记录.md`，需另外交给组员并在最终提交前核对；Git不会自动携带它。当前判断与AI参与范围已有记录。
