# MuSiQue查询感知压缩补充结果-Slow

## 设置与完成情况

沿用组员已固定的MuSiQue-Ans开发集48题，2、3、4跳各16题，保持原样本、段落顺序、DeepSeek-V4.1-Flash、answer-evidence-v3提示、cl100k_base文档计数和2048生成上限。新增完整LongLLMLingua的1024、2048、4096三个预算，官方设置与Qasper完整方法一致。

服务器在单张TITAN RTX上生成144份上下文，沿用固定Llama-2-7b权重与llmlingua 0.2.2。全部通过哈希、题号、预算、段号及正文来源检查，压缩阶段没有失败。样本文档带编号长度为1300–3530，1024下全部需压缩，2048下10题可放入全文，4096下48题全部可放入全文。

与旧LC的完整messages逐条相同时复用响应，共复用58份，新增86次问答。复用响应包含旧LC的截断，未选择性重答。最终1024、2048、4096组分别有2、5、4条截断，无非法段号。新增回答服务端用量为170579 token；复用响应中的历史usage单独保留，未计作新增支出。

## 官方与语义评分

官方Answer EM、Answer F1、Support F1使用原MuSiQue脚本，沿用三位小数汇总。原三基线与新增三组统一补充现有Qwen-Plus整题0–4分语义判准，问题、匿名答案、原答案或单个别名分别评分后取最高。未修订MuSiQue参考，拆解问题和支持标注用于官方评测与分析。Accuracy为4/4比例，截断计零。相同问题、答案和参考的判定按请求缓存复用。

| 方法 | 官方EM | 官方Answer F1 | 官方Support F1 | 语义Accuracy | 满分题数 |
|---|---:|---:|---:|---:|---:|
| LC | 37.5% | 50.4% | 64.7% | 54.17% | 26 |
| RAG 1024 | 33.3% | 39.9% | 49.2% | 39.58% | 19 |
| LLMLingua-2 1024 | 37.5% | 49.6% | 55.3% | 47.92% | 23 |
| LongLLMLingua 1024 | 29.2% | 40.2% | 44.2% | 39.58% | 19 |
| LongLLMLingua 2048 | 39.6% | 49.5% | 53.6% | 50.00% | 24 |
| LongLLMLingua 4096 | 37.5% | 50.4% | 64.7% | 54.17% | 26 |

4096与LC输入、响应及评分相同，体现全文路径。旧RAG与LLMLingua-2仅有1024档，2048和4096用于观察LongLLMLingua自身的预算变化，缺少同预算的另外两种方法。

![六组比较](MuSiQue查询感知材料/comparison.png)

## 配对比较与解释

1024下LongLLMLingua相对RAG的官方Answer F1差为+0.26个百分点，95%区间[−13.63,+13.71]；相对LLMLingua-2为−9.37个百分点，区间[−25.30,+5.79]；相对LC为−10.20个百分点，区间[−21.64,+1.60]。差值按逐题原始精度计算，因此不完全等于主表三位小数相减。

区间沿原MuSiQue设计，按跳数和全文长度形成六层，每层8题，在层内配对有放回重采样2000次、seed=42，未校正多重比较。固定48题的样本规模较小，结果保留截断，区间未包含生成和裁判重复调用波动。

本批MuSiQue没有复现LongLLMLingua在Qasper低预算相对LLMLingua-2的改善。查询感知方法随预算扩大接近全文，1024下与RAG接近。多跳段落集合可能需要保留问题中未直接出现的中间事实，完整问题的相关性排序是否漏掉这些事实，需逐题检查后才能判断。

Qasper同骨干消融支持问题引导选段在其1024设置下有明显作用。此次MuSiQue是整体方法的跨数据集比较，未进行同骨干组件消融，不能由两种骨干的点估计推翻或外推Qasper组件结论。报告宜分别陈述机制证据和整体方法适用范围。

## 文件与复现

[六组汇总](MuSiQue查询感知材料/summary.json) · [配对区间](MuSiQue查询感知材料/paired_intervals.json) · [PDF图](MuSiQue查询感知材料/comparison.pdf)

新增上下文、问答、配置、实际输入、成本、官方评分和语义评分缓存位于data/extension-results/musique-query-aware.tar.gz；逐文件哈希置于同名manifest。六组语义评分另存musique-query-aware-semantic.json.gz。旧三基线归档继续保留。

恢复归档后，在仓库根目录运行官方评分：

~~~powershell
python -m ldcqa.evaluate_musique --experiment outputs/musique-query-aware/answers --gold data/musique/processed/protocol-v1/gold.jsonl
~~~

研究逻辑与建议表述已存[报告素材](问题感知研究逻辑与报告表述-Slow.md)。后续报告应结合本次第二数据集结果，注明整体方法改善依赖数据和预算。后续修改另存v2。
