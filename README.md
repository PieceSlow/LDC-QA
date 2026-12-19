# LDC-QA：长文档问答的初期基线实验

当前Qasper正式50篇、161题基线已完成。交接入口见[阶段交接说明](docs/实验记录/阶段交接说明.md)，包括结果恢复、离线复核命令、错误分类及后续分工。完整正式结果归档在`data/qasper/results/`，无需重新调用模型即可复核。

研究长文档问答中，全文输入、问题相关检索与查询无关压缩的质量及输入成本。当前先建立三种通用实现，检查实际结果和失败样本，再结合文献确定深入分析与扩充实验。

## 第一轮范围

| 基线 | 文档如何进入问答模型 | 当前实现 |
| --- | --- | --- |
| `full`：全文长上下文 | 输入完整文档 | 窗口内全文，无截断 |
| `rag`：普通稠密 RAG | 按问题相似度选择原文片段，并按相似度从高到低排列 | Sentence Transformers 编码、余弦相似度、token 预算约束 |
| `llmlingua2`：查询无关压缩 | 仅根据文档生成压缩文本，再与问题拼接 | 官方 MeetingBank 权重、词级过滤 |

三个基线共享问答模型、问题、任务提示、解码参数与评测样本。RAG 和压缩的预算由命令行 `--token-budgets` 指定，例如 `1024 2048 4096`；全文在完整长度上作为参照。预算指问答模型 tokenizer 计算的文档内容长度。

第一轮不加入 DOS RAG、重排器、检索后压缩或其他消融。DOS RAG 文献用于理解顺序可能产生的影响；需要解释具体失败时，再设计相应扩充。

三个基线分别在独立文件中实现相同的 `select(document_id, context, question, budget, paragraphs=None)` 接口，返回处理后的 `text`、可见段落和诊断记录。`run.py` 调度所选基线，再统一执行问答生成、评分和结果保存。压缩基线不使用问题参数，全文基线不截断文档。

当前基线统一输出答案和证据，采用 `answer-evidence-v3` 提示。此前的31题为答案输出版本的预实验，保留其数据与结果作调试记录，扩大实验统一使用新版。

当前代码提供真实后端适配、Qasper 转换、逐题记录和离线流程检查。真实后端通过 OpenAI-compatible Chat Completions 服务运行同一个问答模型。

## 仓库结构

```text
configs/pilot.json            初期真实实验配置示例
configs/smoke.json            离线流程检查配置
data/examples/demo.jsonl      人工构造的流程样例
data/qasper/raw/             Qasper 原始数据与下载记录
data/qasper/processed/       Qasper 抽样结果与样本清单
ldcqa/core.py                 统一提示、数据校验、基础 EM/F1
ldcqa/evidence.py             原文段落编号、模型JSON解析和证据映射
ldcqa/compression_evidence.py 整篇压缩输出的保留词核对与原段落溯源
ldcqa/backends.py             问答 API、tokenizer、稠密编码器、压缩器
ldcqa/baselines/lc.py         全文 LC 输入
ldcqa/baselines/rag.py        分块、普通稠密检索及预算控制
ldcqa/baselines/compression.py LLMLingua-2 压缩、预算调整与缓存
ldcqa/baselines/base.py       共用接口与预算异常
ldcqa/datasets/qasper.py      官方 Qasper JSON 转统一 JSONL
ldcqa/run.py                  三个基线的共用实验入口
tests/test_experiments.py     预算、数据隔离、复用和完整流程检查
docs/文献调研/                调研与论文阅读报告
outputs/                     本地运行结果，默认不提交 Git
```

## 先检查流程

以下命令在仓库根目录运行，只需要 Python 3.9+，不访问模型或问答服务：

```powershell
python -m unittest discover -s tests -v
python -m ldcqa.run --config configs/smoke.json --data data/examples/demo.jsonl --output outputs/smoke-003 --methods full rag llmlingua2 --token-budgets 1024 2048 4096 --mock
```

`--mock` 使用空白分词、词重合排序和确定性的模拟删词，问答固定返回 `MOCK_OUTPUT`。结果中记录 `mode=mock`，不计算 QA 分数。这一步检查数据、预算、缓存、日志和汇总流程。

同一实验可以分批运行不同基线或增加预算，使用相同输出目录。已有的“基线/预算”结果拒绝覆盖；重跑相同组合使用新的实验目录。

## 准备真实环境

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

按实际 CUDA 环境选择 PyTorch 安装方式。配置默认让嵌入与压缩模型运行在 CPU；可在 `rag.device`、`compression.device` 中改成可用的 CUDA 设备。

`configs/pilot.json` 当前采用以下示例模型：

- 问答及 tokenizer：`Qwen/Qwen2.5-7B-Instruct`。
- 稠密检索：`Snowflake/snowflake-arctic-embed-m-v1.5`，问题使用检索前缀，文档不加前缀。
- 压缩：`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`。

将问答模型部署到支持 `/v1/chat/completions` 的服务，或使用已有兼容端点。服务的模型标识、tokenizer、聊天模板和上下文上限应与配置一致。第一轮只使用文本回答模式，temperature 为 0，输出上限 128 token。

```powershell
$env:LDCQA_BASE_URL = "http://localhost:8000/v1"
# 端点需要密钥时设置 LDCQA_API_KEY；本地无认证服务可以不设。
```

不把密钥写入配置或 Git。配置中的 `send_seed` 控制是否向服务发送种子字段；默认发送 42。

本地检索模型与压缩模型已固定到当前使用的具体版本：Snowflake `e58a8f756156a1293d763f17e3aae643474e9b8a`、LLMLingua-2 `ebaba9b0e874dadd3003ffcff828e4397e568089`。程序优先从本机缓存取得指定版本目录，模型权重与分词器均从该目录加载；其他机器缺少缓存时只下载指定版本，不回退到最新版本。实际目录与版本记录在每组 `manifest.json` 的 `local_models` 中，依赖版本另存 `environment.txt`。权重不复制进Git。这个设置不改变远程DeepSeek问答模型。

## 准备数据

### 使用 MatPool 的 DeepSeek API

密钥可以保存在仓库根目录的 `.env`：在 `LDCQA_API_KEY=` 后粘贴完整密钥，不要加 `Bearer`。该文件已由 Git 忽略，启动脚本、接口检查和直接运行基线都会自动读取。终端环境变量优先；若终端中保留了旧密钥，可先执行 `Remove-Item Env:LDCQA_API_KEY -ErrorAction SilentlyContinue` 再运行，以采用文件中的新值。`.env` 是本机明文文件，不会写入实验结果。

保存后检查接口，无需再加 `--ask-key`：

```powershell
.venv\Scripts\python.exe -m ldcqa.check_api --config configs/matpool-deepseek.json
```

本地试跑已提供启动脚本，使用仓库的 `.venv` 环境。下面第一条只检查环境和数据，不会下载模型或发送 API 请求；第二条启动全文，以及配置中各固定预算下的 RAG 和压缩，未设置密钥时会隐藏提示输入：

```powershell
.\scripts\start_pilot.ps1 -CheckOnly
.\scripts\start_pilot.ps1
```

启动后自动创建带时间的 `outputs/matpool-pilot-…/` 目录，并在旁边保存同名 `.log`。初次真实执行可能下载检索、压缩模型及分词资源；请保持本机开机且不休眠。支持从本地 `.env` 读取密钥。默认处理带原文段落信息的31题 `qasper-dev-pilot-evidence.jsonl`，当前三个预算下合计至多217次问答请求（超窗样本共同排除）。

`configs/matpool-deepseek.json` 已按提供的请求示例配置 `DeepSeek-V4.1-Flash` 和 `https://token.matpool.com/v1`。程序也接受以 `/chat/completions` 结尾的完整地址。问答在服务端执行，本地不需要下载 DeepSeek 权重；RAG 和压缩仍需各自的本地模型。

先在本地终端测试一次接口，不需要安装模型依赖：

```powershell
python -m ldcqa.check_api --config configs/matpool-deepseek.json --ask-key
```

按提示隐藏输入密钥，该检查仅发起一次最多 32 个输出 token 的请求，并打印回答及服务端用量。密钥仅在该进程内使用，不保存到文件。批量实验时在当前终端设置密钥：

```powershell
$keyInput = Read-Host "MatPool API key" -AsSecureString
$env:LDCQA_API_KEY = [System.Net.NetworkCredential]::new("", $keyInput).Password
$env:LDCQA_BASE_URL = "https://token.matpool.com/v1"
python -m pip install -r requirements-api.txt
python -m ldcqa.run --config configs/matpool-deepseek.json --data data/qasper/processed/qasper-dev-pilot-evidence.jsonl --output outputs/matpool-pilot-001 --methods full
```

先运行全文组检查回答，再使用相同配置和输出目录补跑：

```powershell
python -m ldcqa.run --config configs/matpool-deepseek.json --data data/qasper/processed/qasper-dev-pilot-evidence.jsonl --output outputs/matpool-pilot-001 --methods rag llmlingua2 --token-budgets 1024 2048 4096
```

运行基线前安装 `requirements.txt`。任务评测固定 temperature=0；不发送 `seed`。MatPool 当前统一输出上限为2,048 token（包含推理与最终答案），适用于LC、RAG和压缩。此前1,024额度的四题诊断出现一次推理耗尽输出；相同提示在2,048额度下单独复核已正常返回。新实验使用新目录，不与旧配置结果混合。

```powershell
.venv\Scripts\python.exe -m ldcqa.start_pilot --data data/qasper/processed/qasper-dev-diagnostic-evidence.jsonl
```

首次试跑分析见 [实验记录](docs/实验记录/2026-12-18_首次基线试跑分析.md)。离线复核现有结果可执行 `python -m ldcqa.analyze --experiment outputs/实验目录`，新增 `analysis.json`。新代码将截断标记为 `truncated`，空回答标记为 `empty_answer`，其他异常结束标记为 `unexpected_finish`；全样本得分与完整回答子集分开统计。提示版本也纳入实验身份，修改提示后使用新实验目录。

**当前 MatPool 配置用于初期试跑。** 提供的示例没有包含官方 tokenizer 或上下文上限，因此暂用 `cl100k_base` 估算长度，并将输入加输出的本地预检上限设为 32,768；这不是已确认的模型窗口规格。配置中的 `tokenizer_backend=tiktoken_estimate` 会让结果清楚记录 `token_unit=estimated_tokens`。服务实际返回的 token 数保留在每题 `usage` 中，两种计数分别保存。正式研究中的等 token 预算结论，需要先确认该模型的官方分词器或服务端计数方式；不能把当前估算值当作 DeepSeek 的实际 token 数。

数据按数据集归档：每个数据集在 `data/<数据集名称>/` 下拥有自己的 `raw/` 和 `processed/`；对应转换代码放在 `ldcqa/datasets/`。原始数据、处理结果和样本清单允许提交 Git，供组员共享相同数据；下载来源、许可证和哈希一并保留。`.env` 密钥与 `outputs/` 本地运行结果仍由 Git 忽略。

先选择 **Qasper 开发集的小规模文档子集**用于运行检查和观察。转换器按固定随机种子抽取文档，保留这些文档中的问题，方便比较同文档多问题的复用成本。

- [Qasper 正式论文](https://aclanthology.org/2021.naacl-main.365/)
- [作者数据发布页](https://allenai.org/data/qasper)
- [官方训练/开发集压缩包 v0.3](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz)
- [Hugging Face 数据加载脚本与来源说明](https://huggingface.co/datasets/allenai/qasper/blob/main/qasper.py)

将官方 `qasper-dev-v0.3.json` 或对应 `.json.gz` 放到 `data/qasper/raw/`，按数据发布页核对来源与许可。

2026-12-15 已下载官方 train/dev v0.3 压缩包并提取 JSON：开发集 281 篇文档、1,005 个问题；训练集 888 篇文档、2,593 个问题。下载来源、文件大小与 SHA-256 记录在 `data/qasper/raw/qasper-download.json`。初期实验使用开发集，训练集保留原始文件。

```powershell
python -m ldcqa.datasets.qasper --source data/qasper/raw/qasper-dev-v0.3.json --output data/qasper/processed/qasper-dev-pilot-evidence.jsonl --split dev --max-documents 10 --seed 42
```

转换后的文档只由标题、摘要、章节名和正文段落构成。参考答案、证据标注另存，不进入检索、压缩和问答输入。默认使用有可用答案的问题；`--include-unanswerable` 可纳入纯不可回答题，统一答案为 `UNANSWERABLE`。多标注答案中同时出现可回答与不可回答时，保存 `mixed_answerability` 并采用可回答参考答案。

自定义数据也可以直接使用统一 JSONL：

```json
{"id":"question-1","document_id":"paper-1","context":"Full document text...","question":"What is the result?","answers":["Reference answer"],"evidence":[{"texts":["Evidence paragraph..."]}],"metadata":{"dataset":"example","split":"dev"}}
```

`id` 必须唯一，同一 `document_id` 的 `context` 必须一致。`answers` 是可接受的非空参考答案列表。`evidence` 和 `metadata` 可选，供后续人工查看。

## 运行三个基线

确认 `configs/pilot.json` 中的模型、revision、设备和窗口设置后执行：

```powershell
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot-evidence.jsonl --output outputs/qasper-pilot-001 --methods full rag llmlingua2 --token-budgets 1024 2048 4096
```

上述命令每题运行全文一次，另外在三个固定预算下各运行一次 RAG 和压缩，共七次问答。也可以分别执行下面三条命令，结果进入同一实验目录：

```powershell
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot-evidence.jsonl --output outputs/qasper-pilot-002 --methods full
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot-evidence.jsonl --output outputs/qasper-pilot-002 --methods rag --token-budgets 1024 2048 4096
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot-evidence.jsonl --output outputs/qasper-pilot-002 --methods llmlingua2 --token-budgets 1024 2048 4096
```

`--methods` 可选一个或多个；省略时使用配置中的方法列表。`--token-budgets` 指定正整数文档长度上限。MatPool配置默认1,024/2,048/4,096，启动脚本采用该设置，不再使用50%。`--budget-ratios`仅为历史复现保留，与固定上限互斥。全文始终只运行一次。生效参数保存到每组的 `config.json`。

追加到同一实验目录前，会检查模型配置、输入数据内容和真实/模拟模式是否一致。不同配置或数据使用新的目录。每组独立加载和记录模型，跨预算、跨进程不共享内存缓存；同一预算内仍复用文档向量、问题排序和压缩结果。先检查少量文档的记录，再扩大样本。

入口首先检查完整文档加任务提示、问题及输出预留是否超过窗口。超窗题目进入 `excluded.json`，从三个方法中共同排除，维持配对样本集合。

### 统一答案与证据输出

当前使用 `answer-evidence-v3` 提示。输入的原文段落带稳定编号，例如 `[P0003]`，输出为JSON：

```json
{"answer": "yes", "evidence_ids": ["P0003", "P0010"]}
```

LC显示全文及编号；RAG在段落内切块，选中片段带所属原段落编号；压缩将整篇原文作为一个context传入官方接口，利用返回的保留词标签在外部恢复段落编号。逐字核对压缩正文与官方输出，无法对齐时报错。检索相似度与压缩器不使用人工证据标注。编号和分隔符均计入实际输入预算。

Qasper转换器保存 `paragraphs` 列表，保持原始段落字符串。模型选中的可见编号映射回这些原文字符串，用于官方Evidence F1。RAG或压缩可能仅显示原段落的一部分，所以Evidence F1衡量段落定位，不代表整段事实都被保留。

程序保留 `raw_response`、解析后的 `answer`、`predicted_evidence_ids` 和 `predicted_evidence`。答案字段单独评分；JSON错误记为 `format_error`，不存在或未显示的引用记为 `invalid_evidence`，不从参考证据补全。

先使用四题的 `qasper-dev-diagnostic-evidence.jsonl` 验证格式和输出额度，再扩大实验；默认启动入口使用31题的 `qasper-dev-pilot-evidence.jsonl`。旧版无证据实验保留作预实验，不再单独扩样。详见 [统一方案](docs/实验记录/2026-12-18_统一答案与证据输出方案.md)。

### 检索规则

采用无重叠的近似句子分块，目标片段上限 100 个问答模型 token；过长句子按 token 切分。对问题与所有片段编码，按相似度降序排列，同分按原文位置稳定排序。按该顺序装入片段；下一片段放不进预算时结束选择，保留完整片段。

最终预算检查包含片段间分隔符。记录片段文本、ID、长度与相似度。同一预算组内复用文档向量及相同问题的排序结果。

### 压缩规则

只传文档，显式关闭 context-level 过滤并启用 token-level 过滤。默认不强制保留额外词或数字。任务提示和问题在压缩之后拼接。

先扣除段落编号开销，按“剩余预算 ÷ 原文token数 × 0.95”估算保留率。`compression.budget_safety_factor` 默认0.95，表示预留5%余量；全文加编号已在预算内时保留率为1。使用统一预算 tokenizer 检查实际压缩长度，第一个非空且不超预算的结果直接接受，不为用满预算重算。只有超限才降低比例，从整篇原文重新压缩，最多尝试四次（含首次）；空结果直接失败。这是本项目的预算适配，不是官方算法要求的多轮压缩，也不调用问答API。记录实际长度、全部尝试和总耗时。无法产生预算内结果时记为 `budget_error`，不再用开头截断改变方法。

同一文档、同一预算的压缩结果复用给多个问题；保留词标签和每次比例调整记录。

极低保留率保护：官方整数百分位筛词在保留率不高于1%时可能输出为空，因此初始比例及超限调整后的比例最低采用2%（对应下一个整数百分位），仍须检查实际输出是否满足预算；无法满足时记录失败，不强行放宽上限。该规则在正式运行前直接启用，不需要先跑一遍旧规则。当前选择版本为 `fixed-cap-whole-document-compression-v4`。

扩大问答实验前，可先运行本地压缩检查，不调用DeepSeek：

```powershell
.venv\Scripts\python.exe -m ldcqa.check_compression --output outputs/compression-alignment-check-new
```

默认检查已抽取的50篇及配置中的三个预算，保存每次官方输出、段落对应结果和错误。每个预算分别按文档和问题统计成功率，目标全部成功，最低检查条件为90%，不能删除失败文档来提高比例。检查中只对完全相同的模型输入复用真实词分数，官方筛选规则不变；这个功能仅用于正确性检查，该次耗时不能用于正式性能比较。

## 查看结果

结果按实验、基线和预算分开：

```text
outputs/qasper-pilot-002/
├── experiment.json          共用配置、数据指纹与运行模式
├── summary.json             自动汇总已运行的所有组合
├── full/                    全文结果
├── rag/
│   ├── tokens_1024/           普通 RAG，1,024 token上限
│   └── tokens_2048/            普通 RAG，2,048 token上限
└── llmlingua2/
    ├── tokens_1024/           压缩，1,024 token上限
    └── tokens_2048/            压缩，2,048 token上限
```

每个最末级目录独立保存下列文件：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次配置快照 |
| `manifest.json` | 数据与配置哈希、代码版本、软件版本、模式、运行状态和耗时 |
| `environment.txt` | 当前 Python 环境包列表 |
| `sample_ids.json` | 输入与实际评测问题 ID |
| `excluded.json` | 全文超窗等共同排除记录 |
| `results.jsonl` | 逐题、逐方法的输出、质量指标、实际 token、耗时与错误 |
| `artifacts/*.json` | 实际上下文、统一提示、检索片段或压缩标签、参考答案及证据 |
| `summary.json` | 每组结果、失败数量及三个方法共同成功样本上的配对汇总 |
| `costs.json` | 所有逐题文档处理与生成耗时，以及压缩成功、失败和中断事件；各层明细不能重复相加 |

初期质量指标使用英文归一化 EM 和词级 token F1，对每个参考答案计算后取最高值，范围为 0–1。每组的 `summary.json` 提供该组统计；实验根目录的 `summary.json` 汇总所有组合。根目录中 `paired` 只统计三个方法在同一比例下共同成功的题目；方法尚未跑齐时其数量为零。查看逐题结果时，同时查看 `groups` 的失败数量和各组 `excluded.json`。

这是三个基线共用的初期调试指标。Qasper 官方 Answer F1 另用下述离线入口计算；原始输出与旧指标保留，方便核对。

### Qasper 官方评测

```powershell
.venv\Scripts\python.exe -m ldcqa.evaluate_qasper --experiment outputs/matpool-pilot-20261218-135144-253867 --gold data/qasper/raw/qasper-dev-v0.3.json
```

程序直接调用 `third_party/qasper/qasper_evaluator.py`，该文件来自官方 v0.3 发布包，原样保存并校验哈希。使用原始 JSON 中的全部参考标注，按每组 `sample_ids.json` 的 evaluated 清单限定评测范围，防止把未抽样的问题误计为缺失；范围内缺失预测按官方规则计零。保留截断及空回答，不只评分正常回答。

每组生成 `qasper_official/`，包含官方格式的 `predictions.jsonl`、原始标注子集 `gold_subset.json`、逐题 `per_question.json` 和 `metrics.json`；根目录生成 `qasper_official_summary.json`。旧答案和旧统计不会被覆盖。可独立运行原脚本复核：

```powershell
python third_party/qasper/qasper_evaluator.py --predictions outputs/matpool-pilot-20261218-135144-253867/full/qasper_official/predictions.jsonl --gold outputs/matpool-pilot-20261218-135144-253867/full/qasper_official/gold_subset.json
```

主指标为官方 **Answer F1**，范围0–1；同时保存 extractive、abstractive、boolean、none 的分项。官方脚本按最高分参考答案的类型归类，多类型标注时与固定题型分组不同；未出现的类型官方输出0，不代表实际评测了该类型。

新版 `answer-evidence-v3` 将模型选中的段落编号映射为原始段落，报告 **Evidence F1**；旧版无证据输出的结果只报告Answer F1，不报告占位空证据的分数。下载官方评测包时附带的测试数据没有提取或使用。

纯文本实验推荐在官方评测命令后加 `--text-evidence-only`，排除图表金标证据。省略时使用完整官方金标。两种口径都会保存开关值，报告时需明确区分。

证据标注与实际输入一并保存，第一轮先人工检查关键失败样本。重点看必要事实或条件被删、检索只找到部分材料，以及全文输入中证据存在但回答错误的情况。

成本分别查看文档处理、每问题选择和问答生成。`costs.json` 的一次性记录只计一次；不要直接把每题 artifact 中附带的可复用耗时相加。模型加载单独记录。服务返回的 token 用量也与本地计数一起保存。

## 下一步

正式实验的长度统计、文献预算核对与50篇抽样设计见 [预算与抽样方案](docs/实验记录/2026-12-18_正式实验预算与抽样方案.md)。已离线生成 `data/qasper/processed/protocol-v1/qasper-dev-50-evidence.jsonl`（50篇、161题）。`configs/protocol-v1-plan.json` 是研究计划，不是可直接交给run.py的运行配置。推荐固定1,024/2,048/4,096本地token上限；必须先通过证据诊断、离线预算可行性检查并实现固定token入口，不能用比例参数直接替代。

先完成小规模真实运行，确认预算利用率、输出格式和失败数量。随后逐例分析三个方法的差异，再决定是否需要顺序消融、其他预算档位或针对性的改进。相关文献和方法细节见 [文献调研](docs/文献调研/README.md)。

短文档规则：上限不要求必须用满。RAG始终按相似度选择和排列，不自动换成原序全文；压缩的保留率最多为1，原文加编号已在预算内时无需删减。每题记录实际用量和 `full_source_fits_cap`，不将两种方法输入视为相同。
