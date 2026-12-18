# LDC-QA：长文档问答的初期基线实验

研究长文档问答中，全文输入、问题相关检索与查询无关压缩的质量及输入成本。当前先建立三种通用实现，检查实际结果和失败样本，再结合文献确定深入分析与扩充实验。

## 第一轮范围

| 基线 | 文档如何进入问答模型 | 当前实现 |
| --- | --- | --- |
| `full`：全文长上下文 | 输入完整文档 | 窗口内全文，无截断 |
| `rag`：普通稠密 RAG | 按问题相似度选择原文片段，并按相似度从高到低排列 | Sentence Transformers 编码、余弦相似度、token 预算约束 |
| `llmlingua2`：查询无关压缩 | 仅根据文档生成压缩文本，再与问题拼接 | 官方 MeetingBank 权重、词级过滤 |

三个基线共享问答模型、问题、任务提示、解码参数与评测样本。RAG 和压缩的预算由命令行 `--budget-ratios` 指定，例如 `0.25 0.5`；全文在完整长度上作为参照。预算指问答模型 tokenizer 计算的文档内容长度。

第一轮不加入 DOS RAG、重排器、检索后压缩或其他消融。DOS RAG 文献用于理解顺序可能产生的影响；需要解释具体失败时，再设计相应扩充。

三个基线分别在独立文件中实现相同的 `select(document_id, context, question, budget)` 接口，返回处理后的 `text` 和诊断记录。`run.py` 调度所选基线，再统一执行问答生成、评分和结果保存。压缩基线不使用问题参数，全文基线不截断文档。

当前代码提供真实后端适配、Qasper 转换、逐题记录和离线流程检查。真实后端通过 OpenAI-compatible Chat Completions 服务运行同一个问答模型。

## 仓库结构

```text
configs/pilot.json            初期真实实验配置示例
configs/smoke.json            离线流程检查配置
data/examples/demo.jsonl      人工构造的流程样例
data/qasper/raw/             Qasper 原始数据与下载记录
data/qasper/processed/       Qasper 抽样结果与样本清单
ldcqa/core.py                 统一提示、数据校验、基础 EM/F1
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
python -m ldcqa.run --config configs/smoke.json --data data/examples/demo.jsonl --output outputs/smoke-003 --methods full rag llmlingua2 --budget-ratios 0.25 0.5 --mock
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

首次真实运行需要取得模型权重。正式记录实验时，将模型 revision 固定到具体提交，并保存该运行目录的 `environment.txt` 与配置。

## 准备数据

### 使用 MatPool 的 DeepSeek API

密钥可以保存在仓库根目录的 `.env`：在 `LDCQA_API_KEY=` 后粘贴完整密钥，不要加 `Bearer`。该文件已由 Git 忽略，启动脚本、接口检查和直接运行基线都会自动读取。终端环境变量优先；若终端中保留了旧密钥，可先执行 `Remove-Item Env:LDCQA_API_KEY -ErrorAction SilentlyContinue` 再运行，以采用文件中的新值。`.env` 是本机明文文件，不会写入实验结果。

保存后检查接口，无需再加 `--ask-key`：

```powershell
.venv\Scripts\python.exe -m ldcqa.check_api --config configs/matpool-deepseek.json
```

本地第一轮试跑已提供启动脚本，使用仓库的 `.venv` 环境。下面第一条只检查环境和数据，不会下载模型或发送 API 请求；第二条才启动全文、50% RAG、50% 压缩，未设置密钥时会隐藏提示输入：

```powershell
.\scripts\start_pilot.ps1 -CheckOnly
.\scripts\start_pilot.ps1
```

启动后自动创建带时间的 `outputs/matpool-pilot-…/` 目录，并在旁边保存同名 `.log`。初次真实执行可能下载检索、压缩模型及分词资源；请保持本机开机且不休眠。关机后密钥需要重新提供，脚本不会保存密钥。默认处理已准备的 31 个问题，三个方法合计至多 93 次问答请求（超窗样本共同排除）。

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
python -m ldcqa.run --config configs/matpool-deepseek.json --data data/qasper/processed/qasper-dev-pilot.jsonl --output outputs/matpool-pilot-001 --methods full
```

先运行全文组检查回答，再使用相同配置和输出目录补跑：

```powershell
python -m ldcqa.run --config configs/matpool-deepseek.json --data data/qasper/processed/qasper-dev-pilot.jsonl --output outputs/matpool-pilot-001 --methods rag llmlingua2 --budget-ratios 0.25 0.5
```

运行基线前安装 `requirements.txt`。任务评测固定 temperature=0；不发送 `seed`。MatPool 配置在首次试跑后将输出上限从 128 调整为 1,024，因为推理 token 也占用输出额度。先用诊断题检查，再扩大实验。

```powershell
.venv\Scripts\python.exe -m ldcqa.start_pilot --data data/qasper/processed/qasper-dev-diagnostic.jsonl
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
python -m ldcqa.datasets.qasper --source data/qasper/raw/qasper-dev-v0.3.json --output data/qasper/processed/qasper-dev-pilot.jsonl --split dev --max-documents 10 --seed 42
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
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot.jsonl --output outputs/qasper-pilot-001 --methods full rag llmlingua2 --budget-ratios 0.25 0.5
```

上述命令每题运行全文一次，另外在两个预算下各运行一次 RAG 和压缩，共五次问答。也可以分别执行下面三条命令，结果进入同一实验目录：

```powershell
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot.jsonl --output outputs/qasper-pilot-002 --methods full
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot.jsonl --output outputs/qasper-pilot-002 --methods rag --budget-ratios 0.25 0.5
python -m ldcqa.run --config configs/pilot.json --data data/qasper/processed/qasper-dev-pilot.jsonl --output outputs/qasper-pilot-002 --methods llmlingua2 --budget-ratios 0.25 0.5
```

`--methods` 可选一个或多个；省略时使用配置中的方法列表。提供的配置不预设预算，运行 RAG 或压缩时必须指定 `--budget-ratios`，取值在 `(0, 1]`，例如 `0.1 0.25 0.5`。全文不受比例控制，始终只运行一次。命令行参数优先于配置文件中的同名设置，生效参数保存到每组的 `config.json`。

追加到同一实验目录前，会检查模型配置、输入数据内容和真实/模拟模式是否一致。不同配置或数据使用新的目录。每组独立加载和记录模型，跨预算、跨进程不共享内存缓存；同一预算内仍复用文档向量、问题排序和压缩结果。先检查少量文档的记录，再扩大样本。

入口首先检查完整文档加任务提示、问题及输出预留是否超过窗口。超窗题目进入 `excluded.json`，从三个方法中共同排除，维持配对样本集合。

### 检索规则

采用无重叠的近似句子分块，目标片段上限 100 个问答模型 token；过长句子按 token 切分。对问题与所有片段编码，按相似度降序排列，同分按原文位置稳定排序。按该顺序装入片段；下一片段放不进预算时结束选择，保留完整片段。

最终预算检查包含片段间分隔符。记录片段文本、ID、长度与相似度。同一预算组内复用文档向量及相同问题的排序结果。

### 压缩规则

只传文档，显式关闭 context-level 过滤并启用 token-level 过滤。默认不强制保留额外词或数字。任务提示和问题在压缩之后拼接。

使用问答模型 tokenizer 检查实际压缩长度，根据长度比例最多调整四次，以逼近目标预算。选择满足预算的最长非空结果；未用满预算时记录实际利用率。无法产生预算内结果时记为 `budget_error`，不再用开头截断改变方法。

同一文档、同一预算的压缩结果复用给多个问题；保留词标签和每次比例调整记录。

## 查看结果

结果按实验、基线和预算分开：

```text
outputs/qasper-pilot-002/
├── experiment.json          共用配置、数据指纹与运行模式
├── summary.json             自动汇总已运行的所有组合
├── full/                    全文结果
├── rag/
│   ├── ratio_0.25/           普通 RAG，25% 预算
│   └── ratio_0.5/            普通 RAG，50% 预算
└── llmlingua2/
    ├── ratio_0.25/           压缩，25% 预算
    └── ratio_0.5/            压缩，50% 预算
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
| `costs.json` | 文档预处理、问题检索、按文档及预算压缩的一次性耗时 |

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

当前基线没有输出证据段落，适配器的空证据列表只用于满足官方格式，因此不在项目指标中报告 **Evidence F1**。原脚本命令行仍会打印占位输入得到的 Evidence F1，应忽略该项；它不是证据覆盖率。下载官方评测包时附带的测试数据没有提取或使用。

证据标注与实际输入一并保存，第一轮先人工检查关键失败样本。重点看必要事实或条件被删、检索只找到部分材料，以及全文输入中证据存在但回答错误的情况。

成本分别查看文档处理、每问题选择和问答生成。`costs.json` 的一次性记录只计一次；不要直接把每题 artifact 中附带的可复用耗时相加。模型加载单独记录。服务返回的 token 用量也与本地计数一起保存。

## 下一步

先完成小规模真实运行，确认预算利用率、输出格式和失败数量。随后逐例分析三个方法的差异，再决定是否需要顺序消融、其他预算档位或针对性的改进。相关文献和方法细节见 [文献调研](docs/文献调研/README.md)。
