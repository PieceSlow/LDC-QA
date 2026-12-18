"""各基线共用的提示、数据检查、结果读写和初期评分方法。"""
import hashlib
import json
import math
import re
import string
from collections import Counter
from pathlib import Path


SYSTEM = ('Answer the question using only the provided document. Output only the answer, '
          'with no explanation, introduction, or Markdown formatting. For yes/no questions, '
          'output only yes or no. For names or lists, output only the requested items. '
          'Keep other answers concise. If the document does not provide an answer, reply exactly: UNANSWERABLE.')
PROMPT_VERSION = 'concise-answer-v2'


def response_status(response, mock=False):
    """请求返回不代表答案完整；单独标记截断、空回答和其他结束原因。"""
    if mock:
        return 'ok'
    if response.get('finish_reason') == 'length':
        return 'truncated'
    if not response.get('answer', '').strip():
        return 'empty_answer'
    if response.get('finish_reason') != 'stop':
        return 'unexpected_finish'
    return 'ok'


def messages(context, question):
    """三种方法共用同一提示，只替换经过处理的文档内容。"""
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': 'Document:\n' + context + '\n\nQuestion:\n' + question},
    ]


def digest(value):
    """为数据或配置生成稳定指纹，用于检查一致性和命名缓存。"""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def read_jsonl(path):
    """逐行读取问答样本，检查必要字段、问题 ID 和文档内容是否一致。"""
    rows = []
    seen = set()
    docs = {}
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ('id', 'document_id', 'context', 'question', 'answers'):
                if key not in row:
                    raise ValueError(f'Line {number}: missing {key}')
            if not all(isinstance(row[k], str) and row[k].strip() for k in ('id', 'document_id', 'context', 'question')):
                raise ValueError(f'Line {number}: IDs, context and question must be nonempty strings')
            if not isinstance(row['answers'], list) or not row['answers'] or not all(isinstance(a, str) and a.strip() for a in row['answers']):
                raise ValueError(f'Line {number}: answers must be a nonempty list of strings')
            if row['id'] in seen:
                raise ValueError(f'Duplicate question ID: {row["id"]}')
            seen.add(row['id'])
            # 同一文档可以有多个问题，但这些问题必须引用相同的文档内容。
            context_hash = digest(row['context'])
            if row['document_id'] in docs and docs[row['document_id']] != context_hash:
                raise ValueError(f'Conflicting contexts for document {row["document_id"]}')
            docs[row['document_id']] = context_hash
            rows.append(row)
    if not rows:
        raise ValueError('Dataset is empty')
    return rows


def write_json(path, value):
    """保存带缩进的 UTF-8 JSON，中文直接显示，便于人工查看。"""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def normalize(text):
    """英文评分前统一大小写，去掉标点、冠词和多余空白。"""
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def score(prediction, answers):
    """计算归一化完全匹配和词级 F1；多个参考答案取各项最高分。"""
    pred = normalize(prediction)
    em = max(float(pred == normalize(a)) for a in answers)
    f1 = 0.0
    for answer in answers:
        gold = normalize(answer).split()
        tokens = pred.split()
        if not gold or not tokens:
            value = float(gold == tokens)
        else:
            # 按出现次数统计共同词，避免重复词被无限重复计分。
            overlap = sum((Counter(tokens) & Counter(gold)).values())
            value = 2 * overlap / (len(tokens) + len(gold))
        f1 = max(f1, value)
    return {'em': em, 'token_f1': f1}


def validate_config(config):
    """提前拒绝非法方法、比例和长度设置，避免加载模型后才发现配置错误。"""
    methods = config.get('methods', [])
    if not methods or len(set(methods)) != len(methods) or any(m not in ('full', 'rag', 'llmlingua2') for m in methods):
        raise ValueError('Select unique methods from full, rag, llmlingua2')
    ratios = config['budget_ratios']
    if (not ratios and any(m != 'full' for m in methods)) or len(set(ratios)) != len(ratios) or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) or not 0 < x <= 1 for x in ratios):
        raise ValueError('budget_ratios must contain unique numbers in (0, 1]')
    for section, keys in [('reader', ['max_context_tokens', 'max_new_tokens']), ('rag', ['chunk_tokens']), ('compression', ['max_attempts'])]:
        for key in keys:
            value = config[section][key]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{section}.{key} must be a positive integer')
    if config['reader']['max_context_tokens'] <= config['reader']['max_new_tokens']:
        raise ValueError('Reader context must exceed output reserve')
    if config['reader'].get('temperature', 0) != 0:
        raise ValueError('Initial experiment fixes temperature=0')
    tolerance = config['compression'].get('min_budget_fraction', 0.9)
    if not 0 < tolerance <= 1:
        raise ValueError('min_budget_fraction must be in (0, 1]')
