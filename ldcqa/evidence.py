"""给原文段落编号，解析模型选择的证据；不读取参考证据标注。"""
import json
import re


def document_blocks(context, paragraphs=None):
    """优先采用数据转换器保留的原始段落；普通文本按空行分段。"""
    texts = paragraphs if paragraphs is not None else context.split('\n\n')
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise ValueError('paragraphs must be a list of original paragraph strings')
    if '\n\n'.join(t.strip() for t in texts if t.strip()) != context.strip():
        raise ValueError('Paragraphs do not reconstruct the recorded document context')
    return [{'id': f'P{i:04d}', 'text': text} for i, text in enumerate(texts) if text.strip()]


def render_blocks(blocks):
    """编号同样计入文档预算；三个方法使用相同的编号格式。"""
    return '\n\n'.join(f'[{block["id"]}] {block["text"]}' for block in blocks if block['text'].strip())


def parse_answer(raw, visible_blocks, source_blocks):
    """只接受模型实际看到的编号，将证据映射回未经改写的原始段落。"""
    text = raw.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    value = json.loads(text)
    if not isinstance(value, dict) or not isinstance(value.get('answer'), str) or not value['answer'].strip():
        raise ValueError('Expected JSON with nonempty answer')
    ids = value.get('evidence_ids')
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        raise ValueError('Expected evidence_ids as a list of paragraph IDs')
    ids = list(dict.fromkeys(ids))
    visible = {b['id'] for b in visible_blocks if b['text'].strip()}
    source = {b['id']: b['text'] for b in source_blocks}
    invalid = [pid for pid in ids if pid not in visible or pid not in source]
    valid = [pid for pid in ids if pid not in invalid]
    return {'answer': value['answer'].strip(), 'predicted_evidence_ids': valid,
            'predicted_evidence': [source[pid] for pid in valid],
            'invalid_evidence_ids': invalid,
            'evidence_output_version': 'paragraph-ids-v1'}
