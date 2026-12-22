"""用已归档的 LLMLingua-2 词级标签做句子级选择。

这是“选择粒度”消融的共同打分：同一文档、同一预算下的 LLMLingua-2
词级保留标签保持不变，只把 token 级保留改成整句保留。问题不参与选择。
"""
from __future__ import annotations

import re

from .compression_evidence import _characters, parse_word_labels


def split_sentences(text):
    """用句末标点切句，保留原句文本；Qasper 段落内没有额外分段符。"""
    text = text.strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r'(?<=[.!?])\s+', text) if part.strip()]


def normalize_labels(word_labels):
    labels = parse_word_labels(word_labels)
    keep = []
    for item in labels:
        word = _characters(item['word'])
        keep.extend([item['keep']] * len(word))
    return labels, keep


def sentence_records(paragraphs, word_labels):
    """把词级 keep/drop 对齐到原文句子，并计算每句的保留字符数。"""
    labels, keep = normalize_labels(word_labels)
    source_parts = [_characters(paragraph['text']) for paragraph in paragraphs]
    source = ''.join(source_parts)
    labeled = ''.join(_characters(item['word']) for item in labels)
    if source != labeled:
        raise ValueError('LLMLingua-2 word labels do not align with source paragraphs')
    if len(keep) != len(source):
        raise ValueError('Kept-character mask length differs from normalized source')

    cursor = 0
    records = []
    global_order = 0
    for paragraph in paragraphs:
        paragraph_norm = _characters(paragraph['text'])
        paragraph_start = source.find(paragraph_norm, cursor)
        if paragraph_start < 0:
            raise ValueError(f'Paragraph {paragraph["id"]} not found in normalized source')
        cursor = paragraph_start + len(paragraph_norm)
        sentence_cursor = paragraph_start
        for sentence in split_sentences(paragraph['text']):
            normalized = _characters(sentence)
            if not normalized:
                continue
            start = source.find(normalized, sentence_cursor)
            if start < 0:
                raise ValueError(f'Sentence not found in normalized source: {sentence[:80]!r}')
            end = start + len(normalized)
            sentence_cursor = end
            kept = sum(keep[start:end])
            records.append(
                {
                    'paragraph_id': paragraph['id'],
                    'text': sentence,
                    'length': len(normalized),
                    'kept_chars': kept,
                    'density': kept / len(normalized) if normalized else 0.0,
                    'keep_ratio_chars': kept / max(1, sum(keep)),
                    'order': global_order,
                }
            )
            global_order += 1
    return records


def build_text(records):
    selected = sorted(records, key=lambda item: item['order'])
    grouped = {}
    for item in selected:
        grouped.setdefault(item['paragraph_id'], []).append(item['text'])
    blocks = [
        {'id': paragraph_id, 'text': ' '.join(sentences)}
        for paragraph_id, sentences in grouped.items()
    ]
    text = ''.join(f'[{block["id"]}] {block["text"]}' for block in blocks)
    return text, blocks


def select_sentences(records, tokenizer, budget, strategy='density'):
    """按 LLMLingua-2 保留密度排序，贪心加入整句直到 reader token 预算。

    paragraph_cover 先在每个段落选一句保留密度最高的句子，再按全局密度补足；
    它检查的是“段落覆盖”是否能改善句子级变体，而不是用金标证据做选择。
    """
    candidates = [item for item in records if item['kept_chars'] > 0]
    if strategy == 'density':
        key = lambda item: (item['density'], item['kept_chars'], -item['order'])
    elif strategy == 'kept_chars':
        key = lambda item: (item['kept_chars'], item['density'], -item['order'])
    elif strategy == 'paragraph_cover':
        key = lambda item: (item['density'], item['kept_chars'], -item['order'])
    else:
        raise ValueError(f'Unknown sentence selection strategy: {strategy}')
    selected = []
    if strategy == 'paragraph_cover':
        best_by_paragraph = {}
        for candidate in candidates:
            old = best_by_paragraph.get(candidate['paragraph_id'])
            if old is None or key(candidate) > key(old):
                best_by_paragraph[candidate['paragraph_id']] = candidate
        for candidate in sorted(best_by_paragraph.values(), key=key, reverse=True):
            trial = selected + [candidate]
            text, _ = build_text(trial)
            if tokenizer.count(text) <= budget:
                selected.append(candidate)
        candidates = [item for item in candidates if item not in selected]
    for candidate in sorted(candidates, key=key, reverse=True):
        trial = selected + [candidate]
        text, _ = build_text(trial)
        if tokenizer.count(text) <= budget:
            selected.append(candidate)
    if not selected:
        raise ValueError('No sentence fits the document budget')
    text, blocks = build_text(selected)
    return {
        'text': text,
        'visible_blocks': blocks,
        'selected_sentences': selected,
        'candidate_sentences': len(candidates),
        'selected_sentence_count': len(selected),
        'captured_kept_chars': sum(item['kept_chars'] for item in selected),
        'total_kept_chars': sum(item['kept_chars'] for item in records),
    }
