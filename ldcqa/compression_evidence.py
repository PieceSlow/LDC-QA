"""给整篇压缩结果恢复原段落编号，不改变压缩器的输入或正文输出。"""
import unicodedata


def _characters(text):
    # SentencePiece 会规范化字符和空白；只在核对位置时使用该形式。
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if not c.isspace())


def parse_word_labels(labels):
    if isinstance(labels, str):
        parsed = []
        for entry in labels.split('\t\t|\t\t'):
            word, label = entry.rsplit(' ', 1)
            if label not in ('0', '1'):
                raise ValueError('Invalid official compression word label')
            parsed.append({'word': word, 'keep': label == '1'})
        return parsed
    if not isinstance(labels, list):
        raise ValueError('Compression evidence requires original word labels')
    return labels


def label_compressed_text(result, paragraphs, rate, source_normalizer=None):
    """依照官方保留词标签溯源；无法完整核对时明确报错，不猜测出处。"""
    source_parts = [_characters(paragraph['text']) for paragraph in paragraphs]
    source = ''.join(source_parts)
    alignment = 'whole-document-word-labels-v1'

    labels = None
    if rate < 1:
        labels = [(_characters(item['word']), item['keep']) for item in parse_word_labels(result.get('word_labels'))]
        labeled_source = ''.join(word for word, _ in labels)
        if source != labeled_source and source_normalizer is not None:
            # XLM-R 会规范化格式字符并跳过未知字符。只有完整词标签与各段重编码一致才采用。
            normalized = source_normalizer([paragraph['text'] for paragraph in paragraphs])
            if len(normalized) != len(paragraphs):
                raise ValueError('Tokenizer did not return one normalized string per source paragraph')
            source_parts = [_characters(text) for text in normalized]
            source = ''.join(source_parts)
            alignment = 'whole-document-tokenizer-normalized-word-labels-v1'
        if source != labeled_source:
            raise ValueError('Compression words do not align with original document')
    owners = [paragraph['id'] for paragraph, part in zip(paragraphs, source_parts) for _ in part]

    if labels is None:
        # 官方 rate=1 的词标签采用另一套正则，可能不包含全部标点。
        kept = source
        kept_owners = owners
    else:
        position = 0
        kept_parts, kept_owners = [], []
        for word, keep in labels:
            if keep:
                kept_parts.append(word)
                kept_owners.extend(owners[position:position + len(word)])
            position += len(word)
        kept = ''.join(kept_parts)

    text = result['text']
    if _characters(text) != kept:
        raise ValueError('Retained words do not match official compressed output')
    if ''.join(_characters(char) for char in text) != kept:
        raise ValueError('Unicode normalization prevents exact character provenance')

    # 直接切分官方输出字符串，只插入编号；保留其全部字符，包括空白。
    blocks, position, start, current = [], 0, 0, None
    for index, char in enumerate(text):
        normalized = _characters(char)
        if not normalized:
            continue
        char_owners = kept_owners[position:position + len(normalized)]
        if len(set(char_owners)) != 1:
            raise ValueError('A compressed character spans multiple source paragraphs')
        owner = char_owners[0]
        if current is not None and owner != current:
            blocks.append({'id': current, 'text': text[start:index]})
            start = index
        current = owner
        position += len(normalized)
    if current is not None:
        blocks.append({'id': current, 'text': text[start:]})
    if ''.join(b['text'] for b in blocks) != text:
        raise ValueError('Paragraph mapping changed official compressed text')
    return {**result, 'unmarked_compressed_text': text,
            'text': ''.join(f'[{b["id"]}] {b["text"]}' for b in blocks),
            'visible_blocks': blocks,
            'evidence_alignment': alignment}
