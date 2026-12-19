"""普通稠密 RAG：选取相关片段，并按与问题的相似度从高到低排列。"""
import math
import re
import time

from ..core import digest
from ..evidence import render_blocks


def split_chunks(context, tokenizer, max_tokens):
    """尽量按句子合并为无重叠片段；单句过长时再按 token 切开。"""
    units = [x.strip() for x in re.split(r'(?<=[.!?。！？])\s+|\n+', context) if x.strip()]
    # 先让每个小单元不超过上限，再把相邻单元合并成较完整的片段。
    pieces = []
    for unit in units:
        ids = tokenizer.encode(unit)
        if len(ids) <= max_tokens:
            pieces.append(unit)
        else:
            for start in range(0, len(ids), max_tokens):
                part = tokenizer.decode(ids[start:start + max_tokens])
                if tokenizer.count(part) > max_tokens:
                    raise ValueError('Chunk decode exceeds token cap; use a larger chunk size')
                pieces.append(part)
    chunks = []
    current = ''
    for piece in pieces:
        candidate = (current + '\n' + piece).strip()
        if current and tokenizer.count(candidate) > max_tokens:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [{'id': i, 'text': text, 'tokens': tokenizer.count(text)} for i, text in enumerate(chunks)]


def similarity(query, document, mock):
    """真实模式比较归一化向量；模拟模式比较词频，用来检查流程。"""
    if mock:
        product = sum(v * document.get(k, 0) for k, v in query.items())
        denom = math.sqrt(sum(v * v for v in query.values()) * sum(v * v for v in document.values()))
        return product / denom if denom else 0.0
    return float(query @ document)  # 向量已归一化，点积就是余弦相似度。


class RAG:
    """缓存文档向量和问题排序，按给定预算选择完整片段。"""
    def __init__(self, tokenizer, encoder, config, mock=False):
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.config = config
        self.mock = mock
        self.documents = {}
        self.queries = {}

    def prepare(self, document_id, context, paragraphs=None):
        """同一文档只分块和编码一次；内容变化会产生不同缓存键。"""
        key = digest([document_id, context, paragraphs])
        if key in self.documents:
            return key
        start = time.perf_counter()
        if paragraphs is None:
            chunks = split_chunks(context, self.tokenizer, self.config['chunk_tokens'])
        else:
            # 每个片段只属于一个原文段落，长段落仍可切成多个检索片段。
            chunks = []
            for paragraph in paragraphs:
                for chunk in split_chunks(paragraph['text'], self.tokenizer, self.config['chunk_tokens']):
                    chunks.append({**chunk, 'id': len(chunks), 'paragraph_id': paragraph['id']})
        vectors = self.encoder.documents([c['text'] for c in chunks])
        self.documents[key] = {'chunks': chunks, 'vectors': vectors, 'seconds': time.perf_counter() - start, 'document_id': document_id}
        return key

    def select(self, document_id, context, question, budget, paragraphs=None):
        """返回选中原文、片段得分和各阶段耗时，排列始终使用相似度顺序。"""
        key = self.prepare(document_id, context, paragraphs)
        document = self.documents[key]
        qkey = digest([key, question])
        query_reused = qkey in self.queries
        start = time.perf_counter()
        if not query_reused:
            vector = self.encoder.query(question)
            scored = [(similarity(vector, embedding, self.mock), chunk) for chunk, embedding in zip(document['chunks'], document['vectors'])]
            # 相似度相同时用片段位置打破平局，使排序稳定。
            scored.sort(key=lambda x: (-x[0], x[1]['id']))
            self.queries[qkey] = {'scored': scored, 'seconds': time.perf_counter() - start}
        query = self.queries[qkey]
        packing_start = time.perf_counter()
        selected = []
        visible = []
        text = ''
        for score, chunk in query['scored']:
            block = {'id': chunk.get('paragraph_id'), 'text': chunk['text']}
            piece = render_blocks([block]) if paragraphs is not None else chunk['text']
            candidate = text + ('\n\n' if text else '') + piece
            # 连分隔符一起计数；下一完整片段装不下时结束，不截断片段。
            if self.tokenizer.count(candidate) > budget:
                break
            text = candidate
            selected.append({**chunk, 'score': score})
            if paragraphs is not None:
                visible.append(block)
        return {'text': text, 'visible_blocks': visible, 'selected_chunks': selected, 'chunk_count': len(document['chunks']),
                'document_key': key, 'document_preprocess_seconds': document['seconds'],
                'query_seconds': query['seconds'], 'query_reused': query_reused,
                'packing_seconds': time.perf_counter() - packing_start,
                'order': 'similarity_descending', 'packing': 'stop_at_first_overflow'}


