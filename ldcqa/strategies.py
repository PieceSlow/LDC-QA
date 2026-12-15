import math
import re
import time

from .core import digest


class BudgetError(ValueError):
    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


def split_chunks(context, tokenizer, max_tokens):
    """Sentence-oriented, nonoverlapping chunks; split oversized sentences."""
    units = [x.strip() for x in re.split(r'(?<=[.!?。！？])\s+|\n+', context) if x.strip()]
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
    if mock:
        product = sum(v * document.get(k, 0) for k, v in query.items())
        denom = math.sqrt(sum(v * v for v in query.values()) * sum(v * v for v in document.values()))
        return product / denom if denom else 0.0
    return float(query @ document)  # Both embeddings are normalized.


class RAG:
    def __init__(self, tokenizer, encoder, config, mock=False):
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.config = config
        self.mock = mock
        self.documents = {}
        self.queries = {}

    def prepare(self, document_id, context):
        key = digest([document_id, context])
        if key in self.documents:
            return key
        start = time.perf_counter()
        chunks = split_chunks(context, self.tokenizer, self.config['chunk_tokens'])
        vectors = self.encoder.documents([c['text'] for c in chunks])
        self.documents[key] = {'chunks': chunks, 'vectors': vectors, 'seconds': time.perf_counter() - start, 'document_id': document_id}
        return key

    def select(self, document_id, context, question, budget):
        key = self.prepare(document_id, context)
        document = self.documents[key]
        qkey = digest([key, question])
        query_reused = qkey in self.queries
        start = time.perf_counter()
        if not query_reused:
            vector = self.encoder.query(question)
            scored = [(similarity(vector, embedding, self.mock), chunk) for chunk, embedding in zip(document['chunks'], document['vectors'])]
            scored.sort(key=lambda x: (-x[0], x[1]['id']))
            self.queries[qkey] = {'scored': scored, 'seconds': time.perf_counter() - start}
        query = self.queries[qkey]
        packing_start = time.perf_counter()
        selected = []
        text = ''
        for score, chunk in query['scored']:
            candidate = text + ('\n\n' if text else '') + chunk['text']
            if self.tokenizer.count(candidate) > budget:
                break
            text = candidate
            selected.append({**chunk, 'score': score})
        return {'text': text, 'selected_chunks': selected, 'chunk_count': len(document['chunks']),
                'document_key': key, 'document_preprocess_seconds': document['seconds'],
                'query_seconds': query['seconds'], 'query_reused': query_reused,
                'packing_seconds': time.perf_counter() - packing_start,
                'order': 'similarity_descending', 'packing': 'stop_at_first_overflow'}


class Compression:
    def __init__(self, tokenizer, compressor, config):
        self.tokenizer = tokenizer
        self.compressor = compressor
        self.config = config
        self.cache = {}

    def select(self, document_id, context, budget):
        key = digest([document_id, context, budget])
        if key in self.cache:
            return {**self.cache[key], 'cache_hit': True}
        start = time.perf_counter()
        original = self.tokenizer.count(context)
        rate = min(1.0, budget / original)
        trace = []
        best = None
        for _ in range(self.config['max_attempts']):
            result = self.compressor.compress(context, rate)
            actual = self.tokenizer.count(result['text'])
            trace.append({'rate': rate, 'actual_tokens': actual})
            if 0 < actual <= budget and (best is None or actual > self.tokenizer.count(best['text'])):
                best = result
            if 0 < actual <= budget and actual >= budget * self.config.get('min_budget_fraction', 0.9):
                break
            multiplier = (budget / max(actual, 1)) * (0.98 if actual > budget else 1.02)
            next_rate = min(1.0, max(1e-6, rate * multiplier))
            if next_rate == rate:
                break
            rate = next_rate
        if best is None:
            raise BudgetError('Compression could not produce nonempty text within budget', trace)
        result = {**best, 'document_key': key, 'document_id': document_id,
                  'budget_tokens': budget, 'attempts': trace,
                  'preprocess_seconds': time.perf_counter() - start, 'cache_hit': False}
        self.cache[key] = result
        return result
