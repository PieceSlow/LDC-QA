"""句子级选择基线：复用同一 LLMLingua-2 语料预算下的词级保留标签。

不重新加载压缩模型；标签来自归档的 token 级结果。选择单位从 token 改为
整句，问题仍然不参与选择。
"""
import time

from ..compression_evidence import parse_word_labels
from ..core import digest
from ..sentence_selection_11 import (
    build_text,
    select_sentences,
    sentence_records,
)


class SentenceCompression:
    """按文档和预算缓存句子级选择；标签来自同预算的 LLMLingua-2 运行。"""

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.cache = {}
        self.events = []
        labels_dir = config.get('sentence_labels_from')
        if not labels_dir:
            raise ValueError('compression.sentence_labels_from is required')
        from pathlib import Path

        root = Path(labels_dir)
        self.source = {'sentence_labels_from': str(root)}
        self.labels_by_document = {}
        self.baseline_tokens = {}
        for line in (root / 'results.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            import json

            row = json.loads(line)
            artifact = json.loads((root / row['artifact']).read_text(encoding='utf-8'))
            self.labels_by_document.setdefault(row['document_id'], artifact['selection']['word_labels'])
            self.baseline_tokens.setdefault(row['document_id'], row['document_tokens'])

    def select(self, document_id, context, question, budget, paragraphs=None):
        key = digest([document_id, context, budget, paragraphs])
        if key in self.cache:
            return {**self.cache[key], 'cache_hit': True}
        trace = []
        event = {'key': key, 'document_id': document_id, 'budget_tokens': budget,
                 'status': 'interrupted', 'attempts': trace}
        started = time.perf_counter()
        try:
            result = self._select(document_id, budget, paragraphs, key, trace)
            event['status'] = 'ok'
            return result
        except BaseException as exc:
            from .base import BudgetError

            event.update(
                status='budget_error' if isinstance(exc, BudgetError) else
                ('interrupted' if not isinstance(exc, Exception) else 'error'),
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise
        finally:
            event['seconds'] = time.perf_counter() - started
            self.events.append(event)

    def _select(self, document_id, budget, paragraphs, key, trace):
        from .base import BudgetError

        if paragraphs is None:
            raise ValueError('Sentence compression requires source paragraphs')
        if document_id not in self.labels_by_document:
            raise BudgetError(f'No archived LLMLingua-2 labels for {document_id}', [])
        target = budget
        if self.config.get('sentence_length_match') == 'baseline_actual':
            target = min(target, self.baseline_tokens[document_id])
        started = time.perf_counter()
        records = sentence_records(paragraphs, self.labels_by_document[document_id])
        attempt = {
            'strategy': self.config.get('sentence_strategy', 'paragraph_cover'),
            'target_tokens': target,
            'source_budget_tokens': budget,
            'status': 'ok',
        }
        trace.append(attempt)
        try:
            selection = select_sentences(
                records,
                self.tokenizer,
                target,
                strategy=self.config.get('sentence_strategy', 'paragraph_cover'),
            )
        except Exception as exc:
            attempt.update(status='error', error_type=type(exc).__name__, error=str(exc))
            raise
        actual = self.tokenizer.count(selection['text'])
        if actual > target or actual > budget:
            raise BudgetError('Sentence selection exceeds the reader-token budget', [attempt])
        if not selection['text'].strip():
            raise BudgetError('Sentence selection is empty', [attempt])
        result = {
            'text': selection['text'],
            'visible_blocks': selection['visible_blocks'],
            'selection_unit': 'sentence',
            'sentence_strategy': self.config.get('sentence_strategy', 'paragraph_cover'),
            'sentence_length_match': self.config.get('sentence_length_match', 'none'),
            'sentence_target_tokens': target,
            'selected_sentence_count': selection['selected_sentence_count'],
            'candidate_sentence_count': selection['candidate_sentences'],
            'captured_kept_chars': selection['captured_kept_chars'],
            'total_kept_chars': selection['total_kept_chars'],
            'document_key': key,
            'document_id': document_id,
            'budget_tokens': budget,
            'attempts': trace,
            'preprocess_seconds': time.perf_counter() - started,
            'cache_hit': False,
        }
        self.cache[key] = result
        return result
