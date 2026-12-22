"""LongLLMLingua 负责筛段和删词。段号在压缩结束后按作者返回的筛段顺序加回。"""
from pathlib import Path
import json

from ..core import digest
from ..evidence import render_blocks
from .base import BudgetError


def load_engine(model_path, device):
    from llmlingua import PromptCompressor

    class TracedCompressor(PromptCompressor):
        coarse_aware = True

        def get_rank_results(self, context, question, rank_method,
                             condition_in_question, context_tokens_length):
            if not self.coarse_aware:
                question, rank_method, condition_in_question = '', 'llmlingua', 'none'
            return super().get_rank_results(context, question, rank_method,
                                            condition_in_question, context_tokens_length)

        def control_context_budget(self, *args, **kwargs):
            result = super().control_context_budget(*args, **kwargs)
            self.selected_indices = list(result[2])
            return result

    return TracedCompressor(model_name=str(model_path), device_map=device,
                            model_config={'trust_remote_code': False, 'local_files_only': True})


def compress(blocks, question, budget, tokenizer, engine, fine_aware=True,
             target_token=None, max_attempts=4):
    full = render_blocks(blocks)
    if tokenizer.count(full) <= budget:
        return {'text': full, 'visible_blocks': blocks, 'path': 'full', 'attempts': []}

    # 段间双换行交给官方 keep_split 保护，段内换行统一为空格。
    texts = [' '.join(b['text'].split()) for b in blocks]
    target = max(1, int(budget * 0.95)) if target_token is None else target_token
    attempts = []
    for _ in range(max_attempts):
        engine.selected_indices = [0]  # 只有一段时，作者实现跳过段落筛选。
        result = engine.compress_prompt(
            texts, question=question, target_token=target, rank_method='longllmlingua',
            condition_in_question='after_condition' if fine_aware else 'after',
            condition_compare=fine_aware,
            reorder_context='sort', dynamic_context_compression_ratio=0.3,
            keep_split=True, concate_question=False)
        parts = result['compressed_prompt'].split('\n\n')
        indices = engine.selected_indices
        if len(parts) != len(indices) or len(set(indices)) != len(indices):
            raise ValueError('Compressed paragraph boundaries disagree with selected indices')
        visible = []
        decoding_replacement_count = 0
        for part, idx in zip(parts, indices):
            # 段号来自筛段索引；再检查非空白字符按原顺序出现，防止错位。
            source = iter(''.join(texts[idx].split()))
            # Llama 的字节 token 删除后可能形成不完整 UTF-8，官方解码会输出替换符。
            # 段落归属仍由索引和边界确定，其余字符必须按原文顺序出现。
            decoding_replacement_count += part.count('\ufffd')
            if not all(c in source for c in ''.join(part.replace('\ufffd', '').split())):
                raise ValueError(f'Compressed text does not map to {blocks[idx]["id"]}')
            if part.strip():
                visible.append({'id': blocks[idx]['id'], 'text': part.strip()})
        text = render_blocks(visible)
        count = tokenizer.count(text)
        attempts.append({'target': target, 'document_tokens': count})
        if 0 < count <= budget:
            return {'text': text, 'visible_blocks': visible, 'path': 'compressed',
                    'selected_indices': indices, 'attempts': attempts,
                    'decoding_replacement_count': decoding_replacement_count}
        if not count or target == 1:
            break
        target = max(1, min(target - 1, int(target * budget / count * 0.95)))
    raise BudgetError('No nonempty compressed context within budget', attempts)


def selection_key(document_id, blocks, question, budget):
    return digest([document_id, blocks, question, budget])


class PreparedContexts:
    """本地回答时按文档、原段落、问题和预算核对服务器输出。"""
    def __init__(self, path):
        bundle = json.loads(Path(path).read_text(encoding='utf-8'))
        if bundle['method'] != 'longllmlingua' or bundle['version'] != 1:
            raise ValueError('Unexpected context bundle')
        self.metadata = bundle['metadata']
        self.rows = {}
        for row in bundle['rows']:
            if row['key'] in self.rows:
                raise ValueError('Duplicate prepared context')
            self.rows[row['key']] = row

    def select(self, document_id, context, question, budget, paragraphs):
        row = self.rows[selection_key(document_id, paragraphs, question, budget)]
        if 'error' in row:
            raise BudgetError(row['error'], row.get('attempts', []))
        result = row['selection']
        ids = {b['id'] for b in paragraphs}
        if (any(b['id'] not in ids for b in result['visible_blocks'])
                or render_blocks(result['visible_blocks']) != result['text']):
            raise ValueError('Invalid evidence or prepared text')
        return result
