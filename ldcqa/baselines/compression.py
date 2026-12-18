"""查询无关压缩基线：用 LLMLingua-2 删减文档，并控制最终输入长度。"""
import time

from ..core import digest
from .base import BudgetError


class Compression:
    """按文档和预算缓存压缩结果，同一文档的不同问题可以复用。"""
    def __init__(self, tokenizer, compressor, config):
        self.tokenizer = tokenizer
        self.compressor = compressor
        self.config = config
        self.cache = {}

    def select(self, document_id, context, question, budget):
        """返回预算内的压缩文本和尝试记录；question 不参与压缩或缓存。"""
        key = digest([document_id, context, budget])
        if key in self.cache:
            return {**self.cache[key], 'cache_hit': True}
        start = time.perf_counter()
        # 先按问答模型的长度估算比例，再根据压缩后的实际长度调整。
        original = self.tokenizer.count(context)
        rate = min(1.0, budget / original)
        trace = []
        best = None
        for _ in range(self.config['max_attempts']):
            result = self.compressor.compress(context, rate)
            actual = self.tokenizer.count(result['text'])
            trace.append({'rate': rate, 'actual_tokens': actual})
            # 记录尝试中最长的预算内结果，避免后一次调整丢掉较好的结果。
            if 0 < actual <= budget and (best is None or actual > self.tokenizer.count(best['text'])):
                best = result
            if 0 < actual <= budget and actual >= budget * self.config.get('min_budget_fraction', 0.9):
                break
            # 太长就降低保留率，太短就提高；留少量余量减少反复超限。
            multiplier = (budget / max(actual, 1)) * (0.98 if actual > budget else 1.02)
            next_rate = min(1.0, max(1e-6, rate * multiplier))
            if next_rate == rate:
                break
            rate = next_rate
        # 不靠末尾截断“补救”，这样保存的结果仍然来自压缩方法本身。
        if best is None:
            raise BudgetError('Compression could not produce nonempty text within budget', trace)
        result = {**best, 'document_key': key, 'document_id': document_id,
                  'budget_tokens': budget, 'attempts': trace,
                  'preprocess_seconds': time.perf_counter() - start, 'cache_hit': False}
        self.cache[key] = result
        return result
