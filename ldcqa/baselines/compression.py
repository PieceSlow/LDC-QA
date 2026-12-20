"""查询无关压缩基线：用 LLMLingua-2 删减文档，并控制最终输入长度。"""
import time

from ..core import digest
from .base import BudgetError
from ..compression_evidence import label_compressed_text
from ..evidence import render_blocks


class Compression:
    """按文档和预算缓存压缩结果，同一文档的不同问题可以复用。"""
    def __init__(self, tokenizer, compressor, config):
        self.tokenizer = tokenizer
        self.compressor = compressor
        self.config = config
        self.cache = {}
        self.events = []

    def select(self, document_id, context, question, budget, paragraphs=None):
        """返回预算内的压缩文本和尝试记录；question 不参与压缩或缓存。"""
        key = digest([document_id, context, budget, paragraphs])
        if key in self.cache:
            return {**self.cache[key], 'cache_hit': True}
        trace = []
        event = {'key': key, 'document_id': document_id, 'budget_tokens': budget,
                 'status': 'interrupted', 'attempts': trace}
        started = time.perf_counter()
        try:
            result = self._select(document_id, context, budget, paragraphs, key, trace)
            event['status'] = 'ok'
            return result
        except BaseException as exc:
            event.update(status='budget_error' if isinstance(exc, BudgetError) else
                         ('interrupted' if not isinstance(exc, Exception) else 'error'),
                         error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            # 记录实际发生的处理；失败也计费，直接复用已有结果不新增压缩事件。
            event['seconds'] = time.perf_counter() - started
            self.events.append(event)

    def _select(self, document_id, context, budget, paragraphs, key, trace):
        """执行一次文档预算处理，内部所有重试计入同一事件。"""
        start = time.perf_counter()
        # 预算是上限，不要求用满；先留5%余量，只在超限时重新压缩。
        original = self.tokenizer.count(context)
        safety_factor = self.config.get('budget_safety_factor', 0.95)
        # 先扣除固定编号与分隔符开销，再估计正文保留率，减少必然超预算的重算。
        overhead = 0
        if paragraphs is not None:
            overhead = sum(self.tokenizer.count(f'[{p["id"]}] ') for p in paragraphs) + self.tokenizer.count('\n\n') * max(0, len(paragraphs) - 1)
        full_text = render_blocks(paragraphs) if paragraphs is not None else context
        rate = (1.0 if self.tokenizer.count(full_text) <= budget else
                min(1.0, max(1e-6, safety_factor * max(1, budget - overhead) / max(1, original))))
        estimated_rate = rate
        # 官方按整数百分位筛词；<=1%时阈值可能为最大值并删掉全部词。
        # 2%对应下一个整数百分位；只保护这个极低比例区间，仍严格检查输出预算。
        rate = max(0.02, rate)
        best = None
        for _ in range(self.config['max_attempts']):
            attempt_start = time.perf_counter()
            print(f'Compression {document_id}: attempt {len(trace) + 1}, '
                  f'keep_rate={rate:.4f}, cap={budget}', flush=True)
            # 每次重试都压缩同一份原文，官方库负责内部切块；不按原段落重分输入。
            attempt = {'rate': rate, 'status': 'interrupted'}
            trace.append(attempt)
            try:
                result = self.compressor.compress(context, rate)
                attempt['profile'] = result.get('profile')
                if paragraphs is not None:
                    result = label_compressed_text(
                        result, paragraphs, rate, getattr(self.compressor, 'normalize_source_paragraphs', None))
                actual = self.tokenizer.count(result['text'])
                attempt.update(actual_tokens=actual, status='ok')
            except BaseException as exc:
                attempt.update(status='error', error_type=type(exc).__name__, error=str(exc))
                raise
            finally:
                attempt['seconds'] = time.perf_counter() - attempt_start
            print(f'Compression {document_id}: produced {actual} tokens in '
                  f'{trace[-1]["seconds"]:.2f}s', flush=True)
            # 第一个合规结果直接接受，不为填满预算而再次运行模型。
            if 0 < actual <= budget:
                best = result
                break
            if actual == 0:
                break
            # 只有超预算才降低比例；每次仍从整篇原文开始。
            multiplier = min(0.99, safety_factor * max(1, budget - overhead) / max(actual - overhead, 1))
            next_rate = min(1.0, max(0.02, rate * multiplier))
            if next_rate == rate:
                break
            rate = next_rate
        # 不靠末尾截断“补救”，这样保存的结果仍然来自压缩方法本身。
        if best is None:
            raise BudgetError('Compression could not produce nonempty text within budget', trace)
        result = {**best, 'document_key': key, 'document_id': document_id,
                  'budget_safety_factor': safety_factor,
                  'estimated_initial_rate': estimated_rate, 'minimum_keep_rate': 0.02,
                  'low_rate_guard_applied': estimated_rate < 0.02,
                  'budget_tokens': budget, 'attempts': trace,
                  'preprocess_seconds': time.perf_counter() - start, 'cache_hit': False}
        self.cache[key] = result
        return result
