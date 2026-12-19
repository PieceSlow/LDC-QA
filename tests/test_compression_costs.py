"""实际失败的计算不能从成本中扣除，复用结果不能重复计入压缩成本。"""
from itertools import count
import unittest
from unittest.mock import patch

from ldcqa.backends import MockTokenizer
from ldcqa.baselines.base import BudgetError
from ldcqa.baselines.compression import Compression


class CompressionCostTests(unittest.TestCase):
    def test_failed_then_successful_processing_are_two_positive_events(self):
        class Backend:
            fail = True

            def compress(self, context, rate):
                return {'text': context if self.fail else 'one'}

        backend = Backend()
        strategy = Compression(MockTokenizer(), backend, {'max_attempts': 2})
        with patch('ldcqa.baselines.compression.time.perf_counter', side_effect=count()):
            with self.assertRaises(BudgetError):
                strategy.select('doc', 'one two three four', 'q', 2)
            backend.fail = False
            result = strategy.select('doc', 'one two three four', 'q', 2)
            again = strategy.select('doc', 'one two three four', 'another q', 2)
        self.assertEqual([e['status'] for e in strategy.events], ['budget_error', 'ok'])
        self.assertEqual([len(e['attempts']) for e in strategy.events], [2, 1])
        self.assertTrue(all(e['seconds'] > 0 for e in strategy.events))
        self.assertGreater(sum(e['seconds'] for e in strategy.events), strategy.events[1]['seconds'])
        self.assertFalse(result['cache_hit'])
        self.assertTrue(again['cache_hit'])
        self.assertEqual(len(strategy.events), 2)

    def test_alignment_exception_keeps_attempt_time(self):
        class Backend:
            def compress(self, context, rate):
                return {'text': context}

        strategy = Compression(MockTokenizer(), Backend(), {'max_attempts': 2})
        with patch('ldcqa.baselines.compression.label_compressed_text', side_effect=ValueError('alignment error')):
            with self.assertRaises(ValueError):
                strategy.select('doc', 'one', 'q', 10, paragraphs=[{'id': 'P0000', 'text': 'one'}])
        event = strategy.events[0]
        self.assertEqual(event['status'], 'error')
        self.assertEqual(event['attempts'][0]['error'], 'alignment error')
        self.assertGreater(event['seconds'], 0)
        self.assertGreater(event['attempts'][0]['seconds'], 0)

    def test_low_rate_guard_precedes_compression_and_budget_still_applies(self):
        class Backend:
            def __init__(self):
                self.rates = []

            def compress(self, context, rate):
                self.rates.append(rate)
                return {'text': 'one'}

        backend = Backend()
        result = Compression(MockTokenizer(), backend, {'max_attempts': 4}).select('doc', 'word ' * 1000, 'q', 1)
        self.assertEqual(backend.rates, [0.02])
        self.assertTrue(result['low_rate_guard_applied'])
        self.assertEqual(MockTokenizer().count(result['text']), 1)

    def test_low_rate_floor_does_not_disable_budget_failure(self):
        class Backend:
            def compress(self, context, rate):
                return {'text': context}

        strategy = Compression(MockTokenizer(), Backend(), {'max_attempts': 4})
        with self.assertRaises(BudgetError):
            strategy.select('doc', 'word ' * 1000, 'q', 1)
        self.assertEqual(strategy.events[0]['status'], 'budget_error')


if __name__ == '__main__':
    unittest.main()
