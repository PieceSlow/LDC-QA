"""核对整篇压缩、原段落溯源以及预算重试的输入。"""
import unittest

from ldcqa.backends import MockCompressor, MockTokenizer
from ldcqa.baselines.compression import Compression
from ldcqa.compression_evidence import label_compressed_text
from ldcqa.evidence import document_blocks
from ldcqa.restore_negation import restore_selection


class WholeDocumentCompressionTests(unittest.TestCase):
    def test_underfilled_result_is_accepted_without_retry(self):
        class ShortOutput:
            def __init__(self):
                self.rates = []

            def compress(self, context, rate):
                self.rates.append(rate)
                return {'text': 'one two'}

        backend = ShortOutput()
        strategy = Compression(MockTokenizer(), backend, {'max_attempts': 4})
        result = strategy.select('d', 'word ' * 100, 'unused', 20)
        self.assertEqual(backend.rates, [0.19])
        self.assertEqual(len(result['attempts']), 1)

    def test_overflow_retries_original_at_lower_rate_and_stops_on_success(self):
        class OverflowOnce:
            def __init__(self):
                self.calls = []

            def compress(self, context, rate):
                self.calls.append((context, rate))
                return {'text': 'word ' * (25 if len(self.calls) == 1 else 12)}

        backend = OverflowOnce()
        context = 'original ' * 100
        result = Compression(MockTokenizer(), backend, {'max_attempts': 4}).select('d', context, 'unused', 20)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual([c[0] for c in backend.calls], [context, context])
        self.assertLess(backend.calls[1][1], backend.calls[0][1])
        self.assertEqual([t['actual_tokens'] for t in result['attempts']], [25, 12])

    def test_full_document_that_fits_keeps_rate_one(self):
        result = Compression(MockTokenizer(), MockCompressor(), {'max_attempts': 4}).select(
            'd', 'one two three', 'unused', 3)
        self.assertEqual(result['attempts'][0]['rate'], 1)
        self.assertEqual(result['text'], 'one two three')

    def test_official_labels_map_repeated_words_without_changing_output(self):
        blocks = document_blocks('same apple.\n\nsame pear.')
        result = {'text': 'same pear.', 'word_labels':
                  'same 0\t\t|\t\tapple 0\t\t|\t\t. 0\t\t|\t\tsame 1\t\t|\t\tpear 1\t\t|\t\t. 1'}
        mapped = label_compressed_text(result, blocks, 0.5)
        self.assertEqual(mapped['visible_blocks'], [{'id': 'P0001', 'text': 'same pear.'}])
        self.assertEqual(mapped['unmarked_compressed_text'], result['text'])

    def test_whitespace_and_chunk_boundary_join_are_preserved(self):
        blocks = document_blocks('apple\n\npear')
        result = {'text': ' applepear ', 'word_labels':
                  [{'word': 'apple', 'keep': True}, {'word': 'pear', 'keep': True}]}
        mapped = label_compressed_text(result, blocks, 0.8)
        self.assertEqual(''.join(b['text'] for b in mapped['visible_blocks']), result['text'])
        self.assertEqual([b['id'] for b in mapped['visible_blocks']], ['P0000', 'P0001'])

    def test_alignment_failure_is_explicit(self):
        blocks = document_blocks('apple\n\npear')
        with self.assertRaisesRegex(ValueError, 'align'):
            label_compressed_text({'text': 'pear', 'word_labels': [{'word': 'pear', 'keep': True}]}, blocks, 0.5)
        with self.assertRaisesRegex(ValueError, 'match'):
            label_compressed_text({'text': 'invented', 'word_labels':
                                  [{'word': 'apple', 'keep': True}, {'word': 'pear', 'keep': False}]}, blocks, 0.5)

    def test_tokenizer_normalization_recovers_source_paragraph_without_changing_output(self):
        blocks = document_blocks('apple\u200e\n\npearᵻ.')
        result = {'text': ' pear.', 'word_labels': [
            {'word': 'apple', 'keep': False}, {'word': 'pear.', 'keep': True},
        ]}
        mapped = label_compressed_text(result, blocks, 0.5, lambda texts: ['apple', 'pear.'])
        self.assertEqual(mapped['visible_blocks'], [{'id': 'P0001', 'text': ' pear.'}])
        self.assertEqual(mapped['unmarked_compressed_text'], result['text'])
        self.assertEqual(mapped['evidence_alignment'], 'whole-document-tokenizer-normalized-word-labels-v1')
        with self.assertRaisesRegex(ValueError, 'align'):
            label_compressed_text(result, blocks, 0.5, lambda texts: ['apple', 'other.'])

    def test_rate_one_does_not_use_incomplete_regex_labels(self):
        blocks = document_blocks('apple,\n\npear.')
        mapped = label_compressed_text({'text': 'apple, pear.', 'word_labels': 'apple 1'}, blocks, 1)
        self.assertEqual([b['id'] for b in mapped['visible_blocks']], ['P0000', 'P0001'])

    def test_negation_restores_the_anchored_phrase_within_the_token_cap(self):
        blocks = document_blocks('Similar words.\n\nIt does not have similar words.')
        labels = [{'word': word, 'keep': keep} for word, keep in (
            ('Similar', True), ('words.', True), ('It', False), ('does', False),
            ('not', False), ('have', False), ('similar', True), ('words.', True),
        )]
        selection = label_compressed_text({'text': 'Similar words.\n\nsimilar words.', 'word_labels': labels}, blocks, 0.5)
        selection['attempts'] = [{'rate': 0.5}]
        tokenizer = MockTokenizer()
        restored = restore_selection(selection, blocks, tokenizer, budget=10, extra_tokens=3)
        self.assertEqual([b['text'] for b in restored['visible_blocks']], ['Similar words.\n\n', 'does not have similar words.'])
        self.assertEqual([edit['paragraph_id'] for edit in restored['edits']], ['P0001'])
        blocked = restore_selection(selection, blocks, tokenizer, budget=restored['tokens'] - 1, extra_tokens=3)
        self.assertEqual(blocked['text'], selection['text'])
        self.assertEqual(blocked['edits'], [])

    def test_each_retry_receives_original_whole_document(self):
        class RecordingCompressor(MockCompressor):
            def __init__(self):
                self.inputs = []

            def compress(self, context, rate):
                self.inputs.append(context)
                # 故意忽略比例并始终输出全文，让预算适配触发多次尝试。
                return super().compress(context, 1)

            def compress_blocks(self, contexts, rate):
                raise AssertionError('Baseline must not split original paragraphs')

        backend = RecordingCompressor()
        text = 'one two three\n\nfour five six'
        strategy = Compression(MockTokenizer(), backend, {'max_attempts': 3})
        from ldcqa.baselines.base import BudgetError
        with self.assertRaises(BudgetError):
            strategy.select('doc', text, 'unused', 4, paragraphs=document_blocks(text))
        self.assertEqual(backend.inputs, [text] * 3)


if __name__ == '__main__':
    unittest.main()
