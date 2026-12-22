"""检查第四条基线在服务器和本地之间传递的段号、预算及问题。"""
import unittest

from ldcqa.backends import MockTokenizer
from ldcqa.baselines.longllmlingua import compress, selection_key
from ldcqa.evidence import render_blocks


class QueryAwareTests(unittest.TestCase):
    def setUp(self):
        self.blocks = [{'id': 'P0003', 'text': 'a b c d ' * 12},
                       {'id': 'P0010', 'text': 'x y z ' * 12}]
        self.tokenizer = MockTokenizer()

    def test_fitting_source_preserves_exact_text(self):
        result = compress(self.blocks, 'question?', 200, self.tokenizer, None)
        self.assertEqual(result['path'], 'full')
        self.assertEqual(result['text'], render_blocks(self.blocks))

    def test_reranked_paragraphs_keep_original_ids(self):
        class Engine:
            def compress_prompt(self, texts, **kwargs):
                self.options = kwargs
                self.selected_indices = [1, 0]
                return {'compressed_prompt': 'x z\n\na d'}

        engine = Engine()
        result = compress(self.blocks, 'which?', 10, self.tokenizer, engine)
        self.assertEqual(result['text'], '[P0010] x z\n\n[P0003] a d')
        self.assertEqual(engine.options['question'], 'which?')
        self.assertNotEqual(selection_key('d', self.blocks, 'which?', 10),
                            selection_key('d', self.blocks, 'why?', 10))

    def test_missing_boundary_is_rejected(self):
        class Engine:
            def compress_prompt(self, texts, **kwargs):
                self.selected_indices = [1, 0]
                return {'compressed_prompt': 'x z a d'}

        with self.assertRaisesRegex(ValueError, 'boundaries'):
            compress(self.blocks, 'which?', 10, self.tokenizer, Engine())

    def test_byte_decoding_replacement_keeps_indexed_paragraph(self):
        class Engine:
            def compress_prompt(self, texts, **kwargs):
                self.selected_indices = [1, 0]
                return {'compressed_prompt': 'x\ufffd z\n\na d'}

        result = compress(self.blocks, 'which?', 10, self.tokenizer, Engine())
        self.assertEqual(result['decoding_replacement_count'], 1)
        self.assertEqual(result['visible_blocks'][0]['id'], 'P0010')
        self.assertIn('\ufffd', result['text'])

    def test_fine_aware_off_removes_question_prefix_and_comparison(self):
        class Engine:
            def compress_prompt(self, texts, **kwargs):
                self.options = kwargs
                self.selected_indices = [0]
                return {'compressed_prompt': 'a d'}

        engine = Engine()
        compress(self.blocks, 'which?', 10, self.tokenizer, engine, fine_aware=False)
        self.assertEqual(engine.options['condition_in_question'], 'after')
        self.assertFalse(engine.options['condition_compare'])
        self.assertEqual(engine.options['question'], 'which?')
