"""检查证据来自可见段落、压缩对应关系，以及官方证据评分。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ldcqa.backends import MockCompressor, MockEncoder, MockTokenizer
from ldcqa.baselines.compression import Compression
from ldcqa.baselines.lc import LC
from ldcqa.baselines.rag import RAG
from ldcqa.core import write_json
from ldcqa.evidence import document_blocks, parse_answer, render_blocks
from ldcqa.evaluate_qasper import evaluate_group, official_module
from ldcqa.run import run


class EvidenceTests(unittest.TestCase):
    def test_original_paragraph_strings_are_preserved(self):
        original = [' Title ', 'First line.\nSecond line.', 'Other text.']
        context = '\n\n'.join(x.strip() for x in original)
        blocks = document_blocks(context, original)
        parsed = parse_answer('{"answer":"yes","evidence_ids":["P0001","P0001"]}', blocks, blocks)
        self.assertEqual(parsed['predicted_evidence'], [original[1]])
        self.assertEqual(len(parsed['predicted_evidence_ids']), 1)
        with self.assertRaises(ValueError):
            document_blocks('changed document', original)

    def test_invisible_and_invented_ids_are_not_mapped(self):
        blocks = document_blocks('First paragraph.\n\nSecond paragraph.')
        parsed = parse_answer('{"answer":"yes","evidence_ids":["P0000","P0001","P9999"]}', blocks[:1], blocks)
        self.assertEqual(parsed['predicted_evidence'], ['First paragraph.'])
        self.assertEqual(parsed['invalid_evidence_ids'], ['P0001', 'P9999'])
        with self.assertRaises(ValueError):
            parse_answer('yes', blocks, blocks)
        with self.assertRaises(ValueError):
            parse_answer('{"answer":"yes","evidence_ids":"P0000"}', blocks, blocks)

    def test_three_baselines_keep_source_ids_and_count_markers_in_budget(self):
        tokenizer = MockTokenizer()
        context = 'Red fox eats berries.\n\nBlue bird lives above trees.'
        blocks = document_blocks(context)
        lc = LC(tokenizer).select('doc', context, 'question', 30, paragraphs=blocks)
        self.assertEqual(lc['text'], render_blocks(blocks))
        rag = RAG(tokenizer, MockEncoder(), {'chunk_tokens': 8}, mock=True)
        selected = rag.select('doc', context, 'fox berries', 5, paragraphs=blocks)
        self.assertEqual(selected['visible_blocks'][0]['id'], 'P0000')
        self.assertLessEqual(tokenizer.count(selected['text']), 5)
        compression = Compression(tokenizer, MockCompressor(), {'max_attempts': 4})
        output = compression.select('doc', context, 'ignored', 8, paragraphs=blocks)
        self.assertLessEqual(tokenizer.count(output['text']), 8)
        self.assertTrue(all(b['id'] in {'P0000', 'P0001'} for b in output['visible_blocks']))
        self.assertTrue(compression.select('doc', context, 'another question', 8, paragraphs=blocks)['cache_hit'])

    def test_model_json_is_parsed_before_scoring_and_invalid_ids_are_flagged(self):
        class FakeReader:
            def generate(self, prompt):
                return {'answer': '{"answer":"yes","evidence_ids":["P0000","P9999"]}', 'finish_reason': 'stop', 'usage': {}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data.jsonl'
            data.write_text(json.dumps({'id': 'q', 'document_id': 'doc', 'context': 'The result is yes.', 'question': 'Is it yes?', 'answers': ['yes']}) + '\n')
            with patch('ldcqa.run.MockReader', FakeReader):
                result = run('configs/smoke.json', data, root / 'out', mock=True, methods=['full'])
            row = json.loads((root / 'out/full/results.jsonl').read_text())
            self.assertEqual(result['status'], 'completed_with_errors')
            self.assertEqual(row['answer'], 'yes')
            self.assertEqual(row['status'], 'invalid_evidence')
            self.assertEqual(row['predicted_evidence'], ['The result is yes.'])
            self.assertIn('P9999', row['raw_response'])

    def test_compression_alignment_failure_does_not_call_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data.jsonl'
            data.write_text(json.dumps({'id': 'q', 'document_id': 'doc',
                                        'context': 'A small document.', 'question': 'What?',
                                        'answers': ['document']}) + '\n', encoding='utf-8')
            with patch('ldcqa.baselines.compression.label_compressed_text',
                       side_effect=ValueError('Compression words do not align with original document')):
                with patch('ldcqa.run.MockReader.generate') as generate:
                    result = run('configs/smoke.json', data, root / 'out', mock=True,
                                 methods=['llmlingua2'], token_budgets=[20])
            generate.assert_not_called()
            row = json.loads((root / 'out/llmlingua2/tokens_20/results.jsonl').read_text())
            self.assertEqual(result['status'], 'completed_with_errors')
            self.assertEqual(row['status'], 'error')
            self.assertEqual(row['error_stage'], 'selection')
            self.assertNotIn('generation_seconds', row)
            costs = json.loads((root / 'out/llmlingua2/tokens_20/costs.json').read_text())
            self.assertEqual(len(costs['compression_events']), 1)
            self.assertEqual(costs['compression_events'][0]['status'], 'error')
            self.assertGreater(costs['compression_failure_seconds'], 0)
            self.assertEqual(costs['compression_total_seconds'], costs['compression_failure_seconds'])
            self.assertEqual(costs['compression_success_seconds'], 0)

    def test_fixed_caps_and_short_documents_preserve_rag_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data.jsonl'
            text = 'Blue bird sleeps.\n\nRed fox eats berries.'
            data.write_text(json.dumps({'id': 'q', 'document_id': 'd', 'context': text, 'question': 'fox berries', 'answers': ['fox']}) + '\n')
            result = run('configs/smoke.json', data, root / 'out', mock=True,
                         methods=['full', 'rag', 'llmlingua2'], token_budgets=[20, 100])
            self.assertEqual(result['status'], 'completed')
            row = json.loads((root / 'out/rag/tokens_100/results.jsonl').read_text())
            artifact = json.loads((root / 'out/rag/tokens_100' / row['artifact']).read_text())
            self.assertEqual(row['token_budget'], 100)
            self.assertIsNone(row['budget_ratio'])
            self.assertEqual(artifact['selection']['visible_blocks'][0]['id'], 'P0001')
            self.assertLess(row['document_tokens'], 100)
            summary = json.loads((root / 'out/summary.json').read_text())
            self.assertEqual(summary['paired']['tokens_100']['n'], 1)
            self.assertIn('rag@tokens_20', summary['groups'])
            with self.assertRaisesRegex(ValueError, 'not both'):
                run('configs/smoke.json', data, root / 'invalid', mock=True,
                    methods=['rag'], budget_ratios=[0.5], token_budgets=[20])

    def test_official_evidence_f1_uses_model_selected_original_paragraphs(self):
        gold = {'doc': {'qas': [{'question_id': 'q', 'answers': [{'answer': {
            'unanswerable': False, 'yes_no': True, 'extractive_spans': [], 'free_form_answer': '',
            'evidence': ['Original paragraph.']}}]}]}}
        module, source = official_module()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / 'sample_ids.json', {'evaluated': ['q']})
            row = {'id': 'q', 'answer': 'yes', 'status': 'ok', 'finish_reason': 'stop', 'mode': 'real',
                   'evidence_output_version': 'paragraph-ids-v1', 'predicted_evidence': ['Original paragraph.']}
            (root / 'results.jsonl').write_text(json.dumps(row) + '\n')
            report = evaluate_group(root, gold, module, source)
            self.assertEqual(report['answer_f1'], 1)
            self.assertEqual(report['evidence_f1'], 1)
            predictions = json.loads((root / 'qasper_official/predictions.jsonl').read_text())
            self.assertEqual(predictions['predicted_evidence'], ['Original paragraph.'])


if __name__ == '__main__':
    unittest.main()
