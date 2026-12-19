import json
import io
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from ldcqa.backends import APIReader, MockCompressor, MockEncoder, MockTokenizer
from ldcqa.core import read_jsonl, response_status, score
from ldcqa.datasets.qasper import convert
from ldcqa.run import run, summarize
from ldcqa.baselines.base import BudgetError
from ldcqa.baselines.compression import Compression
from ldcqa.baselines.lc import LC
from ldcqa.baselines.rag import RAG, split_chunks
from ldcqa.local_env import load_local_env


class ExperimentTests(unittest.TestCase):
    def test_local_env_loads_only_connection_fields_and_preserves_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '.env'
            path.write_text('# comment\nLDCQA_API_KEY="file-test-key"\nLDCQA_BASE_URL=https://example.test/v1\nOTHER_SETTING=ignored\n', encoding='utf-8')
            with patch.dict('os.environ', {}, clear=True):
                load_local_env(path)
                import os
                self.assertEqual(os.environ['LDCQA_API_KEY'], 'file-test-key')
                self.assertNotIn('OTHER_SETTING', os.environ)
                os.environ['LDCQA_API_KEY'] = 'terminal-test-key'
                load_local_env(path)
                self.assertEqual(os.environ['LDCQA_API_KEY'], 'terminal-test-key')

    def setUp(self):
        self.tokenizer = MockTokenizer()

    def test_rag_keeps_similarity_order_and_counts_separators(self):
        rag = RAG(self.tokenizer, MockEncoder(), {'chunk_tokens': 4}, mock=True)
        text = 'Birds fly above trees. Red fox sleeps quietly. Red fox eats berries.'
        result = rag.select('doc', text, 'fox eats berries', 8)
        self.assertEqual([c['id'] for c in result['selected_chunks']], [2, 1])
        self.assertLessEqual(self.tokenizer.count(result['text']), 8)
        again = rag.select('doc', text, 'fox eats berries', 4)
        self.assertTrue(again['query_reused'])
        self.assertEqual(len(rag.documents), 1)
        self.assertEqual(len(rag.queries), 1)

    def test_chunk_cap_for_oversized_sentence(self):
        context = ' '.join(f'word{i}' for i in range(31))
        chunks = split_chunks(context, self.tokenizer, 7)
        self.assertTrue(all(c['tokens'] <= 7 for c in chunks))
        self.assertEqual(' '.join(c['text'] for c in chunks), context)

    def test_compression_uses_document_cache_without_question(self):
        class CountingCompressor(MockCompressor):
            calls = 0
            def compress(self, context, rate):
                self.calls += 1
                return super().compress(context, rate)
        backend = CountingCompressor()
        strategy = Compression(self.tokenizer, backend, {'max_attempts': 4, 'budget_safety_factor': 0.95})
        context = ' '.join('word' + str(i) for i in range(100))
        first = strategy.select('doc', context, 'First question?', 25)
        second = strategy.select('doc', context, 'A different question?', 25)
        self.assertFalse(first['cache_hit'])
        self.assertTrue(second['cache_hit'])
        self.assertEqual(backend.calls, 1)
        self.assertEqual(self.tokenizer.count(first['text']), 23)

    def test_compression_fails_explicitly_instead_of_truncating(self):
        class NoCompression:
            def compress(self, context, rate):
                return {'text': context}
        strategy = Compression(self.tokenizer, NoCompression(), {'max_attempts': 3})
        with self.assertRaises(BudgetError) as raised:
            strategy.select('doc', 'one two three four five', 'question', 2)
        self.assertEqual(len(raised.exception.trace), 3)

    def test_lc_interface_preserves_full_document_and_rejects_truncation(self):
        baseline = LC(self.tokenizer)
        context = 'one two three four'
        self.assertEqual(baseline.select('doc', context, 'question', 4)['text'], context)
        with self.assertRaises(BudgetError):
            baseline.select('doc', context, 'question', 3)

    def test_loader_rejects_document_content_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.jsonl'
            rows = [{'id': str(i), 'document_id': 'same', 'context': text, 'question': 'q', 'answers': ['a']} for i, text in enumerate(['a', 'b'])]
            path.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Conflicting contexts'):
                read_jsonl(path)

    def test_qasper_reference_answers_do_not_enter_context(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'qasper.json'
            source.write_text(json.dumps({'paper': {'title': 'Title', 'abstract': 'Abstract', 'full_text': [{'section_name': 'Methods', 'paragraphs': ['Real paragraph.']}], 'qas': [{'question_id': 'q1', 'question': 'What?', 'answers': [{'answer': {'free_form_answer': 'SECRET_REFERENCE', 'evidence': ['Real paragraph.']}}]}, {'question_id': 'q2', 'question': 'Unknown?', 'answers': [{'answer': {'unanswerable': True}}]}]}}), encoding='utf-8')
            output = root / 'prepared.jsonl'
            manifest = convert(source, output, 'dev', 1, 42)
            rows = read_jsonl(output)
            self.assertEqual(len(rows), 1)
            self.assertNotIn('SECRET_REFERENCE', rows[0]['context'])
            self.assertEqual(rows[0]['answers'], ['SECRET_REFERENCE'])
            self.assertEqual(manifest['skipped']['unanswerable_excluded'], 1)

    def test_metrics_and_paired_complete_cases(self):
        self.assertEqual(score('The red fox!', ['red fox'])['em'], 1)
        self.assertEqual(score('red', ['red fox'])['token_f1'], 2 / 3)
        rows = []
        for qid in ('a', 'b'):
            for method in ('full', 'rag', 'llmlingua2'):
                rows.append({'id': qid, 'method': method, 'budget_ratio': None if method == 'full' else 0.5,
                             'status': 'error' if (qid, method) == ('b', 'rag') else 'ok',
                             'document_tokens': 10, 'budget_tokens': 10, 'generation_seconds': 0,
                             'answer': 'answer', 'finish_reason': 'stop',
                             'scores': {'em': 1, 'token_f1': 1}})
        summary = summarize(rows, [0.5], False)
        self.assertEqual(summary['paired']['0.5']['ids'], ['a'])

    def test_truncated_empty_and_unexpected_responses_are_not_successes(self):
        self.assertEqual(response_status({'answer': '', 'finish_reason': 'length'}), 'truncated')
        self.assertEqual(response_status({'answer': 'partial', 'finish_reason': 'length'}), 'truncated')
        self.assertEqual(response_status({'answer': ' ', 'finish_reason': 'stop'}), 'empty_answer')
        self.assertEqual(response_status({'answer': 'blocked', 'finish_reason': 'content_filter'}), 'unexpected_finish')
        self.assertEqual(response_status({'answer': 'UNANSWERABLE', 'finish_reason': 'stop'}), 'ok')
        rows = [{'id': 'a', 'method': m, 'budget_ratio': None if m == 'full' else 0.5,
                 'status': 'ok', 'answer': 'partial', 'finish_reason': 'length'} for m in ('full', 'rag', 'llmlingua2')]
        summary = summarize(rows, [0.5], False)
        self.assertEqual(summary['paired']['0.5']['n'], 0)
        self.assertEqual(summary['groups']['full']['statuses'], {'truncated': 1})
        self.assertEqual(rows[0]['status'], 'ok')

    def test_reader_sends_shared_prompt_and_preserves_provider_usage(self):
        reader = APIReader({'model': 'test-reader', 'max_new_tokens': 32, 'send_seed': True}, 42)
        prompt = [{'role': 'user', 'content': 'Document and question'}]
        response = {'choices': [{'message': {'content': 'answer'}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 17, 'completion_tokens': 2}, 'model': 'test-reader'}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as urlopen:
            result = reader.generate(prompt)
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload['messages'], prompt)
        self.assertEqual(payload['seed'], 42)
        self.assertEqual(payload['temperature'], 0)
        self.assertEqual(result['usage']['prompt_tokens'], 17)
        self.assertEqual(result['answer'], 'answer')

    def test_matpool_request_accepts_full_endpoint_without_extra_seed(self):
        config = json.loads(Path('configs/matpool-deepseek.json').read_text(encoding='utf-8'))
        reader_config = {**config['reader'], 'base_url': 'https://token.matpool.com/v1/chat/completions'}
        response = {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 12, 'completion_tokens': 1}}
        with patch.dict('os.environ', {'LDCQA_API_KEY': 'test-key', 'LDCQA_BASE_URL': reader_config['base_url']}):
            with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as urlopen:
                result = APIReader(reader_config, 42).generate([{'role': 'user', 'content': 'test'}])
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, reader_config['base_url'])
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')
        self.assertEqual(payload['model'], 'DeepSeek-V4.1-Flash')
        self.assertNotIn('seed', payload)
        self.assertEqual(result['usage']['prompt_tokens'], 12)
        with patch.dict('os.environ', {'LDCQA_API_KEY': ''}):
            with self.assertRaisesRegex(ValueError, 'LDCQA_API_KEY'):
                APIReader(reader_config, 42).generate([])

    def test_mock_pipeline_excludes_full_overflow_for_all_methods(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = json.loads(Path('configs/pilot.json').read_text(encoding='utf-8'))
            config['rag']['chunk_tokens'] = 8
            config['reader'].update(max_context_tokens=200, max_new_tokens=16)
            (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            normal = {'id': 'normal', 'document_id': 'd', 'context': 'A fox eats berries. ' * 12, 'question': 'What eats berries?', 'answers': ['fox']}
            huge = {**normal, 'id': 'huge', 'document_id': 'large', 'context': 'word ' * 500}
            (root / 'data.jsonl').write_text('\n'.join(json.dumps(s) for s in [normal, huge]), encoding='utf-8')
            result = run(root / 'config.json', root / 'data.jsonl', root / 'out', mock=True, budget_ratios=[0.25, 0.5])
            self.assertEqual(result['status'], 'completed')
            rows = [json.loads(line) for path in (root / 'out').glob('*/**/results.jsonl') for line in path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(r['id'] == 'normal' and 'scores' not in r for r in rows))
            self.assertEqual(json.loads((root / 'out/full/excluded.json').read_text())[0]['id'], 'huge')
            with self.assertRaisesRegex(ValueError, 'not empty'):
                run(root / 'config.json', root / 'data.jsonl', root / 'out', mock=True, budget_ratios=[0.25, 0.5])

    def test_separate_baselines_append_and_merge_without_loading_unused_models(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'experiment'
            config = 'configs/smoke.json'
            data = 'data/examples/demo.jsonl'
            with patch('ldcqa.run.MockEncoder', side_effect=AssertionError('Unused encoder loaded')), patch('ldcqa.run.MockCompressor', side_effect=AssertionError('Unused compressor loaded')):
                run(config, data, out, mock=True, methods=['full'])
            self.assertTrue((out / 'full/results.jsonl').exists())
            run(config, data, out, mock=True, methods=['rag'], budget_ratios=[0.25])
            self.assertFalse((out / 'llmlingua2').exists())
            run(config, data, out, mock=True, methods=['llmlingua2'], budget_ratios=[0.25])
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['paired']['0.25']['n'], 2)
            run(config, data, out, mock=True, methods=['rag'], budget_ratios=[0.5])
            self.assertTrue((out / 'rag/ratio_0.5/results.jsonl').exists())
            with self.assertRaisesRegex(ValueError, 'not empty'):
                run(config, data, out, mock=True, methods=['full'])
            with self.assertRaisesRegex(ValueError, 'differs'):
                run(config, data, out, mock=False, methods=['full'])
            with self.assertRaisesRegex(ValueError, 'budget_ratios'):
                run(config, data, Path(folder) / 'invalid', mock=True, methods=['rag'])
            for invalid in ([0], [1.1], [float('nan')], [0.5, 0.5]):
                with self.assertRaises(ValueError):
                    run(config, data, Path(folder) / 'invalid', mock=True, methods=['rag'], budget_ratios=invalid)


if __name__ == '__main__':
    unittest.main()
