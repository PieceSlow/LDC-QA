"""检查适配结果与原始官方脚本一致，以及子集和缺失预测处理。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ldcqa.evaluate_qasper import evaluate_group, official_module


def annotation(unanswerable=False, spans=None, free='', yes_no=None):
    return {'answer': {'unanswerable': unanswerable, 'extractive_spans': spans or [],
                       'free_form_answer': free, 'yes_no': yes_no, 'evidence': ['Evidence paragraph.']}}


class OfficialEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.module, self.source = official_module()

    def test_original_annotations_subset_missing_and_cli_equivalence(self):
        gold = {'paper': {'qas': [
            {'question_id': 'q1', 'answers': [annotation(yes_no=False), annotation(unanswerable=True)]},
            {'question_id': 'q2', 'answers': [annotation(spans=['SR'])]},
            {'question_id': 'q3', 'answers': [annotation(free='free answer')]},
            {'question_id': 'outside', 'answers': [annotation(yes_no=True)]},
        ]}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'sample_ids.json').write_text(json.dumps({'evaluated': ['q1', 'q2', 'q3']}), encoding='utf-8')
            rows = [{'id': 'q1', 'answer': 'UNANSWERABLE', 'status': 'ok', 'finish_reason': 'stop', 'mode': 'real'},
                    {'id': 'q2', 'answer': 'Sentence Reordering (SR)', 'status': 'ok', 'finish_reason': 'stop', 'mode': 'real'}]
            (root / 'results.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            result = evaluate_group(root, gold, self.module, self.source)
            self.assertEqual(result['missing_predictions'], 1)
            self.assertEqual(result['evaluated_question_count'], 3)
            self.assertEqual(result['answer_f1'], 0.5)
            self.assertNotIn('evidence_f1', result)
            target = root / 'qasper_official'
            exported = json.loads((target / 'gold_subset.json').read_text())
            self.assertEqual(len(exported['paper']['qas'][0]['answers']), 2)
            script = Path('third_party/qasper/qasper_evaluator.py').resolve()
            cli = json.loads(subprocess.check_output([sys.executable, str(script), '--predictions', str(target / 'predictions.jsonl'), '--gold', str(target / 'gold_subset.json')], text=True))
            self.assertEqual(cli['Answer F1'], result['answer_f1'])
            self.assertEqual(cli['Answer F1 by type'], result['answer_f1_by_type'])

    def test_original_answer_priority_and_empty_prediction(self):
        gold = {'p': {'qas': [{'question_id': 'q', 'answers': [annotation(spans=['extractive'], free='abstractive', yes_no=True)]}]}}
        refs = self.module.get_answers_and_evidence(gold, False)
        self.assertEqual(refs['q'][0]['type'], 'extractive')
        self.assertEqual(self.module.token_f1_score('', 'yes'), 0)

    def test_unknown_question_and_duplicate_predictions_are_rejected(self):
        gold = {'p': {'qas': [{'question_id': 'q', 'answers': [annotation(yes_no=True)]}]}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'sample_ids.json').write_text(json.dumps({'evaluated': ['not-in-gold']}))
            with self.assertRaisesRegex(ValueError, 'absent'):
                evaluate_group(root, gold, self.module, self.source)
            (root / 'sample_ids.json').write_text(json.dumps({'evaluated': ['q']}))
            row = {'id': 'q', 'answer': 'Yes', 'status': 'ok', 'finish_reason': 'stop'}
            (root / 'results.jsonl').write_text(json.dumps(row) + '\n' + json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                evaluate_group(root, gold, self.module, self.source)


if __name__ == '__main__':
    unittest.main()
