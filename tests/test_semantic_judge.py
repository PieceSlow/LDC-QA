import sqlite3
import unittest
from unittest.mock import Mock

from ldcqa.semantic_judge import evaluate, judge_once, label_score, parse_grade, plan_group


def reply(score):
    import json
    return {'answer': json.dumps({'score': score, 'reason': 'Only partly answers why'}),
            'finish_reason': 'stop', 'model': 'offline-test'}


class SemanticJudgeTest(unittest.TestCase):
    def test_label_and_mixed_references(self):
        for answer, refs, expected in [
            ('UNANSWERABLE', ['No'], 0), ('Unanswerable.', ['An increase of 2.19'], 0),
            ('no.', ['YES', 'No'], 4),
            ('Yes', ['No', 'Not stated'], None), ('No, because ...', ['No'], None),
            ('unanswerable', ['Yes', 'Unanswerable', 'an explanation'], 4)]:
            with self.subTest(answer=answer, refs=refs):
                self.assertEqual(label_score({'candidate': answer, 'references': [
                    {'reference': r, 'type': 'none' if r == 'Unanswerable' else 'abstractive'}
                    for r in refs]}), expected)

    def test_highest_of_independent_references(self):
        questions = {k: ('Why?', [{'reference': 'A'}, {'reference': 'B'}]) for k in ('ok', 'missing')}
        tasks = plan_group({'ok': {'answer': 'A partly', 'status': 'ok', 'finish_reason': 'stop'}}, questions)
        judge = Mock(side_effect=[reply(1), reply(4)])
        report = evaluate(tasks, judge)
        self.assertEqual([call.args[0]['references'] for call in judge.call_args_list],
                         [[{'reference': 'A'}], [{'reference': 'B'}]])
        self.assertEqual(report['mean_score'], 0.5)
        self.assertEqual(report['questions']['ok']['best_reference_index'], 2)
        self.assertEqual(report['questions']['missing']['score'], 0)

    def test_resume(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE attempts (key TEXT, valid INTEGER, result TEXT)')
        reader = Mock()
        reader.generate.side_effect = [reply(5), reply(4)]
        with self.assertRaises(ValueError):
            judge_once(db, reader, 'test', {})
        for _ in range(2):
            self.assertEqual(parse_grade(judge_once(db, reader, 'test', {}))['score'], 4)
        self.assertEqual(reader.generate.call_count, 2)
