import unittest
from ldcqa.evidence_pr import paragraph_pr, score_group
from ldcqa.evaluate_qasper import official_module
from pathlib import Path
import json
import tempfile


class EvidencePRTests(unittest.TestCase):
    def test_paragraph_overlap_and_empty_convention(self):
        for actual,expected in zip(paragraph_pr(['a','b','x','y'],['a','b','c']),(.5,2/3,4/7)):
            self.assertAlmostEqual(actual,expected)
        self.assertEqual(paragraph_pr([],[]),(1,1,1))
        self.assertEqual(paragraph_pr([],['a']),(0,0,0))
        self.assertEqual(paragraph_pr(['a'],[]),(0,0,0))

    def test_same_reference_selected_for_precision_and_recall_and_missing_zero(self):
        official,_ = official_module()
        refs={'q':[{'answer':'yes','type':'boolean','evidence':['a','b','c']},
                   {'answer':'yes','type':'boolean','evidence':['a']}],
              'missing':[{'answer':'yes','type':'boolean','evidence':[]}]}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'sample_ids.json').write_text(json.dumps({'evaluated':['q','missing']}))
            (root/'results.jsonl').write_text(json.dumps({'id':'q','mode':'real','status':'ok',
                'answer':'yes','predicted_evidence':['a','b'], 'evidence_output_version':'paragraph-ids-v1'})+'\n')
            report,rows=score_group(root,refs,official)
        self.assertEqual(rows[0]['reference_index'],0)
        self.assertEqual(report['precision'],.5)
        self.assertEqual(report['recall'],1/3)
        self.assertEqual(report['missing_predictions'],1)
        self.assertTrue(report['official_f1_verified'])
