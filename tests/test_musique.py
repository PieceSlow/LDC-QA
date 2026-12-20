"""检查 MuSiQue 段落编号、官方别名评分和缺失预测。"""
import json
from pathlib import Path
import tempfile
import unittest

from ldcqa.datasets.musique import convert_instance
from ldcqa.evaluate_musique import evaluate_group


def _instance(qid):
    return {
        "id": qid, "question": "Where?", "answer": "United States", "answer_aliases": ["USA"],
        "answerable": True,
        "paragraphs": [
            {"idx": 7, "title": "Place", "paragraph_text": "First fact.", "is_supporting": True},
            {"idx": 2, "title": "Other", "paragraph_text": "Distractor.", "is_supporting": False},
            {"idx": 9, "title": "Person", "paragraph_text": "Second fact.", "is_supporting": True},
        ],
        "question_decomposition": [{"paragraph_support_idx": 7}, {"paragraph_support_idx": 9}],
    }


class MuSiQueTests(unittest.TestCase):
    def test_original_order_and_support_mapping(self):
        row = convert_instance(_instance("2hop__first"))
        self.assertEqual(row["paragraphs"], ["Place\nFirst fact.", "Other\nDistractor.", "Person\nSecond fact."])
        self.assertEqual(row["metadata"]["paragraph_indices"], {"P0000": 7, "P0001": 2, "P0002": 9})
        self.assertEqual(row["evidence"][0]["support_idxs"], [7, 9])
        self.assertNotIn("USA", row["context"])

    def test_official_evidence_maps_indices_and_missing_prediction_scores_zero(self):
        ids = ["2hop__first", "2hop__missing"]
        gold = {qid: _instance(qid) for qid in ids}
        with tempfile.TemporaryDirectory() as folder:
            group = Path(folder)
            (group / "sample_ids.json").write_text(json.dumps({"evaluated": ids}), encoding="utf-8")
            prediction = {"id": ids[0], "mode": "real", "status": "ok", "answer": "USA",
                          "predicted_evidence_ids": ["P0002", "P0000"], "artifact": "fixture.json"}
            (group / "results.jsonl").write_text(json.dumps(prediction) + "\n", encoding="utf-8")
            artifact = {"messages": [], "selection": {"visible_blocks": [{"id": "P0000"}, {"id": "P0002"}]}}
            (group / "fixture.json").write_text(json.dumps(artifact), encoding="utf-8")

            metrics = evaluate_group(group, gold)
            self.assertEqual(metrics["answer_em"], 0.5)
            self.assertEqual(metrics["answer_f1"], 0.5)
            self.assertEqual(metrics["support_f1"], 0.5)
            self.assertEqual(metrics["missing_predictions"], 1)
            self.assertEqual(metrics["visible_support_questions"], 1)
            self.assertEqual(metrics["all_support_visible_rate"], 1.0)
            predictions = (group / "musique_official/predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(predictions[0])["predicted_support_idxs"], [9, 7])
            self.assertEqual(json.loads(predictions[1])["predicted_support_idxs"], [])
