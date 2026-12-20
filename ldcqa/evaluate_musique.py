"""用 MuSiQue-Ans 官方脚本评估统一问答结果。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from .core import write_json
from .datasets.musique import read_instances


_OFFICIAL_DIRECTORY = Path(__file__).resolve().parent.parent / "third_party/musique"
_OFFICIAL_BRIDGE = """
import json
import runpy
import sys

from metrics.answer import AnswerMetric
from metrics.support import SupportMetric

official = runpy.run_path("evaluate_v1.0.py")
predictions, gold = [official["read_jsonl"](path) for path in sys.argv[1:]]
metrics = official["evaluate"](*sys.argv[1:])
answer_metric, support_metric = AnswerMetric(), SupportMetric()
per_question = []
for predicted, reference in zip(predictions, gold):
    answer_metric(predicted["predicted_answer"], [reference["answer"], *reference["answer_aliases"]])
    support = [p["idx"] for p in reference["paragraphs"] if p["is_supporting"]]
    support_metric(predicted["predicted_support_idxs"], support)
    exact, answer_f1 = answer_metric.get_metric(reset=True)
    _, support_f1 = support_metric.get_metric(reset=True)
    per_question.append({"id": reference["id"], "answer_em": exact,
                         "answer_f1": answer_f1, "support_f1": support_f1})
print(json.dumps({"metrics": metrics, "per_question": per_question}))
"""


def run_official(predictions, gold):
    source = json.loads((_OFFICIAL_DIRECTORY / "source.json").read_text(encoding="utf-8"))
    for file, expected in source["files_sha256"].items():
        actual = hashlib.sha256((_OFFICIAL_DIRECTORY / file).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Official MuSiQue file hash differs: {file}")
    command = [sys.executable, "-X", "utf8", "-B", "-c", _OFFICIAL_BRIDGE,
               str(predictions.resolve()), str(gold.resolve())]
    output = subprocess.check_output(command, cwd=_OFFICIAL_DIRECTORY, encoding="utf-8")
    return json.loads(output), source["commit"]


def _write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _visible_support_recall(group, row, support):
    if not row.get("artifact"):
        return None
    path = (group / row["artifact"]).resolve()
    if not path.is_relative_to(group.resolve()):
        raise ValueError("Run artifact path escapes the group directory")
    if not path.is_file():
        return None
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if "messages" not in artifact:
        return 0.0
    visible_ids = {block["id"] for block in artifact["selection"]["visible_blocks"]}
    if not set(row.get("predicted_evidence_ids", [])) <= visible_ids:
        raise ValueError(f"Prediction includes a paragraph absent from the selected input: {row['id']}")
    return len(support & visible_ids) / len(support)


def evaluate_group(group, gold):
    group = Path(group)
    ids = json.loads((group / "sample_ids.json").read_text(encoding="utf-8"))["evaluated"]
    wanted = set(ids)
    if not ids or len(wanted) != len(ids) or not wanted <= gold.keys():
        raise ValueError("Expected unique evaluated IDs with matching MuSiQue gold data")
    rows = {}
    with (group / "results.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["id"]
            if qid in rows or qid not in wanted:
                raise ValueError(f"Unexpected or duplicate prediction ID: {qid}")
            if row.get("mode") == "mock":
                raise ValueError("Mock results cannot be scored as official predictions")
            rows[qid] = row

    predictions, diagnostics = [], []
    for qid in ids:
        reference = gold[qid]
        row = rows.get(qid, {})
        answer = row.get("answer", "")
        predicted_ids = row.get("predicted_evidence_ids", [])
        indices = {f"P{i:04d}": paragraph["idx"] for i, paragraph in enumerate(reference["paragraphs"])}
        if (not isinstance(answer, str) or not isinstance(predicted_ids, list)
                or any(not isinstance(pid, str) or pid not in indices for pid in predicted_ids)):
            raise ValueError(f"Invalid answer or paragraph IDs in prediction: {qid}")
        if row.get("status") not in ("ok", "invalid_evidence"):
            answer, predicted_ids = "", []
        predictions.append({"id": qid, "predicted_answer": answer,
                            "predicted_support_idxs": list(dict.fromkeys(indices[pid] for pid in predicted_ids)),
                            "predicted_answerable": bool(answer.strip() and answer.upper() != "UNANSWERABLE")})
        supporting = {p["idx"] for p in reference["paragraphs"] if p["is_supporting"]}
        support_ids = {pid for pid, idx in indices.items() if idx in supporting}
        coverage = _visible_support_recall(group, row, support_ids)
        diagnostics.append({"id": qid, "hops": len(reference["question_decomposition"]),
                            "status": row.get("status", "missing"), "visible_support_recall": coverage})

    output = group / "musique_official"
    output.mkdir(exist_ok=True)
    predictions_file, gold_file = output / "predictions.jsonl", output / "gold_subset.jsonl"
    _write_jsonl(predictions_file, predictions)
    _write_jsonl(gold_file, [gold[qid] for qid in ids])
    scores, revision = run_official(predictions_file, gold_file)
    details = [{**d, **s} for d, s in zip(diagnostics, scores["per_question"])]
    covered = [d["visible_support_recall"] for d in details if d["visible_support_recall"] is not None]
    strata = {}
    for hops in sorted({row["hops"] for row in details}):
        subset = [row for row in details if row["hops"] == hops]
        strata[str(hops)] = {"questions": len(subset),
                             **{key: mean(row[key] for row in subset) for key in ("answer_em", "answer_f1", "support_f1")}}
    metrics = {
        **scores["metrics"],
        "evaluator_commit": revision, "evaluated_questions": len(ids), "missing_predictions": len(ids) - len(rows),
        "status_counts": dict(Counter(d["status"] for d in details)),
        "visible_support_questions": len(covered),
        "mean_visible_support_recall": mean(covered) if covered else None,
        "all_support_visible_rate": mean(value == 1 for value in covered) if covered else None,
        "by_hops": strata,
    }
    write_json(output / "per_question.json", details)
    write_json(output / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    args = parser.parse_args()
    gold = {row["id"]: row for row in read_instances(args.gold)}
    groups = {path.parent.relative_to(args.experiment).as_posix(): evaluate_group(path.parent, gold)
              for path in sorted(args.experiment.glob("**/results.jsonl"))}
    if not groups:
        raise ValueError("No baseline results found")
    write_json(args.experiment / "musique_official_summary.json", {"groups": groups})
    for group, scores in groups.items():
        print(f"{group}: Answer F1={scores['answer_f1']:.3f}, Support F1={scores['support_f1']:.3f}")


if __name__ == "__main__":
    main()
