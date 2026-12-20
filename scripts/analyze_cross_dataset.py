"""Summarize the archived Qasper and MuSiQue comparisons without model calls."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median, mean
import tarfile

from ldcqa.core import write_json


def summarize(qasper, musique):
    with (musique / "paired_questions.csv").open(encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    summary = {}
    for label, rows in (
        ("all", pairs),
        ("rag_all_support_visible", [r for r in pairs if float(r["rag_visible_support_recall"]) == 1]),
        ("rag_missed_support", [r for r in pairs if float(r["rag_visible_support_recall"]) < 1]),
    ):
        metrics = {}
        for name in ("answer_f1", "support_f1"):
            rag = mean(float(r[f"rag_{name}"]) for r in rows)
            compression = mean(float(r[f"llmlingua2_{name}"]) for r in rows)
            metrics[name] = {"rag": rag, "compression": compression, "rag_minus_compression": rag - compression}
        summary[label] = {"questions": len(rows), "by_hops": dict(Counter(r["hops"] for r in rows)), **metrics}

    prefix = "formal-qasper-50-v4-output2048/"
    with tarfile.open(qasper) as archive:
        with archive.extractfile(prefix + "full/results.jsonl") as handle:
            full = [json.loads(line) for line in handle]
        scores = {}
        for method in ("rag", "llmlingua2"):
            with archive.extractfile(prefix + f"{method}/tokens_1024/qasper_official/per_question.json") as handle:
                scores[method] = {r["id"]: r["official_answer_f1"] for r in json.load(handle)}
    manifest = json.loads(Path("data/musique/processed/protocol-v1/manifest.json").read_text(encoding="utf-8"))
    interval = manifest["sample_document_tokens"]
    overlap = [r for r in full if interval["min"] <= r["document_tokens"] <= interval["max"]]
    overlap_scores = {m: mean(table[r["id"]] for r in overlap) for m, table in scores.items()}
    return {
        "musique_by_rag_support_visibility": summary,
        "qasper_full_document_median_tokens_per_question": median(r["document_tokens"] for r in full),
        "musique_full_document_median_tokens_per_question": interval["median"],
        "qasper_within_musique_length_range": {
            "interval": [interval["min"], interval["max"]], "questions": len(overlap),
            "documents": len({r["document_id"] for r in overlap}), "answer_f1": overlap_scores,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qasper", type=Path, default=Path("data/qasper/results/formal50-v4-output2048.tar.gz"))
    parser.add_argument("--musique", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, summarize(args.qasper, args.musique))


if __name__ == "__main__":
    main()
