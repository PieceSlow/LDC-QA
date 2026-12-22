"""Offline feasibility check for sentence-level LLMLingua-2 selection.

Reads the archived 1,024-token LLMLingua-2 labels, builds whole-sentence
selections for the same documents, and compares input lengths and gold
evidence coverage. No QA API calls are made.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ldcqa.backends import load_tokenizer  # noqa: E402
from ldcqa.sentence_selection_11 import (  # noqa: E402
    build_text,
    select_sentences,
    sentence_records,
)

RUN = ROOT / "outputs" / "formal-qasper-50-v4-output2048"
GROUP = RUN / "llmlingua2" / "tokens_1024"
DATA = ROOT / "data" / "qasper" / "processed" / "protocol-v1" / "qasper-dev-50-evidence.jsonl"
GOLD = ROOT / "data" / "qasper" / "raw" / "qasper-dev-v0.3.json"
OUT = ROOT / "outputs" / "sentence-1024-check_11"


def load_baseline():
    rows = [json.loads(line) for line in (GROUP / "results.jsonl").open(encoding="utf-8") if line.strip()]
    by_id = {row["id"]: row for row in rows}
    artifacts = {}
    labels_by_doc = {}
    actual_by_doc = {}
    for row in rows:
        artifact = json.loads((GROUP / row["artifact"]).read_text(encoding="utf-8"))
        artifacts[row["id"]] = artifact
        labels_by_doc.setdefault(row["document_id"], artifact["selection"]["word_labels"])
        actual_by_doc.setdefault(row["document_id"], row["document_tokens"])
    return rows, by_id, artifacts, labels_by_doc, actual_by_doc


def load_gold():
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    return {
        qa["question_id"]: qa
        for paper in gold.values()
        for qa in paper["qas"]
    }


def evidence_sets(qa):
    output = []
    for annotation in qa["answers"]:
        answer = annotation["answer"]
        if answer.get("unanswerable"):
            continue
        if answer.get("evidence"):
            output.append(answer["evidence"])
    return output


def visibility(visible_ids, source_blocks, qa):
    source = {block["text"]: block["id"] for block in source_blocks}
    mapped = [evidence for evidence in evidence_sets(qa) if all(text in source for text in evidence)]
    if not mapped:
        return None
    recalls = [
        sum(source[text] in visible_ids for text in evidence) / len(evidence)
        for evidence in mapped
    ]
    return {
        "best_recall": max(recalls),
        "all_visible": any(all(source[text] in visible_ids for text in evidence) for evidence in mapped),
    }


def summarize_visibility(rows, visible_by_question, source_blocks_by_question, gold):
    values = []
    for row in rows:
        qa = gold[row["id"]]
        result = visibility(
            visible_by_question[row["id"]],
            source_blocks_by_question[row["id"]],
            qa,
        )
        if result is not None:
            values.append(result)
    return {
        "n": len(values),
        "mean_best_recall": mean(item["best_recall"] for item in values),
        "all_visible": sum(item["all_visible"] for item in values),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, by_id, artifacts, labels_by_doc, baseline_actual = load_baseline()
    gold = load_gold()
    tokenizer = load_tokenizer(json.loads((ROOT / "configs" / "matpool-deepseek.json").read_text(encoding="utf-8"))["reader"])

    doc_ids = sorted(labels_by_doc)
    sentence_records_by_doc = {}
    selections = {"fixed_1024": {}, "matched_actual": {}}
    sentence_visible = {"fixed_1024": {}, "matched_actual": {}}
    source_blocks_by_question = {}

    for row in rows:
        source_blocks_by_question[row["id"]] = artifacts[row["id"]]["source_blocks"]

    for doc_id in doc_ids:
        document_rows = [row for row in rows if row["document_id"] == doc_id]
        artifact = artifacts[document_rows[0]["id"]]
        paragraphs = artifact["source_blocks"]
        records = sentence_records(paragraphs, labels_by_doc[doc_id])
        sentence_records_by_doc[doc_id] = records
        for mode, budget in (("fixed_1024", 1024), ("matched_actual", baseline_actual[doc_id])):
            selected = select_sentences(records, tokenizer, budget, strategy='paragraph_cover')
            selections[mode][doc_id] = selected
            sentence_visible[mode][doc_id] = {block["id"] for block in selected["visible_blocks"]}

    report = {
        "baseline": {
            "documents": len(doc_ids),
            "questions": len(rows),
            "mean_actual_document_tokens_by_document": mean(baseline_actual.values()),
            "min_actual_document_tokens": min(baseline_actual.values()),
            "max_actual_document_tokens": max(baseline_actual.values()),
        },
        "sentence_selection": {},
        "evidence_visibility": {},
    }

    for mode in ("fixed_1024", "matched_actual"):
        actual = []
        captured = []
        total = []
        selected_sentences = []
        candidate_sentences = []
        for doc_id in doc_ids:
            selection = selections[mode][doc_id]
            actual.append(tokenizer.count(selection["text"]))
            captured.append(selection["captured_kept_chars"])
            selected_sentences.append(selection["selected_sentence_count"])
            candidate_sentences.append(selection["candidate_sentences"])
            total.append(selection["total_kept_chars"])
        report["sentence_selection"][mode] = {
            "mean_actual_document_tokens": mean(actual),
            "min_actual_document_tokens": min(actual),
            "max_actual_document_tokens": max(actual),
            "mean_selected_sentences": mean(selected_sentences),
            "mean_candidate_sentences": mean(candidate_sentences),
            "mean_captured_kept_chars": mean(captured),
            "mean_total_kept_chars": mean(total),
            "mean_captured_fraction": mean(c / max(1, t) for c, t in zip(captured, total)),
        }
        for doc_id in doc_ids:
            selection = selections[mode][doc_id]
            (OUT / "contexts").mkdir(exist_ok=True)
            (OUT / "contexts" / f"{doc_id}_{mode}.json").write_text(
                json.dumps(
                    {
                        "document_id": doc_id,
                        "mode": mode,
                        "text": selection["text"],
                        "visible_blocks": selection["visible_blocks"],
                        "selected_sentence_count": selection["selected_sentence_count"],
                        "captured_kept_chars": selection["captured_kept_chars"],
                        "total_kept_chars": selection["total_kept_chars"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    source_by_doc = {
        row["document_id"]: artifacts[row["id"]]["source_blocks"]
        for row in rows
    }
    token_visible = {}
    for row in rows:
        artifact = artifacts[row["id"]]
        token_visible[row["id"]] = {block["id"] for block in artifact["selection"]["visible_blocks"]}
    # Each question gets its document's sentence-level visible IDs.
    for mode in ("fixed_1024", "matched_actual"):
        vis_by_question = {
            row["id"]: sentence_visible[mode][row["document_id"]]
            for row in rows
        }
        report["evidence_visibility"][mode] = {
            "token_level": summarize_visibility(rows, token_visible, source_blocks_by_question, gold),
            "sentence_level": summarize_visibility(rows, vis_by_question, source_blocks_by_question, gold),
        }

    # Some known critical phrases should survive if their sentence is selected.
    probes = {
        "58ee0cbf1d8e3711c617b1cd3d7aca8620e26187": "similar words",
        "33554065284110859a8ea3ca7346474ab2cab100": "14k",
        "b06512c17d99f9339ffdab12cedbc63501ff527e": "drop-in replacement",
    }
    report["probes"] = {}
    for qid, phrase in probes.items():
        row = by_id[qid]
        artifact = artifacts[qid]
        doc_id = row["document_id"]
        report["probes"][qid] = {
            "phrase": phrase,
            "document_id": doc_id,
            "baseline_text_contains": phrase.lower() in artifact["selection"]["text"].lower(),
            "sentence_fixed_contains": phrase.lower() in selections["fixed_1024"][doc_id]["text"].lower(),
            "sentence_matched_contains": phrase.lower() in selections["matched_actual"][doc_id]["text"].lower(),
        }

    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
