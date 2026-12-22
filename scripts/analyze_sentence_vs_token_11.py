"""Compare sentence-level and token-level LLMLingua-2 at Qasper 1,024."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_rag_compression_1024_11 import get_font, grouped_bar_chart

ARCHIVE = ROOT / "outputs" / "formal-qasper-50-v4-output2048"
SENTENCE = ROOT / "outputs" / "qasper-sentence-1024_11"
FIGDIR = ROOT / "docs" / "实验记录" / "figures" / "sentence-vs-token-1024_11"


def load_per_question(root, group):
    path = root / group / "qasper_official" / "per_question.json"
    return {row["id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


def load_rows(root, group):
    path = root / group / "results.jsonl"
    return {
        row["id"]: row
        for row in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    }


def bootstrap_ci(values, doc_of, ids, revisions=2000, seed=42):
    diffs = np.array([values[q] for q in ids])
    doc_ids = sorted({doc_of[q] for q in ids})
    doc_sum = {doc: sum(values[q] for q in ids if doc_of[q] == doc) for doc in doc_ids}
    doc_n = {doc: sum(1 for q in ids if doc_of[q] == doc) for doc in doc_ids}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(doc_ids), size=(revisions, len(doc_ids)))
    boot = np.array([
        sum(doc_sum[doc_ids[i]] for i in draw) / sum(doc_n[doc_ids[i]] for i in draw)
        for draw in draws
    ])
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
    }


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    token = load_per_question(ARCHIVE, "llmlingua2/tokens_1024")
    sentence = load_per_question(SENTENCE, "llmlingua2_sentence/tokens_1024")
    rag = load_per_question(ARCHIVE, "rag/tokens_1024")
    full = load_per_question(ARCHIVE, "full")
    token_rows = load_rows(ARCHIVE, "llmlingua2/tokens_1024")
    sentence_rows = load_rows(SENTENCE, "llmlingua2_sentence/tokens_1024")
    ids = sorted(token)
    doc_of = {q: token_rows[q]["document_id"] for q in ids}
    outcomes = {
        "token": [token[q]["official_answer_f1"] for q in ids],
        "sentence": [sentence[q]["official_answer_f1"] for q in ids],
    }
    sentence_minus_token = {q: sentence[q]["official_answer_f1"] - token[q]["official_answer_f1"] for q in ids}
    sentence_minus_rag = {q: sentence[q]["official_answer_f1"] - rag[q]["official_answer_f1"] for q in ids}
    sentence_minus_full = {q: sentence[q]["official_answer_f1"] - full[q]["official_answer_f1"] for q in ids}

    def summary(table):
        return {
            "n": len(ids),
            "answer_f1": mean(table[q]["official_answer_f1"] for q in ids),
            "evidence_f1": mean(table[q]["official_evidence_f1"] for q in ids),
        }

    def subset(keys):
        return {
            "n": len(keys),
            "token_answer_f1": mean(token[q]["official_answer_f1"] for q in keys),
            "sentence_answer_f1": mean(sentence[q]["official_answer_f1"] for q in keys),
            "sentence_wins": sum(sentence_minus_token[q] > 1e-9 for q in keys),
            "ties": sum(abs(sentence_minus_token[q]) <= 1e-9 for q in keys),
            "token_wins": sum(sentence_minus_token[q] < -1e-9 for q in keys),
        }

    common_ok = [
        q for q in ids
        if token_rows[q]["status"] == "ok" and sentence_rows[q]["status"] == "ok"
    ]
    result = {
        "dataset": "Qasper dev, 50 documents, 161 questions",
        "budget_tokens": 1024,
        "methods": {
            "full": summary(full),
            "rag": summary(rag),
            "token": summary(token),
            "sentence": summary(sentence),
        },
        "sentence_minus_token": bootstrap_ci(sentence_minus_token, doc_of, ids),
        "sentence_minus_rag": bootstrap_ci(sentence_minus_rag, doc_of, ids),
        "sentence_minus_full": bootstrap_ci(sentence_minus_full, doc_of, ids),
        "win_tie_loss_sentence_vs_token": {
            "sentence_wins": sum(sentence_minus_token[q] > 1e-9 for q in ids),
            "ties": sum(abs(sentence_minus_token[q]) <= 1e-9 for q in ids),
            "token_wins": sum(sentence_minus_token[q] < -1e-9 for q in ids),
        },
        "common_ok": subset(common_ok),
        "common_ok_sentence_minus_token": bootstrap_ci(
            {q: sentence_minus_token[q] for q in common_ok}, doc_of, common_ok
        ),
        "token_status": dict(Counter(token_rows[q]["status"] for q in ids)),
        "sentence_status": dict(Counter(sentence_rows[q]["status"] for q in ids)),
        "token_document_tokens": mean(token_rows[q]["document_tokens"] for q in ids),
        "sentence_document_tokens": mean(sentence_rows[q]["document_tokens"] for q in ids),
    }

    # Bar chart: mean Answer F1 and Evidence F1 for four methods.
    grouped_bar_chart(
        FIGDIR / "method_f1_11.png",
        "Qasper 1,024 档：全文、RAG、词级、句子级",
        ["全文 LC", "RAG", "词级压缩", "句子级压缩"],
        {
            "Answer F1": [
                result["methods"]["full"]["answer_f1"],
                result["methods"]["rag"]["answer_f1"],
                result["methods"]["token"]["answer_f1"],
                result["methods"]["sentence"]["answer_f1"],
            ],
            "Evidence F1": [
                result["methods"]["full"]["evidence_f1"],
                result["methods"]["rag"]["evidence_f1"],
                result["methods"]["token"]["evidence_f1"],
                result["methods"]["sentence"]["evidence_f1"],
            ],
        },
        ["#2f6db5", "#d97706"],
        "分数",
        ymax=0.75,
    )

    # Scatter: sentence vs token per-question Answer F1.
    width, height = 850, 780
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = get_font(25), get_font(18), get_font(14)
    left, right, top, bottom = 110, 45, 90, 95
    plot_w, plot_h, = width - left - right, height - top - bottom
    draw.text((width / 2, 30), "逐题 Answer F1：句子级 vs 词级", font=title_font, fill="#222222", anchor="ma")
    for tick in range(6):
        value = tick / 5
        x = left + plot_w * value
        y = top + plot_h * (1 - value)
        draw.line((x, top, x, top + plot_h), fill="#e3e3e3", width=1)
        draw.line((left, y, width - right, y), fill="#e3e3e3", width=1)
        draw.text((x, top + plot_h + 12), f"{value:.1f}", font=small_font, fill="#222222", anchor="ma")
        draw.text((left - 12, y), f"{value:.1f}", font=small_font, fill="#222222", anchor="rm")
    draw.line((left, top + plot_h, width - right, top), fill="#777777", width=2)
    draw.text((left + plot_w / 2, height - 22), "词级压缩 Answer F1", font=label_font, fill="#222222", anchor="mm")
    draw.text((24, top + plot_h / 2), "句子级压缩 Answer F1", font=label_font, fill="#222222", anchor="lm")
    colors = {"sentence": "#d97706", "token": "#2f6db5", "tie": "#999999"}
    rng = np.random.default_rng(8)
    for q in ids:
        x = left + plot_w * (token[q]["official_answer_f1"] + rng.normal(0, 0.006))
        y = top + plot_h * (1 - (sentence[q]["official_answer_f1"] + rng.normal(0, 0.006)))
        if sentence_minus_token[q] > 1e-9:
            color = colors["sentence"]
        elif sentence_minus_token[q] < -1e-9:
            color = colors["token"]
        else:
            color = colors["tie"]
        r = 5
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    lx, ly = width - right - 210, top + 12
    for i, (name, label) in enumerate((("sentence", "句子级更好"), ("tie", "持平"), ("token", "词级更好"))):
        y = ly + i * 25
        draw.ellipse((lx, y, lx + 14, y + 14), fill=colors[name])
        draw.text((lx + 20, y + 7), label, font=small_font, fill="#222222", anchor="lm")
    image.save(FIGDIR / "sentence_vs_token_scatter_11.png")

    (FIGDIR / "summary_11.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
