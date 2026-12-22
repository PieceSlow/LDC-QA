"""离线分析 Qasper 1,024 档 RAG 与 LLMLingua-2 的逐题差异。

只读取已归档的正式结果，不调用问答 API。输出：
- 诊断 JSON：summary_11.json、selected_cases_11.json
- 四张图：docs/实验记录/figures/rag-vs-compression-1024_11/
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "outputs" / "formal-qasper-50-v4-output2048"
GOLD = ROOT / "data" / "qasper" / "raw" / "qasper-dev-v0.3.json"
FIGDIR = ROOT / "docs" / "实验记录" / "figures" / "rag-vs-compression-1024_11"

RAG_GROUP = "rag/tokens_1024"
COMP_GROUP = "llmlingua2/tokens_1024"
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def load_per_question(group: str):
    path = RUN / group / "qasper_official" / "per_question.json"
    return {row["id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


def load_results(group: str):
    path = RUN / group / "results.jsonl"
    return {
        row["id"]: row
        for row in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    }


def load_artifact(group: str, row: dict):
    return json.loads((RUN / group / row["artifact"]).read_text(encoding="utf-8"))


def load_gold_questions():
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    return {
        qa["question_id"]: qa
        for paper in gold.values()
        for qa in paper["qas"]
    }


def unanswerable(row):
    return str(row.get("answer", "")).strip().upper() == "UNANSWERABLE"


def winner(rag_f1, comp_f1):
    if rag_f1 > comp_f1 + 1e-9:
        return "rag"
    if rag_f1 < comp_f1 - 1e-9:
        return "compression"
    return "tie"


def evidence_sets(qa):
    output = []
    for annotation in qa["answers"]:
        answer = annotation["answer"]
        if answer.get("unanswerable"):
            continue
        evidence = answer.get("evidence", [])
        if evidence:
            output.append(evidence)
    return output


def visibility_stats(visible_ids, source_blocks, qa):
    source = {block["text"]: block["id"] for block in source_blocks}
    mapped = []
    for evidence in evidence_sets(qa):
        if all(text in source for text in evidence):
            mapped.append(evidence)
    if not mapped:
        return {"mapped": False, "best_recall": None, "all_visible": False, "annotation_count": 0}
    recalls = [
        sum(source[text] in visible_ids for text in evidence) / len(evidence)
        for evidence in mapped
    ]
    all_visible = any(all(source[text] in visible_ids for text in evidence) for evidence in mapped)
    return {
        "mapped": True,
        "best_recall": max(recalls),
        "all_visible": all_visible,
        "annotation_count": len(mapped),
    }


def bootstrap_ci(per_question_values, doc_of, ids, revisions=2000, seed=42, alpha=0.05):
    """按文档配对 bootstrap，按题加权。"""
    diffs = np.array([per_question_values[q] for q in ids])
    doc_ids = sorted({doc_of[q] for q in ids})
    doc_sum = {doc: sum(per_question_values[q] for q in ids if doc_of[q] == doc) for doc in doc_ids}
    doc_n = {doc: sum(1 for q in ids if doc_of[q] == doc) for doc in doc_ids}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(doc_ids), size=(revisions, len(doc_ids)))
    boot = np.array(
        [
            sum(doc_sum[doc_ids[i]] for i in draw) / sum(doc_n[doc_ids[i]] for i in draw)
            for draw in draws
        ]
    )
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(diffs.mean()), float(low), float(high)


# ---------- 图表（Pillow，不依赖 matplotlib） ----------

def get_font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def text(draw, xy, value, font, fill="#222222", anchor="mm"):
    draw.text(xy, value, font=font, fill=fill, anchor=anchor)


def grouped_bar_chart(path, title, categories, series, colors, ylabel, ymax=None):
    width, height = 1100, 650
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = get_font(28), get_font(19), get_font(14)
    left, right, top, bottom = 100, 40, 100, 100
    plot_w, plot_h = width - left - right, height - top - bottom
    if ymax is None:
        ymax = max(max(values) for values in series.values()) * 1.15
    if ymax <= 0:
        ymax = 1
    text(draw, (width / 2, 34), title, title_font, anchor="ma")
    # 网格和 y 轴刻度
    for tick in range(6):
        value = ymax * tick / 5
        y = top + plot_h - plot_h * tick / 5
        draw.line((left, y, width - right, y), fill="#dddddd", width=1)
        tick_label = f"{value:.2f}" if ymax <= 1.2 else f"{value:g}"
        text(draw, (left - 12, y), tick_label, small_font, anchor="rm")
    draw.line((left, top, left, top + plot_h), fill="#444444", width=2)
    draw.line((left, top + plot_h, width - right, top + plot_h), fill="#444444", width=2)
    text(draw, (16, top + plot_h / 2), ylabel, label_font, anchor="lm")
    names = list(series)
    group_w = plot_w / len(categories)
    bar_w = group_w * 0.75 / len(names)
    for ci, category in enumerate(categories):
        center = left + group_w * (ci + 0.5)
        start = center - bar_w * len(names) / 2
        for si, name in enumerate(names):
            value = series[name][ci]
            x0 = start + si * bar_w
            y0 = top + plot_h - plot_h * value / ymax
            x1 = x0 + bar_w * 0.86
            draw.rectangle((x0, y0, x1, top + plot_h), fill=colors[si])
            text(draw, ((x0 + x1) / 2, y0 - 10), f"{value:g}", small_font, anchor="ms")
        text(draw, (center, top + plot_h + 22), category, label_font, anchor="ma")
    # 图例
    lx = width - right - 250
    for si, name in enumerate(names):
        ly = top + 12 + si * 28
        draw.rectangle((lx, ly, lx + 22, ly + 16), fill=colors[si])
        text(draw, (lx + 30, ly + 8), name, small_font, anchor="lm")
    image.save(path)


def scatter_chart(path, ids, rag_values, comp_values, outcomes):
    width, height = 900, 800
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = get_font(26), get_font(18), get_font(14)
    left, right, top, bottom = 110, 50, 100, 100
    plot_w, plot_h = width - left - right, height - top - bottom
    text(draw, (width / 2, 32), "每道题的官方 Answer F1：RAG vs 压缩", title_font, anchor="ma")
    for tick in range(6):
        v = tick / 5
        x = left + plot_w * v
        y = top + plot_h * (1 - v)
        draw.line((x, top, x, top + plot_h), fill="#e3e3e3", width=1)
        draw.line((left, y, width - right, y), fill="#e3e3e3", width=1)
        text(draw, (x, top + plot_h + 12), f"{v:.1f}", small_font, anchor="ma")
        text(draw, (left - 12, y), f"{v:.1f}", small_font, anchor="rm")
    draw.line((left, top + plot_h, width - right, top), fill="#777777", width=2)
    text(draw, (left + plot_w / 2, height - 24), "压缩 Answer F1", label_font, anchor="mm")
    text(draw, (24, top + plot_h / 2), "RAG Answer F1", label_font, anchor="lm")
    colors = {"rag": "#2f6db5", "compression": "#d97706", "tie": "#999999"}
    rng = np.random.default_rng(7)
    for q in ids:
        x = left + plot_w * (comp_values[q] + rng.normal(0, 0.006))
        y = top + plot_h * (1 - (rag_values[q] + rng.normal(0, 0.006)))
        r = 5 if outcomes[q] != "tie" else 4
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colors[outcomes[q]])
    # legend
    lx, ly = width - right - 210, top + 12
    for i, (name, label) in enumerate((("rag", "RAG 更好"), ("tie", "持平"), ("compression", "压缩更好"))):
        y = ly + i * 25
        draw.ellipse((lx, y, lx + 14, y + 14), fill=colors[name])
        text(draw, (lx + 20, y + 7), label, small_font, anchor="lm")
    image.save(path)


def stacked_breakdown(path):
    width, height = 1000, 470
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = get_font(25), get_font(18), get_font(14)
    text(draw, (width / 2, 28), "逐题胜负的构成：有多少来自运行失败或拒答", title_font, anchor="ma")
    rows = [
        ("RAG 胜出 75 题", [("对方截断/格式", 9, "#d97706"), ("对方拒答", 6, "#6b7280"), ("其余", 60, "#2f6db5")]),
        ("压缩胜出 36 题", [("对方截断/格式", 2, "#d97706"), ("对方拒答", 8, "#6b7280"), ("其余", 26, "#2f6db5")]),
    ]
    left, right, top, row_h = 230, 50, 100, 100
    plot_w = width - left - right
    for ri, (label, segments) in enumerate(rows):
        y = top + ri * row_h
        text(draw, (left - 18, y + 18), label, label_font, anchor="rm")
        x = left
        total = sum(v for _, v, _ in segments)
        for name, value, color in segments:
            w = plot_w * value / total
            draw.rectangle((x, y, x + w, y + 36), fill=color)
            text(draw, (x + w / 2, y + 18), f"{value}", small_font, anchor="mm")
            x += w
    # 统一图例，避免窄段落的文字互相覆盖
    legend_y = height - 50
    for li, (label, color) in enumerate((("对方截断/格式", "#d97706"), ("对方拒答（UNANSWERABLE）", "#6b7280"), ("其余（内容、评分、标注等）", "#2f6db5"))):
        lx = left + li * 275
        draw.rectangle((lx, legend_y, lx + 18, legend_y + 16), fill=color)
        text(draw, (lx + 24, legend_y + 8), label, small_font, anchor="lm")
    image.save(path)


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    rag = load_per_question(RAG_GROUP)
    comp = load_per_question(COMP_GROUP)
    rag_rows = load_results(RAG_GROUP)
    comp_rows = load_results(COMP_GROUP)
    gold_qas = load_gold_questions()
    ids = sorted(rag)
    diffs = {q: rag[q]["official_answer_f1"] - comp[q]["official_answer_f1"] for q in ids}
    outcomes = {q: winner(rag[q]["official_answer_f1"], comp[q]["official_answer_f1"]) for q in ids}
    doc_of = {q: rag_rows[q]["document_id"] for q in ids}

    rag_wins = [q for q in ids if outcomes[q] == "rag"]
    comp_wins = [q for q in ids if outcomes[q] == "compression"]
    ties = [q for q in ids if outcomes[q] == "tie"]
    common_ok = [q for q in ids if rag_rows[q]["status"] == "ok" and comp_rows[q]["status"] == "ok"]

    # 证据可见性（有至少一条可完整映射到原文的文本证据标注的题目）
    mapped_qs = []
    rag_visibility = {}
    comp_visibility = {}
    for q in ids:
        rag_art = load_artifact(RAG_GROUP, rag_rows[q])
        comp_art = load_artifact(COMP_GROUP, comp_rows[q])
        rag_vis = visibility_stats(
            {b["id"] for b in rag_art["selection"]["visible_blocks"]},
            rag_art["source_blocks"], gold_qas[q],
        )
        comp_vis = visibility_stats(
            {b["id"] for b in comp_art["selection"]["visible_blocks"]},
            comp_art["source_blocks"], gold_qas[q],
        )
        rag_visibility[q] = rag_vis
        comp_visibility[q] = comp_vis
        if rag_vis["mapped"]:
            mapped_qs.append(q)

    mapped = set(mapped_qs)
    unmapped = set(ids) - mapped
    all_diff, all_low, all_high = bootstrap_ci(diffs, doc_of, ids)
    common_diffs = {q: diffs[q] for q in common_ok}
    common_diff, common_low, common_high = bootstrap_ci(common_diffs, doc_of, common_ok)

    def mean_f1(table, qs):
        return mean(table[q]["official_answer_f1"] for q in qs)

    def counts(qs):
        subset = [q for q in qs]
        return {
            "n": len(subset),
            "rag_wins": sum(outcomes[q] == "rag" for q in subset),
            "compression_wins": sum(outcomes[q] == "compression" for q in subset),
            "ties": sum(outcomes[q] == "tie" for q in subset),
        }

    def mapped_metrics(qs):
        qs = [q for q in qs if q in mapped]
        if not qs:
            return {"n": 0}
        return {
            "n": len(qs),
            "rag_mean_recall": mean(rag_visibility[q]["best_recall"] for q in qs),
            "comp_mean_recall": mean(comp_visibility[q]["best_recall"] for q in qs),
            "rag_all_visible": sum(rag_visibility[q]["all_visible"] for q in qs),
            "comp_all_visible": sum(comp_visibility[q]["all_visible"] for q in qs),
        }

    def refusal_and_failure(qs):
        qs = [q for q in qs if q in mapped]
        return {
            "comp_truncated": sum(comp_rows[q]["status"] == "truncated" for q in qs),
            "comp_unanswerable": sum(unanswerable(comp_rows[q]) for q in qs),
            "rag_truncated_or_format": sum(rag_rows[q]["status"] in ("truncated", "format_error") for q in qs),
            "rag_unanswerable": sum(unanswerable(rag_rows[q]) for q in qs),
        }

    summary = {
        "dataset": "Qasper v0.3 dev; 50 documents; 161 questions",
        "budget_tokens": 1024,
        "groups": [RAG_GROUP, COMP_GROUP],
        "all": {
            "n": len(ids),
            **counts(ids),
            "rag_answer_f1": mean_f1(rag, ids),
            "compression_answer_f1": mean_f1(comp, ids),
            "rag_evidence_f1": mean(rag[q]["official_evidence_f1"] for q in ids),
            "compression_evidence_f1": mean(comp[q]["official_evidence_f1"] for q in ids),
            "rag_document_tokens": mean(rag_rows[q]["document_tokens"] for q in ids),
            "compression_document_tokens": mean(comp_rows[q]["document_tokens"] for q in ids),
            "answer_f1_difference": all_diff,
            "answer_f1_ci95": [all_low, all_high],
            "rag_status": dict(Counter(rag_rows[q]["status"] for q in ids)),
            "compression_status": dict(Counter(comp_rows[q]["status"] for q in ids)),
            "rag_unanswerable": sum(unanswerable(rag_rows[q]) for q in ids),
            "compression_unanswerable": sum(unanswerable(comp_rows[q]) for q in ids),
        },
        "common_ok": {
            **counts(common_ok),
            "rag_answer_f1": mean_f1(rag, common_ok),
            "compression_answer_f1": mean_f1(comp, common_ok),
            "answer_f1_difference": common_diff,
            "answer_f1_ci95": [common_low, common_high],
        },
        "mapped_evidence_subset": {
            **counts(mapped_qs),
            "rag_answer_f1": mean_f1(rag, mapped_qs),
            "compression_answer_f1": mean_f1(comp, mapped_qs),
            **mapped_metrics(mapped_qs),
        },
        "unmapped_evidence_subset": {
            **counts(unmapped),
            "rag_answer_f1": mean_f1(rag, sorted(unmapped)),
            "compression_answer_f1": mean_f1(comp, sorted(unmapped)),
        },
        "rag_wins_decomposition": {
            "comp_truncated": sum(comp_rows[q]["status"] == "truncated" for q in rag_wins),
            "comp_unanswerable": sum(unanswerable(comp_rows[q]) for q in rag_wins),
            "other": len(rag_wins)
            - sum(comp_rows[q]["status"] == "truncated" for q in rag_wins)
            - sum(unanswerable(comp_rows[q]) for q in rag_wins),
        },
        "compression_wins_decomposition": {
            "rag_truncated_or_format": sum(rag_rows[q]["status"] in ("truncated", "format_error") for q in comp_wins),
            "rag_unanswerable": sum(unanswerable(rag_rows[q]) for q in comp_wins),
            "other": len(comp_wins)
            - sum(rag_rows[q]["status"] in ("truncated", "format_error") for q in comp_wins)
            - sum(unanswerable(rag_rows[q]) for q in comp_wins),
        },
        "visibility_definition": "One gold evidence annotation's paragraphs all appear as IDs in the actual input; best of annotations is used for recall. Only questions with at least one fully mappable nonempty text evidence annotation are included (135/161).",
        "refusal_definition": "Prediction answer equals UNANSWERABLE after stripping; this is a prompt behavior, not a separate gold label.",
    }

    # 选例：已有手工审阅的 1024 相关案例 + 自动筛选的最高差异、截断和拒答案例
    selected_ids = [
        "58ee0cbf1d8e3711c617b1cd3d7aca8620e26187",
        "33554065284110859a8ea3ca7346474ab2cab100",
        "6bbbb9933aab97ce2342200447c6322527427061",
        "b06512c17d99f9339ffdab12cedbc63501ff527e",
        "899ed05c460bf2aa0aa65101cad1986d4f622652",
        "600b097475b30480407ce1de81c28c54a0b3b2f8",
        "4dcf67b5e7bd1422e7e70c657f6eacccd8de06d3",
        "de3b1145cb4111ea2d4e113f816b537d052d9814",
        "6b6d498546f856ac20958f666fc3fd55811347e2",
        "06be47e2f50b902b05ebf1ff1c66051925f5c247",
        "0602a974a879e6eae223cdf048410b5a0111665e",
    ]
    selected = []
    for q in selected_ids:
        rag_art = load_artifact(RAG_GROUP, rag_rows[q])
        selected.append(
            {
                "id": q,
                "document_id": rag_rows[q]["document_id"],
                "question": rag_art["question"],
                "reference_types": rag[q].get("reference_types", []),
                "rag_answer_f1": rag[q]["official_answer_f1"],
                "compression_answer_f1": comp[q]["official_answer_f1"],
                "outcome": outcomes[q],
                "rag_status": rag_rows[q]["status"],
                "compression_status": comp_rows[q]["status"],
                "rag_answer": rag_rows[q].get("answer", ""),
                "compression_answer": comp_rows[q].get("answer", ""),
                "rag_visibility": rag_visibility[q],
                "compression_visibility": comp_visibility[q],
            }
        )

    out = FIGDIR
    (out / "summary_11.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "selected_cases_11.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 图 1：全样本与共同正常完成子集的胜负
    grouped_bar_chart(
        out / "win_tie_loss_11.png",
        "Qasper 1,024 档逐题胜负（Answer F1）",
        ["RAG 更好", "持平", "压缩更好"],
        {
            "全部 161 题": [len(rag_wins), len(ties), len(comp_wins)],
            "共同正常完成 146 题": [
                sum(outcomes[q] == "rag" for q in common_ok),
                sum(outcomes[q] == "tie" for q in common_ok),
                sum(outcomes[q] == "compression" for q in common_ok),
            ],
        },
        ["#2f6db5", "#999999"],
        "题数",
        ymax=80,
    )

    # 图 2：逐题散点
    scatter_chart(
        out / "rag_vs_compression_scatter_11.png",
        ids,
        {q: rag[q]["official_answer_f1"] for q in ids},
        {q: comp[q]["official_answer_f1"] for q in ids},
        outcomes,
    )

    # 图 3：证据段落可见性
    mapped_metrics_all = mapped_metrics(ids)
    grouped_bar_chart(
        out / "evidence_visibility_11.png",
        "输入中的金标证据段落覆盖（135 题有可映射文本证据）",
        ["平均段落 recall", "全部金标段落可见的题目比例"],
        {
            "RAG": [
                mapped_metrics_all["rag_mean_recall"],
                mapped_metrics_all["rag_all_visible"] / mapped_metrics_all["n"],
            ],
            "压缩": [
                mapped_metrics_all["comp_mean_recall"],
                mapped_metrics_all["comp_all_visible"] / mapped_metrics_all["n"],
            ],
        },
        ["#2f6db5", "#d97706"],
        "比例",
        ymax=1.0,
    )

    # 图 4：胜负中的运行失败/拒答
    stacked_breakdown(out / "outcome_breakdown_11.png")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
