"""用归档的原版 LLMLingua-2 词标签离线补回局部否定短语。"""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean
import tarfile
import unicodedata

from .backends import load_tokenizer
from .compression_evidence import _characters, parse_word_labels
from .core import read_jsonl, write_json
from .evidence import document_blocks


_WORD = r"[A-Za-z]+(?:[-'][A-Za-z]+)*"
_NEGATION = re.compile(
    rf"\b(?:(?:do|does|did|is|are|was|were|be|been|can|could|would|should|will|may|might|must|"
    rf"has|have|had)\s+)?(?P<not>not)(?!\s+(?:only|just)\b)(?:\s+{_WORD}){{1,3}}"
    rf"|\b(?P<non>non)(?:\s+|-){_WORD}(?:\s+{_WORD})?",
    re.IGNORECASE | re.ASCII,
)
_FILLER_WORDS = frozenset(
    "a an the this that it of for and or on to in from with as by be been being have has had".split()
)
_MATCHED_CASES = {"1910.03634": "P0028", "1603.01514": "P0066"}


def _positions(text):
    """返回规范化非空白字符在原字符串中的位置。"""
    return [position for position, char in enumerate(text) for _ in _characters(char)]


def _retained_characters(selection, source):
    words = parse_word_labels(selection["word_labels"])
    original = []
    kept = []
    for word in words:
        characters = _characters(word["word"])
        original.append(characters)
        kept.extend([bool(word["keep"])] * len(characters))
    if "".join(original) != source:
        raise ValueError("Archived word labels do not align with the source document")
    if "".join(char for char, keep in zip(source, kept) if keep) != _characters(selection["unmarked_compressed_text"]):
        raise ValueError("Archived word labels do not reproduce the recorded selection")
    return kept


def _candidates(paragraph, compressed, kept):
    source = unicodedata.normalize("NFKC", paragraph["text"])
    positions = _positions(source)
    compressed_positions = _positions(compressed)
    if len(positions) != len(kept) or sum(kept) != len(compressed_positions):
        raise ValueError("Source and compressed paragraph alignment differs from archived labels")
    retained_prefix = [0]
    for keep in kept:
        retained_prefix.append(retained_prefix[-1] + keep)
    for match in _NEGATION.finditer(source):
        start, end = match.span()
        start_char, end_char = bisect_left(positions, start), bisect_left(positions, end)
        phrase_kept = kept[start_char:end_char]
        if all(phrase_kept):
            continue
        negator_start, negator_end = match.span(match.lastgroup)
        negator_dropped = not all(kept[bisect_left(positions, negator_start):bisect_left(positions, negator_end)])
        # 仅恢复已有完整实词的短语，避免把预算用于原版完全跳过的内容。
        anchors = 0
        for word in re.finditer(_WORD, source[negator_end:end], re.ASCII):
            if word[0].lower() in _FILLER_WORDS:
                continue
            word_start = bisect_left(positions, negator_end + word.start())
            word_end = bisect_left(positions, negator_end + word.end())
            anchors += all(kept[word_start:word_end])
        if anchors:
            compressed_start = compressed_positions[retained_prefix[start_char]]
            compressed_end = compressed_positions[retained_prefix[end_char] - 1] + 1
            yield {"paragraph_id": paragraph["id"], "start": compressed_start, "end": compressed_end,
                   "before": compressed[compressed_start:compressed_end], "after": match[0],
                   "negator": match.lastgroup, "negator_dropped": negator_dropped, "anchors": anchors}


def _render(blocks):
    # 沿用归档压缩提示的编号拼接方式。
    return "".join(f'[{block["id"]}] {block["text"]}' for block in blocks)


def restore_selection(selection, source_blocks, tokenizer, budget, extra_tokens):
    original_blocks = selection["visible_blocks"]
    original_text = selection["text"]
    if _render(original_blocks) != original_text:
        raise ValueError("Archived markers do not match the visible paragraphs")
    base_length = tokenizer.count(original_text)
    if base_length > budget:
        raise ValueError("Archived baseline violates the document budget")
    if selection["attempts"][-1]["rate"] >= 1:
        return {"text": original_text, "visible_blocks": original_blocks, "tokens": base_length,
                "baseline_tokens": base_length, "candidate_count": 0, "edits": []}

    visible = {block["id"]: block["text"] for block in original_blocks}
    source_parts = [_characters(block["text"]) for block in source_blocks]
    retained = _retained_characters(selection, "".join(source_parts))
    candidates = []
    start = 0
    for block, part in zip(source_blocks, source_parts):
        end = start + len(part)
        if block["id"] in visible:
            candidates.extend(_candidates(block, visible[block["id"]], retained[start:end]))
        start = end
    candidates.sort(key=lambda item: (not item["negator_dropped"], -item["anchors"]))

    limit = min(budget, base_length + extra_tokens)
    edits = []
    blocks = original_blocks
    text = original_text
    tokens = base_length
    for candidate in candidates:
        paragraph_id = candidate["paragraph_id"]
        related = [edit for edit in edits if edit["paragraph_id"] == paragraph_id]
        if any(edit["start"] < candidate["end"] and candidate["start"] < edit["end"] for edit in related):
            continue
        updated_paragraph = visible[paragraph_id]
        for edit in sorted([*related, candidate], key=lambda item: item["start"], reverse=True):
            updated_paragraph = updated_paragraph[:edit["start"]] + edit["after"] + updated_paragraph[edit["end"]:]
        updated_blocks = [{**block, "text": updated_paragraph} if block["id"] == paragraph_id else block for block in blocks]
        updated_text = _render(updated_blocks)
        updated_length = tokenizer.count(updated_text)
        if updated_length <= limit:
            edits.append(candidate)
            blocks, text, tokens = updated_blocks, updated_text, updated_length
    return {"text": text, "visible_blocks": blocks, "tokens": tokens,
            "baseline_tokens": base_length, "candidate_count": len(candidates), "edits": edits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/matpool-deepseek.json"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-tokens", type=int, default=24)
    args = parser.parse_args()
    if args.extra_tokens < 0:
        parser.error("--extra-tokens must be nonnegative")
    rows = read_jsonl(args.data)
    docs = {row["document_id"]: row for row in rows}
    tokenizer = load_tokenizer(json.loads(args.config.read_text(encoding="utf-8"))["reader"])
    results = {}
    cases = {}
    with tarfile.open(args.archive, "r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or "/llmlingua2/tokens_1024/artifacts/" not in entry.name:
                continue
            artifact = json.load(archive.extractfile(entry))
            selection = artifact["selection"]
            did = selection["document_id"]
            if did not in docs or did in results:
                continue
            row = docs[did]
            blocks = document_blocks(row["context"], row["paragraphs"])
            if artifact["source_blocks"] != blocks:
                raise ValueError(f"Archived source does not match requested dataset for {did}")
            result = restore_selection(selection, blocks, tokenizer, 1024, args.extra_tokens)
            results[did] = result
            if did in _MATCHED_CASES:
                pid = _MATCHED_CASES[did]
                cases[did] = {"paragraph_id": pid,
                              "source": next(block["text"] for block in blocks if block["id"] == pid),
                              "baseline": next((block["text"] for block in selection["visible_blocks"] if block["id"] == pid), ""),
                              "restored": next((block["text"] for block in result["visible_blocks"] if block["id"] == pid), ""),
                              "edits": [edit for edit in result["edits"] if edit["paragraph_id"] == pid]}
    if results.keys() != docs.keys():
        raise ValueError("Archive did not cover every requested document")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "documents.json", results)
    write_json(args.output / "cases.json", cases)
    deltas = [result["tokens"] - result["baseline_tokens"] for result in results.values()]
    summary = {
        "questions": len(rows), "documents": len(results), "budget": 1024, "extra_tokens": args.extra_tokens,
        "documents_changed": sum(bool(result["edits"]) for result in results.values()),
        "candidate_count": sum(result["candidate_count"] for result in results.values()),
        "restored_spans": dict(Counter(edit["negator"] for result in results.values() for edit in result["edits"])),
        "mean_document_token_delta": mean(deltas), "max_document_token_delta": max(deltas),
        "mean_baseline_tokens_per_question": mean(results[row["document_id"]]["baseline_tokens"] for row in rows),
        "mean_restored_tokens_per_question": mean(results[row["document_id"]]["tokens"] for row in rows),
        "max_document_tokens": max(result["tokens"] for result in results.values()),
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
