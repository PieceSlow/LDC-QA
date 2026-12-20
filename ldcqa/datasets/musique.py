"""准备 MuSiQue-Ans 开发集的固定多跳问答样本。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import median

from ..backends import load_tokenizer
from ..core import messages, write_json
from ..evidence import document_blocks, render_blocks


def read_instances(path):
    with Path(path).open(encoding="utf-8") as handle:
        instances = [json.loads(line) for line in handle if line.strip()]
    ids = [instance["id"] for instance in instances]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty MuSiQue-Ans data with unique question IDs")
    if any(instance["answerable"] is not True for instance in instances):
        raise ValueError("Use the answerable MuSiQue-Ans split")
    return instances


def convert_instance(instance):
    qid = instance["id"]
    source = instance["paragraphs"]
    indices = [paragraph["idx"] for paragraph in source]
    if any(type(index) is not int or index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError(f"Invalid source paragraph indices in {qid}")
    if not source or any(not paragraph["paragraph_text"].strip() for paragraph in source):
        raise ValueError(f"Missing paragraph text in {qid}")
    paragraphs = ["\n".join(filter(None, (p["title"].strip(), p["paragraph_text"].strip()))) for p in source]
    context = "\n\n".join(paragraphs)
    blocks = document_blocks(context, paragraphs)
    paragraph_indices = {block["id"]: index for block, index in zip(blocks, indices)}
    support = [p["idx"] for p in source if p["is_supporting"]]
    hops = len(instance["question_decomposition"])
    if hops not in (2, 3, 4) or set(support) != {step["paragraph_support_idx"] for step in instance["question_decomposition"]}:
        raise ValueError(f"Unexpected support or hop annotations in {qid}")
    answers = [a.strip() for a in [instance["answer"], *instance["answer_aliases"]] if a.strip()]
    if not answers:
        raise ValueError(f"Missing reference answer in {qid}")
    return {
        "id": qid,
        "document_id": qid,
        "question": instance["question"],
        "context": context,
        "paragraphs": paragraphs,
        "answers": list(dict.fromkeys(answers)),
        "evidence": [{"texts": [p for p, idx in zip(paragraphs, indices) if idx in support],
                      "support_idxs": support}],
        "metadata": {"dataset": "musique-ans-v1.0", "split": "dev", "hops": hops,
                     "paragraph_indices": paragraph_indices},
    }


def length_stats(entries):
    lengths = [entry[0] for entry in entries]
    return {"min": min(lengths), "median": median(lengths), "max": max(lengths)}


def prepare(source, output, reader, budget=1024, seed=42, per_stratum=8):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Output directory already exists")
    tokenizer = load_tokenizer(reader)
    entries = []
    for instance in read_instances(source):
        row = convert_instance(instance)
        rendered = render_blocks(document_blocks(row["context"], row["paragraphs"]))
        doc_tokens = tokenizer.count(rendered)
        prompt_tokens = tokenizer.chat_count(messages(rendered, row["question"]))
        row["metadata"]["full_document_tokens"] = doc_tokens
        entries.append((doc_tokens, row["id"], row, instance, prompt_tokens))
    excluded = Counter()
    eligible = {hops: [] for hops in (2, 3, 4)}
    for entry in entries:
        length, _, row, _, prompt_tokens = entry
        if prompt_tokens + reader["max_new_tokens"] > reader["max_context_tokens"]:
            excluded["full_prompt_overflow"] += 1
        elif length <= budget:
            excluded["full_document_within_budget"] += 1
        else:
            eligible[row["metadata"]["hops"]].append(entry)
    rng = random.Random(seed)
    selected, strata = [], []
    used_single_hop_ids = set()
    for hops, group in eligible.items():
        ordered = sorted(group, key=lambda entry: entry[:2])
        split = len(ordered) // 2
        for name, candidates in (("shorter", ordered[:split]), ("longer", ordered[split:])):
            picked = []
            shuffled = candidates[:]
            rng.shuffle(shuffled)
            for entry in shuffled:
                single_hop_ids = {step["id"] for step in entry[3]["question_decomposition"]}
                if single_hop_ids & used_single_hop_ids:
                    continue
                picked.append(entry)
                used_single_hop_ids.update(single_hop_ids)
                if len(picked) == per_stratum:
                    break
            if len(picked) != per_stratum:
                raise ValueError(f"Too few eligible {hops}-hop rows with distinct component IDs in the {name} stratum")
            picked.sort(key=lambda entry: entry[1])
            selected.extend(picked)
            strata.append({"hops": hops, "length_stratum": name, "eligible": len(candidates),
                           "eligible_document_tokens": length_stats(candidates), "sample_document_tokens": length_stats(picked),
                           "question_ids": [entry[1] for entry in picked]})
    with source.open("rb") as stream:
        source_sha256 = hashlib.sha256(stream.read()).hexdigest()
    manifest = {
        "dataset": "musique-ans-v1.0", "split": "dev", "source_sha256": source_sha256,
        "seed": seed, "per_stratum": per_stratum, "budget": budget,
        "tokenizer_backend": reader["tokenizer_backend"], "tokenizer_encoding": reader["tokenizer_encoding"],
        "max_context_tokens": reader["max_context_tokens"], "max_new_tokens": reader["max_new_tokens"],
        "source_count": len(entries), "source_hop_counts": dict(Counter(entry[2]["metadata"]["hops"] for entry in entries)),
        "source_document_tokens": length_stats(entries),
        "eligible_count": sum(map(len, eligible.values())), "excluded": dict(excluded),
        "avoid_repeated_single_hop_ids": True,
        "question_count": len(selected), "document_count": len(selected), "question_ids": [entry[1] for entry in selected],
        "sample_document_tokens": length_stats(selected), "strata": strata,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, offset in (("sample.jsonl", 2), ("gold.jsonl", 3)):
        payload = "".join(json.dumps(entry[offset], ensure_ascii=False) + "\n" for entry in selected).encode("utf-8")
        (output / name).write_bytes(payload)
        manifest[name + "_sha256"] = hashlib.sha256(payload).hexdigest()
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/matpool-deepseek.json"))
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-stratum", type=int, default=8)
    args = parser.parse_args()
    if min(args.budget, args.per_stratum) < 1:
        parser.error("--budget and --per-stratum must be positive")
    reader = json.loads(args.config.read_text(encoding="utf-8"))["reader"]
    manifest = prepare(args.source, args.output, reader, args.budget, args.seed, args.per_stratum)
    print(f"Prepared {manifest['question_count']} questions from {manifest['eligible_count']} eligible questions")


if __name__ == "__main__":
    main()
