"""离线统计开发集长度并固定50篇分层样本，不读取预测或调用问答服务。"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from .backends import EstimatedTokenizer
from .core import digest, messages, write_json
from .datasets.qasper import convert
from .evidence import document_blocks, render_blocks


def quantiles(values):
    values = sorted(values)
    def at(q):
        position = (len(values) - 1) * q
        low = int(position)
        high = min(low + 1, len(values) - 1)
        return values[low] + (values[high] - values[low]) * (position - low)
    return {name: at(q) for name, q in [('min', 0), ('p10', .1), ('p25', .25), ('median', .5), ('p75', .75), ('p90', .9), ('p95', .95), ('max', 1)]}


def prepare(source, output, seed=42):
    out = Path(output)
    if out.exists():
        raise ValueError('Output directory already exists; preserve the previous sample')
    out.mkdir(parents=True)
    all_path = out / 'qasper-dev-all-answerable.jsonl'
    convert(source, all_path, 'dev', 0, seed)
    rows = [json.loads(s) for s in all_path.read_text(encoding='utf-8').splitlines()]
    tokenizer = EstimatedTokenizer({'tokenizer_encoding': 'cl100k_base'})
    raw = json.loads(Path(source).read_text(encoding='utf-8'))
    raw_lengths = []
    for paper in raw.values():
        parts = [paper.get('title', ''), paper.get('abstract', '')]
        for section in paper.get('full_text', []):
            parts.append(section.get('section_name', ''))
            parts.extend(section.get('paragraphs', []))
        text = '\n\n'.join(p.strip() for p in parts if isinstance(p, str) and p.strip())
        raw_lengths.append(tokenizer.count(text))
    documents = {}
    for row in rows:
        doc = documents.setdefault(row['document_id'], {'id': row['document_id'], 'question_ids': [],
                                                       'raw_tokens': tokenizer.count(row['context']),
                                                       'tagged_tokens': tokenizer.count(render_blocks(document_blocks(row['context'], row['paragraphs']))),
                                                       'paragraph_count': len(row['paragraphs']), 'max_prompt_tokens': 0})
        doc['question_ids'].append(row['id'])
        prompt = tokenizer.chat_count(messages(render_blocks(document_blocks(row['context'], row['paragraphs'])), row['question']))
        doc['max_prompt_tokens'] = max(doc['max_prompt_tokens'], prompt)
    # 同篇文档全部问题都放得下，才纳入抽样；不靠预测成绩决定样本。
    eligible = sorted((d for d in documents.values() if d['max_prompt_tokens'] + 1024 <= 32768), key=lambda d: (d['raw_tokens'], d['id']))
    bins = [eligible[i * len(eligible) // 5:(i + 1) * len(eligible) // 5] for i in range(5)]
    rng = random.Random(seed)
    selected = []
    strata = []
    for i, items in enumerate(bins):
        chosen = rng.sample(items, 10)
        selected.extend(d['id'] for d in chosen)
        strata.append({'stratum': i + 1, 'available': len(items), 'length_min': min(d['raw_tokens'] for d in items),
                       'length_max': max(d['raw_tokens'] for d in items), 'selected_ids': [d['id'] for d in chosen]})
    selected_set = set(selected)
    sample = [r for r in rows if r['document_id'] in selected_set]
    sample.sort(key=lambda r: (selected.index(r['document_id']), r['id']))
    (out / 'qasper-dev-50-evidence.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in sample), encoding='utf-8')
    all_docs = list(documents.values())
    stats = {'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(), 'seed': seed,
             'all_document_count': len(raw), 'all_question_count': sum(len(p['qas']) for p in raw.values()),
             'all_document_length_quantiles': quantiles(raw_lengths),
             'length_unit': 'cl100k_base local tokens, not DeepSeek native tokens',
             'answerable_documents': len(documents), 'answerable_questions': len(rows),
             'eligible_documents': len(eligible), 'eligible_questions': sum(len(d['question_ids']) for d in eligible),
             'document_length_quantiles': quantiles([d['raw_tokens'] for d in all_docs]),
             'question_weighted_length_quantiles': quantiles([documents[r['document_id']]['raw_tokens'] for r in rows]),
             'tagged_length_quantiles': quantiles([d['tagged_tokens'] for d in all_docs]),
             'strata': strata, 'selected_document_ids': selected,
             'selected_question_ids': [r['id'] for r in sample], 'selected_question_count': len(sample),
             'selected_document_lengths': quantiles([documents[did]['raw_tokens'] for did in selected]),
             'selected_marker_plus_one_word_tokens': quantiles([tokenizer.count(render_blocks([{'id': b['id'], 'text': 'x'} for b in document_blocks(next(r['context'] for r in sample if r['document_id'] == did), next(r['paragraphs'] for r in sample if r['document_id'] == did))])) for did in selected]),
             'selected_full_input_tokens_local_estimate': sum(tokenizer.chat_count(messages(render_blocks(document_blocks(r['context'], r['paragraphs'])), r['question'])) for r in sample),
             'selected_context_hashes': {did: digest(next(r['context'] for r in sample if r['document_id'] == did)) for did in selected},
             'fixed_budget_coverage': {str(b): {'full_dev_docs_at_or_below': sum(d['tagged_tokens'] <= b for d in all_docs),
                                             'selected_docs_at_or_below': sum(documents[did]['tagged_tokens'] <= b for did in selected),
                                             'selected_median_budget_to_tagged_length': quantiles([min(b, documents[did]['tagged_tokens']) / documents[did]['tagged_tokens'] for did in selected])['median']}
                                       for b in [512, 1024, 2048, 4096, 8192]},
             'documents': all_docs}
    write_json(out / 'design_statistics.json', stats)
    print(json.dumps({k: v for k, v in stats.items() if k not in ('documents', 'selected_context_hashes', 'selected_question_ids', 'selected_document_ids', 'strata')}, ensure_ascii=True, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == '__main__':
    main()
