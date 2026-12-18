"""将逐题审阅笔记与已保存的真实回答合并，生成可追溯的分析附表。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .core import write_json


def build(experiment, notes_path, output):
    root = Path(experiment)
    notes = json.loads(Path(notes_path).read_text(encoding='utf-8'))
    groups = {}
    for method, relative in [('LC', 'full'), ('RAG', 'rag/ratio_0.5'), ('压缩', 'llmlingua2/ratio_0.5')]:
        path = root / relative
        groups[method] = {r['id']: (r, json.loads((path / r['artifact']).read_text(encoding='utf-8'))) for r in map(json.loads, (path / 'results.jsonl').read_text(encoding='utf-8').splitlines())}
    ids = list(groups['LC'])
    if len(notes) != len(ids) or [n['number'] for n in notes] != list(range(1, len(ids) + 1)):
        raise ValueError('Notes must cover each question in original order')
    counts = {}
    for name in ['RAG', '压缩']:
        diffs = [groups[name][qid][0]['scores']['token_f1'] - groups['LC'][qid][0]['scores']['token_f1'] for qid in ids]
        counts[name] = {'f1_above_LC': sum(d > 1e-9 for d in diffs), 'f1_below_LC': sum(d < -1e-9 for d in diffs), 'f1_equal_LC': sum(abs(d) <= 1e-9 for d in diffs)}
    parts = ['# 修正后31题：逐题审阅附表\n', f'实验：`{root.as_posix()}`。下列判断依据保存的回答、参考标注与实际模型输入；词面分数与内容判断分开记录。\n', '标签允许多选，不代表互斥错误类别。\n']
    records = []
    for note, qid in zip(notes, ids):
        row, artifact = groups['LC'][qid]
        parts.extend([f'## {note["number"]:02d}. {artifact["question"]}\n', f'问题 ID：`{qid}`；文档：`{row["document_id"]}`。\n', '**参考答案**：' + ' / '.join(artifact['references']['answers']).replace('\n', ' ') + '\n', '| 方法 | 实际回答 | F1 |\n| --- | --- | ---: |'])
        for method, group in groups.items():
            r = group[qid][0]
            answer = r['answer'].replace('|', '\\|').replace('\n', ' ')
            parts.append(f'| {method} | {answer} | {r["scores"]["token_f1"] * 100:.2f}% |')
        parts.extend(['\n**标签**：' + '、'.join(note['tags']) + '。\n', '**审阅**：' + note['note'] + '\n'])
        records.append({'id': qid, 'document_id': row['document_id'], **note})
    Path(output).write_text('\n'.join(parts), encoding='utf-8')
    stats = {'question_count': len(ids), 'pairwise_f1_counts': counts, 'tag_counts_nonexclusive': dict(Counter(tag for note in notes for tag in note['tags'])), 'reviews': records}
    write_json(root / 'question_review.json', stats)
    print(json.dumps({k: v for k, v in stats.items() if k != 'reviews'}, ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--notes', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    build(args.experiment, args.notes, args.output)


if __name__ == '__main__':
    main()
