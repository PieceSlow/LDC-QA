"""读取四组已评分消融结果，生成配对统计和汇总图。全程离线。"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/qasper/processed/protocol-v1/qasper-dev-50-evidence.jsonl'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    opener = gzip.open if args.scores.suffix == '.gz' else open
    with opener(args.scores, 'rt', encoding='utf8') as stream:
        report = json.load(stream)
    scores = {Path(k).parent.name: v for k, v in report['groups'].items()}
    if set(scores) != set('ABCD'):
        raise ValueError('Expected four A/B/C/D groups')
    samples = [json.loads(line) for line in args.data.read_text(encoding='utf8').splitlines()]
    ids = [s['id'] for s in samples]
    records = {}
    summary = []
    for label in 'ABCD':
        folder = args.experiment / label / 'tokens_1024'
        rows = {r['id']: r for r in map(json.loads, (folder / 'results.jsonl').read_text(encoding='utf8').splitlines())}
        if set(rows) != set(ids) or set(scores[label]['questions']) != set(ids):
            raise ValueError('Question IDs differ')
        records[label] = rows
        metric = json.loads((folder / 'qasper_official/metrics.json').read_text(encoding='utf8'))
        summary.append({'group': label, 'n': len(ids), 'full_credit': sum(
            v['earned'] == 4 for v in scores[label]['questions'].values()),
            'accuracy': scores[label]['accuracy'], 'semantic_mean': scores[label]['mean_score'],
            'answer_f1': metric['answer_f1'], 'evidence_f1': metric['evidence_f1'],
            'truncated': sum(r['status'] == 'truncated' for r in rows.values()),
            'mean_document_tokens': sum(r['document_tokens'] for r in rows.values()) / len(ids)})
    common = [qid for qid in ids if all(records[x][qid]['status'] == 'ok' for x in 'ABCD')]
    for row in summary:
        row['common_ok_full_credit'] = sum(scores[row['group']]['questions'][qid]['earned'] == 4 for qid in common)
    docs = sorted({s['document_id'] for s in samples})
    counts = np.array([sum(s['document_id'] == doc for s in samples) for doc in docs])
    draws = np.random.default_rng(42).integers(0, len(docs), size=(2000, len(docs)))
    pairs = []
    for a, b in [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D'), ('A', 'D')]:
        diffs = {qid: int(scores[a]['questions'][qid]['earned'] == 4) -
                 int(scores[b]['questions'][qid]['earned'] == 4) for qid in ids}
        sums = np.array([sum(diffs[s['id']] for s in samples if s['document_id'] == doc) for doc in docs])
        bootstrap = 100 * sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        pairs.append({'comparison': a + '-' + b, 'difference_pp': 100 * sum(diffs.values()) / len(ids),
                      'ci95_pp': np.quantile(bootstrap, [.025, .975]).tolist(),
                      'wins': sum(v == 1 for v in diffs.values()), 'losses': sum(v == -1 for v in diffs.values()),
                      'common_ok_difference_pp': 100 * sum(diffs[qid] for qid in common) / len(common)})
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'groups': summary, 'paired': pairs, 'common_ok_n': len(common),
              'ci_protocol': 'document paired bootstrap 2000 seed42, unadjusted'}
    (args.output / 'statistics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    labels = ['A\n选段＋删词', 'B\n仅选段', 'C\n仅删词', 'D\n均关闭']
    colors = ['#3a9660', '#2474b5', '#d46a2e', '#888888']
    for ax, field, title in zip(axes, ['accuracy', 'answer_f1'], ['语义 Accuracy', '官方 Answer F1']):
        values = [100 * row[field] for row in summary]
        bars = ax.bar(labels, values, color=colors, width=.65)
        ax.bar_label(bars, fmt='%.2f', padding=3)
        ax.set(ylabel='%', title=title, ylim=(0, max(values) + 10))
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Qasper 问题感知消融 · 1,024 token 上限 · 161题')
    fig.text(.5, .02, 'Accuracy 使用项目修订参考，4/4计为答对。截断计零；实际输入长度另报。', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .92))
    for ext in ('png', 'pdf'):
        fig.savefig(args.output / ('ablation1024.' + ext), dpi=180)
    plt.close(fig)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
