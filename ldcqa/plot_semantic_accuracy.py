"""用完整的两套语义评分与已有成本表生成 Accuracy 图。"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_scores(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        data = json.load(stream)
    return {Path(k).resolve(): v['questions'] for k, v in data['groups'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('original', 'revised', 'experiment', 'costs', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--additional-original', type=Path)
    parser.add_argument('--additional-revised', type=Path)
    args = parser.parse_args()
    original, revised = read_scores(args.original), read_scores(args.revised)
    for target, path in ((original, args.additional_original), (revised, args.additional_revised)):
        if path:
            extra = read_scores(path)
            if target.keys() & extra.keys():
                raise ValueError('Duplicate score groups')
            target.update(extra)
    with args.costs.open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    groups = {(args.experiment / r['group']).resolve() for r in rows}
    if groups != original.keys() or groups != revised.keys():
        raise ValueError('Expected matching baseline groups')
    for row in rows:
        group = (args.experiment / row['group']).resolve()
        ids = set(json.loads((group / 'sample_ids.json').read_text())['evaluated'])
        if len(ids) != int(row['n']) or original[group].keys() != ids or revised[group].keys() != ids:
            raise ValueError('Scores and cost denominator differ')
        for label, source in [('original', original), ('revised', revised)]:
            hits = sum(v['earned'] == v['possible'] for v in source[group].values())
            row[label + '_correct'] = hits
            row[label + '_accuracy'] = 100 * hits / len(ids)
            row[label + '_mean_semantic_percent'] = 100 * sum(
                v['earned'] / v['possible'] for v in source[group].values()) / len(ids)
        row['gained_full_credit'] = sum(original[group][k]['score'] < 1 and revised[group][k]['score'] == 1 for k in ids)
        row['lost_full_credit'] = sum(original[group][k]['score'] == 1 and revised[group][k]['score'] < 1 for k in ids)
        row['seconds_per_question'] = float(row['selection_seconds_per_question']) + float(row['generation_seconds_per_question'])
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / 'accuracy_cost.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True, sharex='col')
    fig.subplots_adjust(left=.09, right=.98, bottom=.17, top=.81, hspace=.15, wspace=.13)
    fig.suptitle('Qasper 长文档问答：回答正确率与成本', fontsize=17, y=.97)
    methods = {'full': ('LC 全文', '#343434'), 'rag': ('RAG', '#2474b5'),
               'llmlingua2': ('LLMLingua-2', '#c45e2c')}
    if any(r['method'] == 'longllmlingua' for r in rows):
        methods['longllmlingua'] = ('LongLLMLingua', '#3a9660')
    markers = {'': '*', '1024': 'o', '2048': 's', '4096': '^'}
    legend = [Line2D([], [], color=color, lw=2, label=name) for name, color in methods.values()]
    legend += [Line2D([], [], color='#666', marker=m, ls='none', label=b or '全文')
               for b, m in markers.items()]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5,.922), ncol=7, frameon=False)
    columns = [('mean_document_tokens', '文档输入量', '本地计数（token / 题）'),
               ('mean_total_tokens', '问答服务用量', '输入＋输出，含推理（token / 题）'),
               ('seconds_per_question', '问答耗时', '文档处理＋生成等待（秒 / 题）')]
    for index, (axis_row, label) in enumerate(zip(axes, ('original', 'revised'))):
        for ax, (key, title, xlabel) in zip(axis_row, columns):
            for method, (_, color) in methods.items():
                points = sorted((r for r in rows if r['method'] == method), key=lambda r: int(r['budget'] or 0))
                x = [float(r[key]) for r in points]
                y = [r[label + '_accuracy'] for r in points]
                ax.plot(x, y, color=color, lw=1.4)
                for a, b, row in zip(x, y, points):
                    ax.scatter(a, b, marker=markers[row['budget']], color=color, edgecolor='white',
                               linewidth=.5, s=105 if method=='full' else 48, zorder=3)
            if index == 0:
                ax.set_title(title, fontsize=12)
            else:
                ax.set_xlabel(xlabel)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.grid(axis='y', alpha=.22)
            ax.spines[['top','right']].set_visible(False)
        axis_row[0].set_ylabel(('原参考' if index == 0 else '项目修订参考') + ' · Accuracy（%）')
    note = '每点 161 题，4/4 分计为答对。旧基线为 CPU，LongLLMLingua 为 TITAN RTX；耗时未含模型加载。'
    fig.text(.09,.045,note if args.additional_original else
             '每点 161 题，4/4 分计为答对。成本取自基线实验；压缩 1024 的原始耗时含一次约 1550 秒的异常记录。',fontsize=9)
    for ext in ('pdf','png'):
        fig.savefig(args.output / ('cost_accuracy.' + ext), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
