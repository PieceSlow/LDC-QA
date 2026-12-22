"""从已完成的官方评分和成本记录画图，不调用问答服务。"""
import argparse
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--additional-experiment', action='append', default=[])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
                         'font.size': 10, 'savefig.dpi': 180})
    root, out = Path(args.experiment), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    paths = sorted(root.glob('*/**/results.jsonl'))
    for extra in args.additional_experiment:
        paths.extend(sorted(Path(extra).glob('*/**/results.jsonl')))
    for path in paths:
        rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
        metric = json.loads((path.parent/'qasper_official/metrics.json').read_text(encoding='utf-8'))
        costs = json.loads((path.parent/'costs.json').read_text(encoding='utf-8'))
        n = len(rows)
        group = Path(os.path.relpath(path.parent, root)).as_posix()
        record = {'group': group, 'method': rows[0]['method'],
                  'budget': rows[0]['token_budget'], 'n': n, 'answer_f1': metric['answer_f1']*100,
                  'evidence_f1': metric['evidence_f1']*100,
                  'mean_document_tokens': sum(r['document_tokens'] for r in rows)/n,
                  'mean_input_tokens': sum(r['usage']['prompt_tokens'] for r in rows)/n,
                  'mean_output_tokens': sum(r['usage']['completion_tokens'] for r in rows)/n,
                  'mean_reasoning_tokens': sum(r['usage']['completion_tokens_details']['reasoning_tokens'] for r in rows)/n,
                  'selection_seconds_per_question': costs['selection_total_seconds']/n,
                  'generation_seconds_per_question': costs['generation_total_seconds']/n,
                  'truncation_percent': sum(r['status']=='truncated' for r in rows)/n*100}
        record['mean_total_tokens'] = record['mean_input_tokens']+record['mean_output_tokens']
        records.append(record)
    with (out/'plot_data.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    full = next(r for r in records if r['method']=='full')
    methods = [('rag','RAG','#2474b5','o'), ('llmlingua2','压缩','#d46a2e','s')]
    if any(r['method'] == 'longllmlingua' for r in records):
        methods.append(('longllmlingua', 'LongLLMLingua', '#3a9660', '^'))
    fig, axes = plt.subplots(1,2,figsize=(12,4.8))
    for ax, xkey, xlabel in [(axes[0],'mean_document_tokens','实际文档长度（本地 token / 题）'),
                             (axes[1],'mean_total_tokens','服务端实际输入＋输出（token / 题，含推理）')]:
        for method, label, color, marker in methods:
            points = sorted((r for r in records if r['method']==method),key=lambda r:r['budget'])
            ax.plot([r[xkey] for r in points],[r['answer_f1'] for r in points],label=label,color=color,marker=marker,lw=1.6)
            for r in points:
                ax.annotate(str(r['budget']), (r[xkey],r['answer_f1']),xytext=(4,7 if method=='rag' else -15),textcoords='offset points',fontsize=9)
        ax.scatter([full[xkey]],[full['answer_f1']],marker='*',s=140,color='#343434',label='LC（全文）',zorder=5)
        ax.set(xlabel=xlabel,ylabel='官方 Answer F1（%）')
        ax.margins(y=.14)
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('50篇 / 161题：实际成本与回答质量（越靠左上越好）')
    fig.text(.5,.01,'标注数字为文档预算上限；所有失败均计入。点之间连线仅便于观察，不代表连续测量或统计显著性。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    for ext in ('png','pdf'):
        fig.savefig(out/f'cost_quality.{ext}')
    plt.close(fig)
    ordered = [full]+[r for m, _, _, _ in methods for r in sorted(
        (r for r in records if r['method'] == m), key=lambda r: r['budget'])]
    names = {m: name for m, name, _, _ in methods}
    labels = ['LC'] + [names[r['method']].replace('LongLLMLingua', 'LongLLM\nLingua') + '\n' + str(r['budget']) for r in ordered[1:]]
    x = np.arange(len(ordered))
    fig, axes = plt.subplots(1,2,figsize=(16 if args.additional_experiment else 12,5.4))
    bottom = np.zeros(len(ordered))
    for key, label, color in [('mean_input_tokens','输入','#5796c5'),('mean_reasoning_tokens','推理','#e5a052')]:
        vals = np.array([r[key] for r in ordered]); axes[0].bar(x,vals,bottom=bottom,label=label,color=color); bottom+=vals
    final = [r['mean_output_tokens']-r['mean_reasoning_tokens'] for r in ordered]
    axes[0].bar(x,final,bottom=bottom,label='其他输出',color='#7fb58a')
    selection = np.array([r['selection_seconds_per_question'] for r in ordered])
    generation = np.array([r['generation_seconds_per_question'] for r in ordered])
    axes[1].bar(x,selection,label='文档处理（按本批题数摊销）',color='#5796c5')
    axes[1].bar(x,generation,bottom=selection,label='API等待（含失败）',color='#e5a052')
    axes[0].set_ylabel('服务端 token / 题')
    axes[1].set_ylabel('秒 / 题')
    for ax in axes:
        ax.set_xticks(x,labels); ax.legend(fontsize=8); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('成本分解：更短的输入不一定带来更少的推理或更短的总耗时')
    timing_note = ('旧基线为 CPU，LongLLMLingua 为 TITAN RTX；未含模型加载。跨设备耗时需结合设备解释。'
                   if args.additional_experiment else
                   '耗时为本次CPU串行运行实测，未含模型加载；压缩1024含一次1550秒异常处理，不能据此推断稳定速度。')
    fig.text(.5,.01,timing_note,ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    for ext in ('png','pdf'):
        fig.savefig(out/f'cost_breakdown.{ext}')
    plt.close(fig)
    print('Saved charts and plot_data.csv to',out)


if __name__ == '__main__':
    main()
