"""Offline paired document bootstrap and result integrity analysis; no API calls."""
import json
from pathlib import Path
from collections import Counter
import numpy as np

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    args = parser.parse_args()
    root = Path(args.experiment)
    groups = {}
    integrity = {}
    for p in sorted(root.glob('*/**/results.jsonl')):
        name = p.parent.relative_to(root).as_posix()
        rows = [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
        detail = {r['id']: r for r in json.loads((p.parent/'qasper_official/per_question.json').read_text())}
        groups[name] = {r['id']: {**r, 'f1': detail[r['id']]['official_answer_f1']} for r in rows}
        check = Counter()
        for r in rows:
            a = json.loads((p.parent/r['artifact']).read_text(encoding='utf-8'))
            s = a['selection']
            check['budget_violations'] += r['document_tokens'] > r['budget_tokens']
            check['missing_context'] += not s['text'].strip()
            if r['method'] == 'llmlingua2':
                check['body_changed'] += ''.join(b['text'] for b in s['visible_blocks']) != s['unmarked_compressed_text']
            golds = [e['texts'] for e in a['references']['evidence'] if e.get('texts')]
            visible = {b['id'] for b in s['visible_blocks']}
            sources = {b['text']: b['id'] for b in a['source_blocks']}
            recalls = [sum(sources.get(t) in visible for t in g)/len(g) for g in golds]
            r['gold_visible_recall'] = max(recalls) if recalls else None
        integrity[name] = dict(check)

    base = groups['full']
    ids = sorted(base)
    docs = sorted({r['document_id'] for r in base.values()})
    docids = {d: [q for q in ids if base[q]['document_id'] == d] for d in docs}
    rng = np.random.default_rng(42)
    samples = rng.integers(0,len(docs),size=(2000,len(docs)))
    def paired(a,b,subset=None):
        chosen = ids if subset is None else subset
        sums = np.array([sum(a[q]['f1']-b[q]['f1'] for q in docids[d] if q in chosen) for d in docs])
        counts = np.array([sum(q in chosen for q in docids[d]) for d in docs])
        denom = counts[samples].sum(axis=1)
        boots = sums[samples].sum(axis=1)[denom>0]/denom[denom>0]
        return {'n':len(chosen),'difference':sum(a[q]['f1']-b[q]['f1'] for q in chosen)/len(chosen),
                'ci95':np.quantile(boots,[.025,.975]).tolist()}
    comparisons = {}
    for b in (1024,2048,4096):
        comp,rag = groups[f'llmlingua2/tokens_{b}'],groups[f'rag/tokens_{b}']
        common = [q for q in ids if comp[q]['status']==rag[q]['status']=='ok']
        comparisons[str(b)] = {'compression_minus_rag':paired(comp,rag),
                               'compression_minus_full':paired(comp,base),
                               'rag_minus_full':paired(rag,base),
                               'common_success_only':paired(comp,rag,common),
                               'compression_missing_answer_best_possible':sum(r['f1'] if r['status']=='ok' else 1 for r in comp.values())/len(ids)}
    truncated = [r for g in groups.values() for r in g.values() if r['status']=='truncated']
    allrows = [r for g in groups.values() for r in g.values()]
    summary = {'integrity':integrity,'identical_sample_ids':all(set(g)==set(ids) for g in groups.values()),
               'comparisons':comparisons,'truncated_count':len(truncated),
               'truncated_all_2048':all(r['usage']['completion_tokens']==2048 for r in truncated),
               'truncated_empty_content':sum(not r.get('raw_response','').strip() for r in truncated),
               'truncated_unique_questions':len({r['id'] for r in truncated}),
               'truncated_usage':sum(r['usage']['total_tokens'] for r in truncated),
               'total_usage':{k:sum(r.get('usage',{}).get(k,0) for r in allrows) for k in ('prompt_tokens','completion_tokens','total_tokens')},
               'failure_best_possible':{k:sum(r['f1'] if r['status']=='ok' else 1 for r in g.values())/161 for k,g in groups.items()}}
    summary['truncation_by_question'] = Counter(r['id'] for r in truncated)
    summary['rejection'] = {k: {'unanswerable':sum(r['answer'].upper()=='UNANSWERABLE' for r in g.values()),
                              'success_mean_reasoning':float(np.mean([r['usage']['completion_tokens_details']['reasoning_tokens'] for r in g.values() if r['status']=='ok']))} for k,g in groups.items()}
    (root/'offline_analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
