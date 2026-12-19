"""离线核对跨方法、跨预算变化，导出人工分析所需的原文和实际输入。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .core import write_json


CASES = [
    ('58ee0cbf1d8e3711c617b1cd3d7aca8620e26187', ['P0028']),
    ('33554065284110859a8ea3ca7346474ab2cab100', ['P0040']),
    ('6bbbb9933aab97ce2342200447c6322527427061', ['P0045','P0053']),
    ('b06512c17d99f9339ffdab12cedbc63501ff527e', ['P0039']),
    ('111afb77cfbf4c98e0458606378fa63a0e965e36', ['P0066']),
    ('6b6d498546f856ac20958f666fc3fd55811347e2', ['P0022','P0023','P0024','P0026']),
    ('899ed05c460bf2aa0aa65101cad1986d4f622652', ['P0029']),
    ('de3b1145cb4111ea2d4e113f816b537d052d9814', ['P0012','P0013','P0014']),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--gold', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, out = Path(args.experiment), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for p in sorted(root.glob('*/**/results.jsonl')):
        details = {r['id']: r for r in json.loads((p.parent/'qasper_official/per_question.json').read_text(encoding='utf-8'))}
        groups[p.parent.relative_to(root).as_posix()] = {
            r['id']: {**r, 'official': details[r['id']], 'folder': p.parent}
            for r in map(json.loads,p.read_text(encoding='utf-8').splitlines())}
    raw = json.loads(Path(args.gold).read_text(encoding='utf-8'))
    references = {q['question_id']: [a['answer'] for a in q['answers']]
                  for paper in raw.values() for q in paper['qas']}

    def artifact(row):
        return json.loads((row['folder']/row['artifact']).read_text(encoding='utf-8'))

    def transition(a,b):
        counts = Counter()
        for q in a:
            delta = b[q]['official']['official_answer_f1']-a[q]['official']['official_answer_f1']
            counts['improved' if delta>1e-9 else ('worsened' if delta < -1e-9 else 'unchanged')] += 1
        return dict(counts)

    stats = {'definition': 'Improved/worsened refer to official lexical Answer F1, not manual semantic correctness.',
             'rag_to_compression_1024': transition(groups['rag/tokens_1024'],groups['llmlingua2/tokens_1024']),
             'budget_changes': {}, 'source_paragraph_visibility': {}}
    for method in ('rag','llmlingua2'):
        for budget in (2048,4096):
            stats['budget_changes'][f'{method}:1024_to_{budget}'] = transition(groups[f'{method}/tokens_1024'],groups[f'{method}/tokens_{budget}'])
    for name, rows in groups.items():
        counts = Counter()
        for q,r in rows.items():
            a = artifact(r)
            sources = {b['text']: b['id'] for b in a['source_blocks']}
            visible = {b['id'] for b in a['selection']['visible_blocks']}
            evidence_sets = [ref.get('evidence',[]) for ref in references[q] if not ref.get('unanswerable')]
            evidence_sets = [s for s in evidence_sets if s and all(t in sources for t in s)]
            if not evidence_sets:
                continue
            counts['questions_with_fully_mappable_text_evidence_annotation'] += 1
            if any(all(sources[t] in visible for t in s) for s in evidence_sets):
                counts['all_reference_paragraph_ids_visible'] += 1
                counts['visible_but_answer_f1_zero'] += r['official']['official_answer_f1']==0
        stats['source_paragraph_visibility'][name] = dict(counts)
    stats['visibility_definition'] = 'An original paragraph ID is visible when ANY of its text survives. This does not establish that gold answer facts survive. Uses best-covered fully mappable nonempty text annotation; denominator is limited accordingly.'
    write_json(out/'cause_statistics.json',stats)
    snapshots = []
    for q,pids in CASES:
        full = artifact(groups['full'][q])
        snapshots.append({'question_id':q, 'document_id':groups['full'][q]['document_id'],
                          'question':full['question'], 'reference_annotations':references[q],
                          'source_blocks':[b for b in full['source_blocks'] if b['id'] in pids],
                          'methods':{name:{'answer':rows[q]['answer'],'status':rows[q]['status'],
                                           'answer_f1':rows[q]['official']['official_answer_f1'],
                                           'predicted_evidence_ids':rows[q]['predicted_evidence_ids'],
                                           'source_artifact':str(rows[q]['folder']/rows[q]['artifact']),
                                           'visible_blocks':[b for b in artifact(rows[q])['selection']['visible_blocks'] if b['id'] in pids]}
                                     for name,rows in groups.items()}})
    write_json(out/'case_snapshots.json',snapshots)
    # 内容分类取自逐例审阅记录，程序只核验运行失败与官方分数，不自动猜原因。
    annotation_path = out/'case_annotations.json'
    annotations = json.loads(annotation_path.read_text(encoding='utf-8')) if annotation_path.exists() else []
    manual = {(a['group'],a['question_id']):a for a in annotations}
    ledger = []
    for name,rows in groups.items():
        for q,r in rows.items():
            annotation = manual.get((name,q))
            category,review = 'unreviewed','pending_content_review'
            observation = '未逐项判定内容原因；F1不足1不自动代表事实错误。'
            if r['status']=='truncated':
                category,review = 'output_truncated','verified_from_response'
                observation = 'finish_reason=length，输出额度用尽；不判定缺失答案原本能否正确生成。'
            elif r['status']=='format_error':
                category,review = 'format_error','verified_from_response'
                observation = 'answer为列表而非提示要求的字符串。'
            elif annotation:
                category,review = annotation['primary_category'],annotation['review_status']
                observation = annotation['observation']
            elif r['official']['official_answer_f1']==1:
                category,review = 'full_score_unreviewed','automatic_score_only'
                observation = '官方F1满分，未独立判定其推理与全部证据正确性。'
            ledger.append({'group':name,'question_id':q,'document_id':r['document_id'],
                           'run_status':r['status'],'official_answer_f1':r['official']['official_answer_f1'],
                           'review_status':review,'primary_category':category,'observation':observation})
    with (out/'review_ledger.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    write_json(out/'review_summary.json',{
        'unit':'question × method × budget; LC once', 'total_rows':len(ledger),
        'primary_category_counts':dict(Counter(r['primary_category'] for r in ledger)),
        'manual_case_questions':len({a['question_id'] for a in annotations}),
        'manual_reviewed_rows':len(annotations),
        'definition':'内容分类不代表总体原因频率；满分记录不等于已独立审阅语义正确性。'})
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
