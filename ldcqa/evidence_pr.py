"""从Qasper已有预测补算证据Precision/Recall，不生成新回答。"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .core import write_json
from .evaluate_qasper import official_module, read_gold


def paragraph_pr(prediction, reference):
    """沿用官方F1的原段落字符串交集及列表长度分母。"""
    if not prediction and not reference:
        return 1.0, 1.0, 1.0
    common = len(set(prediction) & set(reference))
    precision = common / len(prediction) if prediction else 0.0
    recall = common / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score_group(folder, references, official):
    ids = json.loads((folder/'sample_ids.json').read_text(encoding='utf-8'))['evaluated']
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= references.keys():
        raise ValueError('Expected unique evaluated IDs present in Qasper gold')
    rows = {}
    for line in (folder/'results.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['id'] in rows or row['id'] not in ids or row.get('mode') == 'mock':
            raise ValueError('Unexpected, duplicate or mock prediction')
        if row.get('evidence_output_version') != 'paragraph-ids-v1':
            raise ValueError('Expected existing evidence-output predictions')
        rows[row['id']] = row
    details = []
    official_predictions = {}
    for qid in ids:
        row = rows.get(qid)
        evidence = row.get('predicted_evidence', []) if row else []
        if not isinstance(evidence, list) or any(not isinstance(t,str) for t in evidence):
            raise ValueError('Expected original paragraph strings')
        if row is None:
            p,r,f,index = 0.0,0.0,0.0,None
        else:
            # 三个指标使用同一个F1最优标注；并列时保留原始标注顺序。
            candidates = [paragraph_pr(evidence,ref['evidence']) for ref in references[qid]]
            index = max(range(len(candidates)),key=lambda i:candidates[i][2])
            p,r,f = candidates[index]
            official_predictions[qid] = {'answer':row.get('answer',''),'evidence':evidence}
        details.append({'id':qid,'status':row.get('status') if row else 'missing',
                        'precision':p,'recall':r,'f1':f,'reference_index':index,
                        'predicted_paragraph_count':len(evidence),
                        'matched_reference_paragraph_count':len(references[qid][index]['evidence']) if index is not None else None,
                        'empty_empty_match':index is not None and not evidence and not references[qid][index]['evidence']})
    reference_subset = {qid:references[qid] for qid in ids}
    expected = official.evaluate(reference_subset,official_predictions)['Evidence F1']
    actual = mean(d['f1'] for d in details)
    if abs(expected-actual)>1e-12:
        raise ValueError('Evidence F1 differs from official evaluator')
    return {'n':len(ids),'precision':mean(d['precision'] for d in details),
            'recall':mean(d['recall'] for d in details),'evidence_f1':actual,
            'official_f1_verified':True,'missing_predictions':len(ids)-len(rows),
            'empty_empty_matches':sum(d['empty_empty_match'] for d in details)}, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments',nargs='+',required=True)
    parser.add_argument('--gold',default='data/qasper/raw/qasper-dev-v0.3.json')
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    official,source = official_module()
    references = official.get_answers_and_evidence(read_gold(args.gold),True)
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    summary,details,table = {},{},[]
    for experiment in args.experiments:
        root = Path(experiment)
        paths = sorted(root.glob('*/**/results.jsonl'))
        if not paths:
            raise ValueError('No result groups found: '+str(root))
        for path in paths:
            key = root.name+'/'+path.parent.relative_to(root).as_posix()
            report,rows = score_group(path.parent,references,official)
            summary[key],details[key] = report,rows
            table.append({'group':key,**report})
    write_json(out/'metrics.json',{'definition':'Macro mean over fixed questions; select one max-Evidence-F1 reference per question, ties follow annotation order; text evidence only. Missing predictions score zero; empty prediction and empty reference score P=R=F1=1, matching official F1 convention. Scores use recorded predictions, including failures; these are supplementary P/R, not official named metrics.',
                                 'evaluator_sha256':source['script_sha256'],'groups':summary})
    write_json(out/'per_question.json',details)
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    for row in table:
        print(f'{row["group"]}: P={row["precision"]:.6f}, R={row["recall"]:.6f}, F1={row["evidence_f1"]:.6f}')


if __name__ == '__main__':
    main()
