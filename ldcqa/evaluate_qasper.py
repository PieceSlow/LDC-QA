"""使用原样保存的 Qasper 官方脚本，离线评估已有问答结果。"""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

from .core import response_status, write_json


def official_module():
    """只从仓库固定路径载入脚本，核对来源指纹，不执行下载内容的命令行。"""
    folder = Path(__file__).resolve().parent.parent / 'third_party/qasper'
    path = folder / 'qasper_evaluator.py'
    source = json.loads((folder / 'source.json').read_text(encoding='utf-8'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != source['script_sha256']:
        raise ValueError('Official evaluator hash differs from recorded upstream source')
    spec = importlib.util.spec_from_file_location('qasper_official', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def read_gold(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def evaluate_group(group, gold_data, module, source, text_evidence_only=False):
    """按本组原先记录的评测样本限定金标范围，缺失预测仍计零分。"""
    group = Path(group)
    ids = json.loads((group / 'sample_ids.json').read_text(encoding='utf-8'))['evaluated']
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Evaluated sample IDs must be nonempty and unique')
    wanted = set(ids)
    subset = {}
    for paper_id, paper in gold_data.items():
        questions = [qa for qa in paper['qas'] if qa['question_id'] in wanted]
        if questions:
            subset[paper_id] = {**paper, 'qas': questions}
    references = module.get_answers_and_evidence(subset, text_evidence_only)
    if set(references) != wanted:
        raise ValueError('Some evaluated question IDs are absent from original Qasper gold')
    # 直接使用原始多标注数据，避免转换过程丢失答案类型或不可回答标注。
    rows = [json.loads(line) for line in (group / 'results.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    predictions = {}
    details = []
    valid_count = 0
    evidence_rows = 0
    for row in rows:
        qid = row['id']
        if qid not in wanted or qid in predictions:
            raise ValueError('Unexpected or duplicate prediction ID: ' + qid)
        if row.get('mode') == 'mock':
            raise ValueError('Mock results cannot be scored as official predictions')
        answer = row.get('answer', '')
        if not isinstance(answer, str):
            raise ValueError('Predicted answer must be a string')
        state = response_status(row) if row['status'] == 'ok' else row['status']
        valid_count += int(state == 'ok')
        evidence = row.get('predicted_evidence', [])
        if not isinstance(evidence, list) or not all(isinstance(p, str) for p in evidence):
            raise ValueError('Predicted evidence must contain original paragraph strings')
        evidence_rows += int(row.get('evidence_output_version') == 'paragraph-ids-v1')
        predictions[qid] = {'answer': answer, 'evidence': evidence}
        candidates = [(module.token_f1_score(answer, ref['answer']), ref['type']) for ref in references[qid]]
        best_f1, best_type = max(candidates, key=lambda x: x[0])
        details.append({'id': qid, 'status': state, 'official_answer_f1': best_f1,
                        'official_evidence_f1': max(module.paragraph_f1_score(evidence, ref['evidence']) for ref in references[qid]) if row.get('evidence_output_version') else None,
                        'official_best_reference_type': best_type,
                        'reference_types': sorted({ref['type'] for ref in references[qid]}),
                        'generic_token_f1': row.get('scores', {}).get('token_f1')})
    result = module.evaluate(references, predictions)
    # 保存可直接交给官方命令行的文件，便于独立核验。
    target = group / 'qasper_official'
    target.mkdir(exist_ok=True)
    write_json(target / 'gold_subset.json', subset)
    with (target / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for qid, value in predictions.items():
            stream.write(json.dumps({'question_id': qid, 'predicted_answer': value['answer'], 'predicted_evidence': value['evidence']}, ensure_ascii=False) + '\n')
    write_json(target / 'per_question.json', details)
    report = {'evaluator': 'Qasper official v0.3', 'evaluator_sha256': source['script_sha256'],
              'evaluated_question_count': len(ids), 'prediction_count': len(predictions),
              'valid_completed_count': valid_count, 'missing_predictions': result['Missing predictions'],
              'answer_f1': result['Answer F1'], 'answer_f1_by_type': result['Answer F1 by type'],
              'best_reference_type_counts': dict(Counter(item['official_best_reference_type'] for item in details)),
              'answer_type_assignment': 'Official evaluator uses the type of the highest-F1 reference; ties follow original annotation order.',
              'evidence_evaluation': 'official paragraph F1' if evidence_rows else 'not_available: legacy answer-only predictions',
              'evidence_output_rows': evidence_rows,
              'scope': 'Recorded evaluated subset; all predictions, including incomplete or empty answers, are scored. Missing predictions score zero.',
              'text_evidence_only': text_evidence_only}
    if evidence_rows:
        if evidence_rows != len(rows):
            raise ValueError('Cannot mix legacy answer-only results with evidence-output results')
        report['evidence_f1'] = result['Evidence F1']
    write_json(target / 'metrics.json', report)
    return report


def evaluate_experiment(experiment, gold_path, text_evidence_only=False):
    root = Path(experiment)
    module, source = official_module()
    gold = read_gold(gold_path)
    groups = {}
    for path in sorted(root.glob('*/**/results.jsonl')):
        groups[path.parent.relative_to(root).as_posix()] = evaluate_group(path.parent, gold, module, source, text_evidence_only)
    if not groups:
        raise ValueError('No baseline result files found')
    report = {'gold_file_sha256': hashlib.sha256(Path(gold_path).read_bytes()).hexdigest(),
              'official_source': source, 'groups': groups}
    write_json(root / 'qasper_official_summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--gold', required=True, help='Original official Qasper JSON, not converted QA JSONL')
    parser.add_argument('--text-evidence-only', action='store_true')
    args = parser.parse_args()
    report = evaluate_experiment(args.experiment, args.gold, args.text_evidence_only)
    for name, metrics in report['groups'].items():
        print(f'{name}: official Answer F1={metrics["answer_f1"]:.6f}, n={metrics["evaluated_question_count"]}, missing={metrics["missing_predictions"]}')


if __name__ == '__main__':
    main()
