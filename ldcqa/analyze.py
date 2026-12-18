"""离线复核已保存的实验结果，输出质量、截断、成本和配对样本统计。"""
import argparse
import json
from pathlib import Path

from .core import response_status, write_json


def analyze(root):
    root = Path(root)
    groups = {}
    records = {}
    for path in sorted(root.glob('*/**/results.jsonl')):
        name = path.parent.relative_to(root).as_posix()
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows:
            continue
        mock = rows[0].get('mode') == 'mock'
        valid = [r for r in rows if r['status'] == 'ok' and response_status(r, mock) == 'ok']
        mean = lambda rs, fn: sum(fn(r) for r in rs) / len(rs) if rs else None
        manifest = json.loads((path.parent / 'manifest.json').read_text(encoding='utf-8'))
        costs = json.loads((path.parent / 'costs.json').read_text(encoding='utf-8'))
        scored = [r for r in rows if 'scores' in r]
        group = {
            'attempts': len(rows), 'valid_completed': len(valid),
            'truncated': sum(r.get('finish_reason') == 'length' for r in rows),
            'empty_answers': sum(not r.get('answer', '').strip() for r in rows),
            'request_errors': sum(r['status'] in ('error', 'budget_error') for r in rows),
            'truncated_ids': [r['id'] for r in rows if r.get('finish_reason') == 'length'],
            'mean_document_tokens_local': mean(rows, lambda r: r.get('document_tokens', 0)),
            'mean_budget_utilization': mean(rows, lambda r: r.get('document_tokens', 0) / r['budget_tokens']),
            'prompt_tokens_api_total': sum(r.get('usage', {}).get('prompt_tokens', 0) for r in rows),
            'completion_tokens_api_total': sum(r.get('usage', {}).get('completion_tokens', 0) for r in rows),
            'reasoning_tokens_api_total': sum(r.get('usage', {}).get('completion_tokens_details', {}).get('reasoning_tokens', 0) for r in rows),
            'generation_seconds_total': sum(r.get('generation_seconds', 0) for r in rows),
            'model_load_seconds': manifest.get('model_load_seconds'),
            'wall_seconds': manifest.get('wall_seconds'),
            'preprocess_seconds_total': sum(item['seconds'] for key in ('rag_documents', 'rag_queries', 'compression_documents_per_budget') for item in costs.get(key, [])),
            'mean_scores_observed_including_truncation': {k: mean(scored, lambda r: r['scores'][k]) for k in ('em', 'token_f1')},
            'mean_scores_valid_only': {k: mean([r for r in valid if 'scores' in r], lambda r: r['scores'][k]) for k in ('em', 'token_f1')},
        }
        groups[name] = group
        records[name] = {r['id']: r for r in valid}
    shared = sorted(set.intersection(*(set(rs) for rs in records.values()))) if records else []
    paired = {name: {k: sum(rs[qid]['scores'][k] for qid in shared) / len(shared) if shared and all('scores' in rs[qid] for qid in shared) else None for k in ('em', 'token_f1')} for name, rs in records.items()}
    result = {'experiment': str(root), 'groups': groups, 'all_groups_valid_shared_ids': shared,
              'all_groups_valid_shared_count': len(shared), 'paired_valid_scores': paired,
              'note': 'Observed scores include incomplete answers. Valid-only means use different subsets unless paired. These are generic EM/F1, not the official Qasper evaluator.'}
    # 只新增分析文件，不修改原始逐题结果或原来的汇总。
    write_json(root / 'analysis.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.experiment), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
