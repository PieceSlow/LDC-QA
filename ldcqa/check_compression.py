"""不调用问答API，检查固定样本的真实压缩、预算和原段落对应关系。"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

from .core import read_jsonl, write_json
from .evidence import document_blocks


@contextmanager
def reuse_diagnostic_logits(model):
    """检查专用：相同模型输入复用真实输出，避免每个预算重复算词分数。

    不改变官方筛词、阈值或输出。检查期间的耗时不能作为正式性能结果。
    每篇文档检查完清空分数；正式实验的模型加载入口不使用这个功能。
    """
    if model.training:
        raise ValueError('Diagnostic output reuse requires evaluation mode')
    original = model.forward
    cache = {}
    stats = {'real_forward_calls': 0, 'reused_forward_calls': 0}

    def forward(*args, **kwargs):
        if args or set(kwargs) != {'input_ids', 'attention_mask'}:
            raise ValueError('Unexpected inputs for diagnostic output reuse')
        key = hashlib.sha256()
        for name in ('input_ids', 'attention_mask'):
            tensor = kwargs[name].detach().cpu().contiguous()
            key.update(str((name, str(tensor.dtype), tuple(tensor.shape))).encode())
            key.update(tensor.numpy().tobytes())
        fingerprint = key.hexdigest()
        if fingerprint not in cache:
            cache[fingerprint] = original(**kwargs)
            stats['real_forward_calls'] += 1
        else:
            stats['reused_forward_calls'] += 1
        return cache[fingerprint]

    model.forward = forward
    try:
        yield stats, cache
    finally:
        model.forward = original


def check(config_path, data_path, output_path):
    from .backends import LinguaCompressor, load_tokenizer
    from .baselines.base import BudgetError
    from .baselines.compression import Compression

    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    rows = read_jsonl(data_path)
    documents = {}
    for row in rows:
        entry = documents.setdefault(row['document_id'], {'sample': row, 'question_count': 0})
        entry['question_count'] += 1
    budgets = config['token_budgets']
    out = Path(output_path)
    if out.exists():
        raise ValueError('Choose a new diagnostic output directory')
    out.mkdir(parents=True)
    (out / 'artifacts').mkdir()
    write_json(out / 'config.json', config)
    tokenizer = load_tokenizer(config['reader'])
    backend = LinguaCompressor(config['compression'])
    summary = {'status': 'running', 'document_count': len(documents), 'question_count': len(rows),
               'budgets': budgets, 'model_source': backend.source,
               'purpose': 'Alignment and budget validation, not timing benchmark; no reader API calls.',
               'logits_reuse': 'Only identical token IDs and attention masks reuse real model outputs.',
               'groups': {str(b): {'attempted_documents': 0, 'passed_documents': 0,
                                  'alignment_failures': 0, 'budget_failures': 0, 'other_failures': 0,
                                  'attempted_questions': 0, 'passed_questions': 0} for b in budgets}}
    write_json(out / 'summary.json', summary)
    with (out / 'results.jsonl').open('w', encoding='utf-8') as stream:
        with reuse_diagnostic_logits(backend.model.model) as (stats, forward_cache):
            for index, (did, entry) in enumerate(documents.items(), 1):
                sample = entry['sample']
                blocks = document_blocks(sample['context'], sample.get('paragraphs'))
                # 保存官方原始输出；若对应失败，可以离线定位，无需再运行模型。
                raw_calls = []
                official_compress = backend.compress

                def capture(context, rate):
                    result = official_compress(context, rate)
                    raw_calls.append({'rate': rate, 'result': result})
                    return result

                backend.compress = capture
                try:
                    for budget in budgets:
                        raw_calls.clear()
                        strategy = Compression(tokenizer, backend, config['compression'])
                        start = time.perf_counter()
                        record = {'document_id': did, 'budget': budget,
                                  'question_count': entry['question_count']}
                        artifact = {'context': sample['context'], 'source_blocks': blocks}
                        try:
                            result = strategy.select(did, sample['context'], '', budget, paragraphs=blocks)
                            record.update(status='ok', actual_tokens=tokenizer.count(result['text']),
                                          attempts=len(result['attempts']),
                                          visible_paragraphs=len(result['visible_blocks']),
                                          content_preserved=''.join(b['text'] for b in result['visible_blocks']) == result['unmarked_compressed_text'])
                            if not record['content_preserved']:
                                raise ValueError('Mapping changed official output')
                            artifact['selection'] = result
                        except BudgetError as exc:
                            record.update(status='budget_error', error=str(exc))
                        except ValueError as exc:
                            record.update(status='alignment_error', error=str(exc))
                        except Exception as exc:
                            record.update(status='error', error_type=type(exc).__name__, error=str(exc))
                        record['diagnostic_seconds'] = time.perf_counter() - start
                        record['compression_calls'] = len(raw_calls)
                        artifact['raw_compressions'] = list(raw_calls)
                        name = hashlib.sha256(f'{did}:{budget}'.encode()).hexdigest() + '.json'
                        write_json(out / 'artifacts' / name, artifact)
                        record['artifact'] = 'artifacts/' + name
                        stream.write(json.dumps(record) + '\n')
                        stream.flush()
                        group = summary['groups'][str(budget)]
                        group['attempted_documents'] += 1
                        group['attempted_questions'] += entry['question_count']
                        if record['status'] == 'ok':
                            group['passed_documents'] += 1
                            group['passed_questions'] += entry['question_count']
                        else:
                            field = {'alignment_error': 'alignment_failures', 'budget_error': 'budget_failures'}.get(record['status'], 'other_failures')
                            group[field] += 1
                        group['success_rate_documents'] = group['passed_documents'] / group['attempted_documents']
                        group['success_rate_questions'] = group['passed_questions'] / group['attempted_questions']
                        summary['forward_calls'] = dict(stats)
                        write_json(out / 'summary.json', summary)
                        print(f'CHECK {index}/{len(documents)} {did} budget={budget}: {record["status"]}', flush=True)
                finally:
                    backend.compress = official_compress
                    forward_cache.clear()
    summary['status'] = 'completed'
    summary['meets_90_percent_per_budget'] = all(g['success_rate_documents'] >= .9 and g['success_rate_questions'] >= .9 for g in summary['groups'].values())
    write_json(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/matpool-deepseek.json')
    parser.add_argument('--data', default='data/qasper/processed/protocol-v1/qasper-dev-50-evidence.jsonl')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    result = check(args.config, args.data, args.output)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
