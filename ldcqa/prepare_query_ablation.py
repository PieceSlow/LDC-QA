"""用相同目标长度生成选段/删词问题感知的四组上下文，只做本地压缩。"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from importlib.metadata import version

from .backends import EstimatedTokenizer
from .baselines.base import BudgetError
from .baselines.longllmlingua import compress, load_engine, selection_key
from .core import write_json
from .evidence import document_blocks

VARIANTS = {'A': (True, True), 'B': (True, False),
            'C': (False, True), 'D': (False, False)}


def prepare_sample(sample, budget, tokenizer, engine, variants=None):
    variants = VARIANTS if variants is None else variants
    blocks = document_blocks(sample['context'], sample.get('paragraphs'))
    target = int(budget * 0.95)
    events = []
    selections = {}
    for attempt in range(4):
        selections = {}
        counts = []
        for label, (coarse, fine) in variants.items():
            engine.coarse_aware = coarse
            start = time.perf_counter()
            event = {'variant': label, 'attempt': attempt + 1, 'target': target}
            try:
                selection = compress(blocks, sample['question'], budget, tokenizer,
                                     engine, fine_aware=fine, target_token=target, max_attempts=1)
                selections[label] = selection
                event.update(status='ok', tokens=tokenizer.count(selection['text']))
            except BudgetError as exc:
                event.update(status='overflow', tokens=exc.trace[-1]['document_tokens'])
            finally:
                event['seconds'] = time.perf_counter() - start
                events.append(event)
            counts.append(event['tokens'])
        if len(selections) == len(variants):
            # 同一选段规则下，只改删词开关时，入选段与顺序必须相同。
            for x, y in (('A', 'B'), ('C', 'D')):
                if x not in selections or y not in selections:
                    continue
                if selections[x].get('selected_indices') != selections[y].get('selected_indices'):
                    raise ValueError('Paired paragraph selections differ')
            return blocks, selections, events
        target = max(1, min(target - 1, int(target * budget / max(counts) * 0.95)))
    raise BudgetError('Selected variants do not jointly satisfy the cap', events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'model-dir', 'output', 'model-revision'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--budget', type=int, default=1024)
    p.add_argument('--limit', type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    args = p.parse_args()
    out = Path(args.output)
    if args.budget < 1 or out.exists():
        p.error('positive budget and a new output directory are required')
    out.mkdir(parents=True)
    variants = {label: VARIANTS[label] for label in args.variants}
    tokenizer = EstimatedTokenizer({'tokenizer_encoding': 'cl100k_base'})
    samples = [json.loads(l) for l in Path(args.data).read_text(encoding='utf8').splitlines() if l.strip()]
    if args.limit:
        samples = samples[:args.limit]
    start = time.perf_counter()
    engine = load_engine(args.model_dir, args.device)
    import torch
    metadata = {'model_revision': args.model_revision, 'device': torch.cuda.get_device_name(),
                'load_seconds': time.perf_counter() - start,
                'packages': {k: version(k) for k in ('torch', 'transformers', 'llmlingua', 'tiktoken')},
                'input_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                'variants': variants, 'joint_target': True, 'budget': args.budget}
    bundles = {k: {'version': 1, 'method': 'longllmlingua',
                  'metadata': {**metadata, 'variant': k}, 'rows': []} for k in variants}
    failures = []
    for sample in samples:
        try:
            blocks, selections, events = prepare_sample(sample, args.budget, tokenizer, engine, variants)
            key = selection_key(sample['document_id'], blocks, sample['question'], args.budget)
            for label, bundle in bundles.items():
                work = [e for e in events if e['variant'] == label]
                bundle['rows'].append({'id': sample['id'], 'budget': args.budget, 'key': key,
                                       'selection': selections[label], 'events': work,
                                       'seconds': sum(e['seconds'] for e in work)})
        except Exception as exc:
            failures.append({'id': sample['id'], 'error': str(exc), 'trace': getattr(exc, 'trace', [])})
        for label, bundle in bundles.items():
            tmp = out / (label + '.tmp')
            write_json(tmp, bundle)
            tmp.replace(out / (label + '.json'))
        write_json(out / 'failures.json', failures)
        print(sample['id'], len(next(iter(bundles.values()))['rows']), 'failures', len(failures), flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
