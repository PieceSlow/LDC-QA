"""服务器只读取题目和原段落；生成的 JSON 可直接复制回本地运行问答。"""
import argparse
import json
import platform
import time
from pathlib import Path
from importlib.metadata import version

from .backends import EstimatedTokenizer
from .baselines.longllmlingua import compress, load_engine, selection_key
from .core import write_json
from .evidence import document_blocks, render_blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'model-dir', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--token-budgets', type=int, nargs='+', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--model-revision', required=True)
    args = p.parse_args()
    if min(args.token_budgets) < 1 or len(set(args.token_budgets)) != len(args.token_budgets):
        p.error('budgets must be positive and unique')
    if args.output.exists():
        p.error('choose a new output path')
    tokenizer = EstimatedTokenizer({'tokenizer_encoding': 'cl100k_base'})
    engine = None
    meta = {'model_revision': args.model_revision, 'model_dir': args.model_dir.name,
            'load_seconds': 0, 'host_platform': platform.platform(), 'device': None,
            'packages': {'tiktoken': version('tiktoken')}}
    bundle = {'version': 1, 'method': 'longllmlingua', 'metadata': meta, 'rows': []}
    for line in args.data.read_text(encoding='utf-8').splitlines():
        s = json.loads(line)
        blocks = document_blocks(s['context'], s.get('paragraphs'))
        for budget in args.token_budgets:
            if engine is None and tokenizer.count(render_blocks(blocks)) > budget:
                import torch
                start = time.perf_counter()
                engine = load_engine(args.model_dir, args.device)
                meta.update(load_seconds=time.perf_counter() - start,
                            device=torch.cuda.get_device_name() if args.device.startswith('cuda') else args.device)
                meta['packages'].update({k: version(k) for k in ('torch', 'llmlingua', 'transformers')})
            row = {'id': s['id'], 'budget': budget, 'key': selection_key(
                s['document_id'], blocks, s['question'], budget)}
            start = time.perf_counter()
            try:
                row['selection'] = compress(blocks, s['question'], budget, tokenizer, engine)
            except Exception as exc:
                row.update(error=f'{type(exc).__name__}: {exc}', attempts=getattr(exc, 'trace', []))
            row['seconds'] = time.perf_counter() - start
            bundle['rows'].append(row)
            tmp = args.output.with_suffix('.tmp')
            write_json(tmp, bundle)
            tmp.replace(args.output)
            print(s['id'], budget, row.get('error', 'ok'), flush=True)
    return int(any('error' in row for row in bundle['rows']))


if __name__ == '__main__':
    raise SystemExit(main())
