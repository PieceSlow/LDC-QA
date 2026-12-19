"""本地试跑入口：先检查环境，再提示密钥，运行并保存终端日志。"""
import argparse
import datetime
import getpass
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .core import read_jsonl
from .local_env import load_local_env


def preflight(config_path, data_path):
    """只检查本地环境和样本，不下载模型、不请求问答服务。"""
    for module in ('torch', 'transformers', 'sentence_transformers', 'llmlingua', 'tiktoken'):
        importlib.import_module(module)
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    rows = read_jsonl(data_path)
    print('Model:', config['reader']['model'])
    print('Questions:', len(rows), 'Documents:', len({r['document_id'] for r in rows}))
    print('Plan: full document + RAG/compression at fixed token caps (see command/config).')
    print('Local checks passed. No API request has been sent.', flush=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--config', default='configs/matpool-deepseek.json')
    parser.add_argument('--data', default='data/qasper/processed/qasper-dev-pilot-evidence.jsonl')
    parser.add_argument('--output', help='不指定时自动生成带时间的实验目录')
    parser.add_argument('--token-budgets', nargs='+', type=int, help='Fixed local token caps; defaults to config')
    args = parser.parse_args()
    config = preflight(args.config, args.data)
    budgets = args.token_budgets or config['token_budgets']
    if any(b <= 0 for b in budgets):
        raise ValueError('Token budgets must be positive')
    print('Fixed token caps:', budgets, flush=True)
    if args.check_only:
        return 0
    load_local_env()
    out = Path(args.output or ('outputs/matpool-pilot-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')))
    if out.exists():
        raise ValueError('Output path already exists; choose a new experiment directory')
    key_name = config['reader'].get('api_key_env', 'LDCQA_API_KEY')
    if not os.environ.get(key_name):
        key = getpass.getpass('MatPool API key (hidden, not saved): ')
        if not key.strip():
            raise ValueError('API key cannot be empty')
        os.environ[key_name] = key.strip()
    out.parent.mkdir(parents=True, exist_ok=True)
    # 日志放在实验目录旁边，避免占用 run.py 要求为空的新实验目录。
    log_path = out.with_name(out.name + '.log')
    # 实验目录由 run.py 创建；父目录提前准备好，以便写旁边的日志。
    command = [sys.executable, '-u', '-m', 'ldcqa.run', '--config', args.config,
               '--data', args.data, '--output', str(out), '--methods',
               'full', 'rag', 'llmlingua2', '--token-budgets', *map(str, budgets)]
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    print('Output:', out, '\nLog:', log_path, flush=True)
    with log_path.open('x', encoding='utf-8') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            return process.wait()


if __name__ == '__main__':
    sys.exit(main())
