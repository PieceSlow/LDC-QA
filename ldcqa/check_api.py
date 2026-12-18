"""单次检查问答接口；不加载本地模型，也不运行整个数据集。"""
import argparse
import getpass
import json
import os
from pathlib import Path

from .backends import APIReader
from .local_env import load_local_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--ask-key', action='store_true', help='在本地终端隐藏输入密钥，仅本进程使用')
    args = parser.parse_args()
    load_local_env()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    reader_config = {**config['reader'], 'max_new_tokens': 32}
    if args.ask_key:
        os.environ[reader_config.get('api_key_env', 'LDCQA_API_KEY')] = getpass.getpass('API key: ')
    result = APIReader(reader_config, config['seed']).generate([
        {'role': 'system', 'content': 'Reply briefly.'},
        {'role': 'user', 'content': 'Reply with exactly: OK'},
    ])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
