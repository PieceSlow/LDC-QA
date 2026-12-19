"""本地分析压缩耗时：相同文档、保留率和线程数下比较单context与分段context。"""
import argparse
import json
import os
from pathlib import Path

from .core import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='configs/matpool-deepseek.json')
    parser.add_argument('--data', default='data/qasper/processed/qasper-dev-diagnostic-evidence.jsonl')
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from .backends import LinguaCompressor
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    row = json.loads(Path(args.data).read_text(encoding='utf-8').splitlines()[0])
    compressor = LinguaCompressor(config['compression'])
    original_threads = torch.get_num_threads()
    reports = []
    # 先测试受控的小线程数；默认线程测试使用同一输入，仅一批以限制诊断成本。
    for threads, name, contexts in [(4, 'whole_document', [row['context']]),
                                    (4, 'original_paragraphs', row['paragraphs']),
                                    (original_threads, 'single_paragraph_default_threads', [row['paragraphs'][3]]),
                                    (4, 'single_paragraph_4_threads', [row['paragraphs'][3]])]:
        torch.set_num_threads(threads)
        result = compressor.compress_blocks(contexts, 0.5)
        report = {'case': name, 'rate': 0.5, 'profile': result['profile'],
                  'output_contexts': len(result['texts'])}
        reports.append(report)
        print(json.dumps(report), flush=True)
        write_json(args.output, {'document_id': row['document_id'], 'original_threads': original_threads,
                                 'model': config['compression']['model'], 'runs': reports})
    torch.set_num_threads(original_threads)


if __name__ == '__main__':
    main()
