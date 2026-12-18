"""实验总入口：选择基线和预算，依次生成上下文、回答问题并保存结果。

run 管理整个实验目录，run_batch 执行其中一个“基线 × 预算”组合。
三个基线只负责处理文档，后面的提示拼接、问答和评分共用同一套流程。
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

from .backends import (APIReader, DenseEncoder, HFTokenizer, LinguaCompressor,
                       MockCompressor, MockEncoder, MockReader, MockTokenizer, load_tokenizer)
from .core import (PROMPT_VERSION, SYSTEM, digest, messages, read_jsonl,
                   response_status, score, validate_config, write_json)
from .baselines.base import BudgetError
from .baselines.compression import Compression
from .baselines.lc import LC
from .baselines.rag import RAG


def software_versions():
    """记录关键依赖的版本，方便以后还原运行环境。"""
    versions = {}
    for name in ('torch', 'transformers', 'sentence-transformers', 'llmlingua', 'numpy'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def summarize(results, ratios, mock):
    """分别统计每组结果，再找出三个方法都成功回答的问题进行配对比较。"""
    # 兼容旧结果中的 ok 标记，不修改原始记录。
    results = [{**r, 'status': response_status(r, mock) if r['status'] == 'ok' else r['status']} for r in results]
    summary = {'mode': 'mock' if mock else 'real', 'score_definition': 'generic English normalized EM / word-token F1', 'groups': {}, 'paired': {}}
    for row in results:
        key = row['method'] + ('' if row['method'] == 'full' else f'@{row["budget_ratio"]:g}')
        group = summary['groups'].setdefault(key, {'n': 0, 'ok': 0, 'statuses': {}, 'rows': [], 'all_rows': []})
        group['n'] += 1
        group['all_rows'].append(row)
        group['statuses'][row['status']] = group['statuses'].get(row['status'], 0) + 1
        if row['status'] == 'ok':
            group['ok'] += 1
            group['rows'].append(row)
    for group in summary['groups'].values():
        all_rows = group.pop('all_rows')
        group['empty_answers'] = sum(not r.get('answer', '').strip() for r in all_rows)
        # 全部尝试的得分保留截断损失；只看正常回答容易遗漏系统失败。
        if not mock:
            group['mean_scores_all_attempts'] = {name: sum(r.get('scores', {}).get(name, 0) for r in all_rows) / len(all_rows) for name in ('em', 'token_f1')}
        rows = group.pop('rows')
        if rows:
            group['mean_document_tokens'] = sum(r['document_tokens'] for r in rows) / len(rows)
            group['mean_generation_seconds'] = sum(r['generation_seconds'] for r in rows) / len(rows)
            group['mean_budget_utilization'] = sum(r['document_tokens'] / r['budget_tokens'] for r in rows) / len(rows)
            if not mock:
                group['mean_scores'] = {name: sum(r['scores'][name] for r in rows) / len(rows) for name in ('em', 'token_f1')}
    # 各方法可能失败在不同题目上；配对比较只使用同一批共同成功的题目。
    by_key = {(r['id'], r['method'], r['budget_ratio']): r for r in results}
    for ratio in ratios:
        ids = sorted({r['id'] for r in results if r['method'] == 'full' and r['status'] == 'ok'})
        paired = [qid for qid in ids if all(by_key.get((qid, method, ratio), {}).get('status') == 'ok' for method in ('rag', 'llmlingua2'))]
        group = {'n': len(paired), 'ids': paired}
        if paired and not mock:
            group['mean_scores'] = {}
            for method in ('full', 'rag', 'llmlingua2'):
                rows = [by_key[(qid, method, None if method == 'full' else ratio)] for qid in paired]
                group['mean_scores'][method] = {name: sum(r['scores'][name] for r in rows) / len(rows) for name in ('em', 'token_f1')}
        summary['paired'][str(ratio)] = group
    return summary


def run_batch(config, data_path, output_path, mock=False):
    """执行一组任务，并将配置、逐题输出、诊断材料和耗时写到该组目录。"""
    validate_config(config)
    data = read_jsonl(data_path)
    out = Path(output_path)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory is not empty; choose a new run directory')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'artifacts').mkdir(exist_ok=True)
    write_json(out / 'config.json', config)
    # 保存生效配置和环境，而不是只依赖以后可能被修改的原配置文件。
    installed = sorted({f'{item.metadata["Name"]}=={item.version}' for item in importlib.metadata.distributions() if item.metadata.get('Name')})
    (out / 'environment.txt').write_text('\n'.join(installed) + '\n', encoding='utf-8')
    random.seed(config['seed'])
    try:
        git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
        git_dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        git_commit, git_dirty = None, None
    manifest = {
        'mode': 'mock' if mock else 'real', 'status': 'initializing',
        'config_sha256': digest(config), 'input_sha256': digest(data),
        'input_file_sha256': hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        'python': sys.version, 'platform': platform.platform(), 'packages': software_versions(),
        'git_commit': git_commit, 'git_dirty': git_dirty,
        'seed': config['seed'], 'sample_count': len(data),
        'prompt_version': PROMPT_VERSION, 'system_prompt_sha256': digest(SYSTEM),
        'token_unit': 'whitespace_mock' if mock else ('estimated_tokens' if config['reader'].get('tokenizer_backend') == 'tiktoken_estimate' else 'reader_tokenizer'),
        'tokenizer_backend': config['reader'].get('tokenizer_backend', 'huggingface'),
        'tokenizer_encoding': config['reader'].get('tokenizer_encoding'),
        'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_json(out / 'manifest.json', manifest)
    started = time.perf_counter()
    results = []
    excluded = []
    rag = None
    compression = None
    reader = None
    try:
        if mock:
            tokenizer = MockTokenizer()
        else:
            import numpy as np
            import torch
            np.random.seed(config['seed'])
            torch.manual_seed(config['seed'])
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(config['seed'])
            tokenizer = load_tokenizer(config['reader'])
        manifest['resolved_tokenizer_commit'] = getattr(getattr(tokenizer, 'tokenizer', None), 'init_kwargs', {}).get('_commit_hash')
        # 即便单独跑 RAG，也按全文能否放入窗口筛选，保证分批运行时样本一致。
        # 窗口需要容纳完整提示，并给生成的答案预留空间。
        usable = []
        for sample in data:
            prompt_count = tokenizer.chat_count(messages(sample['context'], sample['question']))
            if prompt_count + config['reader']['max_new_tokens'] > config['reader']['max_context_tokens']:
                excluded.append({'id': sample['id'], 'document_id': sample['document_id'], 'reason': 'full_context_overflow', 'full_prompt_tokens': prompt_count})
            else:
                usable.append(sample)
        write_json(out / 'excluded.json', excluded)
        write_json(out / 'sample_ids.json', {'input': [s['id'] for s in data], 'evaluated': [s['id'] for s in usable]})
        if not usable:
            raise ValueError('No sample fits the full-context window; see excluded.json')
        model_load_start = time.perf_counter()
        reader = MockReader() if mock else APIReader(config['reader'], config['seed'])
        # 只加载本次选择的方法，跑全文时不需要检索模型或压缩模型。
        baselines = {}
        if 'full' in config['methods']:
            baselines['full'] = LC(tokenizer)
        if 'rag' in config['methods']:
            encoder = MockEncoder() if mock else DenseEncoder(config['rag'])
            rag = RAG(tokenizer, encoder, config['rag'], mock)
            baselines['rag'] = rag
        if 'llmlingua2' in config['methods']:
            compressor = MockCompressor() if mock else LinguaCompressor(config['compression'])
            compression = Compression(tokenizer, compressor, config['compression'])
            baselines['llmlingua2'] = compression
        manifest['model_load_seconds'] = time.perf_counter() - model_load_start
        manifest['evaluated_sample_count'] = len(usable)
        manifest['status'] = 'running'
        write_json(out / 'manifest.json', manifest)
        with (out / 'results.jsonl').open('w', encoding='utf-8') as stream:
            for sample in usable:
                original_tokens = tokenizer.count(sample['context'])
                tasks = [(method, ratio) for method in config['methods'] for ratio in ([None] if method == 'full' else config['budget_ratios'])]
                for method, ratio in tasks:
                    # 比例只限制文档内容；完整聊天输入的长度会在下面另外检查。
                    budget = original_tokens if ratio is None else max(1, math.floor(original_tokens * ratio))
                    record = {
                        'id': sample['id'], 'document_id': sample['document_id'],
                        'method': method, 'budget_ratio': ratio, 'budget_tokens': budget,
                        'original_document_tokens': original_tokens, 'mode': manifest['mode'],
                    }
                    # record 保存便于汇总的结果，artifact 保存较长的实际输入和诊断材料。
                    artifact = {'question': sample['question'], 'method': method, 'budget_tokens': budget}
                    stage = 'selection'
                    select_start = time.perf_counter()
                    try:
                        selection = baselines[method].select(
                            sample['document_id'], sample['context'], sample['question'], budget)
                        record['selection_wall_seconds'] = time.perf_counter() - select_start
                        artifact['selection'] = selection
                        text = selection['text']
                        # 用问答模型的分词器重新计数，不能直接采用压缩器内部的长度。
                        actual = tokenizer.count(text)
                        if not text.strip():
                            raise BudgetError('Selected context is empty at this budget', [])
                        if actual > budget:
                            raise BudgetError('Selected context exceeds reader-token budget', [])
                        prompt = messages(text, sample['question'])
                        count = tokenizer.chat_count(prompt)
                        if count + config['reader']['max_new_tokens'] > config['reader']['max_context_tokens']:
                            raise BudgetError('Selected chat exceeds model context window', [])
                        record.update(document_tokens=actual, prompt_tokens_local=count,
                                      actual_retention=actual / original_tokens,
                                      budget_underfilled=actual < 0.9 * budget)
                        artifact['messages'] = prompt
                        # 参考答案只用于后面的评分与分析，不传给基线或问答模型。
                        stage = 'generation'
                        generate_start = time.perf_counter()
                        response = reader.generate(prompt)
                        record['generation_seconds'] = time.perf_counter() - generate_start
                        stage = 'scoring'
                        record.update(response)
                        if not mock:
                            record['scores'] = score(response['answer'], sample['answers'])
                        record['status'] = response_status(response, mock)
                    # 单题失败也保存原因，后续题目继续执行，避免只留下成功样本。
                    except BudgetError as exc:
                        record.update(status='budget_error', error=str(exc), error_stage=stage)
                        artifact['budget_attempts'] = exc.trace
                    except Exception as exc:
                        record.update(status='error', error_type=type(exc).__name__, error=str(exc), error_stage=stage)
                    if 'selection_wall_seconds' not in record:
                        record['selection_wall_seconds'] = time.perf_counter() - select_start
                    if stage == 'generation' and 'generation_seconds' not in record:
                        record['generation_seconds'] = time.perf_counter() - generate_start
                    artifact['references'] = {'answers': sample['answers'], 'evidence': sample.get('evidence', []), 'metadata': sample.get('metadata', {})}
                    artifact_name = digest([sample['id'], method, ratio]) + '.json'
                    write_json(out / 'artifacts' / artifact_name, artifact)
                    record['artifact'] = 'artifacts/' + artifact_name
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()  # 每题立即写入文件，运行中断时尽量保留已完成结果。
                    results.append(record)
                    print(f'{sample["id"]} {method} {ratio}: {record["status"]}', flush=True)
        manifest['status'] = 'completed' if all(r['status'] == 'ok' for r in results) else 'completed_with_errors'
    except BaseException as exc:
        manifest.update(status='failed', failure_type=type(exc).__name__, failure=str(exc))
        raise
    finally:
        # 即使加载模型失败或运行中断，也尽量留下状态、已有结果和耗时。
        manifest['wall_seconds'] = time.perf_counter() - started
        write_json(out / 'manifest.json', manifest)
        write_json(out / 'summary.json', summarize(results, config['budget_ratios'], mock))
        # 文档向量、压缩文本可以复用，这里只记录一次实际处理成本。
        cost = {'note': 'One-time work is itemized once; result artifacts also retain reusable stage timings.', 'rag_documents': [], 'rag_queries': [], 'compression_documents_per_budget': []}
        if rag is not None:
            cost['rag_documents'] = [{'key': key, 'document_id': value['document_id'], 'seconds': value['seconds'], 'chunk_count': len(value['chunks'])} for key, value in rag.documents.items()]
            cost['rag_queries'] = [{'key': key, 'seconds': value['seconds']} for key, value in rag.queries.items()]
        if compression is not None:
            cost['compression_documents_per_budget'] = [{'key': key, 'document_id': value['document_id'], 'budget_tokens': value['budget_tokens'], 'seconds': value['preprocess_seconds'], 'attempts': value['attempts']} for key, value in compression.cache.items()]
        write_json(out / 'costs.json', cost)
    return manifest


def refresh_summary(out, mock):
    """读取实验目录中已有的各组结果，更新总汇总，支持分批补跑。"""
    results = []
    ratios = set()
    for path in sorted(out.glob('*/**/results.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            row['artifact'] = (path.parent.relative_to(out) / row['artifact']).as_posix()
            results.append(row)
            if row['budget_ratio'] is not None:
                ratios.add(row['budget_ratio'])
    write_json(out / 'summary.json', summarize(results, sorted(ratios), mock))


def run(config_path, data_path, output_path, mock=False, methods=None, budget_ratios=None):
    """合并命令行与文件配置，检查是否属于同一实验，再调度各个组合。"""
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    config['methods'] = methods if methods is not None else config.get('methods', ['full', 'rag', 'llmlingua2'])
    config['budget_ratios'] = budget_ratios if budget_ratios is not None else config.get('budget_ratios', [])
    validate_config(config)
    data = read_jsonl(data_path)
    out = Path(output_path)
    # 方法和预算允许追加；模型设置、数据和模拟/真实模式必须保持一致。
    identity_config = {k: v for k, v in config.items() if k not in ('methods', 'budget_ratios')}
    identity = {'config': identity_config, 'input_sha256': digest(data), 'mode': 'mock' if mock else 'real',
                'prompt_version': PROMPT_VERSION, 'system_prompt_sha256': digest(SYSTEM)}
    identity['identity_sha256'] = digest(identity)
    experiment_path = out / 'experiment.json'
    if out.exists() and any(out.iterdir()):
        if not experiment_path.exists():
            raise ValueError('Output directory is not empty and is not an experiment directory')
        previous = json.loads(experiment_path.read_text(encoding='utf-8'))
        if previous != identity:
            raise ValueError('Experiment configuration, data or mode differs; choose a new output directory')
    # 先检查所有目标目录，再开始运行，防止跑到一半才发现会覆盖旧结果。
    jobs = []
    for method in config['methods']:
        for ratio in ([None] if method == 'full' else config['budget_ratios']):
            # 保留比例的精度，避免两个不同预算被四舍五入到同一个文件夹。
            relative = Path('full') if ratio is None else Path(method) / ('ratio_' + repr(float(ratio)))
            target = out / relative
            if target.exists() and any(target.iterdir()):
                raise ValueError(f'Result directory is not empty: {target}; choose an unrun method/budget or a new experiment')
            jobs.append((method, ratio, target))
    out.mkdir(parents=True, exist_ok=True)
    write_json(experiment_path, identity)
    statuses = []
    try:
        for method, ratio, target in jobs:
            # 每组独立运行和保存；不同预算之间不共享内存缓存。
            child_config = {**config, 'methods': [method], 'budget_ratios': [] if ratio is None else [ratio]}
            result = run_batch(child_config, data_path, target, mock)
            statuses.append(result['status'])
    finally:
        refresh_summary(out, mock)
    return {'status': 'completed' if all(s == 'completed' for s in statuses) else 'completed_with_errors'}


def main():
    """解析命令行；有单题错误时返回非零状态，方便脚本发现异常。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--methods', nargs='+', choices=['full', 'rag', 'llmlingua2'], help='Baselines to run; defaults to config or all three')
    parser.add_argument('--budget-ratios', nargs='+', type=float, help='Document retention ratios, e.g. 0.1 0.25 0.5; required for RAG/compression if absent from config')
    parser.add_argument('--mock', action='store_true', help='Offline plumbing check; no model inference or QA scores')
    args = parser.parse_args()
    result = run(args.config, args.data, args.output, args.mock, args.methods, args.budget_ratios)
    print('Run status:', result['status'])
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
