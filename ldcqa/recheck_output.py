"""复用已保存的同一提示验证输出额度，不重新压缩或覆盖原结果。"""
import argparse
import json
from pathlib import Path
import time

from .backends import APIReader, load_tokenizer
from .core import digest, response_status, write_json
from .evidence import parse_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True)
    parser.add_argument('--question-id', required=True)
    parser.add_argument('--config', default='configs/matpool-deepseek.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    group, out = Path(args.group), Path(args.output)
    if out.exists():
        raise ValueError('Choose a new output directory')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    previous_config = json.loads((group / 'config.json').read_text(encoding='utf-8'))
    expected = {**previous_config['reader'], 'max_new_tokens': config['reader']['max_new_tokens']}
    if config['reader'] != expected:
        raise ValueError('Only output limit may change when replaying this diagnostic')
    rows = [json.loads(s) for s in (group / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    row = next(r for r in rows if r['id'] == args.question_id)
    artifact = json.loads((group / row['artifact']).read_text(encoding='utf-8'))
    prompt = artifact['messages']
    tokenizer = load_tokenizer(config['reader'])
    if tokenizer.chat_count(prompt) + config['reader']['max_new_tokens'] > config['reader']['max_context_tokens']:
        raise ValueError('Replayed prompt exceeds local window check')
    out.mkdir(parents=True)
    write_json(out / 'config.json', config)
    write_json(out / 'input.json', {'source_group': str(group), 'source_artifact': row['artifact'],
                                   'question_id': row['id'], 'messages_sha256': digest(prompt),
                                   'messages': prompt, 'original_status': row['status'],
                                   'original_max_new_tokens': previous_config['reader']['max_new_tokens']})
    started = time.perf_counter()
    result = {'id': row['id'], 'source_group': str(group), 'max_new_tokens': config['reader']['max_new_tokens'],
              'purpose': 'Output-cap validation only; not a replacement for original results.',
              'reused_preprocessing': True}
    try:
        response = APIReader(config['reader'], config['seed']).generate(prompt)
        result.update(response)
        result['raw_response'] = response['answer']
        result['status'] = response_status(response)
        if result['status'] == 'ok':
            try:
                parsed = parse_answer(response['answer'], artifact['selection']['visible_blocks'], artifact['source_blocks'])
            except (ValueError, TypeError) as exc:
                result.update(status='format_error', error=str(exc))
            else:
                result.update(parsed)
                if parsed['invalid_evidence_ids']:
                    result['status'] = 'invalid_evidence'
    except Exception as exc:
        result.update(status='error', error_type=type(exc).__name__, error=str(exc))
    finally:
        result['generation_seconds'] = time.perf_counter() - started
        write_json(out / 'result.json', result)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
