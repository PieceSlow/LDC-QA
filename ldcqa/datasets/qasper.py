"""将官方 Qasper JSON 转为统一问答格式，并按固定种子抽取文档。"""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from ..core import write_json


def convert(source, output, split, max_documents, seed, include_unanswerable=False):
    """保留抽中文档的可用问题，另存抽样清单和原文件指纹。"""
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError('Output already exists; use a new path')
    opener = gzip.open if source.suffix == '.gz' else open
    with opener(source, 'rt', encoding='utf-8') as stream:
        papers = json.load(stream)
    if not isinstance(papers, dict):
        raise ValueError('Expected official Qasper paper-id-to-paper JSON')
    # 先排序再随机打乱，使相同数据和种子得到相同的文档子集。
    ids = sorted(papers)
    random.Random(seed).shuffle(ids)
    if max_documents:
        ids = ids[:max_documents]
    rows = []
    counts = {'questions_without_answers': 0, 'unanswerable_excluded': 0}
    for paper_id in ids:
        paper = papers[paper_id]
        # 文档只取论文内容；问答标注和证据不拼入模型输入。
        parts = [paper.get('title', ''), paper.get('abstract', '')]
        for section in paper.get('full_text', []):
            parts.append(section.get('section_name', ''))
            parts.extend(section.get('paragraphs', []))
        context = '\n\n'.join(p.strip() for p in parts if isinstance(p, str) and p.strip())
        for qa in paper.get('qas', []):
            annotations = qa.get('answers', [])
            answerable, unanswerable, evidence = [], [], []
            for annotation in annotations:
                answer = annotation.get('answer', {})
                if answer.get('unanswerable'):
                    unanswerable.append('UNANSWERABLE')
                    continue
                # 将是非题、自由回答和抽取式答案统一为参考答案字符串。
                if answer.get('yes_no') is not None:
                    text = 'yes' if answer['yes_no'] else 'no'
                elif answer.get('free_form_answer'):
                    text = answer['free_form_answer'].strip()
                elif answer.get('extractive_spans'):
                    text = ', '.join(answer['extractive_spans'])
                else:
                    continue
                if text:
                    answerable.append(text)
                    evidence.append({'texts': answer.get('evidence', []), 'highlighted_evidence': answer.get('highlighted_evidence', [])})
            # 标注有分歧时优先保留可回答答案，并在 metadata 标记分歧。
            # 只有全为不可回答时，才由开关决定是否纳入。
            references = answerable or (unanswerable if include_unanswerable else [])
            if not references or not context:
                counts['unanswerable_excluded' if unanswerable and not answerable else 'questions_without_answers'] += 1
                continue
            rows.append({'id': str(qa['question_id']), 'document_id': str(paper_id), 'context': context,
                         'paragraphs': [p for p in parts if isinstance(p, str) and p.strip()],
                         'question': qa['question'], 'answers': list(dict.fromkeys(references)),
                         'evidence': evidence,
                         'metadata': {'dataset': 'qasper', 'split': split, 'title': paper.get('title'),
                                      'answer_type': 'answerable' if answerable else 'unanswerable',
                                      'mixed_answerability': bool(answerable and unanswerable)}})
    if not rows:
        raise ValueError('No questions with usable answers were found')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    # 清单记录抽样依据，后续换机器也能核对是否使用同一批数据。
    manifest = {'dataset': 'qasper', 'split': split, 'seed': seed, 'selected_document_ids': ids,
                'question_ids': [r['id'] for r in rows], 'question_count': len(rows),
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'include_unanswerable': include_unanswerable,
                'context_fields': ['title', 'abstract', 'full_text.section_name', 'full_text.paragraphs'],
                'skipped': counts}
    write_json(str(output) + '.manifest.json', manifest)
    return manifest


def main():
    """命令行入口；max_documents=0 表示保留全部文档。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', required=True, choices=['train', 'dev', 'test'])
    parser.add_argument('--max-documents', type=int, default=10, help='0 means all documents')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--include-unanswerable', action='store_true')
    args = parser.parse_args()
    if args.max_documents < 0:
        parser.error('--max-documents must be nonnegative')
    result = convert(args.source, args.output, args.split, args.max_documents, args.seed, args.include_unanswerable)
    print('Prepared questions:', result['question_count'])


if __name__ == '__main__':
    main()
