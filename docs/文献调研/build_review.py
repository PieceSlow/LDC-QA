"""Render verified source records and Chinese reading notes as Markdown."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
notes = json.loads((ROOT / 'reading_notes.json').read_text(encoding='utf-8'))
papers = json.loads((ROOT / 'sources/verified_papers.json').read_text(encoding='utf-8'))
papers = {p['url'].rstrip('/').split('/')[-1]: p for p in papers}
groups = {}
bib = []
for index, note in enumerate(notes, 1):
    pid = note['id']
    paper = papers[pid]
    meta = paper['metadata']
    assert paper['abstract'], pid
    assert '__PENDING__' not in note['translation'], pid
    title = meta['citation_title'][0]
    authors = meta['citation_author']
    venue = meta.get('citation_conference_title', meta.get('citation_journal_title'))[0]
    date = meta['citation_publication_date'][0]
    doi = meta['citation_doi'][0]
    track = 'TACL 期刊' if 'citation_journal_title' in meta else ('Findings 正式论文集，非主会' if 'findings' in pid else ('Industry Track，非主会研究轨' if 'industry' in pid else '主会正式论文集'))
    links = f"[官方发表页]({paper['url']}) · [正式版 PDF]({meta['citation_pdf_url'][0]}) · [DOI](https://doi.org/{doi})"
    code = [a for a in paper['links'] if 'github.com' in a['url'] and 'acl-org' not in a['url']]
    if code:
        links += ' · ' + ' · '.join(f"[作者提供的代码链接]({a['url']})" for a in {a['url']: a for a in code}.values())
    else:
        links += '。官方摘要页未直接列出作者代码链接，本轮不据此判断代码是否公开。'
    section = f"""## {index:02d}. {note['short']}

**原题**：{title}

**作者**：{'；'.join(authors)}

**正式发表**：{venue}，{date}；{track}。页码 {meta['citation_firstpage'][0]}–{meta['citation_lastpage'][0]}。  
**阅读优先级**：{note['priority']}。  
**链接**：{links}

### 摘要中文译文

{note['translation']}

### 对当前选题的意义（调研者判断）

{note['relevance']}

**可以追问的问题，尚未证实为创新点**：{note['question']}

**解读边界/待精读项**：{note['limit']}

<details>
<summary>官方英文摘要，供逐句核对</summary>

{paper['abstract']}

</details>

"""
    groups.setdefault(note['group'], []).append(section)
    is_journal = 'citation_journal_title' in meta
    year = date.split('/')[0]
    lines = [f"@{'article' if is_journal else 'inproceedings'}{{{pid.replace('.', '-')},", f"  title = {{{title}}},", f"  author = {{{' and '.join(authors)}}},", f"  {'journal' if is_journal else 'booktitle'} = {{{venue}}},", f"  year = {{{year}}},", f"  pages = {{{meta['citation_firstpage'][0]}--{meta['citation_lastpage'][0]}}},", f"  doi = {{{doi}}},", f"  url = {{{paper['url']}}}", '}']
    bib.append('\n'.join(lines))
for group, entries in groups.items():
    intro = f"# {group[3:]}\n\n核实日期：2026-12-09。以下摘要为依据官方英文摘要整理的中文译文，非作者官方中文版；数值属于原论文报告。全文尚待精读，分析与待验证问题另行标注。\n\n"
    (ROOT / (group + '.md')).write_text(intro + '\n'.join(entries), encoding='utf-8')
(ROOT / 'references.bib').write_text('\n\n'.join(bib) + '\n', encoding='utf-8')
print(f'Generated {len(groups)} reading files and {len(bib)} BibTeX entries.')
print(dict(Counter('journal' if 'citation_journal_title' in papers[n['id']]['metadata'] else 'findings' if 'findings' in n['id'] else 'industry' if 'industry' in n['id'] else 'main' for n in notes)))
