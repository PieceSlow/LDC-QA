"""离线核对固定48题的支持链、实际输入及语义评分，保留逐题观察。"""
import argparse
import csv
import gzip
import json
from pathlib import Path

# 序号与固定gold.jsonl顺序对应。观察来自正文、分解标注和保存的实际输入。
NOTES = {
1: ('评分存疑', 'Smallville段明确列出两位共同创作者；所有组都回答两人，裁判仍按单个参考扣分，并引入DC漫画背景。'),
2: ('答对', '歌手和词曲作者两段均可见，五组均答John D. Loudermilk。'),
3: ('来源链存疑', '原问题问父亲，分解却走child关系；支持段叙述Sidney、Arthur、Robert三代。LQ漏两段，LC也拒答。'),
4: ('来源链存疑', 'Bansaan位于Bohol，第二支持段是Bohol省内一处洞穴位于Panglao；无法直接推出整省位于Panglao。各组答Bohol。'),
5: ('答对', '冠军Pakistan和人口207.77 million均完整保留。'),
6: ('来源链存疑', '标注首跳用RTC广播介绍连接Assomada与Cabo Verde，所给段落未出现Assomada；全文仍拒答。'),
7: ('答对', '演员Edward G. Robinson及角色Dathan均可见。'),
8: ('回答对象混淆', 'Song Cry段完整写three different relationships，四组正常输出却答Jay-Z；LQ还漏婚姻连接段。'),
9: ('输出截断', 'LQ漏engine与Nile连接段P0010，保留August 15但输出截断；2048补段后答对。'),
10: ('来源链存疑', '分解从Tang dynasty转向Tang surname同形词；支持文本不建立朝代是姓氏的关系。LQ漏姓氏段。'),
11: ('答对但证据不足', 'LQ答2010且得满分，但压缩输入中2010变为201等残缺数字；其他组保留2010仍拒答，不能当完整链成功。'),
12: ('答对', '保留航空公司所在地Majuro及首座清真寺日期；RAG遗漏日期段。'),
13: ('来源链存疑', '首跳问producer，支持段只明确John Wayne主演；全文仍拒答，需核查producer关系。'),
14: ('段内限定删除', 'LQ选中奖项段P0004但删Short，回答奖项类别不完整；2048恢复Short后答对。LC与L2同义答案判分不一致。'),
15: ('支持段遗漏', 'LQ漏电影与演员段、演员关系段；原配偶支持段仅提两人同行，关系本身也需核查。'),
16: ('段内数字删除', '两支持段编号都在，LQ删掉Population (2018) 260,897；1024和2048均拒答，L2保留数字答对。'),
17: ('答对但标注链不全', '漏纽约广播网络连接段P0019，但保留CBS收购Oriole直接事实，答对；可走短路径。'),
18: ('答对', 'LQ保留wettest year was 1905完整句；L2也保留wettest 1905却拒答，改善无法只归信息有无。'),
19: ('答对但证据不足', 'LQ将Warner Music Group删成Music等残片却答完整名称；L2保留名称仍拒答，需区分输出命中与链完整。'),
20: ('来源链存疑', 'Raven Creek段在Pennsylvania，后接同名Columbia County的Oregon材料；全文仍拒答。'),
21: ('支持段遗漏', 'LQ漏Sazerac到New Orleans的P0019，保留1970s仍拒答；2048补段答对。标注公司与鸡尾酒同名映射也存疑。'),
22: ('答对但标注链不全', '漏Cleveland Indians属于MLB的P0005，仍有Pete Rose在MLB最多安打直接事实，答对。'),
23: ('来源链存疑', '原文写1973油危机约十年后建厂，1981修饰出口限制；参考1981与事件时间关系存疑，全文也未命中。'),
24: ('答对', 'Vietnam、Da Nang、South Central Coast各段均保留，答对。'),
25: ('输出截断', 'LQ1024截断且Georgia到Atlanta段中Atlanta丢失；2048拒答。终点段未明确Biermann为NFL球员。'),
26: ('答对', 'LQ保留Sufi missionaries这一限定；L2在传播段留下missionaries但删Sufi，拒答。'),
27: ('支持段遗漏', 'LQ漏South-West Africa到Namibia和最终Bloomberg评价两段；2048仍漏国家连接段，答案缺in Africa。'),
28: ('答对', 'LQ保留Mao到Politburo事实并答对；L2本题截断。部分中间名称被删，需避免将得分等同完整推理。'),
29: ('支持段遗漏', 'LQ保留The Handmaids Tale和New England，漏Maine面积连接P0008及人口P0005；2048仍漏两段，L2答对。'),
30: ('答对但标注链不全', 'LQ漏Titian到Venice的P0016，仍保留Venice plague 22 times，答对；2048同样漏桥接段却拒答。'),
31: ('答对但标注链不全', 'LQ漏P0018但保留Republicans、Senate、January 2015终点信息，答对；L2截断。'),
32: ('来源链存疑', '标注把2017 ALCS参赛叙述用于回答2017 AL East赢家，又用2009夺冠回答last play；全文拒答，存在年份与关系歧义。'),
33: ('支持段遗漏', 'LQ漏Brannan、Sacramento、Rio Linda三个支持段；原Rio Linda High School位置段也未明确shares border关系。'),
34: ('支持段遗漏', 'LQ漏Santa Monica连接段P0005和May 4终点P0002；2048补回后答对。'),
35: ('支持段遗漏', 'LQ漏Brunei版节目段P0005，虽有大量美国版NBC，仍拒答；2048补回目标版本后答对。'),
36: ('支持段遗漏', 'LQ漏Appleton到Outagamie的P0000；其他支持段对county capital、border关系也未直接表述，需另核查来源。'),
37: ('支持段遗漏', 'LQ漏Arizona到Phoenix连接P0009，保留Mario Andretti仍拒答；2048仍漏该段但答对，存在可绕过的链路。'),
38: ('支持段遗漏', 'LQ漏内战时间连接P0002，最终段同时出现Hood和Sherman且关系被压缩；1024拒答、2048截断。'),
39: ('答对', '四个支持段均可见，USSR、NATO与May 1990相关表达保留，答对。'),
40: ('支持段遗漏', 'LQ漏Karmapa连接P0011及400 years终点P0017；2048补段后答对。'),
41: ('支持段遗漏', 'LQ漏Israel到Middle East与Saudi Arabia连接，终点1930也删损；原问题north与材料地理描述亦存疑。'),
42: ('答对', 'East Germany、German Democratic Republic、GDR等连接保留，答对；标注首跳含原问题外的Sun线索。'),
43: ('答对但标注链不全', '漏Guadalajara到North America的P0009，保留John Cabot到Sebastian关系并答对；该缺失段本身也未明确Guadalajara地理关系。'),
44: ('支持段遗漏', 'LQ保留Ferrieri和Luther长段，漏宗教改革连接P0004与Saxony-Anhalt终点P0016；2048补回答对。'),
45: ('答对', '终点Yugoslavia可设使馆于Paraguay仍保留，答对；部分中间词被删，未据满分认定完整推理。'),
46: ('来源冲突兼数字删除', '支持链将Missouri的Hillcrest/Springfield连到Illinois的Springfield；LQ又将最终1839删成183，拒答，L2答1839。'),
47: ('支持段遗漏', 'LQ漏乐队到California及San Diego第三大两个段落；2048截断，LC答Third。'),
48: ('答对', 'LQ保留Malmedy、Latin、Charlemagne、Medieval Latin；L2传播段删Latin等链信息后拒答。'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packets', type=Path, default=Path('outputs/musique-question-review/packets.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.packets.read_text(encoding='utf8'))
    if len(cases) != 48 or len(NOTES) != 48:
        raise ValueError('Expected fixed48 questions and review notes')
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = []
    cells = []
    for case in cases:
        source, gold = case['sample'], case['gold']
        row = {'number': case['number'], 'id': gold['id'], 'question': gold['question'],
               'reference': gold['answer'], 'aliases': gold['answer_aliases'],
               'hops': len(gold['question_decomposition']),
               'full_tokens': source['metadata']['full_document_tokens'],
               'primary_observation': NOTES[case['number']][0],
               'note': NOTES[case['number']][1], 'groups': {}}
        for method, value in case['groups'].items():
            blocks = value['artifact']['selection']['visible_blocks']
            visible = {b['id'] for b in blocks}
            supporting = {f'P{h["paragraph_support_idx"]:04d}' for h in gold['question_decomposition']}
            info = {'answer': value['record']['answer'], 'status': value['record']['status'],
                    'earned': value['grade']['earned'],
                    'missing_support_ids': sorted(supporting - visible),
                    'support_paragraph_recall': len(supporting & visible) / len(supporting)}
            row['groups'][method] = info
            cells.append({'id': gold['id'], 'number': case['number'], 'hops': row['hops'],
                          'method': method, **{k: v for k, v in info.items() if k != 'missing_support_ids'},
                          'missing_support_ids': '|'.join(info['missing_support_ids'])})
        ledger.append(row)
    (args.output / '逐题审阅.json').write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding='utf8')
    with (args.output / '逐题指标.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    summary = {}
    for method in cases[0]['groups']:
        rows = [r for r in cells if r['method'] == method]
        complete = [r for r in rows if not r['missing_support_ids']]
        incomplete = [r for r in rows if r['missing_support_ids']]
        summary[method] = {
            'full_credit': sum(r['earned'] == 4 for r in rows),
            'all_support_visible': len(complete),
            'full_credit_when_all_support_visible': sum(r['earned'] == 4 for r in complete),
            'full_credit_when_support_missing': sum(r['earned'] == 4 for r in incomplete),
            'by_hops': {str(h): {'n': 16, 'full_credit': sum(r['earned'] == 4 for r in rows if r['hops'] == h),
                                  'all_support_visible': sum(not r['missing_support_ids'] for r in rows if r['hops'] == h)}
                        for h in (2, 3, 4)}}
    (args.output / '分组统计.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    chosen = {14, 16, 18, 19, 26, 29, 34, 35, 44, 46, 48, 1}
    snapshots = []
    for c in cases:
        if c['number'] not in chosen:
            continue
        support_ids = {f'P{h["paragraph_support_idx"]:04d}' for h in c['gold']['question_decomposition']}
        snapshots.append({'number': c['number'], 'id': c['gold']['id'],
                          'question': c['gold']['question'],
                          'reference': c['gold']['answer'], 'decomposition': c['gold']['question_decomposition'],
                          'support_source': [{'id': pid, 'text': c['sample']['paragraphs'][int(pid[1:])]} for pid in sorted(support_ids)],
                          'groups': {m: {'answer': v['record']['answer'], 'earned': v['grade']['earned'],
                                         'judge_reason': v['grade'].get('reason'),
                                         'support_visible_text': [b for b in v['artifact']['selection']['visible_blocks'] if b['id'] in support_ids]}
                                     for m, v in c['groups'].items()}})
    (args.output / '案例证据.json').write_text(json.dumps(snapshots, ensure_ascii=False, indent=2), encoding='utf8')
    print('Reviewed48, metric rows', len(cells))


if __name__ == '__main__':
    main()
