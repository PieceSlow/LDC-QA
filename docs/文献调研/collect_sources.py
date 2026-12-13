"""Collect public publication metadata and abstracts from ACL Anthology."""
import concurrent.futures
import json
import re
import time
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta = {}
        self.links = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'meta' and attrs.get('name', '').startswith('citation_'):
            self.meta.setdefault(attrs['name'], []).append(attrs.get('content', ''))
        if tag == 'a':
            self.current = {'url': attrs.get('href', ''), 'class': attrs.get('class', ''), 'text': ''}

    def handle_data(self, data):
        if self.current is not None:
            self.current['text'] += data

    def handle_endtag(self, tag):
        if tag == 'a' and self.current is not None:
            self.links.append(self.current)
            self.current = None


def plain(value):
    return unescape(re.sub('<[^>]+>', '', value)).strip()

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'sources'
CACHE.mkdir(exist_ok=True)


def fetch(url):
    path = CACHE / (url.rstrip('/').split('/')[-1] + '.html')
    if path.exists():
        return path.read_text(encoding='utf-8')
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Academic literature review contact via public web'})
            with urllib.request.urlopen(req, timeout=60) as response:
                html = response.read().decode('utf-8')
            path.write_text(html, encoding='utf-8')
            return html
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def scan(volume):
    url = 'https://aclanthology.org/' + volume + '/'
    parser = Tags()
    parser.feed(fetch(url))
    matches = []
    pattern = re.compile(r'LLMLingua|LongBench|Lost in the Middle|Long.Context|Long.Document|Context Compression|CompAct|LaRA:|SARA:|SCBench|Retrieval.Augmented|MuSiQue|Qasper|Unanswerable|∞Bench|InfiniteBench', re.I)
    for a in parser.links:
        if 'align-middle' not in a['class']:
            continue
        title = a['text'].strip()
        if pattern.search(title):
            href = a['url']
            matches.append({'title': title, 'url': 'https://aclanthology.org' + href if href.startswith('/') else href})
    return matches


def paper(url):
    html = fetch(url)
    parser = Tags()
    parser.feed(html)
    abstract = re.search(r'<div[^>]*class=[^>]*acl-abstract[^>]*>(.*?)</div>', html, re.S)
    return {'url': url, 'metadata': parser.meta,
            'abstract': re.sub(r'^Abstract\s*', '', plain(abstract.group(1))) if abstract else '',
            'links': [{'text': a['text'].strip(), 'url': a['url']} for a in parser.links if any(k in a['url'] for k in ('github.com', '.pdf', '.bib'))]}


if __name__ == '__main__':
    import sys
    mode = sys.argv[1]
    if mode == 'scan':
        volumes = sys.argv[2:]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for volume, result in zip(volumes, pool.map(scan, volumes)):
                print(json.dumps({'volume': volume, 'papers': result}, ensure_ascii=True), flush=True)
    elif mode == 'papers':
        urls = sys.argv[2:]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(paper, urls))
        existing = ROOT / 'sources' / 'verified_papers.json'
        old = json.loads(existing.read_text(encoding='utf-8')) if existing.exists() else []
        merged = {item['url']: item for item in old + results}
        existing.write_text(json.dumps(list(merged.values()), ensure_ascii=False, indent=2), encoding='utf-8')
        for item in results:
            print(json.dumps(item, ensure_ascii=True), flush=True)
