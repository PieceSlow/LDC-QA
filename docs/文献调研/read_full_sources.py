import concurrent.futures
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'sources' / 'deep_reading'
ROOT.mkdir(exist_ok=True)
URLS = {
    'DOS_RAG.pdf': 'https://aclanthology.org/2025.emnlp-main.1656.pdf',
    'LLMLingua2.pdf': 'https://aclanthology.org/2024.findings-acl.57.pdf',
    'llmlingua_README.md': 'https://raw.githubusercontent.com/microsoft/LLMLingua/main/README.md',
    'llmlingua_prompt_compressor.py': 'https://raw.githubusercontent.com/microsoft/LLMLingua/main/llmlingua/prompt_compressor.py',
    'dos_repo_tree.json': 'https://api.github.com/repos/alex-laitenberger/stronger-baselines-rag/git/trees/main?recursive=1',
    'dos_README.md': 'https://raw.githubusercontent.com/alex-laitenberger/stronger-baselines-rag/main/README.md',
    'llmlingua_head.json': 'https://api.github.com/repos/microsoft/LLMLingua/commits/main',
    'dos_method_tree.json': 'https://api.github.com/repos/alex-laitenberger/dos-rag-eval/git/trees/main?recursive=1',
    'dos_method_README.md': 'https://raw.githubusercontent.com/alex-laitenberger/dos-rag-eval/main/README.md',
    'dos_RAG.py': 'https://raw.githubusercontent.com/alex-laitenberger/dos-rag-eval/781944cddaf8382e75f76772fdb364eca98afccf/source/method/RAG.py',
    'dos_utils.py': 'https://raw.githubusercontent.com/alex-laitenberger/dos-rag-eval/781944cddaf8382e75f76772fdb364eca98afccf/source/method/utils.py',
    'dos_precreate_nodes.py': 'https://raw.githubusercontent.com/alex-laitenberger/dos-rag-eval/781944cddaf8382e75f76772fdb364eca98afccf/source/experiments/quality/precreate_nodes.py',
    'dos_run_experiment.py': 'https://raw.githubusercontent.com/alex-laitenberger/dos-rag-eval/781944cddaf8382e75f76772fdb364eca98afccf/source/experiments/quality/run_experiment.py',
}

def download(item):
    name, url = item
    if (ROOT / name).exists():
        return name, 'cached', url
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        (ROOT / name).write_bytes(data)
        return name, len(data), url
    except Exception as exc:
        return name, str(exc), url

if __name__ == '__main__':
    if sys.argv[1] == 'download':
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(download, URLS.items()):
                print(ascii(result), flush=True)
    if sys.argv[1] == 'extract':
        sys.path.insert(0, str(Path.cwd() / '.research_deps'))
        from pypdf import PdfReader
        for name in ('DOS_RAG', 'LLMLingua2'):
            reader = PdfReader(ROOT / (name + '.pdf'))
            pages = [f'\n===== PDF PAGE {i + 1} =====\n' + page.extract_text() for i, page in enumerate(reader.pages)]
            (ROOT / (name + '.txt')).write_text('\n'.join(pages), encoding='utf-8')
            print(name, len(pages))
