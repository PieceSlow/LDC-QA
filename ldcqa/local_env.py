"""读取仓库根目录的本地连接配置，不打印密钥，也不执行文件中的内容。"""
import os
from pathlib import Path


def load_local_env(path=None):
    """只识别密钥和服务地址；终端中已有的设置优先于文件。"""
    path = Path(path) if path is not None else Path(__file__).resolve().parent.parent / '.env'
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        name, value = line.split('=', 1)
        name, value = name.strip(), value.strip()
        if name not in ('LDCQA_API_KEY', 'LDCQA_BASE_URL', 'LDCQA_JUDGE_API_KEY', 'LDCQA_JUDGE_BASE_URL'):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if value and name not in os.environ:
            os.environ[name] = value
