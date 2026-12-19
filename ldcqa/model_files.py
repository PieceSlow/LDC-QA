"""先确定模型文件的固定目录，再把同一目录交给模型和分词器。"""
from pathlib import Path
import re


def resolve_model_files(repo_id, revision):
    """优先复用本地快照；缺少文件时只下载指定版本，不回退到main。"""
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Local model revision must be a full 40-character commit ID')
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        folder = snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        folder = snapshot_download(repo_id=repo_id, revision=revision)
    folder = str(Path(folder).absolute())
    return {'repo_id': repo_id, 'revision': revision, 'snapshot_path': folder}
