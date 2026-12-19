"""确认两个本地模型实际使用固定目录，缺少版本时不悄悄改用最新文件。"""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ldcqa.backends import DenseEncoder, LinguaCompressor
from ldcqa.model_files import resolve_model_files


class ModelFileTests(unittest.TestCase):
    def test_pinned_revision_resolves_from_local_cache(self):
        revision = 'a' * 40
        with patch('huggingface_hub.snapshot_download', return_value='cached-model') as download:
            source = resolve_model_files('owner/model', revision)
        download.assert_called_once_with(repo_id='owner/model', revision=revision, local_files_only=True)
        self.assertEqual(source['snapshot_path'], str(Path('cached-model').absolute()))
        self.assertEqual(source['revision'], revision)

    def test_missing_cache_downloads_same_revision(self):
        from huggingface_hub.errors import LocalEntryNotFoundError
        revision = 'b' * 40
        with patch('huggingface_hub.snapshot_download', side_effect=[LocalEntryNotFoundError('missing'), 'cached-model']) as download:
            resolve_model_files('owner/model', revision)
        self.assertEqual(download.call_args_list[1].kwargs, {'repo_id': 'owner/model', 'revision': revision})

    def test_mutable_revision_is_rejected(self):
        for revision in (None, 'main', 'latest', 'abc123'):
            with self.assertRaisesRegex(ValueError, 'commit ID'):
                resolve_model_files('owner/model', revision)

    def test_both_backends_load_resolved_directory(self):
        source = {'repo_id': 'owner/model', 'revision': 'c' * 40, 'snapshot_path': '/fixed/model'}
        encoder_factory, compressor_factory = Mock(), Mock()
        with patch('ldcqa.backends.resolve_model_files', return_value=source):
            with patch.dict('sys.modules', {'sentence_transformers': SimpleNamespace(SentenceTransformer=encoder_factory),
                                           'llmlingua': SimpleNamespace(PromptCompressor=compressor_factory)}):
                encoder = DenseEncoder({'embedding_model': 'owner/model', 'revision': source['revision']})
                compressor = LinguaCompressor({'model': 'owner/model', 'revision': source['revision']})
        self.assertEqual(encoder_factory.call_args.args, ('/fixed/model',))
        self.assertTrue(encoder_factory.call_args.kwargs['local_files_only'])
        self.assertEqual(compressor_factory.call_args.kwargs['model_name'], '/fixed/model')
        self.assertTrue(compressor_factory.call_args.kwargs['model_config']['local_files_only'])
        self.assertEqual(encoder.source, source)
        self.assertEqual(compressor.source, source)


if __name__ == '__main__':
    unittest.main()
