"""封装模型调用，让基线代码只关心如何处理文档。

真实实验使用分词器、模型和问答服务；Mock 类只用于离线检查程序流程。
"""
import json
import os
import re
import urllib.error
import urllib.request
import time

from .local_env import load_local_env
from .model_files import resolve_model_files


class HFTokenizer:
    """使用问答模型自己的分词规则，统一计算各个方法的输入长度。"""
    def __init__(self, config):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            config['tokenizer'], revision=config.get('tokenizer_revision', 'main'),
            trust_remote_code=False,
        )
        if not self.tokenizer.chat_template:
            raise ValueError('Reader tokenizer must provide a chat template')

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def count(self, text):
        return len(self.encode(text))

    def chat_count(self, messages):
        # 聊天模板也占长度，计数时包含角色标记和开始生成答案的标记。
        return len(self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


class EstimatedTokenizer:
    """用固定的公开分词规则估算预算，供尚无官方分词器的 API 试跑使用。"""
    def __init__(self, config):
        import tiktoken
        self.encoding = tiktoken.get_encoding(config['tokenizer_encoding'])

    def encode(self, text):
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, tokens):
        return self.encoding.decode(tokens)

    def count(self, text):
        return len(self.encode(text))

    def chat_count(self, messages):
        # 这里只是长度预检，不代表服务端实际的聊天模板计数。
        return sum(self.count(m['content']) + 4 for m in messages) + 3


def load_tokenizer(config):
    if config.get('tokenizer_backend', 'huggingface') == 'tiktoken_estimate':
        return EstimatedTokenizer(config)
    if config.get('tokenizer_backend', 'huggingface') != 'huggingface':
        raise ValueError('Unknown tokenizer_backend')
    return HFTokenizer(config)


class APIReader:
    """通过兼容 Chat Completions 的服务调用统一的问答模型。"""
    def __init__(self, config, seed):
        load_local_env()
        self.config = config
        self.seed = seed

    def generate(self, messages):
        """发送实际提示，返回回答、服务端 token 用量和结束原因。"""
        c = self.config
        base_url = os.environ.get(c.get('base_url_env', 'LDCQA_BASE_URL'), c.get('base_url', 'http://localhost:8000/v1')).rstrip('/')
        # 地址和密钥从环境变量读取，配置文件中只保存环境变量名。
        key = os.environ.get(c.get('api_key_env', 'LDCQA_API_KEY'), '')
        if c.get('require_api_key', False) and not key:
            raise ValueError('Set ' + c.get('api_key_env', 'LDCQA_API_KEY') + ' before calling the reader')
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        payload = {
            'model': c['model'], 'messages': messages,
            'temperature': 0, 'max_tokens': c['max_new_tokens'], 'stream': False,
        }
        if c.get('send_seed', True):
            payload['seed'] = self.seed
        # 同时接受 /v1 基地址和用户示例里的完整 /chat/completions 地址。
        url = base_url if base_url.endswith('/chat/completions') else base_url + '/chat/completions'
        request = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=c.get('timeout_seconds', 180)) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            # 只保存 HTTP 状态，不把可能包含敏感信息的服务响应写入结果。
            raise RuntimeError(f'Reader HTTP {exc.code}; check endpoint and serving logs') from None
        except urllib.error.URLError:
            raise RuntimeError('Cannot reach reader endpoint; check LDCQA_BASE_URL and server') from None
        choice = result['choices'][0]
        answer = choice['message'].get('content')
        if not isinstance(answer, str):
            raise RuntimeError('Reader did not return text content')
        return {'answer': answer, 'usage': result.get('usage', {}), 'finish_reason': choice.get('finish_reason'), 'model': result.get('model'), 'system_fingerprint': result.get('system_fingerprint')}


class DenseEncoder:
    """把文档片段和问题转为向量，供 RAG 比较相似度。"""
    def __init__(self, config):
        from sentence_transformers import SentenceTransformer
        self.config = config
        self.source = resolve_model_files(config['embedding_model'], config.get('revision'))
        self.model = SentenceTransformer(self.source['snapshot_path'],
                                        device=config.get('device', 'cpu'),
                                        trust_remote_code=False, local_files_only=True)

    def documents(self, texts):
        # 向量归一化后，两个向量的点积就等于余弦相似度。
        return self.model.encode(texts, batch_size=self.config.get('batch_size', 16), normalize_embeddings=True, show_progress_bar=False)

    def query(self, text):
        # 某些编码器要求问题带检索前缀；文档片段不添加这个前缀。
        prefix = self.config.get('query_prefix', '')
        return self.model.encode([prefix + text], normalize_embeddings=True, show_progress_bar=False)[0]


class LinguaCompressor:
    """调用官方 LLMLingua-2，只压缩文档，不输入当前问题。"""
    def __init__(self, config):
        from llmlingua import PromptCompressor
        self.config = config
        self.source = resolve_model_files(config['model'], config.get('revision'))
        self.model = PromptCompressor(
            model_name=self.source['snapshot_path'], use_llmlingua2=True,
            device_map=config.get('device', 'cpu'),
            model_config={'local_files_only': True, 'trust_remote_code': False},
        )

    def compress(self, context, rate):
        """rate 是期望保留的比例；同时取回词标签，供失败分析使用。"""
        return self.compress_blocks([context], rate)

    def normalize_source_paragraphs(self, paragraphs):
        """复现 LLMLingua-2 的 tokenizer 字符规范化与未知词跳过，用于段落溯源。"""
        tokenizer = self.model.tokenizer
        input_ids = tokenizer(paragraphs, add_special_tokens=False, verbose=False)['input_ids']
        return tokenizer.batch_decode(input_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def compress_blocks(self, contexts, rate):
        """官方多 context 接口；基线只传一个整篇 context，分段仅用于耗时对照。"""
        profile = {'source_context_count': len(contexts), 'forward_calls': 0,
                   'forward_seconds': 0.0, 'forward_batches': []}
        # 只测量，不替换模型输出；每次压缩都保存真实前向批次形状。
        def before(module, args, kwargs):
            profile['_start'] = time.perf_counter()
            ids = kwargs.get('input_ids')
            if ids is not None:
                profile['forward_batches'].append(list(ids.shape))
        def after(module, args, output):
            profile['forward_calls'] += 1
            profile['forward_seconds'] += time.perf_counter() - profile.pop('_start')
        model = self.model.model
        pre = model.register_forward_pre_hook(before, with_kwargs=True)
        post = model.register_forward_hook(after)
        start = time.perf_counter()
        try:
            result = self.model.compress_prompt(
            context=contexts, rate=rate,
            use_context_level_filter=False, use_token_level_filter=True,
            force_tokens=self.config.get('force_tokens', []),
            force_reserve_digit=False, drop_consecutive=False,
            return_word_label=True,
            )
        finally:
            pre.remove()
            post.remove()
        profile['total_seconds'] = time.perf_counter() - start
        profile['non_forward_seconds'] = profile['total_seconds'] - profile['forward_seconds']
        import torch
        profile['torch_threads'] = torch.get_num_threads()
        # 内部 token 数作为诊断记录，最终预算由外部问答模型分词器判断。
        return {
            'text': result['compressed_prompt'],
            'texts': result['compressed_prompt_list'],
            'profile': profile,
            'word_labels': result.get('fn_labeled_original_prompt'),
            'internal_origin_tokens': result.get('origin_tokens'),
            'internal_compressed_tokens': result.get('compressed_tokens'),
        }


class MockTokenizer:
    """用空白切词来检查流程；这里的长度不是真实模型的 token 数。"""
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return ' '.join(tokens)

    def count(self, text):
        return len(self.encode(text))

    def chat_count(self, messages):
        return sum(self.count(m['content']) + 4 for m in messages) + 3


class MockReader:
    """固定返回占位文字，避免把模拟运行误当作真实问答成绩。"""
    def generate(self, messages):
        # 不读取参考答案，也不尝试模拟模型的正确率。
        return {'answer': json.dumps({'answer': 'MOCK_OUTPUT', 'evidence_ids': []}), 'usage': {}, 'finish_reason': 'mock', 'model': 'mock'}


class MockEncoder:
    """用词出现的次数代替向量，离线检查检索和排序代码。"""
    def vector(self, text):
        from collections import Counter
        return Counter(re.findall(r'\w+', text.lower()))

    def documents(self, texts):
        return [self.vector(t) for t in texts]

    def query(self, text):
        return self.vector(text)


class MockCompressor:
    """按固定间隔保留词，检查长度控制和缓存；不代表真实压缩算法。"""
    def compress(self, context, rate):
        words = context.split()
        count = max(1, int(len(words) * rate))
        keep = {min(len(words) - 1, int(i * len(words) / count)) for i in range(count)}
        return {'text': ' '.join(w for i, w in enumerate(words) if i in keep), 'word_labels': [{'word': w, 'keep': i in keep} for i, w in enumerate(words)]}

    def compress_blocks(self, contexts, rate):
        results = [self.compress(text, rate) for text in contexts]
        return {'texts': [r['text'] for r in results],
                'text': '\n\n'.join(r['text'] for r in results),
                'word_labels': [r['word_labels'] for r in results]}
