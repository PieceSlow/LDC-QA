import json
import os
import re
import urllib.error
import urllib.request


class HFTokenizer:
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
        return len(self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


class APIReader:
    def __init__(self, config, seed):
        self.config = config
        self.seed = seed

    def generate(self, messages):
        c = self.config
        base_url = os.environ.get(c.get('base_url_env', 'LDCQA_BASE_URL'), 'http://localhost:8000/v1').rstrip('/')
        key = os.environ.get(c.get('api_key_env', 'LDCQA_API_KEY'), '')
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        payload = {
            'model': c['model'], 'messages': messages,
            'temperature': 0, 'max_tokens': c['max_new_tokens'], 'stream': False,
        }
        if c.get('send_seed', True):
            payload['seed'] = self.seed
        request = urllib.request.Request(base_url + '/chat/completions', data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=c.get('timeout_seconds', 180)) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            # Do not put provider responses or credentials in result files.
            raise RuntimeError(f'Reader HTTP {exc.code}; check endpoint and serving logs') from None
        except urllib.error.URLError:
            raise RuntimeError('Cannot reach reader endpoint; check LDCQA_BASE_URL and server') from None
        choice = result['choices'][0]
        answer = choice['message'].get('content')
        if not isinstance(answer, str):
            raise RuntimeError('Reader did not return text content')
        return {'answer': answer, 'usage': result.get('usage', {}), 'finish_reason': choice.get('finish_reason'), 'model': result.get('model')}


class DenseEncoder:
    def __init__(self, config):
        from sentence_transformers import SentenceTransformer
        self.config = config
        self.model = SentenceTransformer(config['embedding_model'], revision=config.get('revision', 'main'), device=config.get('device', 'cpu'), trust_remote_code=False)

    def documents(self, texts):
        return self.model.encode(texts, batch_size=self.config.get('batch_size', 16), normalize_embeddings=True, show_progress_bar=False)

    def query(self, text):
        prefix = self.config.get('query_prefix', '')
        return self.model.encode([prefix + text], normalize_embeddings=True, show_progress_bar=False)[0]


class LinguaCompressor:
    def __init__(self, config):
        from llmlingua import PromptCompressor
        self.config = config
        self.model = PromptCompressor(
            model_name=config['model'], use_llmlingua2=True,
            device_map=config.get('device', 'cpu'),
            model_config={'revision': config.get('revision', 'main')},
        )

    def compress(self, context, rate):
        result = self.model.compress_prompt(
            context=[context], rate=rate,
            use_context_level_filter=False, use_token_level_filter=True,
            force_tokens=self.config.get('force_tokens', []),
            force_reserve_digit=False, drop_consecutive=False,
            return_word_label=True,
        )
        return {
            'text': result['compressed_prompt'],
            'word_labels': result.get('fn_labeled_original_prompt'),
            'internal_origin_tokens': result.get('origin_tokens'),
            'internal_compressed_tokens': result.get('compressed_tokens'),
        }


class MockTokenizer:
    """Whitespace units for offline plumbing checks only, never model tokens."""
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return ' '.join(tokens)

    def count(self, text):
        return len(self.encode(text))

    def chat_count(self, messages):
        return sum(self.count(m['content']) + 4 for m in messages) + 3


class MockReader:
    def generate(self, messages):
        # Deliberately does not use gold answers or simulate QA performance.
        return {'answer': 'MOCK_OUTPUT', 'usage': {}, 'finish_reason': 'mock', 'model': 'mock'}


class MockEncoder:
    def vector(self, text):
        from collections import Counter
        return Counter(re.findall(r'\w+', text.lower()))

    def documents(self, texts):
        return [self.vector(t) for t in texts]

    def query(self, text):
        return self.vector(text)


class MockCompressor:
    def compress(self, context, rate):
        words = context.split()
        count = max(1, int(len(words) * rate))
        keep = {min(len(words) - 1, int(i * len(words) / count)) for i in range(count)}
        return {'text': ' '.join(w for i, w in enumerate(words) if i in keep), 'word_labels': [{'word': w, 'keep': i in keep} for i, w in enumerate(words)]}
