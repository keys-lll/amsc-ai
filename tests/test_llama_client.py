import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
from brain2 import local_client


class Response:
    def __init__(self, content):
        self.content = content
    def raise_for_status(self):
        pass
    def json(self):
        return self.content


def test_qwen8b_chat_request_and_response(monkeypatch):
    sent = []
    def post(url, json, timeout):
        sent.append((url, json, timeout))
        return Response({'choices': [{'message': {'content': '請先休息。'}}]})
    monkeypatch.setattr(local_client.requests, 'post', post)
    assert local_client.call_ollama_generate('你好') == '請先休息。'
    url, body, _ = sent[0]
    assert url.endswith('/v1/chat/completions')
    assert body['model'] == 'Qwen3-8B'
    assert body['messages'] == [{'role': 'user', 'content': '你好'}]
    assert body['chat_template_kwargs']['enable_thinking'] is False
    assert body['max_tokens'] == 768
    assert 'keep_alive' not in body


@pytest.mark.parametrize('body', [{}, {'choices': []},
    {'choices': [{'message': {'content': None}}]},
    {'choices': [{'message': {'content': '   '}}]},
    {'choices': [{'message': {'content': '<think>unfinished'}}]}])
def test_invalid_or_unfinished_answers_fail_for_template_fallback(monkeypatch, body):
    monkeypatch.setattr(local_client.requests, 'post', lambda *a, **kw: Response(body))
    with pytest.raises(ValueError):
        local_client.call_ollama_generate('你好')


def test_reasoning_is_not_sent_to_android(monkeypatch):
    monkeypatch.setattr(local_client.requests, 'post', lambda *a, **kw:
        Response({'choices': [{'message': {'content': '<think>私有分析</think>最終答案'}}]}))
    assert local_client.call_ollama_generate('測試') == '最終答案'


def test_health_and_warmup_use_llama_not_ollama(monkeypatch):
    calls = []
    monkeypatch.setattr(local_client.requests, 'get', lambda url, timeout:
                        calls.append(('GET', url, None)) or Response({}))
    monkeypatch.setattr(local_client.requests, 'post', lambda url, json, timeout:
                        calls.append(('POST', url, json)) or Response({'choices': [{'message': {'content': '好'}}]}))
    assert local_client.keep_generate_model_warm()
    assert local_client.warm_generate_model()
    assert calls[0][1].endswith('/health')
    assert calls[-1][2]['max_tokens'] == 1


def test_launcher_pins_alias_single_slot_and_no_thinking():
    path = Path(__file__).resolve().parents[1] / 'rk3588/server.py'
    spec = importlib.util.spec_from_file_location('llama_launcher', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = SimpleNamespace(llama_dir=Path('/opt/rk-llama'), model=Path('/models/qwen.gguf'),
                           host='127.0.0.1', port=8088, context=2048, max_new_tokens=768)
    command = module.build_command(args)
    assert command[0] == '/opt/rk-llama/build/bin/llama-server'
    assert command[command.index('--alias') + 1] == 'Qwen3-8B'
    assert command[command.index('--parallel') + 1] == '1'
    assert command[command.index('--reasoning') + 1] == 'off'
    assert module.launch_environment(args.llama_dir)['RKNPU_HYBRID'] == 'W8A8_STANDARD'
