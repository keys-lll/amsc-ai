from brain2 import local_client


def test_qwen35_generation_uses_rkllm_adapter(monkeypatch):
    sent = []
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'response': '辛苦了，我們先找安全的地方休息一下，好嗎？'}
    monkeypatch.setattr(local_client.requests, 'post', lambda url, json, timeout:
                        sent.append((url, json)) or Response())
    assert '辛苦了' in local_client.call_ollama_generate('疲勞')
    assert sent[0][0].endswith('/api/generate')
    assert sent[0][1]['model'] == 'qwen3.5-2b'


def test_all_generated_prompts_are_caring_and_keep_safety(monkeypatch):
    monkeypatch.setattr(local_client, 'find_most_relevant', lambda *a: '')
    prompts = [local_client.build_prompt('urgent', 'drowsiness'),
               local_client.build_followup_prompt('我有點累'),
               local_client.build_open_question_prompt('怎麼改善睡眠'),
               local_client.build_environmental_prompt('雨天')]
    for prompt in prompts:
        assert prompt.startswith(local_client.CARING_TONE)
        assert '溫柔、貼心' in prompt
        assert '不因安慰而淡化疲勞或緊急風險' in prompt
    assert '25 字' in prompts[0]
    assert '300 至 600 字' in prompts[2]

