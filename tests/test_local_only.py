import pytest
from brain2 import cloud_client, responder, local_client


def forbidden(*args, **kwargs):
    pytest.fail('Cloud AI must never be invoked')


def test_cloud_sdk_calls_are_retired():
    for fn in (cloud_client.call_cloud_api, cloud_client.classify_reply_cloud,
               cloud_client.answer_open_question_cloud):
        with pytest.raises(RuntimeError, match='Cloud AI removed'):
            fn('test')


def test_generation_ignores_injected_cloud():
    result = responder.generate_message('urgent', 'drowsiness', cloud_fn=forbidden,
                                        local_fn=lambda *a: '請靠邊休息。')
    assert result['source'] == 'local'


def test_detailed_answer_is_not_rejected_or_truncated():
    text = '請先在安全處停車。' * 50
    result = responder.answer_open_question('說明原因', cloud_fn=forbidden,
                 local_fn=lambda *a, **kw: text, timeout=120, budget=120)
    assert result == {'source': 'local', 'message': text}


def test_open_question_prompt_requests_detail_but_alert_stays_short(monkeypatch):
    detailed = local_client.build_open_question_prompt('如何改善睡眠？')
    assert '300 至 600 字' in detailed
    assert '25 字' not in detailed
    monkeypatch.setattr(local_client, 'find_most_relevant', lambda *a: '')
    assert '25 字' in local_client.build_prompt('urgent', 'drowsiness')


def test_environment_and_followup_never_use_cloud():
    assert responder.generate_environmental_message('雨天', cloud_fn=forbidden,
             local_fn=lambda *a: '請減速。')['source'] == 'local'
    assert responder.generate_followup_message('嗯', cloud_fn=forbidden,
             local_fn=lambda *a: '需要休息嗎？')['source'] == 'local'
