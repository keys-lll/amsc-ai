import json
from unittest.mock import patch

import brain2.app as brain2_app


def test_respond_stream_open_question_emits_deltas_and_done():
    client = brain2_app.app.test_client()
    with brain2_app._conversation_lock:
        brain2_app._conversation_extended = True
        brain2_app._conversation_turn = 0
        brain2_app._nav_reset_locked()

    def fake_stream(reply_text, poi_context=None, timeout=120, env_context=None):
        yield "建議每開兩小時"
        yield "就休息十五分鐘。"

    with patch.object(brain2_app, "answer_open_question_local_stream", side_effect=fake_stream):
        resp = client.post("/respond/stream", json={"reply": "長途開車怎麼避免疲勞？"})

    assert resp.status_code == 200
    assert resp.mimetype == "application/x-ndjson"
    lines = [json.loads(line) for line in resp.get_data(as_text=True).splitlines() if line.strip()]
    assert [e for e in lines if e["type"] == "delta"] == [
        {"type": "delta", "delta": "建議每開兩小時"},
        {"type": "delta", "delta": "就休息十五分鐘。"},
    ]
    done = lines[-1]
    assert done["type"] == "done"
    assert done["message"] == "建議每開兩小時就休息十五分鐘。"
    assert done["intent"] == "question"
    assert done["source"] == "local"
    assert done["conversation_over"] is False


def test_respond_stream_emergency_returns_single_done_event():
    client = brain2_app.app.test_client()
    resp = client.post("/respond/stream", json={"reply": "幫我叫救護車"})
    assert resp.status_code == 200
    assert resp.mimetype == "application/x-ndjson"
    lines = [json.loads(line) for line in resp.get_data(as_text=True).splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["type"] == "done"
    assert lines[0]["alert_sound"] is True
    assert lines[0]["conversation_over"] is True
