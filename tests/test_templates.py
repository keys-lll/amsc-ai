from brain2.templates import template_message


def test_urgent_template_mentions_signal():
    result = template_message(priority="urgent", signal_type="drowsiness")
    # 這一層一定是固定範本，source 應該永遠是 "template"
    assert result["source"] == "template"
    # 訊息裡應該要看得到訊號資訊（中文「疲勞閉眼」或至少原始代號），不能是空的
    assert "疲勞閉眼" in result["message"] or "drowsiness" in result["message"]
    assert len(result["message"]) > 0


def test_normal_template_is_different_from_urgent():
    # 同一個訊號類型，但急迫程度不同，兩句話應該長得不一樣
    urgent = template_message(priority="urgent", signal_type="drowsiness")
    normal = template_message(priority="normal", signal_type="drowsiness")
    assert urgent["message"] != normal["message"]


def test_none_priority_has_empty_message():
    result = template_message(priority="none", signal_type="drowsiness")
    assert result["message"] == ""
    assert result["source"] == "template"
