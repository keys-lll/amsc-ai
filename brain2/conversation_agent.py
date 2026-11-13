# 2026-09-23 新增：/respond 原本是「問一次、答一次就結束」，現在要支援
# 「意圖含糊時主動追問」的多輪對話。這個檔案只放「純決策」——輸入這次的
# 意圖分類結果、目前第幾輪、（可能有的）休息站查詢結果，輸出這輪該回什麼話、
# 要不要配警示音、對話有沒有結束。完全不碰I/O、不管狀態怎麼存，狀態管理
# （目前第幾輪、什麼時候要重置）留給 app.py 負責——跟 decision.py 同一種
# 「純函式」設計，好測試、也好跟 app.py 的實際狀態管理分開來看

from brain2.navigation import SAFE_FALLBACK_MESSAGE, propose, rest_stop_proposal_message

# 意圖含糊時最多追問幾次，超過就不管三七二十一強制收尾，
# 避免駕駛一直含糊其辭、agent 無限追問下去
MAX_TURNS = 3

FOLLOW_UP_MESSAGE = "真的還好嗎？要不要考慮先靠邊找地方休息一下？"
# 駕駛說「沒事很好」，但系統剛剛才真的偵測到疲勞徵兆，不能因為駕駛自己說沒事
# 就完全放鬆戒心——這句話還是要配警示音提醒，安全優先於使用者體驗
FINE_REMINDER_MESSAGE = "請繼續保持專注，如有不適請立即停靠休息。"


def decide_conversation_step(
    intent: str, turn: int, stop_info: str | None, rest_stop: dict | None = None
) -> dict:
    if intent == "need_rest" and rest_stop is not None:
        # 2026-10-02新增（導航）：查到最近的休息站（含座標的 destination 物件，由 app.py 注入）
        # → 不直接結束，改成提議導航並繼續聽駕駛回答（conversation_over=False）。
        # 查不到（rest_stop=None）就落到下面既有的分支，行為完全不變
        return {
            "message": rest_stop_proposal_message(rest_stop),
            "alert_sound": False,
            "conversation_over": False,
            "navigation": propose(rest_stop),
        }

    if intent == "need_rest":
        # 休息站查詢是「錦上添花」，查不到（斷網/鏡像站不穩）就用通用建議，
        # 不能讓這個加值功能拖累整條對話的可用性
        message = f"建議您先找地方休息。{stop_info}" if stop_info else "建議您先找安全地點停靠休息。"
        return {"message": message, "alert_sound": False, "conversation_over": True}

    if intent == "fine":
        return {"message": FINE_REMINDER_MESSAGE, "alert_sound": True, "conversation_over": True}

    # intent == "unclear"：意圖含糊，追問一次，但輪數到上限就不再繼續問，
    # 強制用保底安全訊息收尾（同樣配警示音，這是安全底線，不能省略）
    if turn >= MAX_TURNS:
        return {"message": SAFE_FALLBACK_MESSAGE, "alert_sound": True, "conversation_over": True}
    return {"message": FOLLOW_UP_MESSAGE, "alert_sound": False, "conversation_over": False}
