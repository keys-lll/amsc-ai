"""
一次展示大腦②所有已完成功能的檢查腳本，適合 demo 前跑一次確認、或直接
在老師面前執行，逐段印出「這個功能做了什麼、結果是什麼」。

執行方式：python3 demo_check.py
（不需要先啟動 Flask 服務，這裡直接呼叫各個模組的函式，跳過 HTTP 那一層）
"""

from brain2.decision import judge
from brain2.local_agent import decide_escalation
from brain2.local_client import get_reference_guideline
from brain2.time_context import get_time_risk_note
from brain2.weather_client import get_weather_context


def section(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


# ---------------------------------------------------------------
section("核心功能：規則式急迫程度判斷（decision.judge）")
# ---------------------------------------------------------------
print("閉眼、持續4秒 →", judge(signal_type="drowsiness", detected=True, duration_sec=4))
print("閉眼、持續1秒 →", judge(signal_type="drowsiness", detected=True, duration_sec=1))
print("打哈欠、持續10秒 →", judge(signal_type="yawning", detected=True, duration_sec=10))
print("完全沒偵測到 →", judge(signal_type="drowsiness", detected=False, duration_sec=0))


# ---------------------------------------------------------------
section("Stretch Goal 1：取得即時資訊（天氣）")
# ---------------------------------------------------------------
try:
    print("目前天氣：", get_weather_context())
except Exception as error:
    print("查詢失敗（可能沒有網路）：", error)


# ---------------------------------------------------------------
section("Stretch Goal 1：取得即時資訊（時段風險）")
# ---------------------------------------------------------------
print("假裝現在是下午2點 →", repr(get_time_risk_note(hour=14)) or "（無提示，正常時段）")
print("假裝現在是凌晨3點 →", get_time_risk_note(hour=3))


# ---------------------------------------------------------------
section("Stretch Goal 2：Local RAG 語意搜尋（三種訊號各自查到的準則）")
# ---------------------------------------------------------------
for signal_type in ("drowsiness", "yawning", "inattention"):
    print(f"\n[{signal_type}]")
    print(get_reference_guideline(signal_type))


# ---------------------------------------------------------------
section("Stretch Goal 3：Local Agent 自主升級判斷")
# ---------------------------------------------------------------
print("\n情境A：白天、天氣普通 → 預期維持 normal")
result_a = decide_escalation(
    priority="normal", signal_type="yawning", duration_sec=10,
    weather="晴朗，氣溫約25度", hour=14,
)
print("結果：", result_a)

print("\n情境B：凌晨3點、豪大雨 → 觀察 AI 是否判斷升級")
result_b = decide_escalation(
    priority="normal", signal_type="yawning", duration_sec=10,
    weather="大雨，氣溫約18度", hour=3,
)
print("結果：", result_b)

print("\n情境C：已經是 urgent，Agent 不該介入（直接短路）")
result_c = decide_escalation(priority="urgent", signal_type="drowsiness", duration_sec=10)
print("結果：", result_c, "（應該跟輸入一樣是 urgent）")


# ---------------------------------------------------------------
section("完成，以上為大腦②目前所有已驗證功能")
# ---------------------------------------------------------------
