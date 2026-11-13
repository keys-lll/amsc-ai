import re

# 2026-10-02新增（意圖保險，審查 Minor 3）：否定判斷的共用小工具。
# ml/dataset.py 的 label_hint（視窗 5 字、否定詞較多，用來稽核語料標籤）與
# intent_safety.py 的 safety_override（視窗 2 字、較保守，用來強制改判）
# 原本各抄了一份「地名遮蔽」「小句切分」，現在合併成這一份；視窗大小與否定詞表仍由各自決定。
PLACE_NAMES = ("休息站", "休息區", "休息室")  # 地名不是疲勞字眼，偵測前先遮掉
CLAUSE_BREAK = re.compile(r"[，,。！？!?、…\s]")  # 標點與空白＝小句邊界，否定詞不跨小句


def mask_places(text: str) -> str:
    for place in PLACE_NAMES:
        text = text.replace(place, "〇" * len(place))
    return text


def clause_before(text: str, pos: int) -> str:
    # 取 pos 之前、同一小句的文字（逗號句號之前的不算）
    return CLAUSE_BREAK.split(text[:pos])[-1]
