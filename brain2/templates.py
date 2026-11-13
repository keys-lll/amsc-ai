# 訊號類型代號對照表：視覺隊友傳來的是英文代號（如 "drowsiness"）
# 顯示給人看的警示句要用中文，所以要有這個「翻譯字典」
SIGNAL_NAMES = {
    "drowsiness": "疲勞閉眼",
    "yawning": "打哈欠",
    "inattention": "分心未看路",
}

# 三種急迫程度，各自對應一句固定範本
# {signal} 是佔位符，稍後會被 .format() 換成真正的訊號中文名稱
# 這是「第三層保底」——不管雲端、本地 Ollama 是不是都掛了，這裡永遠有話可以說。
# 2026-09-29新增：原本句尾固定標示「(系統提醒)」，跟雲端／本地做出區隔。
# 2026-10-03修正（駕駛實測 D-5b）：標記會被 TTS 唸出來，message 改成乾淨文字；
# 來源（template／cloud／local）看回應的 source 欄位，HMI 若要用耳朵分辨自己依 source 加短提示。
# 語氣刻意保持最簡短、最直白，不像雲端/本地那樣有額外的語氣潤飾
_TEMPLATES = {
    "urgent": "⚠️ 偵測到駕駛{signal}，請立即注意行車安全",
    "normal": "偵測到駕駛{signal}徵兆，建議適時休息",
    "none": "",  # 沒有警示時，就是空字串，畫面上不用顯示任何話
}


def template_message(priority: str, signal_type: str) -> dict:
    # .get(signal_type, signal_type) 是防呆：字典裡查不到（例如隊友傳來新的訊號類型）
    # 就直接顯示原始英文代號，不會讓程式整個報錯掛掉
    signal_name = SIGNAL_NAMES.get(signal_type, signal_type)

    # 同樣道理，.get(priority, "") 是防呆：傳進奇怪的急迫程度字串，
    # 找不到對應範本就給空字串
    text = _TEMPLATES.get(priority, "").format(signal=signal_name)

    # 2026-09-28改成"template"：這裡永遠是寫死的固定句子，不是本地Ollama生成的，
    # 用"template"才誠實區分開來，不要跟"local"（本地AI真的成功回應）混在一起
    return {"message": text, "source": "template"}
