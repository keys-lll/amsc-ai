import random
import sys

from brain2.ml.dataset import DATA_DIR, load_heldout

# 2026-10-02新增（意圖強化）：語音辨識錯字（STT typo）模擬器。
# 比喻：駕駛講話經過「語音轉文字」就像傳話遊戲——聽起來一樣的字會被寫成別的字
# （「休息」變「修習」、「累」變「壘」），句子意思沒變，但文字長得不一樣，
# 而分類器是看文字（bge-m3 向量）的，字一換向量就會偏。這個檔案做兩件事：
#   1. 產生「錯字測試集」：拿 held-out 每句換 1～2 個詞，量分類器遇到錯字會掉多少分；
#   2. （選用）資料增強：訓練句也以某機率加一個錯字版，讓模型見過錯字長什麼樣。
# 全部用固定 seed 的 random.Random，同樣輸入永遠同樣輸出，報告才可重現。
# 執行：.venv/bin/python -m brain2.ml.augment_stt  →  寫出 intent_heldout_stt.tsv
STT_HELDOUT_PATH = DATA_DIR / "intent_heldout_stt.tsv"

# 同音／近音替換表：(原詞, [可能被辨識成的錯字…])。
# 來源：台灣口音常見混淆（ㄣ/ㄥ、ㄕ/ㄙ、ㄖ/ㄌ 不分、ㄏ/ㄈ）與注音輸入選錯字（的/得、在/再、那/哪、做/作、以/已）。
# 【語意不安全】「不／沒／不用／不累」→「步／每／妹／部／不壘」這群會讓否定消失（fine 句變得像 need_rest）；
# 它們模擬真實辨識錯誤所以留著，但要知道錯字測試集的 fine→need_rest 錯誤大多來自這裡（見報告），
# 增強時這些錯字版標籤仍沿用原句（fine），對模型是「安全方向」的教學。
# 詞長的放前面無所謂——挑選時用「位置」而不是「順序」，且同位置優先取較長的詞（見 make_stt_variant）
SUBSTITUTIONS: list[tuple[str, list[str]]] = [
    # --- 疲勞核心詞（最重要：換掉這些最容易讓模型誤判）---
    ("休息站", ["修習站", "修息站"]),
    ("休息區", ["修習區", "修息區"]),
    ("休息", ["修習", "修息", "休習"]),
    ("累", ["壘", "淚", "類"]),
    ("睏", ["困", "捆"]),
    ("睡覺", ["水覺", "睡叫"]),
    ("睡", ["誰", "水"]),
    ("想", ["像", "響"]),
    ("眼皮", ["演皮", "眼疲"]),
    ("眼", ["演", "嚴"]),
    ("撐", ["稱", "成"]),
    ("疲勞", ["皮勞", "疲牢"]),
    ("恍神", ["慌神", "晃神"]),
    ("度估", ["度古", "賭估"]),
    ("瞌睡", ["磕睡", "科睡"]),
    ("哈欠", ["哈嗆"]),
    ("提神", ["提身", "體神"]),
    ("清醒", ["輕醒", "青醒"]),
    ("精神", ["經神", "精身"]),
    ("痠", ["酸", "孫"]),
    ("酸", ["痠", "孫"]),
    ("暈", ["運", "雲"]),
    ("視線", ["是線", "事線"]),
    ("模糊", ["模湖", "磨糊"]),
    ("專注", ["專住", "轉注"]),
    ("專心", ["專新", "轉心"]),
    ("注意", ["住意", "主意"]),
    # --- 地點／導航詞 ---
    ("廁所", ["測所", "側所"]),
    ("洗手間", ["洗守間", "洗首間"]),
    ("加油站", ["佳油站", "加由站"]),
    ("加油", ["佳油", "加有"]),
    ("交流道", ["交留道", "交流到"]),
    ("服務區", ["服務去", "服務取"]),
    ("超商", ["超傷", "抄商"]),
    ("便利商店", ["便利商點", "便力商店"]),
    ("停車場", ["聽車場", "停車廠"]),
    ("停車", ["聽車", "廷車"]),
    ("導航", ["到航", "倒航"]),
    ("國道", ["國到", "果道"]),
    ("塞車", ["賽車", "塞扯"]),
    ("路況", ["路礦"]),
    ("附近", ["付近", "副近"]),
    ("咖啡", ["咖非", "卡啡"]),
    ("目的地", ["木的地"]),
    ("多久", ["多九", "多玖"]),
    ("公里", ["公裡", "公理"]),
    ("哪裡", ["那裡", "哪里"]),
    ("開車", ["開扯", "該車"]),
    ("前面", ["錢面", "前麵"]),
    # --- 口語常用詞 ---
    ("還好", ["還號", "孩好"]),
    ("沒事", ["沒是", "每事"]),
    ("不用", ["部用", "不勇"]),
    ("剛剛", ["鋼鋼", "剛綱"]),
    ("不累", ["不壘", "步累"]),
    ("好睏", ["好困", "好捆"]),
    ("擔心", ["單心", "丹心"]),
    ("緊張", ["金張", "僅張"]),
    ("掌控", ["掌空", "長控"]),
    ("安全", ["安泉", "按全"]),
    ("方向盤", ["方向般", "方嚮盤"]),
    ("正常", ["正嘗", "整常"]),
    ("一切", ["一且", "衣切"]),
    # --- 注音輸入常見同音字誤選（單字）---
    ("的", ["得", "地"]),
    ("在", ["再"]),
    ("再", ["在"]),
    ("那", ["哪"]),
    ("哪", ["那"]),
    ("做", ["作"]),
    ("以", ["已"]),
    ("他", ["它"]),
    ("你", ["妳"]),
    ("好", ["號", "豪"]),
    ("是", ["事", "市"]),
    ("有", ["又", "油"]),
    ("沒", ["每", "妹"]),
    ("嗎", ["媽", "馬"]),
    ("啦", ["拉"]),
    ("點", ["店", "電"]),
    ("開", ["該", "凱"]),
    ("車", ["扯", "徹"]),
    ("路", ["露", "鹿"]),
    ("停", ["聽", "廷"]),
    ("找", ["招", "照"]),
    ("下", ["夏", "嚇"]),
    ("要", ["藥", "耀"]),
    ("到", ["道", "倒"]),
    ("多", ["朵", "躲"]),
    ("會", ["回", "惠"]),
    ("可", ["渴", "克"]),
    ("幫", ["綁", "邦"]),
    ("去", ["趣", "取"]),
    ("頭", ["投", "透"]),
    ("很", ["恨", "狠"]),
    ("就", ["救", "舊"]),
    ("還", ["孩", "海"]),
    ("近", ["進", "盡"]),
    ("現", ["線", "限"]),
    ("前", ["錢", "潛"]),
    ("面", ["麵", "密"]),
    ("一", ["衣", "依"]),
    ("不", ["步", "部"]),
    ("了", ["啦", "嘞"]),
    ("個", ["各", "哥"]),
    ("這", ["者", "遮"]),
    ("風", ["瘋", "封"]),
    ("大", ["打", "達"]),
]


def make_stt_variant(sentence: str, rng: random.Random) -> str:
    # 步驟一：找出句子裡所有「可以被換的詞」與位置。同一位置有多個詞（休息站 vs 休息 vs 休）時只留最長的，
    # 否則「休息站」會被當成「休息」＋「站」換兩次，不像真的辨識錯誤
    spans: dict[int, tuple[int, str]] = {}
    for original, _ in SUBSTITUTIONS:
        start = sentence.find(original)
        while start != -1:
            if start not in spans or len(original) > spans[start][0]:
                spans[start] = (len(original), original)
            start = sentence.find(original, start + 1)
    if not spans:
        return sentence
    # 步驟二：先挑「換幾處」（1 或 2），再挑位置；位置不能重疊，避免同一個字被換兩次（連鎖替換）。
    # 先照詞長由長到短排、同長度才洗牌，讓核心疲勞詞（兩字以上）比「的」「在」這種單字更常被選到，
    # 因為真實辨識錯誤影響大的是內容詞
    candidates = sorted(spans.items(), key=lambda item: (-item[1][0], rng.random()))
    want = rng.choice([1, 2])
    chosen: list[tuple[int, int, str]] = []
    for start, (length, original) in candidates:
        if len(chosen) >= want:
            break
        if all(start + length <= s or e <= start for s, e, _ in chosen):
            chosen.append((start, start + length, original))
    # 步驟三：由右往左替換，左邊的位置索引才不會因為右邊字數變動而跑掉
    table = dict(SUBSTITUTIONS)
    result = sentence
    for start, end, original in sorted(chosen, reverse=True):
        result = result[:start] + rng.choice(table[original]) + result[end:]
    return result


def make_stt_heldout(rows: list[tuple[str, str]], seed: int = 42) -> list[tuple[str, str]]:
    # 每句 held-out 生一個錯字版，標籤沿用（錯字不改變駕駛真正想表達的意思）；固定 seed 可重現
    rng = random.Random(seed)
    return [(make_stt_variant(text, rng), label) for text, label in rows]


def augment_training(
    train: list[tuple[str, str]], seed: int = 43, probability: float = 0.5
) -> list[tuple[str, str]]:
    # 資料增強：每個訓練句以 probability 的機率「多」產生一個錯字版（原句仍保留）。
    # 只拿訓練句呼叫，測試集絕不碰，所以不會污染評估；seed 跟測試集的 42 錯開
    rng = random.Random(seed)
    extra = []
    for text, label in train:
        if rng.random() < probability:
            variant = make_stt_variant(text, rng)
            if variant != text:
                extra.append((variant, label))
    return extra


def main() -> None:
    rows = load_heldout()
    stt_rows = make_stt_heldout(rows)
    STT_HELDOUT_PATH.write_text("\n".join(f"{t}\t{l}" for t, l in stt_rows) + "\n", encoding="utf-8")
    print(f"已寫出 {len(stt_rows)} 句錯字版到 {STT_HELDOUT_PATH}")
    for (orig, _), (stt, _) in list(zip(rows, stt_rows))[:8]:
        print(f"  {orig}  →  {stt}")


if __name__ == "__main__":
    sys.exit(main())
