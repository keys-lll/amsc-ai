# 匯入第三層保底用的固定範本，這是唯一「寫死」直接匯入的東西，
# 因為範本層不需要外部依賴，永遠可以直接呼叫
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from brain2.templates import template_message

# 2026-09-29新增：實測發現 Gemini SDK 自己設定的 http_options.timeout
# 不可靠——伺服器如果是「慢慢回應503」（不是完全斷線），SDK有時候不會在
# 設定的秒數內放棄，曾經實測12秒的逾時設定，實際卡了34-97秒才真的失敗。
# 這裡不管candidate內部自己設的timeout準不準，我們自己在外層再包一層
# 「硬性等待上限」：時間一到不管candidate有沒有回應，直接當作失敗、
# 換下一個候選，不繼續等——這樣才能真正保證「一個候選最多等多久」由我們
# 自己說了算，不是任由第三方SDK決定
HARD_TIMEOUT_SECONDS = 25

# 2026-10-03修正（駕駛實測 D-5a）：開車時一句超過 25 字就太長（實測雲端警示句 43～47 字）。
# 提示詞已要求 25 字內；模型不聽話、超過 35 字就整句不用（不裁切——裁一半的句子比範本更糟）
MAX_REPLY_CHARS = 35
# 2026-10-03修正（駕駛實測 D-5b）：message 要是乾淨文字（TTS 會把「(雲端語音)」唸出來）。
# 提示詞已不再要求標記；模型若仍自己加了，這裡剝掉，來源看 source 欄位
_SOURCE_TAG_RE = re.compile(r"\s*[\(（](?:雲端語音|本地語音|系統提醒)[\)）]\s*$")


def _strip_source_tag(text):
    return _SOURCE_TAG_RE.sub("", text).strip() if isinstance(text, str) else text


def _too_long(text) -> bool:
    return isinstance(text, str) and len(text) > MAX_REPLY_CHARS


# 2026-10-03修正（修正輪 I3a）：只有「真的撐到 25 秒硬上限」才算 Gemini 失敗（app 會掛上 hook 去開 120 秒斷路器）。
# 互動路徑自己設的 2.5 秒上限（或總預算用完）只是「這次不等了」，不是 Gemini 壞掉——
# 否則第一句慢一點的問題就讓之後 120 秒全部不問雲端。真正的錯誤（例外）由 app 的 _with_breaker 在呼叫內處理
HARD_TIMEOUT_HOOK = None


def _try_in_order(
    candidates: list[tuple[str, "callable"]], timeout: float | None = None, budget: float | None = None
) -> dict | None:
    # 2026-10-03修正（最終體檢 M2）：互動路徑（/respond）不能跟背景加值一樣「最多等 25 秒」。
    #   timeout：每個候選最多等幾秒（None＝沿用 HARD_TIMEOUT_SECONDS，背景路徑行為不變）；
    #   budget：整個 _try_in_order 的總時間上限（None＝不限）。每個候選實際等待＝min(timeout, 剩餘 budget)，
    #   剩餘不到 0.05 秒就不再試下一個。比喻：計程車跳表，叫車（雲端）等太久就放棄、換下一台，但總車資（總等待）有封頂
    started_all = time.monotonic()
    # 2026-09-24 簡化：從「雲端跟本地同時跑、雲端優先」改成單純照順序試——
    # 先試 candidates 的第一個（呼叫方都排cloud在前面），失敗（斷網/報錯）
    # 才試下一個。不再同時起跑：雲端成功就直接用，本地根本不會被呼叫；
    # 雲端失敗才輪到本地開始跑。行為更直覺、好解釋：「雲端沒接，本地才上」。
    # 全部候選都失敗、或候選一個都沒給，回傳 None，讓呼叫方自己決定保底行為
    for source, fn in candidates:
        start = time.monotonic()
        wait = HARD_TIMEOUT_SECONDS if timeout is None else min(timeout, HARD_TIMEOUT_SECONDS)
        if budget is not None:
            remaining = budget - (start - started_all)
            if remaining < 0.05:
                print(f"[responder] 總等待上限用完，略過 {source}")
                break
            wait = min(wait, remaining)
        # 2026-09-29新增：用單一執行緒的executor包住這次呼叫，靠
        # future.result(timeout=...) 拿到「不管candidate內部發生什麼事，
        # 最多只等這麼久」的硬性保證。逾時會拋出FutureTimeoutError，
        # 下面統一當成跟candidate自己失敗一樣處理。executor.shutdown(wait=False)
        # 代表就算候選那個執行緒還卡著沒真的結束，我們也不等它，先放它自己
        # 在背景收尾，程式繼續往下一個候選走
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(fn)
            try:
                text = future.result(timeout=wait)
            except Exception as error:
                # 2026-09-28新增：這個來源失敗了（斷網、報錯、額度用完、
                # Ollama沒開、或是被我們自己的硬性上限打斷都算），原本這裡
                # 完全沒留下任何紀錄，實機測試時只看得到最終結果是"template"，
                # 完全查不出是雲端還是本地失敗、失敗原因是什麼——加一行印出來，
                # 之後卡住直接看跑 brain2.app 的終端機視窗就知道原因
                elapsed = time.monotonic() - start
                if isinstance(error, FutureTimeoutError) and wait >= HARD_TIMEOUT_SECONDS and HARD_TIMEOUT_HOOK:
                    HARD_TIMEOUT_HOOK(source)
                reason = (
                    f"超過等待上限{wait:.1f}秒"
                    if isinstance(error, FutureTimeoutError)
                    else f"{type(error).__name__}: {error}"
                )
                print(f"[responder] {source} 失敗（耗時 {elapsed:.1f} 秒）：{reason}")
                continue
        finally:
            executor.shutdown(wait=False)
        return {"message": _strip_source_tag(text), "source": source}

    return None


def _race(candidates: list[tuple[str, "callable"]], timeout: float | None = None, budget: float | None = None) -> dict | None:
    # 2026-10-05新增，同日依負責人裁定改成「雲端優先的賽跑」：兩邊同時起跑（本地先暖身，不浪費時間），
    # 但雲端有成功且非空的回覆就一律用雲端，即使本地更早完成。比喻：兩個人同時出門買咖啡，
    # 指定的那家（雲端）只要在期限內買到就用它的；它沒買到才用另一個人（本地）帶回來的。
    #   (1) 先等雲端，最多等 min(timeout, 剩餘 budget)；成功且非空 → 雲端勝出。
    #   (2) 雲端失敗／空字串／超過雲端上限 → 改用本地：本地已完成就立刻用，否則等到總 budget 用完。
    #   (3) 只有本地（雲端不可用）→ 只跑本地，給完整 budget。
    #   (4) 都失敗 → None（呼叫方用保底句）。
    # 斷路器：逾時不呼叫 HARD_TIMEOUT_HOOK（互動上限造成的逾時不算 Gemini 壞掉）；真例外由 app 的 _with_breaker 處理。
    # 執行緒：executor.shutdown(wait=False)，逾時的那條自己在背景收尾，不拖住回應。
    if not candidates:
        return None
    started = time.monotonic()
    total = HARD_TIMEOUT_SECONDS if budget is None else min(budget, HARD_TIMEOUT_SECONDS)
    if total < 0.05:
        print("[responder] 總等待上限用完，略過賽跑")
        return None
    cloud_wait = total if timeout is None else min(timeout, total)

    def _outcome(future, wait):
        # 等 future 最多 wait 秒；回傳 (文字或 None, 失敗原因)
        try:
            text = future.result(timeout=max(0.0, wait))
        except FutureTimeoutError:
            return None, "逾時"
        except Exception as error:
            return None, f"{type(error).__name__}: {error}"
        if not isinstance(text, str) or not text.strip():
            return None, "回空字串"
        return text, ""

    executor = ThreadPoolExecutor(max_workers=len(candidates))
    try:
        futures = {source: executor.submit(fn) for source, fn in candidates}
        if "cloud" in futures:
            text, why = _outcome(futures["cloud"], cloud_wait)
            elapsed = time.monotonic() - started
            if text is not None:
                print(f"[responder] 雲端勝出（耗時 {elapsed:.1f} 秒）")
                return {"message": _strip_source_tag(text), "source": "cloud"}
            if "local" in futures:
                print(f"[responder] 雲端{why}（耗時 {elapsed:.1f} 秒），改用本地")
            else:
                print(f"[responder] cloud 失敗（耗時 {elapsed:.1f} 秒）：{why}")
        for source, future in futures.items():
            if source == "cloud":
                continue
            text, why = _outcome(future, total - (time.monotonic() - started))
            elapsed = time.monotonic() - started
            if text is not None:
                print(f"[responder] 本地勝出（耗時 {elapsed:.1f} 秒）")
                return {"message": _strip_source_tag(text), "source": source}
            print(f"[responder] {source} 失敗（耗時 {elapsed:.1f} 秒）：{why}")
        return None
    finally:
        executor.shutdown(wait=False)


def generate_message(priority: str, signal_type: str, cloud_fn=None, local_fn=None) -> dict:
    # cloud_fn 跟 local_fn 是「依賴注入」——呼叫這個函式的人，
    # 決定要不要傳「真正打雲端/本地的函式」進來

    # 沒事發生（none），不用浪費力氣打任何 API，直接用範本回傳空字串
    if priority == "none":
        return template_message(priority, signal_type)

    candidates = []
    if cloud_fn is not None:
        candidates.append(("cloud", lambda: cloud_fn(priority, signal_type)))
    if local_fn is not None:
        candidates.append(("local", lambda: local_fn(priority, signal_type)))

    result = _try_in_order(candidates)
    # 全部候選都失敗、或候選一個都沒給，或 AI 句子太長（D-5a），用永遠不會出錯的固定範本兜底
    if result is None or _too_long(result["message"]):
        return template_message(priority, signal_type)
    return result


def generate_followup_message(
    reply_text: str, cloud_fn=None, local_fn=None, timeout: float | None = None, budget: float | None = None
) -> dict | None:
    # 2026-09-23新增：多輪對話裡，駕駛回答含糊時的追問句一樣先試雲端、
    # 雲端失敗才退到本地。跟 generate_message 不同的是：這裡沒有「固定範本」
    # 可以自動兜底（追問句沒有像警示文字那樣天然的固定寫法），全部失敗就
    # 回傳 None，呼叫方（app.py）自己決定要用哪句保底文字
    candidates = []
    if cloud_fn is not None:
        candidates.append(("cloud", lambda: cloud_fn(reply_text)))
    if local_fn is not None:
        candidates.append(("local", lambda: local_fn(reply_text)))

    result = _try_in_order(candidates, timeout=timeout, budget=budget)
    # 追問句太長 → 不用這句（message=None），app.py 會維持 conversation_agent 的固定追問範本；
    # 保留 source 並標 rejected，讓 app 不要把「雲端有回、只是太長」誤記成雲端失敗而開斷路器
    if result is not None and _too_long(result["message"]):
        return {"message": None, "source": result["source"], "rejected": "too_long"}
    return result


def answer_open_question(
    reply_text: str,
    poi_context: str | None = None,
    cloud_fn=None,
    local_fn=None,
    timeout: float | None = None,
    budget: float | None = None,
) -> dict | None:
    # 2026-09-23新增：「延伸模式」（2026-10-02修正：現在由本地分類器判出 question 觸發，駕駛還能繼續問
    # 更多問題）底下，把駕駛的話當開放問題回答，一樣先試雲端、雲端失敗才退到
    # 本地，跟 generate_followup_message 是同一種形狀，只是提示詞內容不同
    # （在 cloud_client.py／local_client.py 裡各自的 build_open_question_prompt）。
    # 2026-09-29新增：poi_context是app.py用nearby_stops_client查到的真實
    # POI資料（附近加油站/休息站/超商），原封不動轉給cloud_fn/local_fn，
    # 讓AI回答時有真實資料可以引用，不用自己瞎掰
    candidates = []
    if cloud_fn is not None:
        candidates.append(("cloud", lambda: cloud_fn(reply_text, poi_context=poi_context)))
    if local_fn is not None:
        candidates.append(("local", lambda: local_fn(reply_text, poi_context=poi_context)))

    # 2026-10-05：雲端與本地賽跑（見 _race），取代串聯
    return _race(candidates, timeout=timeout, budget=budget)


def generate_environmental_message(rule_message: str, cloud_fn=None, local_fn=None) -> dict:
    # 2026-09-29新增：環境問候（夜間/天氣提醒、路況良好問候）原本完全是
    # 固定範本，現在也讓它走雲端/本地潤飾——跟 generate_message 一樣先試
    # 雲端、失敗才退到本地，全部失敗就直接用規則算出來的那句話兜底
    # （不是template_message，因為這句話本來就是規則產生的，不是另一種範本）
    candidates = []
    if cloud_fn is not None:
        candidates.append(("cloud", lambda: cloud_fn(rule_message)))
    if local_fn is not None:
        candidates.append(("local", lambda: local_fn(rule_message)))

    result = _try_in_order(candidates)
    if result is None or _too_long(result["message"]):
        return {"message": rule_message, "source": "template"}
    return result
