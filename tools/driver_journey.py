# 以「駕駛」身分端到端實測大腦②：依真實時間流打 /location /detect /status /respond，
# 每一步記錄送出內容、回應、耗時，最後存成 tools/driver_journey_log.json
# 這是測試腳本，不改 brain2/ 任何程式碼
import json
import sys
import time

import requests

BASE = "http://127.0.0.1:5001"
LAT, LON = 23.6958, 120.5340  # 雲科大附近
LOG = []
T0 = time.time()


def call(method, path, body=None, tag=""):
    t = time.time()
    try:
        r = requests.request(method, BASE + path, json=body, timeout=90)
        resp = r.json()
        code = r.status_code
    except Exception as e:  # noqa
        resp, code = {"error": str(e)}, -1
    dt = round(time.time() - t, 3)
    LOG.append({"t": round(t - T0, 2), "scenario": CUR[0], "tag": tag, "method": method,
                "path": path, "sent": body, "http": code, "resp": resp, "elapsed_s": dt})
    return resp, dt


CUR = [""]


def detect(sig, det, dur, **kw):
    b = {"signal_type": sig, "detected": det, "duration_sec": dur, **kw}
    return call("POST", "/detect", b, "detect")


def status(tag="status"):
    return call("GET", "/status", None, tag)


def say(text, tag="respond"):
    r, dt = call("POST", "/respond", {"reply": text, "lat": LAT, "lon": LON}, tag)
    nav = r.get("navigation")
    print(f"  駕駛:「{text}」 -> ({dt}s) {r.get('message')!r} sound={r.get('alert_sound')} over={r.get('conversation_over')} "
          f"intent={r.get('intent')}/{r.get('intent_source')} nav={nav and (nav['action'], nav['destination'] and nav['destination'].get('name'), nav['destination'] and nav['destination'].get('distance_m'))}")
    return r, dt


def reset_clean():
    # 回到乾淨狀態：送 detected=false，輪詢 /status 直到 priority==none（維持期 15 秒）
    t = time.time()
    while time.time() - t < 40:
        detect("drowsiness", False, 0, tag="reset")
        s, _ = status("reset_poll")
        if s.get("priority") == "none":
            return round(time.time() - t, 1)
        time.sleep(1)
    return None


def wait_final(maxs=45):
    # 像 HMI 一樣每秒輪詢 /status，記錄第一次看到訊息與 enhancing=false 的時間
    t = time.time()
    first = None
    seq = []
    while time.time() - t < maxs:
        s, _ = status("poll")
        if first is None and s.get("message"):
            first = round(time.time() - t, 2)
        if not seq or seq[-1][1] != s.get("message"):
            seq.append((round(time.time() - t, 1), s.get("message"), s.get("source"), s.get("enhancing")))
        if not s.get("enhancing"):
            return first, round(time.time() - t, 1), seq, s
        time.sleep(1)
    return first, None, seq, s


def trigger(sig="drowsiness", durs=(1, 2, 3)):
    # 閉眼持續累積：每秒重送 duration 1,2,3
    t0 = time.time()
    last = None
    for d in durs:
        last, dt = detect(sig, True, d, confidence=0.9, fatigue_index=70)
        print(f"  detect {sig} dur={d} -> ({dt}s) prio={last.get('priority')} ep={last.get('episode_id')} msg={last.get('message')!r} src={last.get('source')}")
        time.sleep(1)
    first, final, seq, s = wait_final()
    print(f"  /status 首訊息 {first}s, enhancing 結束 {final}s; 訊息演變={seq}")
    return {"first_msg_s": first, "enhance_done_s": final, "seq": seq, "final": s}


SUMMARY = {}


def scen(name, fn):
    CUR[0] = name
    print(f"\n===== 情境 {name} =====")
    t = reset_clean()
    print(f"  (reset 到 none 花 {t}s)")
    out = {}
    try:
        out = fn() or {}
    except Exception as e:  # noqa
        print("  !! 例外", e)
        out = {"exception": str(e)}
    out["reset_s"] = t
    SUMMARY[name] = out


def sA():
    o = trigger()
    say("我沒事")
    return {"trigger": o}


def need_rest_flow():
    o = trigger()
    r, dt = say("有點累想休息")
    return o, r


def sB():
    o, r = need_rest_flow()
    say("好")
    return {"trigger": o}


def sC():
    o, r = need_rest_flow()
    say("換加油站")
    say("可以")
    return {"trigger": o}


def sD():
    o, r = need_rest_flow()
    say("去台中車站")
    say("好")
    return {"trigger": o}


def sE():
    o, r = need_rest_flow()
    say("換個目的地")
    say("最近的超商")
    say("好")
    return {"trigger": o}


def sF():
    o = trigger()
    for _ in range(4):
        r, _ = say("嗯…")
        if r.get("conversation_over"):
            break
    return {"trigger": o}


def sG():
    o = trigger()
    say("附近有廁所嗎")
    say("還要多久")
    return {"trigger": o}


def sH():
    o = trigger()
    say("我有點壘，想修習")
    return {"trigger": o}


def sI():
    o = trigger()
    say("不用擔心我有點睏")
    return {"trigger": o}


def sJ():
    o, r = need_rest_flow()
    say("好")
    say("改去超商")
    return {"trigger": o}


def sK():
    out = []
    for i in range(3):
        r, dt = detect("yawning", True, 1.5, confidence=0.8, fatigue_index=50)
        print(f"  yawn#{i+1} -> prio={r.get('priority')} ep={r.get('episode_id')} msg={r.get('message')!r}")
        out.append(r.get("priority"))
        time.sleep(1)
    first, final, seq, s = wait_final()
    print(f"  首訊息 {first}s 完成 {final}s seq={seq}")
    return {"prios": out, "seq": seq}


def sL():
    r, dt = detect("inattention", True, 1.5)
    print(f"  inattention 1.5s -> prio={r.get('priority')}")
    time.sleep(1)
    r, dt = detect("inattention", True, 2.5)
    print(f"  inattention 2.5s -> prio={r.get('priority')} msg={r.get('message')!r}")
    first, final, seq, s = wait_final()
    print(f"  首訊息 {first}s 完成 {final}s seq={seq}")
    return {"seq": seq}


def sN():
    o = trigger()
    e1 = o["final"].get("episode_id")
    outs = []
    for i in range(3):
        r, _ = detect("inattention", True, 3, confidence=0.9)
        outs.append((r.get("episode_id"), r.get("signal_type"), r.get("priority"), r.get("message")))
        time.sleep(1)
    first, final, seq, s = wait_final()
    print(f"  drowsiness ep={e1}; 換分心後 {outs}; 最終 ep={s.get('episode_id')} sig={s.get('signal_type')} msg={s.get('message')!r} seq={seq}")
    return {"outs": outs, "seq": seq}


def sM():
    # 無法模擬斷網：只觀察連線欄位
    s, _ = status("conn")
    print("  cloud_available=", s.get("cloud_available"), "local=", s.get("local_llm_available"), "last_check=", s.get("last_cloud_check_at"))
    return {"cloud_available": s.get("cloud_available"), "note": "無法在不改程式下注入 Gemini 失敗，僅觀察"}


def main():
    r, dt = call("POST", "/location", {"lat": LAT, "lon": LON}, "location")
    print("location", r, dt)
    only = sys.argv[1:]
    plan = [("A", sA), ("B", sB), ("C", sC), ("D", sD), ("E", sE), ("F", sF), ("G", sG), ("H", sH),
            ("I", sI), ("J", sJ), ("K", sK), ("L", sL), ("N", sN), ("M", sM)]
    for name, fn in plan:
        if only and name not in only:
            continue
        scen(name, fn)
        with open("tools/driver_journey_log.json", "w") as f:
            json.dump({"summary": SUMMARY, "log": LOG}, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
