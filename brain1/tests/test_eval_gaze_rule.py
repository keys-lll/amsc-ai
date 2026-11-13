"""2026-10-05新增：ml/eval_gaze_rule.py 的事件／誤報定義與 LOSO 不洩漏。"""

import numpy as np

from ml import eval_gaze_rule as E


def _rec(person, nl, head=None, gaze_v=None, fps=30.0, base=(0.5, 0.5)):
    n = len(nl)
    gv = np.full(n, 0.5) if gaze_v is None else np.asarray(gaze_v, float)
    gh = np.full(n, 0.5)
    r = E.Recording(person, f"{person}_s1", fps, np.arange(n) / fps, np.asarray(nl, bool),
                    np.zeros(n, bool) if head is None else np.asarray(head, bool), np.zeros(n, bool),
                    gh, gv, np.ones(n, bool), np.zeros(n), np.ones(n, bool), base)
    r.base_h = np.full(n, base[0]) if base else np.full(n, np.nan)
    r.base_v = np.full(n, base[1]) if base else np.full(n, np.nan)
    r.events, r.quiet = E.segments(r.not_looking, fps)
    return r


def test_segments_definitions():
    fps = 10.0
    nl = np.zeros(300, bool)
    nl[150:160] = True     # 1.0 秒 → 事件
    nl[200:205] = True     # 0.5 秒 → 不是事件
    ev, quiet = E.segments(nl, fps)
    assert ev == [(150, 160), (200, 205)][:1]
    # 看路段：[0,150) 長 15 秒 → 縮成 [10,140)；[160,200) 只有 4 秒不算；[205,300) 9.5 秒不算
    assert quiet == [(10, 140)]


def test_score_hits_delay_and_false_alarm_rising_edges():
    fps = 10.0
    nl = np.zeros(300, bool)
    nl[150:170] = True
    ev, quiet = E.segments(nl, fps)
    rule = np.zeros(300, bool)
    rule[155:160] = True                     # 事件開始後 0.5 秒成立
    rule[5:15] = True                        # 從看路段縮掉的頭延續進來 → 不算誤報
    rule[50:52] = True
    rule[80:81] = True                       # 兩次由無轉有 → 2 次誤報
    s = E.score(rule, ev, quiet, fps)
    assert s["hits"] == 1 and s["delays"] == [0.5] and s["fa"] == 2
    assert abs(s["quiet_s"] - 24.0) < 1e-9          # [10,140) 13 秒＋[180,290) 11 秒


def test_gaze_mask_uses_onboard_rule_and_needs_baseline():
    nl = np.zeros(300, bool)
    v = np.full(300, 0.5)
    v[100:160] = 0.7                          # 往下看 2 秒
    r = _rec("p1", nl, gaze_v=v)
    m = E.gaze_mask(r, 0.12, 0.10, 1.0)
    on = np.flatnonzero(m)
    assert on[0] in (129, 130) and on[-1] == 159
    r2 = _rec("p1", nl, gaze_v=v, base=None)
    r2.baseline = None
    assert not E.gaze_mask(r2, 0.12, 0.10, 1.0).any()


def test_loso_selection_never_uses_held_out_person():
    # p0 的事件只在 dy=0.07 的往下看時出現：只有 dy 0.06 能抓到；其他人都是 dy=0.2 的大動作。
    # 若選門檻時偷看了留下的人，留 p0 時就會選到 0.06；正確的 LOSO 不受 p0 影響。
    recs = []
    for k in range(4):
        nl = np.zeros(900, bool); nl[400:460] = True
        v = np.full(900, 0.5); v[400:460] = 0.70
        v[100:140] = 0.565                   # 看路段裡小幅往下 → 只有很低的 dy 門檻會誤報
        recs.append(_rec(f"p{k + 1}", nl, gaze_v=v))
    nl = np.zeros(900, bool); nl[400:460] = True
    v = np.full(900, 0.5); v[400:460] = 0.57
    recs.append(_rec("p0", nl, gaze_v=v))
    grid = [(0.12, 0.06, 1.0), (0.12, 0.08, 1.0)]
    res = E.evaluate(recs, grid=grid)
    held = {x["person"]: x for x in res["loso"]}
    assert held["p0"]["cfg"] == (0.12, 0.08, 1.0)          # 由 p1–p4 選：0.06 會在他們的看路段誤報
    assert held["p0"]["gaze"]["hits"] == 0                  # 用選出的門檻，p0 的小幅下看抓不到（照實反映）
    assert res["loso_pooled"]["gaze"]["events"] == 5
