"""ml/eval_threshold_rules.py 的回歸測試：用合成的特徵資料驗證規則重放、事件命中、清醒段誤報（不碰真實資料）。"""
import numpy as np

from ml import eval_threshold_rules as E
from src.detectors.fatigue_features import CSV_COLUMNS


def _raw(n=600, fps=30.0, open_ear=0.30, closed_mar=0.05):
    """合成一支錄影：全程睜眼、閉嘴、眼嘴可用；校正值從第 10 列起生效。"""
    r = {c: np.zeros(n) for c in CSV_COLUMNS}
    r["t"] = (np.arange(n) + 1) / fps
    r["left_ear"] = np.full(n, 0.30)
    r["right_ear"] = np.full(n, 0.30)
    r["mar"] = np.full(n, 0.05)
    for c in ("eye_available", "mouth_available", "pose_available", "face_found"):
        r[c] = np.ones(n)
    r["open_eye_ear"] = np.where(np.arange(n) >= 10, open_ear + 0.0071, 0.30)   # 前 10 列＝預設值（未校正）
    r["closed_mouth_mar"] = np.where(np.arange(n) >= 10, closed_mar, 0.24)
    r["_frame_idx"] = np.arange(n) + 5
    return r


def test_first_calibrated_row_and_thresholds():
    raw = _raw()
    assert E.first_calibrated_row(raw) == 10
    ear, mar = E.row_thresholds(raw, 20)
    assert abs(ear - np.clip(0.3071 * 0.72, 0.10, 0.35)) < 1e-9 and mar == 0.35     # 0.05*2.5=0.125 -> 夾到下限 0.35
    ear0, mar0 = E.row_thresholds(raw, 0)
    assert (ear0, mar0) == (0.25, 0.60)                                          # 沒校正：settings 預設
    uncal = _raw(open_ear=0.30 - 0.0071, closed_mar=0.24)
    uncal["open_eye_ear"][:] = 0.30
    uncal["closed_mouth_mar"][:] = 0.24
    assert E.first_calibrated_row(uncal) is None


def test_eye_rule_needs_half_second_continuous_and_recovers():
    raw = _raw()
    raw["left_ear"][100:130] = 0.05       # 閉眼 1 秒（30 列）
    raw["right_ear"][100:130] = 0.05
    raw["left_ear"][200:205] = 0.05       # 只閉 5 列（0.17 秒）＝眨眼，不該觸發
    raw["right_ear"][200:205] = 0.05
    out = E.replay_rules(raw, 10)
    assert out.drowsy[100:130].any() and not out.drowsy[:100].any()
    first = int(np.flatnonzero(out.drowsy)[0])
    assert 0.45 <= raw["t"][first] - raw["t"][100] <= 0.6            # 約 0.5 秒後才觸發
    assert not out.drowsy[200:215].any()
    assert not out.drowsy[160:].any()                                # 睜眼後恢復
    assert not out.urgent.any()                                      # 只閉 1 秒，不到 duration > 2


def test_urgent_requires_two_seconds_and_eye_unavailable_pauses():
    raw = _raw(n=900)
    raw["left_ear"][100:250] = 0.05
    raw["right_ear"][100:250] = 0.05
    out = E.replay_rules(raw, 10)
    assert out.urgent.any()
    assert 1.4 <= raw["t"][int(np.flatnonzero(out.urgent)[0])] - raw["t"][int(np.flatnonzero(out.drowsy)[0])] <= 1.6   # 0.5 + 1.5 > 2
    raw2 = _raw(n=900)
    raw2["left_ear"][100:250] = 0.05
    raw2["right_ear"][100:250] = 0.05
    raw2["eye_available"][100:250] = 0.0                              # 眼睛不可用：旗標必須是無，不是睏
    assert not E.replay_rules(raw2, 10).drowsy.any()


def test_yawn_rule_needs_1_2_seconds():
    raw = _raw()
    raw["mar"][100:130] = 0.9             # 張嘴 1 秒：不夠 1.2 秒
    raw["mar"][300:360] = 0.9             # 張嘴 2 秒：夠
    out = E.replay_rules(raw, 10)
    assert not out.yawn[100:200].any()
    assert out.yawn[300:360].any()


def _recording(raw, close, yawn=None, awake=None):
    n = len(raw["t"])
    rec = E.Recording("dmd", "p1", "clip", E.Path("x.csv"), raw, close, yawn if yawn is not None else np.zeros(n, bool),
                      awake if awake is not None else np.ones(n, bool))
    rec.c0 = E.first_calibrated_row(raw)
    rec.rules = E.replay_rules(raw, rec.c0)
    rec.model = E.ModelOutput(np.array([], int), np.array([], dtype=object), np.array([], float))
    return rec


def test_event_hit_delay_and_quiet_false_alarm_counting():
    raw = _raw(n=1500)
    close = np.zeros(1500, bool)
    close[200:260] = True                     # 標註閉眼 2 秒
    raw["left_ear"][200:260] = 0.05
    raw["right_ear"][200:260] = 0.05
    close[400:410] = True                     # 標註閉眼 0.33 秒：短於 0.5 秒，不算事件
    raw["left_ear"][800:830] = 0.05           # 清醒段（無標註）內的真實閉眼 1 秒 -> 1 次誤報
    raw["right_ear"][800:830] = 0.05
    rec = _recording(raw, close)
    events = E.score_events(rec)
    drowsy = [e for e in events if e["kind"] == "drowsy"]
    assert len(drowsy) == 1                                           # 短事件被排除
    hit, delay = drowsy[0]["methods"]["rule"]
    assert hit and 0.45 <= delay <= 0.6
    assert drowsy[0]["methods"]["rule_urgent"][0] is False or not drowsy[0]["methods"]["rule_urgent"][0]
    quiet = E.score_quiet(rec)
    assert sum(q["fa"]["rule"] for q in quiet) == 1
    assert all(q["seconds"] > 0 for q in quiet)


def test_events_before_calibration_are_skipped_and_wilson_interval():
    raw = _raw(n=600)
    close = np.zeros(600, bool)
    close[2:40] = True                         # 起點在校正完成（第 10 列）之前：不計
    rec = _recording(raw, close)
    assert E.score_events(rec) == []
    lo, hi = E.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert all(np.isnan(x) for x in E.wilson(0, 0))
