"""2026-10-05新增：視線（虹膜）特徵與「視線離開路面」規則的測試。"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.detectors.eye_detector import LEFT_EYE_IDX, RIGHT_EYE_IDX
from src.detectors.fatigue_features import (
    CSV_COLUMNS, FEATURE_COLUMNS, GAZE_COLUMNS, LEGACY_CSV_WIDTHS, features_from_results,
)
from src.detectors.gaze import (
    LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER, GazeDistractionRule, GazeSample,
    compute_gaze, eye_gaze_ratio, merge_gaze_into_pose,
)
from src.integrations.ai_agent_client import build_detection_payload
from src.monitoring.startup_calibrator import StartupCalibrator


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


# ---------- 幾何（合成點） ----------
def _eye(cx=100.0, cy=50.0, half_w=20.0, half_h=6.0, angle_deg=0.0, flip=False):
    """合成一隻眼的 EAR 六點 [p1, p2, p3, p4, p5, p6]（像素），可旋轉（模擬頭歪 roll）。flip＝p1 在右側（像專案的 RIGHT_EYE 33/133 順序相反時）。"""
    pts = [(-half_w, 0), (-5, -half_h), (5, -half_h), (half_w, 0), (5, half_h), (-5, half_h)]
    if flip:
        pts = [(half_w, 0), (5, -half_h), (-5, -half_h), (-half_w, 0), (-5, half_h), (5, half_h)]
    a = math.radians(angle_deg)
    return [(cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)) for x, y in pts]


def test_center_iris_is_half_half():
    h, v = eye_gaze_ratio(_eye(), (100.0, 50.0))
    assert h == pytest.approx(0.5) and v == pytest.approx(0.5)


def test_horizontal_ratio_runs_left_to_right_regardless_of_corner_order():
    # 虹膜靠影像右側眼角 → 接近 1；p1/p4 順序反過來（flip）結果要一樣，兩眼平均才有意義
    for flip in (False, True):
        h, _ = eye_gaze_ratio(_eye(flip=flip), (115.0, 50.0))
        assert h == pytest.approx(0.875)


def test_vertical_ratio_grows_when_looking_down():
    _, v_up = eye_gaze_ratio(_eye(), (100.0, 47.0))
    _, v_down = eye_gaze_ratio(_eye(), (100.0, 53.0))
    assert v_up == pytest.approx(0.25) and v_down == pytest.approx(0.75)


def test_ratios_invariant_to_head_roll():
    a = math.radians(15.0)
    iris = (100 + 10 * math.cos(a), 50 + 10 * math.sin(a))   # 沿著歪掉的眼角連線往右 10 px
    h, v = eye_gaze_ratio(_eye(angle_deg=15.0), iris)
    assert h == pytest.approx(0.75) and v == pytest.approx(0.5)


def test_degenerate_eye_returns_none():
    pts = [(100.0, 50.0)] * 6
    assert eye_gaze_ratio(pts, (100.0, 50.0)) is None


def _face(left_iris=(0.5, 0.5), right_iris=(0.5, 0.5), n=478, w=1280, h=720, left_degenerate=False):
    """合成 478 點（正規化座標）。左眼眶中心 (0.6, 0.4)、右眼眶中心 (0.4, 0.4)；虹膜位置用眼眶內的 (h, v) 比例給。"""
    pts = [SimpleNamespace(x=0.0, y=0.0) for _ in range(n)]

    def place(idx, cx, cy, ratio):
        eye = _eye(cx * w, cy * h, 20, 6)
        if left_degenerate and idx is LEFT_EYE_IDX:
            eye = [(cx * w, cy * h)] * 6
        for i, (x, y) in zip(idx, eye):
            pts[i] = SimpleNamespace(x=x / w, y=y / h)
        return (cx * w + (ratio[0] - 0.5) * 40) / w, (cy * h + (ratio[1] - 0.5) * 12) / h

    lx, ly = place(LEFT_EYE_IDX, 0.6, 0.4, left_iris)
    rx, ry = place(RIGHT_EYE_IDX, 0.4, 0.4, right_iris)
    if n > LEFT_IRIS_CENTER:
        pts[LEFT_IRIS_CENTER] = SimpleNamespace(x=lx, y=ly)
        pts[RIGHT_IRIS_CENTER] = SimpleNamespace(x=rx, y=ry)
    return SimpleNamespace(landmark=pts)


def test_compute_gaze_averages_both_eyes_in_pixel_space():
    g = compute_gaze(_face(left_iris=(0.7, 0.6), right_iris=(0.5, 0.4)), (720, 1280, 3))
    assert g.eyes == 2
    assert g.h == pytest.approx(0.6) and g.v == pytest.approx(0.5)


def test_single_eye_missing_uses_the_other_eye():
    face = _face(left_iris=(0.7, 0.6), right_iris=(0.5, 0.4))
    g = compute_gaze(face, (720, 1280, 3), use_left_eye=False, use_right_eye=True)
    assert g.eyes == 1 and g.h == pytest.approx(0.5) and g.v == pytest.approx(0.4)
    g = compute_gaze(face, (720, 1280, 3), use_left_eye=True, use_right_eye=False)
    assert g.eyes == 1 and g.h == pytest.approx(0.7) and g.v == pytest.approx(0.6)


def test_degenerate_eye_falls_back_to_other_eye_and_both_missing_is_none():
    face = _face(left_iris=(0.7, 0.6), right_iris=(0.5, 0.4), left_degenerate=True)
    g = compute_gaze(face, (720, 1280, 3))
    assert g.eyes == 1 and g.h == pytest.approx(0.5)
    assert compute_gaze(face, (720, 1280, 3), use_left_eye=False, use_right_eye=False) is None


def test_no_iris_landmarks_is_none():
    assert compute_gaze(_face(n=468), (720, 1280, 3)) is None


def test_iris_pairing_matches_real_mediapipe_geometry():
    # 2026-10-05 從 DMD gA_1_s1 第 300 幀實測的正規化座標：468 落在 33–133 之間、473 落在 362–263 之間
    real = {33: (0.3803, 0.508), 133: (0.4115, 0.4937), 362: (0.4552, 0.4752), 263: (0.4844, 0.4615),
            468: (0.395, 0.4984), 473: (0.4742, 0.464)}
    assert RIGHT_EYE_IDX[0] == 33 and RIGHT_EYE_IDX[3] == 133 and RIGHT_IRIS_CENTER == 468
    assert LEFT_EYE_IDX[0] == 362 and LEFT_EYE_IDX[3] == 263 and LEFT_IRIS_CENTER == 473
    assert real[33][0] < real[468][0] < real[133][0]
    assert real[362][0] < real[473][0] < real[263][0]


# ---------- 個人校正基準 ----------
def _cal_results():
    return {"avg_ear": 0.3, "left_ear": 0.3, "right_ear": 0.3}, {"mar": 0.2}, {"success": True, "rotation_matrix": np.eye(3)}


def test_calibrator_gaze_baseline_is_median_and_ignores_a_glance():
    clock = Clock()
    cal = StartupCalibrator(duration_seconds=1.0, min_samples=5, clock=clock)
    samples = [(0.50, 0.45)] * 20 + [(0.90, 0.80)] * 5 + [(0.50, 0.45)] * 20   # 開機時瞄一下後照鏡（離群）
    done = False
    for h, v in samples:
        done = cal.observe(*_cal_results(), gaze=(h, v))
        if done:
            break
        clock.now += 1 / 30
    assert done
    r = cal.result
    assert r.gaze_calibrated and r.gaze_sample_count >= 31     # t=0～1.0 秒約 31 幀（浮點累加可能多一幀）
    assert r.gaze_h_baseline == pytest.approx(0.50) and r.gaze_v_baseline == pytest.approx(0.45)


def test_calibrator_without_gaze_samples_is_not_gaze_calibrated_but_still_completes():
    clock = Clock()
    cal = StartupCalibrator(duration_seconds=1.0, min_samples=5, clock=clock)
    for _ in range(40):
        cal.observe(*_cal_results())          # 舊呼叫方式（沒有 gaze 參數）仍可用
        clock.now += 1 / 30
    assert cal.is_complete and not cal.result.gaze_calibrated
    assert math.isnan(cal.result.gaze_h_baseline)


def test_calibrator_restart_discards_gaze_samples():
    clock = Clock()
    cal = StartupCalibrator(duration_seconds=1.0, min_samples=5, clock=clock)
    for _ in range(10):
        cal.observe(*_cal_results(), gaze=(0.9, 0.9))
        clock.now += 1 / 30
    cal.reject_obstructed_face()
    for _ in range(40):
        cal.observe(*_cal_results(), gaze=(0.5, 0.5))
        clock.now += 1 / 30
    assert cal.result.gaze_h_baseline == pytest.approx(0.5)


# ---------- 規則計時 ----------
def _rule(clock, **kw):
    r = GazeDistractionRule(clock=clock, **kw)
    r.set_baseline(0.5, 0.5)
    return r


def _onset_time(fps, gaze_fn, seconds=4.0, **kw):
    """以 fps 取樣 gaze_fn(t)，回傳規則第一次成立的時間（沒成立回 None）。"""
    clock = Clock()
    rule = _rule(clock, **kw)
    n = int(seconds * fps)
    for i in range(n):
        clock.now = i / fps
        if rule.update(gaze_fn(clock.now))["is_distracted"]:
            return clock.now
    return None


@pytest.mark.parametrize("kind", ["down", "side"])
def test_rule_timing_is_fps_independent(kind):
    # 0.5 秒開始往下看（或往旁邊看），規則應在 0.5 + 1.0 秒成立；23 與 30 fps 誤差不超過一幀
    # （同 TemporalHysteresisGate：條件第一幀就計入與上一幀的間隔＝「條件在兩幀之間開始」，所以可能早不到一幀）
    off = GazeSample(0.5, 0.65, 2) if kind == "down" else GazeSample(0.65, 0.5, 2)
    fn = lambda t: off if t >= 0.5 else GazeSample(0.5, 0.5, 2)
    t23, t30 = _onset_time(23, fn), _onset_time(30, fn)
    for t, fps in ((t23, 23), (t30, 30)):
        assert t is not None and abs(t - 1.5) <= 1.0 / fps + 1e-6


def test_rule_short_glance_never_triggers_at_any_fps():
    fn = lambda t: GazeSample(0.5, 0.65, 2) if 0.5 <= t < 1.4 else GazeSample(0.5, 0.5, 2)
    assert _onset_time(23, fn) is None and _onset_time(30, fn) is None


def test_rule_thresholds_and_up_is_not_distraction():
    clock = Clock()
    rule = _rule(clock)
    assert rule.condition(0.13, 0.0) and rule.condition(-0.13, 0.0)
    assert rule.condition(0.0, 0.11)
    assert not rule.condition(0.11, 0.09)
    assert not rule.condition(0.0, -0.3)      # 往上看（看後照鏡上緣）不算往下
    assert not rule.condition(float("nan"), float("nan"))


def test_rule_resets_when_condition_breaks_and_releases_immediately():
    clock = Clock()
    rule = _rule(clock)
    off, on = GazeSample(0.5, 0.7, 2), GazeSample(0.5, 0.5, 2)
    for i in range(36):
        clock.now = i / 30
        out = rule.update(off)
    assert out["is_distracted"]
    clock.now += 1 / 30
    assert not rule.update(on)["is_distracted"]
    assert rule.elapsed_seconds == 0.0


def test_rule_short_gap_pauses_long_gap_resets():
    clock = Clock()
    rule = _rule(clock, gap_reset_seconds=0.4)
    off = GazeSample(0.5, 0.7, 2)
    for i in range(16):                      # 0～0.5 秒往下看
        clock.now = i / 30
        rule.update(off)
    for i in range(16, 22):                  # 0.2 秒看不到（眨眼／手揮過）：暫停不歸零
        clock.now = i / 30
        assert not rule.update(None)["is_distracted"]
    assert rule.elapsed_seconds == pytest.approx(0.5)
    for i in range(22, 60):
        clock.now = i / 30
        if rule.update(off)["is_distracted"]:
            break
    assert clock.now == pytest.approx(22 / 30 + 0.5, abs=1 / 30 + 1e-6)   # 暫停不算時間，再累 0.5 秒就成立
    rule.reset_timer()
    for i in range(10):
        clock.now = 3.0 + i / 30
        rule.update(off)
    for i in range(20):                      # 0.67 秒看不到 > 0.4 → 歸零
        clock.now = 3.4 + i / 30
        rule.update(None)
    assert rule.elapsed_seconds == 0.0


def test_rule_defers_to_head_rule_when_yaw_is_large_and_needs_baseline():
    clock = Clock()
    rule = _rule(clock)
    off = GazeSample(0.8, 0.5, 2)
    for i in range(60):
        clock.now = i / 30
        assert not rule.update(off, yaw=40.0, pose_available=True)["is_distracted"]
    rule.clear_baseline()
    for i in range(60):
        clock.now = 3 + i / 30
        out = rule.update(off)
        assert not out["is_distracted"] and math.isnan(out["gaze_dx"])


# ---------- 與頭轉 OR，沿用 inattention 契約 ----------
def test_merge_gaze_only_yields_inattention_payload():
    pose = {"is_distracted": False, "distracted_duration_seconds": 0.0, "distraction_trigger_seconds": 1.0}
    gaze_state = {"is_distracted": True, "elapsed_seconds": 1.2, "trigger_seconds": 1.0}
    merged, ok = merge_gaze_into_pose(pose, False, gaze_state)   # 頭姿不可用也照樣成立
    assert ok and merged["is_distracted"] and merged["distraction_source"] == "gaze"
    assert pose["is_distracted"] is False                        # 不改到原 dict
    p = build_detection_payload({"is_drowsy": False}, {"is_yawning": False}, merged, pose_available=ok)
    assert p == {"signal_type": "inattention", "detected": True, "duration_sec": 1.2}


def test_merge_head_rule_takes_precedence_and_none_passes_through():
    head = {"is_distracted": True, "distracted_duration_seconds": 2.0, "distraction_trigger_seconds": 1.0}
    gaze_state = {"is_distracted": True, "elapsed_seconds": 1.1, "trigger_seconds": 1.0}
    merged, ok = merge_gaze_into_pose(head, True, gaze_state)
    assert merged is head and ok
    calm = {"is_distracted": False}
    assert merge_gaze_into_pose(calm, True, None) == (calm, True)
    assert merge_gaze_into_pose(calm, True, {"is_distracted": False}) == (calm, True)


# ---------- 特徵欄位 ----------
def test_gaze_columns_are_appended_last_and_model_contract_unchanged():
    assert CSV_COLUMNS[-5:] == ("gaze_h", "gaze_v", "gaze_dx", "gaze_dy", "gaze_available") == GAZE_COLUMNS
    assert CSV_COLUMNS[:18][-2:] == ("blink_left", "blink_right") and len(CSV_COLUMNS) == 23
    assert LEGACY_CSV_WIDTHS == (16, 18, 23)
    assert len(FEATURE_COLUMNS) == 9 and not set(GAZE_COLUMNS) & set(FEATURE_COLUMNS)


def test_features_carry_gaze_values_and_defaults():
    base = (0.0, {"left_ear": 0.3, "right_ear": 0.3}, {"mar": 0.24}, {"pitch": 0, "yaw": 0, "roll": 0})
    kw = dict(eye_available=True, mouth_available=True, pose_available=True, face_found=True,
              open_eye_ear=0.3, closed_mouth_mar=0.24)
    f = features_from_results(*base, **kw, gaze=(0.55, 0.6, 0.05, 0.1))
    assert f.row()[-5:] == pytest.approx([0.55, 0.6, 0.05, 0.1, 1.0])
    assert len(f.vector()) == 9
    f = features_from_results(*base, **kw, gaze=(0.55, 0.6, float("nan"), float("nan")))   # 還沒校正基準
    assert f.gaze_available == 1.0 and math.isnan(f.gaze_dx)
    f = features_from_results(*base, **kw)                                                    # 沒算出視線
    assert f.gaze_available == 0.0 and math.isnan(f.gaze_h)
    kw["face_found"] = False
    f = features_from_results(*base, **kw, gaze=(0.5, 0.5, 0.0, 0.0))                         # 沒臉：一律不可用
    assert f.gaze_available == 0.0 and math.isnan(f.gaze_h) and len(f.row()) == 23


# ---------- DriverMonitor 接線 ----------
def _monitor(sink):
    from config.settings import AppConfig
    from src.monitoring import driver_monitor as dm
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    clock = Clock()
    return dm.DriverMonitor(config, headless=True, clock=clock, feature_sink=sink), clock


def _payload_for(m, pose):
    """與 driver_monitor 送 payload 前相同的合併方式（頭姿可用、頭沒轉）。"""
    merged, ok = merge_gaze_into_pose(pose, True, m._gaze_state)
    return build_detection_payload({"is_drowsy": False}, {"is_yawning": False}, merged, pose_available=ok)


def test_monitor_default_off_still_writes_gaze_columns_but_never_pushes_inattention():
    """2026-10-05 主控裁定：預設關閉。視線五欄照常寫 CSV，但規則不推 inattention。"""
    from src.monitoring.hand_occlusion import DetectionAvailability
    from src.monitoring.startup_calibrator import CalibrationResult
    seen = []
    m, clock = _monitor(seen.append)
    try:
        assert m.config.thresholds.gaze_rule_enabled is False
        m._calibrator._result = CalibrationResult(
            open_eye_ear=0.3, ear_threshold=0.22, closed_mouth_mar=0.2, mar_threshold=0.5,
            neutral_rotation=np.eye(3), sample_count=30,
            left_ear_threshold=0.22, right_ear_threshold=0.22,
            gaze_h_baseline=0.52, gaze_v_baseline=0.40, gaze_calibrated=True, gaze_sample_count=30)
        m._apply_calibration()
        pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "is_distracted": False}
        for i in range(90):                                    # 往下看 3 秒，遠超過任何持續門檻
            clock.now = i / 30
            m._frame_gaze = GazeSample(0.52, 0.80, 2)
            m._emit_features(True, {"left_ear": 0.3, "right_ear": 0.3}, {"mar": 0.2}, pose, DetectionAvailability(), True)
        f = seen[-1]
        assert f.gaze_available == 1.0 and f.gaze_dy == pytest.approx(0.40)    # 特徵照常
        assert m._gaze_state is None
        assert _payload_for(m, pose)["detected"] is False                      # 不推 inattention
    finally:
        m._face_landmarker.close()
        m._hand_landmarker.close()


def test_monitor_applies_gaze_baseline_emits_offsets_and_clears_on_new_driver():
    """開啟時（gaze_rule_enabled=True）行為同評估時：成立後推 inattention。"""
    from src.monitoring.hand_occlusion import DetectionAvailability
    from src.monitoring.startup_calibrator import CalibrationResult
    seen = []
    m, clock = _monitor(seen.append)
    m.config.thresholds.gaze_rule_enabled = True
    try:
        m._calibrator._result = CalibrationResult(
            open_eye_ear=0.3, ear_threshold=0.22, closed_mouth_mar=0.2, mar_threshold=0.5,
            neutral_rotation=np.eye(3), sample_count=30,
            left_ear_threshold=0.22, right_ear_threshold=0.22,
            gaze_h_baseline=0.52, gaze_v_baseline=0.40, gaze_calibrated=True, gaze_sample_count=30)
        m._apply_calibration()
        assert m._gaze_rule.baseline == (0.52, 0.40)
        pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        eye = {"left_ear": 0.3, "right_ear": 0.3}
        th = m.config.thresholds                               # 跟著 settings 的門檻走（門檻調整後測試不用改）
        down = th.gaze_dy_threshold + 0.03
        for i in range(int((th.gaze_duration_seconds + 0.3) * 30)):   # 往下看「持續秒數＋0.3 秒」
            clock.now = i / 30
            m._frame_gaze = GazeSample(0.52, 0.40 + down, 2)
            m._emit_features(True, eye, {"mar": 0.2}, pose, DetectionAvailability(), True)
        f = seen[-1]
        assert f.gaze_available == 1.0 and f.gaze_dy == pytest.approx(down) and f.gaze_dx == pytest.approx(0.0)
        assert m._gaze_state["is_distracted"]
        assert _payload_for(m, {**pose, "is_distracted": False})["signal_type"] == "inattention"
        m._frame_gaze = None                                   # 沒臉的幀：視線欄不可用、規則不成立
        clock.now += 1 / 30
        m._emit_features(False, eye, {"mar": 0.2}, pose, DetectionAvailability(), False)
        assert seen[-1].gaze_available == 0.0 and not m._gaze_state["is_distracted"]
        m._reset_for_new_driver()
        assert m._gaze_rule.baseline is None
    finally:
        m._face_landmarker.close()
        m._hand_landmarker.close()


def test_gaze_settings_defaults_exist():
    from config.settings import DetectionThresholds
    t = DetectionThresholds()
    assert t.gaze_rule_enabled is False and t.gaze_max_head_yaw == 30.0   # 2026-10-05 主控裁定：預設不上線
    assert (t.gaze_dx_threshold, t.gaze_dy_threshold, t.gaze_duration_seconds) == (0.08, 0.12, 1.5)   # LOSO 選出的值保留
    assert t.gaze_dx_threshold > 0 and t.gaze_dy_threshold > 0 and t.gaze_duration_seconds > 0
