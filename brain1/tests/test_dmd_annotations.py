"""2026-10-02新增（路三）：DMD OpenLABEL 逐幀標註解析與視窗標籤規則。"""
import json

import numpy as np

from ml.dmd_annotations import list_action_types, load_frame_labels, window_label


def _write(tmp_path, actions):
    ol = {"openlabel": {"actions": {str(i): {"name": "", "type": t, "frame_intervals": iv}
                                    for i, (t, iv) in enumerate(actions)}}}
    p = tmp_path / "x.json"
    p.write_text(json.dumps(ol))
    return p


def _iv(a, b):
    return {"frame_start": a, "frame_end": b}


def test_intervals_are_inclusive_both_ends_and_clipped(tmp_path):
    p = _write(tmp_path, [("eyes_state/close", [_iv(2, 4), _iv(8, 50)]),
                          ("yawning/Yawning with hand", [_iv(0, 0)])])
    lab = load_frame_labels(p, 10)
    assert lab["eyes_state/close"].tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 1, 1]   # 兩端都含；超出總幀數被截掉
    assert lab["yawning/Yawning with hand"].tolist() == [1] + [0] * 9
    assert lab["eyes_state/close"].dtype == np.uint8 and len(lab["eyes_state/close"]) == 10


def test_lists_all_action_types_not_only_known_ones(tmp_path):
    p = _write(tmp_path, [("gaze_on_road/looking_road", [_iv(0, 3)]), ("driver_actions/texting_right", [_iv(1, 2)])])
    assert list_action_types(p) == ["driver_actions/texting_right", "gaze_on_road/looking_road"]
    assert set(load_frame_labels(p, 5)) == {"gaze_on_road/looking_road", "driver_actions/texting_right"}


def test_same_type_in_several_actions_is_merged(tmp_path):
    p = _write(tmp_path, [("eyes_state/close", [_iv(0, 1)]), ("eyes_state/close", [_iv(3, 3)])])
    assert load_frame_labels(p, 5)["eyes_state/close"].tolist() == [1, 1, 0, 1, 0]


def _labels(n=90, yawn=(), close=()):
    d = {"yawning/Yawning with hand": np.zeros(n, np.uint8), "yawning/Yawning without hand": np.zeros(n, np.uint8),
         "eyes_state/close": np.zeros(n, np.uint8)}
    for a, b in yawn:
        d["yawning/Yawning without hand"][a:b + 1] = 1
    for a, b in close:
        d["eyes_state/close"][a:b + 1] = 1
    return d


def test_window_yawning_needs_15_frames():
    assert window_label(_labels(yawn=[(0, 14)]), 0, 90) == "yawning"          # 15 幀
    assert window_label(_labels(yawn=[(0, 13)]), 0, 90) == "normal"           # 14 幀
    assert window_label(_labels(yawn=[(0, 6), (50, 57)]), 0, 90) == "yawning"  # 兩段累計 15 幀（總數，不要求連續）


def test_window_drowsiness_needs_15_consecutive_closed():
    assert window_label(_labels(close=[(10, 24)]), 0, 90) == "drowsiness"
    assert window_label(_labels(close=[(10, 23)]), 0, 90) == "normal"
    assert window_label(_labels(close=[(0, 9), (20, 29)]), 0, 90) == "normal"   # 總數 20 但不連續（眨眼不算）


def test_yawning_beats_drowsiness_and_hand_variant_counts():
    lab = _labels(yawn=[(0, 20)], close=[(30, 80)])
    assert window_label(lab, 0, 90) == "yawning"
    lab = _labels(close=[(30, 80)])
    lab["yawning/Yawning with hand"][0:15] = 1
    assert window_label(lab, 0, 90) == "yawning"


def test_window_label_missing_types_is_normal():
    assert window_label({}, 0, 90) == "normal"


# ---- 2026-10-02新增（路四）：distraction 模式的視窗標籤 ----
NOT_LOOKING = "gaze_on_road/not_looking_road"


def _dist(n=90, off=()):
    d = {NOT_LOOKING: np.zeros(n, np.uint8), "gaze_on_road/looking_road": np.ones(n, np.uint8)}
    for a, b in off:
        d[NOT_LOOKING][a:b + 1] = 1
    return d


def test_distraction_window_inattention_needs_15_not_looking_frames():
    assert window_label(_dist(off=[(0, 14)]), 0, 90, mode="distraction") == "inattention"   # 15 幀
    assert window_label(_dist(off=[(0, 13)]), 0, 90, mode="distraction") == "normal"        # 14 幀
    assert window_label(_dist(off=[(0, 6), (50, 57)]), 0, 90, mode="distraction") == "inattention"  # 累計 15，不要求連續


def test_distraction_mode_ignores_eyes_and_yawning_and_drowsiness_mode_never_inattention():
    lab = _dist(off=[(0, 40)])
    lab.update(_labels(yawn=[(0, 20)], close=[(30, 80)]))
    assert window_label(lab, 0, 90, mode="distraction") == "inattention"     # 分心子集不看哈欠／閉眼
    assert window_label(lab, 0, 90) == "yawning"                              # 預設（drowsiness）模式維持原規則
    assert window_label(_dist(off=[(0, 80)]), 0, 90) == "normal"              # 低頭打瞌睡那邊不產生 inattention
