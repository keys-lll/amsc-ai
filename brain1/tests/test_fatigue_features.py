import math

from src.detectors.fatigue_features import (
    CLASSES, CSV_COLUMNS, FEATURE_COLUMNS, FrameFeatures, features_from_results,
)


def test_feature_columns_are_nine_and_csv_starts_with_time():
    assert len(FEATURE_COLUMNS) == 9
    assert CSV_COLUMNS[0] == "t"
    assert CLASSES[0] == "normal"


def test_features_from_results_normalises_by_calibration():
    f = features_from_results(
        1.5,
        {"left_ear": 0.15, "right_ear": 0.30, "is_drowsy": False},
        {"mar": 0.48, "is_yawning": False},
        {"pitch": 5.0, "yaw": -3.0, "roll": 1.0, "is_distracted": False},
        eye_available=True, mouth_available=False, pose_available=True,
        face_found=True, open_eye_ear=0.30, closed_mouth_mar=0.24,
    )
    assert f.left_ear_norm == 0.5 and f.right_ear_norm == 1.0
    assert f.mar_norm == 2.0
    assert f.vector() == [0.5, 1.0, 2.0, 5.0, -3.0, 1.0, 1.0, 0.0, 1.0]
    assert len(f.row()) == len(CSV_COLUMNS)
    assert f.t == 1.5


def test_features_from_results_uses_defaults_when_uncalibrated():
    f = features_from_results(
        0.0, {"left_ear": 0.30, "right_ear": 0.30}, {"mar": 0.24}, {"pitch": 0, "yaw": 0, "roll": 0},
        eye_available=True, mouth_available=True, pose_available=True,
        face_found=True, open_eye_ear=0.0, closed_mouth_mar=0.0,
    )
    assert f.left_ear_norm == 1.0 and f.mar_norm == 1.0
    assert not any(math.isnan(v) for v in f.vector())


def test_features_when_no_face_are_all_zero_with_flags_down():
    f = features_from_results(
        2.0, {}, {}, {}, eye_available=False, mouth_available=False, pose_available=False,
        face_found=False, open_eye_ear=0.3, closed_mouth_mar=0.24,
    )
    assert f.vector() == [0.0] * 9
    assert f.face_found == 0.0


def test_tiny_closed_mouth_reference_is_floored_at_0_05():
    # 2026-10-02修正（計畫 3 最終審查 I-3）：校正出的閉嘴 MAR 常只有 0.001~0.015，
    # 拿它當分母 mar_norm 會爆成幾十倍；下限 0.05 當分母
    from src.detectors.fatigue_features import MIN_CLOSED_MOUTH_MAR
    assert MIN_CLOSED_MOUTH_MAR == 0.05
    f = features_from_results(
        0.0, {"left_ear": 0.3, "right_ear": 0.3}, {"mar": 0.10}, {"pitch": 0, "yaw": 0, "roll": 0},
        eye_available=True, mouth_available=True, pose_available=True,
        face_found=True, open_eye_ear=0.3, closed_mouth_mar=0.004,
    )
    assert abs(f.mar_norm - 2.0) < 1e-9          # 0.10 / 0.05，不是 0.10 / 0.004
    assert f.closed_mouth_mar == 0.05            # CSV 存的是實際用的分母


# ---- 2026-10-03新增（路六A）：blendshape 眨眼係數只進 CSV，不進 9 欄即時契約 ----
def test_blink_columns_are_csv_only_and_contract_stays_nine():
    assert FEATURE_COLUMNS == (
        "left_ear_norm", "right_ear_norm", "mar_norm", "pitch", "yaw", "roll",
        "eye_available", "mouth_available", "pose_available",
    )
    # 2026-10-05：gaze 五欄接在 blink 後面，blink 位置（第 17、18 欄）不變
    assert CSV_COLUMNS[16:18] == ("blink_left", "blink_right")
    assert "blink_left" not in FEATURE_COLUMNS


def test_blink_defaults_to_nan_and_never_enters_vector():
    f = features_from_results(
        0.0, {"left_ear": 0.3, "right_ear": 0.3}, {"mar": 0.24}, {"pitch": 0, "yaw": 0, "roll": 0},
        eye_available=True, mouth_available=True, pose_available=True,
        face_found=True, open_eye_ear=0.30, closed_mouth_mar=0.24,
    )
    assert math.isnan(f.blink_left) and math.isnan(f.blink_right)
    assert len(f.vector()) == 9 and not any(math.isnan(v) for v in f.vector())
    assert len(f.row()) == len(CSV_COLUMNS)


def test_blink_values_are_written_to_row_tail():
    f = features_from_results(
        0.0, {"left_ear": 0.3, "right_ear": 0.3}, {"mar": 0.24}, {"pitch": 0, "yaw": 0, "roll": 0},
        eye_available=True, mouth_available=True, pose_available=True,
        face_found=True, open_eye_ear=0.30, closed_mouth_mar=0.24,
        blink_left=0.7, blink_right=0.2,
    )
    assert f.row()[16:18] == [0.7, 0.2]   # 2026-10-05：後面接了 gaze 五欄，blink 位置固定在第 17、18 欄
    assert len(f.vector()) == 9


def test_no_face_keeps_blink_nan_even_if_given():
    f = features_from_results(
        0.0, {}, {}, {}, eye_available=False, mouth_available=False, pose_available=False,
        face_found=False, open_eye_ear=0.30, closed_mouth_mar=0.24, blink_left=0.9, blink_right=0.9,
    )
    assert math.isnan(f.blink_left) and math.isnan(f.blink_right)
