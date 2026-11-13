from pathlib import Path

from ml.extract_features import label_from_path, person_from_path


def test_label_from_filename_mode():
    assert label_from_path(Path("raw/gary/drowsiness_01.mp4"), "filename") == "drowsiness"
    assert label_from_path(Path("raw/gary/normal_2.mp4"), "filename") == "normal"
    assert label_from_path(Path("raw/gary/sleepy_1.mp4"), "filename") is None


def test_label_from_uta_mode_maps_0_and_10_and_skips_5():
    assert label_from_path(Path("UTA-RLDD/48/0.mp4"), "uta") == "normal"
    assert label_from_path(Path("UTA-RLDD/48/10.mov"), "uta") == "drowsiness"
    assert label_from_path(Path("UTA-RLDD/48/5.mp4"), "uta") is None


def test_person_from_path_is_parent_folder():
    assert person_from_path(Path("UTA-RLDD/48/0.mp4")) == "48"
    assert person_from_path(Path("raw/gary/normal_1.mp4")) == "gary"


def test_measure_fps_counts_frames_over_elapsed_time(monkeypatch):
    # 2026-10-02修正（計畫 3 最終審查 I-5）：record_clip 用量到的 fps 建 VideoWriter，不再寫死 30
    import ml.record_clip as rc
    now = [0.0]
    monkeypatch.setattr(rc.time, "monotonic", lambda: now[0])

    class FakeCap:
        def read(self):
            now[0] += 1 / 15          # 每次讀取花 1/15 秒 = 15 fps 相機
            return True, None

    assert abs(rc.measure_fps(FakeCap(), seconds=2.0) - 15.0) < 1.0
