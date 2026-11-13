"""2026-10-03新增（路六A）：把 FL3D 標註過的 44 支 NITYMED 影片 stage 成 extract_features 吃的目錄結構。"""
import json

from ml.stage_nitymed_fl3d import stage


def _ann(path, videos):
    path.write_text(json.dumps({f"./classification_frames/{v}/frame{i}.jpg": {"driver_state": "alert"}
                                for v in videos for i in (1, 2)}))


def test_stage_links_only_annotated_videos_with_label_prefix(tmp_path):
    src = tmp_path / "NITYMED"
    for cls, v in (("Microsleep", "A1_720"), ("Yawning", "B2_720"), ("Yawning", "NOT_ANNOTATED_720")):
        d = src / cls / "Male" / "HDTV720"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{v}.mp4").write_bytes(b"x")
    ann = tmp_path / "ann.json"
    _ann(ann, ["A1_720", "B2_720", "MISSING_720"])
    out = tmp_path / "out"
    linked, missing = stage(ann, src, out)
    assert linked == 2 and missing == ["MISSING_720"]
    assert (out / "n_A1_720" / "drowsiness_A1_720.mp4").is_symlink()
    assert (out / "n_B2_720" / "yawning_B2_720.mp4").is_symlink()
    assert not (out / "n_NOT_ANNOTATED_720").exists()
