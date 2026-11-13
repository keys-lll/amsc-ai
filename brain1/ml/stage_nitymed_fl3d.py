"""2026-10-03新增（路六A）：只把 FL3D 有逐幀標註的 44 支 NITYMED 影片 stage 出來重抽特徵。

比喻：抽特徵很慢（每支約數分鐘），不需要的 80 支就不用再跑；這支腳本像「揀貨員」，
照 FL3D 標註清單把影片連結（symlink，不複製）到 extract_features 讀的目錄結構：
    <out>/n_<video>/{drowsiness|yawning}_<video>.mp4
person＝資料夾名 n_<video>、檔名前綴＝標籤，與 multi_dataset._load_nitymed_fl3d 的找檔規則一致。
"""
import argparse
from pathlib import Path

from ml.fl3d_annotations import load_fl3d_frame_labels

PREFIX = {"Microsleep": "drowsiness", "Yawning": "yawning"}   # NITYMED 資料夾名 -> 檔名前綴（extract 的 filename 標籤模式）
DEFAULT_ANN = Path.home() / "Downloads" / "FL3D" / "classification_frames" / "annotations_all.json"
DEFAULT_SRC = Path.home() / "Downloads" / "NITYMED" / "DSM_Dataset-HDTV720"


def stage(ann_path, nitymed_root, out_root) -> tuple[int, list[str]]:
    """回 (成功連結的支數, 找不到影片的 video id 清單)。重複執行安全（已存在的連結略過）。"""
    videos = sorted(load_fl3d_frame_labels(ann_path))
    found = {}
    for cls, prefix in PREFIX.items():
        for p in Path(nitymed_root).glob(f"{cls}/*/HDTV720/*.mp4"):
            found[p.stem] = (prefix, p)
    linked, missing = 0, []
    for v in videos:
        if v not in found:
            missing.append(v)
            continue
        prefix, src = found[v]
        d = Path(out_root) / f"n_{v}"
        d.mkdir(parents=True, exist_ok=True)
        link = d / f"{prefix}_{v}.mp4"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(src)
        linked += 1
    return linked, missing


def main() -> None:
    ap = argparse.ArgumentParser(description="stage FL3D 標註過的 NITYMED 影片")
    ap.add_argument("--annotations", default=str(DEFAULT_ANN))
    ap.add_argument("--nitymed", default=str(DEFAULT_SRC))
    ap.add_argument("--output", default=str(Path.home() / "Downloads" / "staged" / "nitymed_fl3d44"))
    a = ap.parse_args()
    linked, missing = stage(a.annotations, a.nitymed, a.output)
    print(f"已連結 {linked} 支；找不到影片：{missing}")


if __name__ == "__main__":
    main()
