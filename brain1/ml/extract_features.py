"""影片 → 每幀特徵 CSV。重用 DriverMonitor（headless、影片時鐘、feature_sink），不另寫管線。

2026-10-02新增（設計文件§2.1）：為什麼重用 DriverMonitor？因為即時推論也走同一條管線，
訓練資料與推論資料的特徵定義才會一致（避免 training-serving skew）。
"""

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path

import cv2

from config.settings import AppConfig
from src.detectors.fatigue_features import CLASSES, CSV_COLUMNS
from src.monitoring.driver_monitor import DriverMonitor
from src.utils.camera import CameraManager

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
UTA_LABELS = {"0": "normal", "10": "drowsiness"}  # 5（微睏）太模糊，不用


def label_from_path(path: Path, mode: str) -> str | None:
    # 取檔名第一段：filename 模式是底線前（drowsiness_01 → drowsiness）；uta 模式是數字（10.mov → 10）
    head = path.stem.split("_")[0].split(".")[0]
    if mode == "filename":
        return head if head in CLASSES else None
    if mode == "uta":
        return UTA_LABELS.get(head)
    raise ValueError(f"未知的 label 模式：{mode}")


def person_from_path(path: Path) -> str:
    # 同一個人的影片放同一個資料夾；之後切訓練/驗證集要「按人切」，所以要記人名
    return path.parent.name


_FINGERPRINT_FILES = ("ml/extract_features.py", "src/monitoring/driver_monitor.py", "src/detectors/eye_detector.py",
                      "src/detectors/mouth_detector.py", "src/detectors/head_pose_detector.py", "src/detectors/fatigue_features.py",
                      "src/utils/camera.py", "models/face_landmarker.task", "config/settings.py")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def video_identity(video: Path) -> dict:
    """2026-10-03新增（路八 fix round 1，I4）：影片的身分證（實體路徑、大小、sha256），寫進 sidecar。
    為什麼：昨天的事故是「CSV 對應哪支影片」只靠檔名；有了內容 hash，事後驗證才能確認 CSV 真的來自這支 mp4。"""
    real = Path(video).resolve()
    return {"video_realpath": str(real), "video_size": real.stat().st_size, "video_sha256": _sha256(real)}


def extractor_fingerprint() -> str:
    """2026-10-03新增（路八 fix round 1，I4）：抽取器指紋＝產生特徵的程式（管線、偵測器、設定、人臉模型）內容的 sha256 串接再 hash。
    混用不同版本的抽取器時，指紋不同就看得出來（欄數只能分 16／18 欄，指紋能分任何程式改動）。"""
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in _FINGERPRINT_FILES:
        f = root / rel
        h.update(rel.encode() + b":" + (_sha256(f).encode() if f.exists() else b"missing"))
    return h.hexdigest()


class _VideoClock:
    # 用影片自己的時間軸當時鐘：抽特徵跑多快都不影響校正的 2 秒、計時閘的秒數
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def extract_one(video: Path, out_dir: Path, label: str, person: str, max_seconds: float | None) -> int:
    cap = cv2.VideoCapture(str(video))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    config = AppConfig()
    config.camera.source = str(video)  # cv2.VideoCapture 接受檔案路徑
    # 2026-10-02合併（0924加強版）：隊友的 CameraManager 預設 backend=auto 會優先抓 RealSense，
    # 離線讀影片檔必須強制走 OpenCV，否則接著 RealSense 的機器會忽略 video 路徑
    config.camera.backend = "opencv"
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False

    clock = _VideoClock()
    rows = []

    def sink(features):
        rows.append(features.row())

    monitor = DriverMonitor(config, headless=True, clock=clock, feature_sink=sink)
    # 每讀一幀把時鐘往前推 1/fps：DriverMonitor 在 read_frame 之後才算特徵，所以包一層 read_frame
    original_read = monitor._camera.read_frame

    def timed_read():
        ret, frame = original_read()
        if ret:
            clock.now += 1.0 / source_fps
            if max_seconds is not None and clock.now > max_seconds:
                return False, None  # 超過上限就假裝影片結束，headless 迴圈會 break
        return ret, frame

    monitor._camera.read_frame = timed_read
    frames = monitor.run()

    # 2026-10-02修正（T2 審查）：讀不到任何幀（壞檔／格式不支援）就不要寫出空 CSV，免得被誤當成有效資料
    if not frames:
        print(f"[warn] 讀不到任何幀：{video}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{video.stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    (out_dir / f"{video.stem}.json").write_text(
        json.dumps({"person": person, "label": label, "source_fps": source_fps, "frames": frames,
                    "seconds": clock.now, "video": str(video), **video_identity(video),
                    "extractor_fingerprint": extractor_fingerprint(), "csv_columns": len(CSV_COLUMNS),
                    # 2026-10-03新增（路八 fix round 2）：開檔丟掉的暖機幀數（CSV 第 i 列＝影片第 i+此值幀），loader 讀它把標註幀號對回列
                    "warmup_frames_skipped": CameraManager.OPENCV_WARMUP_FRAMES}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="影片 → 每幀特徵 CSV")
    parser.add_argument("--input", required=True, help="影片檔或資料夾（遞迴）")
    parser.add_argument("--output", default="ml/data/features")
    parser.add_argument("--label-from", choices=["filename", "uta"], required=True)
    parser.add_argument("--max-seconds", type=float, default=None, help="每支影片最多抽幾秒")
    parser.add_argument("--person", default=None, help="覆蓋人名（預設取上一層資料夾名）")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    root = Path(args.input)
    videos = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    done = skipped = 0
    for video in videos:
        label = label_from_path(video, args.label_from)
        if label is None:
            print(f"跳過（無法對應標籤）：{video}")
            skipped += 1
            continue
        person = args.person or person_from_path(video)
        print(f"抽特徵：{video}（{person} / {label}）…", flush=True)
        frames = extract_one(video, Path(args.output) / person, label, person, args.max_seconds)
        print(f"  完成 {frames} 幀")
        done += 1
    print(f"完成 {done} 支，跳過 {skipped} 支")


if __name__ == "__main__":
    main()
