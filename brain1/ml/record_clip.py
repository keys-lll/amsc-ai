"""自錄訓練影片：一段只演一種狀態，整段一個標籤（設計文件§2.1）。

2026-10-02新增：為什麼一段一標籤？標註成本最低，且之後 extract_features 的 filename 模式
直接從檔名（drowsiness_01.mp4）取標籤，不用另外維護標註檔。
"""

import argparse
import time
from pathlib import Path

import cv2

from src.detectors.fatigue_features import CLASSES


def next_path(person: str, label: str) -> Path:
    folder = Path("ml/data/raw") / person
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"{label}_{n:02d}.mp4").exists():  # 編號自動遞增，不覆蓋舊錄影
        n += 1
    return folder / f"{label}_{n:02d}.mp4"


def measure_fps(cap, seconds: float = 2.0) -> float:
    # 算「讀到的幀數 ÷ 經過秒數」；相機標稱的 CAP_PROP_FPS 常常不準（自動曝光、USB 頻寬都會拖慢）
    start = time.monotonic()
    frames = 0
    while time.monotonic() - start < seconds:
        ret, _ = cap.read()
        if ret:
            frames += 1
    elapsed = time.monotonic() - start
    return frames / elapsed if elapsed > 0 and frames > 0 else 30.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True)
    parser.add_argument("--label", required=True, choices=CLASSES)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--source", type=int, default=0)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    out_path = next_path(args.person, args.label)
    # 2026-10-02修正（計畫 3 最終審查 I-5）：原本不管相機實際給幾 fps 都把檔案標成 30 fps，
    # 相機若只有 15 fps，影片會被「快轉」2 倍、時間軸全錯；先量 2 秒真實 fps，用量到的值建 VideoWriter
    measured_fps = measure_fps(cap)
    print(f"量到的相機 fps：{measured_fps:.1f}")
    if measured_fps < 24:
        print(f"警告：fps {measured_fps:.1f} < 24，模型視窗（90 幀＝3 秒）的假設會偏掉，建議換相機或關掉其他程式")
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), measured_fps, (1280, 720))

    # 先倒數 3 秒讓人就位，倒數期間不錄
    start = time.monotonic()
    while time.monotonic() - start < 3:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, f"{args.label}  ready in {3 - int(time.monotonic() - start)}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imshow("record", frame)
        cv2.waitKey(1)

    start = time.monotonic()
    frames = 0
    recorded_start = start
    while time.monotonic() - start < args.seconds:
        ret, frame = cap.read()
        if not ret:
            continue
        writer.write(frame)  # 先寫原始幀（不含文字），錄下來的影片才乾淨
        frames += 1
        shown = frame.copy()  # 倒數文字只畫在預覽用的副本上
        cv2.putText(shown, f"REC {args.label}  {args.seconds - int(time.monotonic() - start)}s", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow("record", shown)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    real_seconds = time.monotonic() - recorded_start
    print(f"已存 {out_path}（{frames} 幀，實際錄了 {real_seconds:.1f} 秒，檔案 fps {measured_fps:.1f}）")


if __name__ == "__main__":
    main()
