"""DMD（Driver Monitoring Dataset）逐幀標註解析（2026-10-02新增（路三））。

比喻：DMD 的標註檔像「剪輯軟體的時間軸」——每個動作（閉眼、打哈欠…）列出它佔了哪幾段幀區間。
我們把每條時間軸攤成「每幀 0/1」的陣列，再依規則把 3 秒視窗的標籤算出來。
這樣標籤跟畫面是逐幀對得上的，不像 UTA 一整段 10 分鐘只有一個標籤（那是答案卷的天花板）。

用法：python -m ml.dmd_annotations <標註 json 或資料夾>   # 列出所有 action type 與幀數
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ml.windowing import _longest_run   # 2026-10-02（路三 fix1）：不重複實作，與門檻 baseline 共用同一份

# 視窗標籤規則（負責人裁定）：先看打哈欠，再看閉眼，其餘 normal
YAWN_PREFIX = "yawning/"
CLOSE_TYPE = "eyes_state/close"
YAWN_MIN_FRAMES = 15      # 視窗內打哈欠幀「總數」>= 15（0.5 秒）
CLOSE_MIN_RUN = 15        # 閉眼「最長連續」>= 15 幀（0.5 秒；短於此多半是眨眼）
# 2026-10-02新增（路四）：distraction 子集沒有 eyes_state／yawning 標註，改看視線離開路面的幀數
NOT_LOOKING_TYPE = "gaze_on_road/not_looking_road"
INATTENTION_MIN_FRAMES = 15   # 視窗內 not_looking_road 幀「總數」>= 15（0.5 秒，不要求連續）


def _actions(json_path) -> list[dict]:
    return list(json.loads(Path(json_path).read_text())["openlabel"].get("actions", {}).values())


def list_action_types(json_path) -> list[str]:
    """列出這個標註檔裡所有 action type（排序）。為什麼不寫死：之後 distraction 子集會多出
    gaze_on_road/...、driver_actions/...，解析器不該只認閉眼與哈欠。"""
    return sorted({a["type"] for a in _actions(json_path)})


def face_total_frames(json_path) -> int | None:
    """2026-10-03新增（路六B）：標註檔宣告的臉部攝影機總幀數（openlabel.streams.face_camera.stream_properties.total_frames）。
    為什麼要讀它：DMD 有 3 位受試者（gB-10／gZ-33／gF-23）的標註幀數與released臉部影片幀數差 4–12%，
    逐幀標籤因此對不上畫面；loader 拿它跟 CSV 原始列數比，差太多就跳過。讀不到（欄位缺）回 None＝無從判斷。"""
    try:
        v = json.loads(Path(json_path).read_text())["openlabel"]["streams"]["face_camera"]["stream_properties"]["total_frames"]
        return int(v)
    except (KeyError, TypeError, ValueError):
        return None


def load_frame_labels(json_path, total_frames: int) -> dict[str, np.ndarray]:
    """每個 action type 回一條長度 total_frames 的 0/1 陣列（uint8）。
    frame_intervals 的 frame_start／frame_end 兩端都含（所以切片要 +1）；超出 total_frames 的部分截掉。
    同一 type 出現在多個 action 時取聯集。"""
    out: dict[str, np.ndarray] = {}
    for a in _actions(json_path):
        arr = out.setdefault(a["type"], np.zeros(total_frames, np.uint8))
        for iv in a.get("frame_intervals", []):
            lo, hi = max(int(iv["frame_start"]), 0), min(int(iv["frame_end"]) + 1, total_frames)
            if hi > lo:
                arr[lo:hi] = 1
    return out


OPEN_TYPE = "eyes_state/open"


def dmd_awake_frames(labels: dict[str, np.ndarray], total_frames: int, mode: str = "drowsiness") -> np.ndarray:
    """2026-10-03新增（路九）：逐幀「清醒」布林陣列（原始幀軸）。裁定：eyes_state/open 且沒有閉眼、沒有任何 yawning 標註。
    比喻：上車校正時駕駛是清醒的；這支函式在標註裡找出「像校正時那樣清醒」的幀，之後取其中連續 2 秒當個人基準。
    沒有 open 標註＝沒有任何清醒幀（無從證明清醒，寧可排除該片，也不猜）。
    mode="distraction"：該子集沒有 eyes_state／yawning 標註、受試者清醒（與 window_label 同一個前提），全部幀都算清醒。"""
    if mode == "distraction":
        return np.ones(total_frames, bool)
    op = labels.get(OPEN_TYPE)
    if op is None:
        return np.zeros(total_frames, bool)
    awake = np.asarray(op[:total_frames]) > 0
    close = labels.get(CLOSE_TYPE)
    if close is not None:
        awake &= ~(np.asarray(close[:total_frames]) > 0)
    for k, v in labels.items():
        if k.startswith(YAWN_PREFIX):
            awake &= ~(np.asarray(v[:total_frames]) > 0)
    return awake


def window_label(labels: dict[str, np.ndarray], start: int, end: int, mode: str = "drowsiness") -> str:
    """2026-10-02新增（路四）：mode="distraction" 時走分心規則：not_looking_road 幀數 >= 15 -> inattention，否則 normal
    （這個子集沒有閉眼／哈欠標註、受試者清醒；為什麼由 loader 明確指定而不是偵測 json 內容：
    drowsiness 子集的低頭是打瞌睡，萬一哪個檔剛好帶 gaze 標註也不能被誤判成 inattention，明確模式比猜測安全）。
    預設 mode="drowsiness" 維持原規則，永遠不會回 inattention。
    幀區間 [start, end) 的視窗標籤：yawning 幀數 >= 15 -> yawning；否則 eyes_state/close 最長連續 >= 15
    -> drowsiness；否則 normal。有手／沒手的哈欠兩種 type 都算（前綴 yawning/）。缺的 type 視為全 0。"""
    if mode == "distraction":
        nl = labels.get(NOT_LOOKING_TYPE)
        n_off = int(np.sum(np.asarray(nl[start:end]) > 0)) if nl is not None else 0
        return "inattention" if n_off >= INATTENTION_MIN_FRAMES else "normal"
    if mode != "drowsiness":
        raise ValueError(f"unknown window_label mode {mode!r}")
    yawn = 0
    for k, v in labels.items():
        if k.startswith(YAWN_PREFIX):
            yawn = yawn + np.asarray(v[start:end], np.int64)      # 兩種哈欠逐幀相加，>0 即該幀在打哈欠
    if np.sum(np.asarray(yawn) > 0) >= YAWN_MIN_FRAMES:
        return "yawning"
    close = labels.get(CLOSE_TYPE)
    if close is not None and _longest_run(close[start:end]) >= CLOSE_MIN_RUN:
        return "drowsiness"
    return "normal"


def main():
    ap = argparse.ArgumentParser(description="列出 DMD 標註檔的 action types 與標記幀數")
    ap.add_argument("path")
    a = ap.parse_args()
    p = Path(a.path)
    for f in sorted(p.rglob("*.json")) if p.is_dir() else [p]:
        try:
            doc = json.loads(f.read_text())["openlabel"]
            total = max(int(iv["frame_end"]) for ac in doc["actions"].values() for iv in ac["frame_intervals"]) + 1
            labs = load_frame_labels(f, total)
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
        print(f"{f}: {total} 幀")
        for k in sorted(labs):
            print(f"  {k}: {int(labs[k].sum())} 幀")


if __name__ == "__main__":
    main()
