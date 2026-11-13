"""訓練前資料驗證（2026-10-03新增（路八））：每筆錄影逐項檢查，全部通過才准訓練。

比喻：進料檢驗站。昨晚 DMD 三位受試者的標註 json 與影片 mp4 被 staging 配錯（每人 s5 有兩段錄影，
`find | head -1` 各抓了一個），症狀被誤判成「資料與感測器問題」。這支工具把「配對、幀數、標籤與量測是否吻合、
基準、可用率、視窗標籤、完整性、人眼目視」八道關卡對每一筆錄影都跑一遍，每一項都給 PASS／WARN／FAIL＋理由字串。
FAIL 的錄影，train_stats_lr 會自動排除（見 ml/validation_gate.py）；驗證結果過期或不存在則拒絕訓練。

用法：python -m ml.validate_dataset --sources dmd,dmd_distraction,nitymed_fl3d,uta --out ml/reports/dataset_validation.md [--no-sheets]
同時輸出同名 .json（機器讀，訓練閘門用）；contact sheet 在 ml/reports/validation_sheets/<source>/<stem>.png。
"""
import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ml import validation_gate as vg
from ml.dmd_annotations import CLOSE_TYPE, NOT_LOOKING_TYPE, YAWN_PREFIX, face_total_frames, load_frame_labels, window_label
from ml.fl3d_annotations import frame_label_arrays, load_fl3d_frame_labels, window_label_fl3d
from ml.multi_dataset import (
    ALIGN_MIN_FRAMES, DEFAULT_DMD_ANNOTATIONS, DEFAULT_DMD_DISTRACTION_ANNOTATIONS, DEFAULT_FL3D_ANNOTATIONS, DEFAULT_ROOTS,
    FL3D_MAX_FRAME_OVERRUN, UTA_LABELS, _Skip, fl3d_alignment_check, _reference, _windows, dmd_group_key, load_raw,
)
from ml.train_stats_lr import CLASSES, normal_reference, resampled_matrix, whole_clip_reference

OPEN_TYPE = "eyes_state/open"
CHECKS = ("pairing", "frames", "frame_alignment", "source_identity", "label_vs_measure", "reference", "availability", "labels", "integrity", "visual")
ORDER = {"N/A": 0, "PASS": 0, "WARN": 1, "FAIL": 2}
DEFAULT_SOURCES = "dmd,dmd_distraction,nitymed_fl3d,uta"
DEFAULT_OUT = Path(__file__).parent / "reports" / "dataset_validation.md"
DEFAULT_SHEETS = Path(__file__).parent / "reports" / "validation_sheets"
DEFAULT_NITYMED_STAGED = Path.home() / "Downloads" / "staged" / "nitymed"

# 門檻（負責人在 route8-brief 裡指定；全部集中在這裡，改門檻只改一處）
FRAME_TOL = 10                       # 標註總幀數／影片幀數 與 CSV 原始列數的容許差
EAR_PASS, EAR_WARN = 0.5, 0.7        # 閉眼 EAR 中位數 / 睜眼 EAR 中位數：<=0.5 PASS、<=0.7 WARN、其餘 FAIL
MAR_PASS, MAR_WARN = 2.0, 1.5        # 哈欠 MAR 中位數 / 清醒 MAR 中位數：>=2 PASS、>=1.5 WARN、其餘 FAIL
OPEN_EAR_RANGE, CLOSED_MAR_MAX = (0.15, 0.45), 0.15
FIRST2S_MAR_RATIO = 2.0              # 開頭 2 秒校正 MAR / 整片 MAR 超過這個比＝開頭即事件
AVAIL_PASS, AVAIL_WARN = 0.6, 0.4
FPS_RANGE, MIN_SECONDS = (28.0, 31.0), 10.0
MIN_CLASS_WINDOWS, CHANGE_MARGIN = 5, 3
SHEET_TILE = (256, 144)              # 每格 (寬, 高)
SHEET_HEADER_H = 64                  # 2026-10-03新增（路八 修正）：sheet 頂端資訊列高度（影片／標註／幀數來源，防止目視時不知道在看哪支）
ALIGN_FRAMES, ALIGN_OFFSET = 5, 30   # FL3D 影像對齊：抽 5 張標註幀、對影片第 N±30 幀搜尋最佳位移（fix round 1 C1：原本只搜 ±3，判不出大錯位）
ALIGN_ABS_MIN = 0.95                 # 0 位移的相似度絕對下限：低於＝jpg 與影片第 N 幀不像（配錯影片或大錯位）；真實對齊最低 0.986、錯位 30 幀最高 0.905、配錯影片最高 0.823
ALIGN_BEST_TOL = 1                   # 每張的最佳位移必須在 ±1 內（沒有容許差的把戲）；整支要所有抽樣幀都過才 PASS
IDENT_FRAMES, IDENT_WARMUP, IDENT_TOL, IDENT_MAX_OFFSET = 5, 25, 1e-3, 8   # source_identity：抽 5 幀、每幀往前暖機 25 幀（EMA 0.35 殘差 0.65^25≈2e-5）、容差 1e-3
FL3D_OFFICIAL_HOLDOUT = "annotations_holdout.json"
EXTRACT_PATTERN = r"python.* -m ml\.extract_features"   # 抽特徵程序的命令列特徵（pgrep -f 用）
# 相依程式碼清單只在 ml/validation_gate.py 的 CODE_FILES 維護一份（避免兩份漂移）


def ear_ratio_status(r: float) -> str:
    return "PASS" if r <= EAR_PASS else "WARN" if r <= EAR_WARN else "FAIL"


def mar_ratio_status(r: float) -> str:
    return "PASS" if r >= MAR_PASS else "WARN" if r >= MAR_WARN else "FAIL"


def worst(statuses) -> str:
    """N/A 不參與；全是 N/A 才回 N/A。"""
    s = [x for x in statuses if x != "N/A"]
    return max(s, key=ORDER.get) if s else "N/A"


def video_frame_count(path):
    """cv2 讀到的影片幀數（CAP_PROP_FRAME_COUNT）；打不開回 None。獨立成函式方便測試替換。"""
    try:
        cap = cv2.VideoCapture(str(path))
        try:
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else None
        finally:
            cap.release()
    except Exception:
        return None


@dataclass
class Config:
    roots: dict = field(default_factory=lambda: dict(DEFAULT_ROOTS))
    dmd_ann: Path = DEFAULT_DMD_ANNOTATIONS
    dd_ann: Path = DEFAULT_DMD_DISTRACTION_ANNOTATIONS
    fl3d_ann: Path = DEFAULT_FL3D_ANNOTATIONS
    nitymed_staged: Path = DEFAULT_NITYMED_STAGED
    sheets_dir: Path = DEFAULT_SHEETS
    sheets: bool = True
    identity: bool = True      # 2026-10-03（fix round 1，I4）：source_identity 要跑 MediaPipe 重算，測試可關


@dataclass
class Rec:
    source: str
    subject: str          # DMD＝受試者；FL3D＝video id；UTA＝person
    stem: str
    csv: Path
    kind: str             # "dmd" | "dmd_distraction" | "fl3d" | "uta"
    ann: Path | None = None
    mp4: Path | None = None
    video: str = ""       # FL3D video id
    uta_label: str = ""


def discover(source: str, cfg: Config, fl3d_videos=None) -> list[Rec]:
    """列出一個來源要驗證的錄影，配對規則與 multi_dataset 的 loader 完全相同（同一套命名）。"""
    root = Path(cfg.roots[source])
    if not root.is_dir():
        return []
    out = []
    if source in ("dmd", "dmd_distraction"):
        ann_dir = Path(cfg.dmd_ann if source == "dmd" else cfg.dd_ann)
        for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
            for c in sorted(pdir.glob("*.csv")):
                stem = c.stem[len("normal_"):] if c.stem.startswith("normal_") else c.stem
                out.append(Rec(source, pdir.name, stem, c, source, ann_dir / pdir.name / f"{stem}.json", ann_dir / pdir.name / f"{c.stem}.mp4"))
    elif source == "nitymed_fl3d":
        for pdir in sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("n_")):
            video = pdir.name[2:]
            if fl3d_videos is not None and video not in fl3d_videos:
                continue          # 不在 FL3D 標註裡的片，loader 也不會用，不驗
            csvs = sorted(pdir.glob("*.csv"))
            if not csvs:
                continue
            c = csvs[0]           # loader 只取第一個 CSV
            sd = Path(cfg.nitymed_staged) / pdir.name
            mp4 = sd / f"{c.stem}.mp4"
            if not (mp4.exists() or mp4.is_symlink()):
                cand = sorted(sd.glob("*.mp4")) if sd.is_dir() else []
                mp4 = cand[0] if cand else mp4
            out.append(Rec(source, video, c.stem, c, "fl3d", None, mp4, video=video))
    elif source == "uta":
        for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
            for k, lab in UTA_LABELS.items():
                if (pdir / f"{k}.csv").exists():
                    out.append(Rec(source, pdir.name, f"{pdir.name}_{k}", pdir / f"{k}.csv", "uta", uta_label=lab))
    else:
        raise ValueError(f"unknown source {source!r}")
    return out


# ---------------------------------------------------------------- 1 pairing
_DMD_TARGET = re.compile(r"^(g[A-Z]_\d+_s\d+)_(\d{4})-(\d{2})-(\d{2})T(\d{2});(\d{2});(\d{2})")
_DMD_STEM = re.compile(r"^(g[A-Z]_\d+_s\d+)(?:_(\d{8}T\d{6}))?$")


def _key_from_target(name: str):
    m = _DMD_TARGET.match(name)
    return (m.group(1), "".join(m.groups()[1:4]) + "T" + "".join(m.groups()[4:7])) if m else (None, None)


def _key_from_stem(stem: str):
    m = _DMD_STEM.match(stem)
    return (m.group(1), m.group(2)) if m else (None, None)


def _target_name(p: Path) -> str:
    return Path(p).resolve().name       # symlink 指到哪個實體檔（不存在也會回名字）


def _ann_uri(ann):
    """標註檔自己宣告的臉部影片（openlabel.streams.face_camera.uri）。2026-10-03新增（路八 監督者）：
    這是「這份標註對應哪支影片」最強的證據（標註作者自己寫的），比 staging 自己取的檔名可靠。"""
    try:
        return str(json.loads(Path(ann).read_text())["openlabel"]["streams"]["face_camera"]["uri"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _raw_folder_problems(raw_dir: Path, cache: dict) -> list[str]:
    """原始資料夾（symlink 指到的實體資料夾）一對一檢查：臉部 mp4 與標註 json 數量相同、每個 json 的 uri 都指到本資料夾裡真的存在的 mp4、
    沒有孤兒 mp4。為什麼：昨晚的事故就是同資料夾有兩段錄影，被 `head -1` 各抓一個。"""
    key = str(raw_dir)
    if key in cache:
        return cache[key]
    mp4s = sorted(p.name for p in raw_dir.glob("*_rgb_face.mp4"))
    jsons = sorted(raw_dir.glob("*_rgb_ann_*.json"))
    probs = []
    if len(mp4s) != len(jsons):
        probs.append(f"原始資料夾 {raw_dir} 的臉部 mp4 有 {len(mp4s)} 支、標註 json 有 {len(jsons)} 份，不是一對一")
    uris = set()
    for j in jsons:
        u = _ann_uri(j)
        uris.add(Path(u).name if u else None)
        if not u or Path(u).name not in mp4s:
            probs.append(f"{j.name} 的 uri {Path(u).name if u else None!r} 在原始資料夾找不到對應 mp4")
    for m in mp4s:
        if m not in uris:
            probs.append(f"原始資料夾的 mp4 {m} 沒有任何標註 json 指向它（孤兒）")
    cache[key] = probs
    return probs


def check_pairing(rec: Rec, ctx, shared=None) -> tuple[str, str]:
    sc = ctx.sidecar
    if rec.kind == "uta":
        return "N/A", "UTA 整段標籤，沒有逐幀標註可配對"
    if sc is None:
        return "FAIL", "沒有可讀的 sidecar json，無法確認 CSV 對應哪支影片"
    vstem = Path(str(sc.get("video", ""))).stem
    if vstem != rec.csv.stem:
        return "FAIL", f"sidecar video 欄位的檔名 {vstem!r} 與 CSV 檔名 {rec.csv.stem!r} 不一致（sidecar 是舊的或配錯）"
    if rec.mp4 is None or not (rec.mp4.exists() or rec.mp4.is_symlink()):
        return "FAIL", f"staged mp4 不存在：{rec.mp4}"
    if Path(str(sc["video"])).resolve() != rec.mp4.resolve():
        return "FAIL", f"sidecar video 路徑 {sc['video']} 與 staged mp4 {rec.mp4} 不是同一個實體檔"
    # 新版抽取器會在 sidecar 寫 mp4 realpath／大小／sha256；有的話逐項核對（舊 CSV 沒有，靠 source_identity 重算比對）
    ident = []
    if "video_realpath" in sc and sc["video_realpath"] != str(rec.mp4.resolve()):
        ident.append(f"sidecar 記錄的影片實體路徑 {sc['video_realpath']} 與現在 staged mp4 指向的 {rec.mp4.resolve()} 不同")
    if "video_size" in sc and sc["video_size"] != rec.mp4.resolve().stat().st_size:
        ident.append("sidecar 記錄的影片大小與現在的 mp4 不同")
    if "video_sha256" in sc and sc["video_sha256"] != vg.sha256_file(rec.mp4.resolve()):
        ident.append("sidecar 記錄的影片 sha256 與現在的 mp4 不同")
    if ident:
        return "FAIL", "；".join(ident)
    if rec.kind == "fl3d":
        tgt = Path(_target_name(rec.mp4)).stem
        if tgt != rec.video:
            return "FAIL", f"staged mp4 指向影片 {tgt!r}，但 CSV 資料夾／標註是 {rec.video!r}"
        if ctx.fl3d_states is None:
            return "FAIL", f"FL3D 標註不可讀或沒有影片 {rec.video!r}：{ctx.ann_err}"
        return "PASS", f"CSV、sidecar、staged mp4（→ {tgt}.mp4）、FL3D 標註的 video id 皆為 {rec.video}"
    # DMD：標註 symlink 與 mp4 symlink 的實體檔名帶時間戳，必須與 CSV stem 的時間戳相同，且標註自己的 uri 必須指向這支 mp4
    if rec.ann is None or not (rec.ann.exists() or rec.ann.is_symlink()):
        return "FAIL", f"找不到標註檔 {rec.ann}"
    mp4_name, ann_name = _target_name(rec.mp4), _target_name(rec.ann)
    ctx.detail["pairing"] = {"mp4_realpath": str(rec.mp4.resolve()), "ann_realpath": str(rec.ann.resolve())}
    problems = []
    uri = _ann_uri(rec.ann)
    ctx.detail["pairing"]["ann_uri"] = uri
    if uri is None:
        problems.append("標註檔沒有 streams.face_camera.uri，無法用標註自己的指標驗證配對")
    elif Path(uri).name != mp4_name:
        problems.append(f"標註 uri 指向 {Path(uri).name}，但 staged mp4 實體檔是 {mp4_name}（標註與影片不是同一段錄影）")
    problems += _raw_folder_problems(Path(rec.ann.resolve()).parent, shared["raw_dirs"] if shared else {})
    sp, sts = _key_from_stem(rec.stem)
    mp, mts = _key_from_target(mp4_name)
    ap, ats = _key_from_target(ann_name)
    if mp is None or ap is None:
        problems.append(f"無法從 symlink 目標解析受試者／時間戳（mp4→{mp4_name}；json→{ann_name}）")
    elif not (sp == mp == ap):
        problems.append(f"錄影代號不一致：CSV {sp}、mp4 {mp}、標註 {ap}")
    else:
        present = {k: v for k, v in {"CSV stem": sts, "mp4": mts, "標註 json": ats}.items() if v}
        if len(set(present.values())) > 1:
            problems.append("時間戳不一致（同一人有多段錄影被配錯）：" + "、".join(f"{k} {v}" for k, v in present.items()))
    if problems:
        return "FAIL", "；".join(problems)
    note = "" if sts else "（CSV stem 沒有時間戳，只確認 mp4 與標註彼此一致）"
    return "PASS", f"{sp} 時間戳 {mts or '-'}：CSV、sidecar、mp4、標註一致；標註 uri＝mp4 實體檔名；原始資料夾一對一{note}"


# ---------------------------------------------------------------- 2b frame_alignment（FL3D 影像對齊）
def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def alignment_scores(video, img_dir: Path, picks, shift: int = 0, offset: int = ALIGN_OFFSET):
    """每張標註幀 N 回 (N, 長度 2*offset+1 的相似度陣列 或 None)：jpg（臉部裁切）對影片第 N+shift+d 幀（d＝-offset..+offset）做
    matchTemplate 取最高值。每張只 seek 一次、循序解碼 2*offset+1 幀（不是每個位移各 seek 一次）。
    shift 只給測試用（人為製造標籤錯位）。"""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    out = []
    try:
        for n in picks:
            crop = cv2.imread(str(img_dir / f"frame{n}.jpg"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n + shift - offset))
            scores = []
            for _ in range(2 * offset + 1):
                ok, f = cap.read()
                if not ok or crop is None:
                    scores = None
                    break
                g, c = _gray(f), _gray(crop)
                if g.shape[0] < c.shape[0] or g.shape[1] < c.shape[1]:
                    c = cv2.resize(c, (g.shape[1], g.shape[0]))     # 裁切圖比影片還大（不該發生）：退而求其次整張比
                if g.shape[1] >= 640:
                    # 先半解析度粗找位置，再在原解析度小視窗內精修：靜態車內畫面上，半解析度的相似度太平（相鄰幀差 <0.005），
                    # 最佳位移會被雜訊決定；原解析度才分得出 0 與 ±1（fix round 1 實測）
                    _, _, _, loc = cv2.minMaxLoc(cv2.matchTemplate(cv2.resize(g, None, fx=0.5, fy=0.5), cv2.resize(c, None, fx=0.5, fy=0.5), cv2.TM_CCOEFF_NORMED))
                    x0, y0 = max(0, loc[0] * 2 - 8), max(0, loc[1] * 2 - 8)
                    win = g[y0:y0 + c.shape[0] + 16, x0:x0 + c.shape[1] + 16]
                    scores.append(float(cv2.matchTemplate(win, c, cv2.TM_CCOEFF_NORMED).max()) if win.shape[0] >= c.shape[0] and win.shape[1] >= c.shape[1] else 0.0)
                else:
                    scores.append(float(cv2.matchTemplate(g, c, cv2.TM_CCOEFF_NORMED).max()))
            out.append((n, None if scores is None else np.array(scores)))
    finally:
        cap.release()
    return out


def check_frame_alignment(rec: Rec, ctx, cfg: Config, shift: int = 0) -> tuple[str, str]:
    """2026-10-03新增（路八 監督者）／fix round 1（C1）：FL3D 影像對齊＝標籤幀號與影片幀號對不對得上的決定性證據。
    FL3D 附有 classification_frames/<video>/frame<N>.jpg（臉部裁切圖）。抽 5 張，各自對影片第 N-30..N+30 幀找最像的位移。
    逐張判定（不先平均，免得一張壞幀被好幀稀釋）：0 位移相似度 >= 0.95（絕對下限，抓配錯影片／大錯位）且最佳位移在 ±1 內。
    整支要所有抽樣幀都通過才 PASS；任一張不過＝FAIL。可用抽樣幀 < 3 -> WARN（無法判定，不假裝 PASS）。"""
    if rec.kind != "fl3d":
        return "N/A", "只有 FL3D 有 frame<N>.jpg 可比對"
    img_dir = Path(cfg.fl3d_ann).parent / rec.video
    have = sorted(int(m.group(1)) for f in (img_dir.glob("frame*.jpg") if img_dir.is_dir() else [])
                  if (m := re.match(r"frame(\d+)\.jpg$", f.name)))
    n_total = video_frame_count(rec.mp4)
    cand = [n for n in have if n >= ALIGN_OFFSET and (n_total is None or n + shift + ALIGN_OFFSET < n_total)]
    if not cand:
        return "WARN", f"找不到可用的 frame<N>.jpg（{img_dir}）或影片幀數未知，無法做影像對齊"
    res = alignment_scores(rec.mp4, img_dir, _pick_evenly(np.array(cand), ALIGN_FRAMES), shift)
    if res is None:
        return "WARN", f"影片打不開，無法做影像對齊：{rec.mp4}"
    res = [(n, sc) for n, sc in res if sc is not None]
    if len(res) < 3:
        return "WARN", f"可讀的標註幀只有 {len(res)} 張（需要 >= 3），無法做影像對齊"
    per, bad = [], []
    for n, sc in res:
        best = int(np.argmax(sc)) - ALIGN_OFFSET
        s0 = float(sc[ALIGN_OFFSET])
        per.append({"frame": n, "best_offset": best, "score0": s0, "score_max": float(sc.max())})
        if s0 < ALIGN_ABS_MIN:
            bad.append(f"N={n}：與影片第 N 幀不像（相似度 {s0:.3f} < {ALIGN_ABS_MIN}，配錯影片或大幅錯位；最佳位移 {best:+d}）")
        elif abs(best) > ALIGN_BEST_TOL:
            bad.append(f"N={n}：最佳位移 {best:+d} 幀（超出 ±{ALIGN_BEST_TOL}；相似度 0 位移 {s0:.3f}、最高 {float(sc.max()):.3f}）")
    ctx.detail["frame_alignment"] = per
    desc = f"{len(res)} 張 frame<N>.jpg 對影片 N±{ALIGN_OFFSET} 幀：" + "、".join(f"N={p['frame']} 位移 {p['best_offset']:+d}（0 位移 {p['score0']:.3f}）" for p in per)
    return ("FAIL", desc + "；" + "；".join(bad)) if bad else ("PASS", desc)


# ---------------------------------------------------------------- 2c source_identity（CSV 真的是從這支影片抽的嗎）
_REPLAY = {}


def replay_ear_mar(video, rows, warmup: int = IDENT_WARMUP, max_offset: int = IDENT_MAX_OFFSET):
    """用與抽特徵同一條路徑重算 left_ear／right_ear／mar：同一個 FaceLandmarker（IMAGE 模式、同模型與門檻）、
    同一個 CameraManager.prepare_rgb（低光增強）、同一組 EyeDetector／MouthDetector（含 EMA 平滑，從 row-warmup 幀暖機）。
    回 {row: [影片第 row+0 幀, row+1 幀, …, row+max_offset 幀 的 (left, right, mar)] 或 None}。
    為什麼回一串：抽特徵時 CameraManager 開檔會丟掉開頭 5 幀暖機，CSV 第 i 列其實是影片第 i+5 幀，
    所以要在 0..max_offset 的位移裡找對得上的那個。暖機窗內任何一幀不是「剛好一張臉」就回 None（跟當時挑哪張臉的狀態對不上，不冒險比對）。"""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from config.settings import AppConfig
    from src.detectors.eye_detector import EyeDetector
    from src.detectors.mouth_detector import MouthDetector
    from src.monitoring.driver_monitor import _LegacyLandmarkList
    from src.utils.camera import CameraManager
    cfg = AppConfig()
    if "lm" not in _REPLAY:
        models = Path(__file__).resolve().parent.parent / "models"
        _REPLAY["lm"] = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models / "face_landmarker.task")),
            running_mode=mp_vision.RunningMode.IMAGE, num_faces=cfg.driver_tracking.max_num_faces,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5, min_tracking_confidence=0.5))
    cam = CameraManager(source=str(video), width=cfg.camera.width, height=cfg.camera.height, fps=cfg.camera.fps, backend="opencv",
                        enable_low_light_enhancement=cfg.camera.enable_low_light_enhancement,
                        low_light_threshold=cfg.camera.low_light_threshold, low_light_target=cfg.camera.low_light_target,
                        low_light_clahe_clip_limit=cfg.camera.low_light_clahe_clip_limit)
    t, out = cfg.thresholds, {}
    cap = cv2.VideoCapture(str(video))
    try:
        for row in rows:
            eye = EyeDetector(t.ear_threshold, t.ear_duration_seconds, t.ear_recovery_seconds, t.ear_reopen_margin, t.ear_smoothing_alpha,
                              t.single_eye_duration_multiplier, t.observation_gap_reset_seconds, clock=lambda: 0.0)
            mouth = MouthDetector(t.mar_threshold, t.mar_duration_seconds, t.mar_recovery_seconds, t.mar_close_margin, t.mar_smoothing_alpha,
                                  t.observation_gap_reset_seconds, clock=lambda: 0.0)
            start = max(0, row - warmup)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            seq, ok_all = [], True
            for f_idx in range(start, row + max_offset + 1):
                ok, frame = cap.read()
                if not ok:
                    ok_all = False
                    break
                frame = cam.prepare_rgb(frame)
                r = _REPLAY["lm"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if len(r.face_landmarks or []) != 1:
                    ok_all = False
                    break
                lm = _LegacyLandmarkList(r.face_landmarks[0])
                e, m = eye.process(lm, frame.shape), mouth.process(lm, frame.shape)
                if f_idx >= row:
                    seq.append((float(e["left_ear"]), float(e["right_ear"]), float(m["mar"])))
            out[row] = seq if ok_all else None
    finally:
        cap.release()
    return out


def check_source_identity(rec: Rec, ctx) -> tuple[str, str]:
    """2026-10-03新增（路八 fix round 1，I4）：CSV 真的是從這支 mp4 抽的嗎？sidecar 與幀數都可能被手改或剛好湊巧，
    所以直接重算：挑 5 個「前面連續 25 幀眼嘴都可用」的列，用同一條路徑（見 replay_ear_mar）重算 left_ear／right_ear／mar，
    與 CSV 該列比對（容差 1e-3）；找出 CSV 第 i 列對應影片第 i+d 幀的位移 d（0..8），所有樣本必須在同一個 d 上吻合；
    任一不符＝FAIL（CSV 不是從這支影片抽的）。可驗證的樣本 < 3 -> WARN，不假裝 PASS。
    d != 0 不算失敗但會記下來（見報告「系統性發現」）：標註用的是影片原始幀號，loader 卻拿 CSV 列號去對。"""
    video = rec.mp4 if rec.kind != "uta" else ctx.uta_video
    if video is None or not Path(video).exists():
        return "N/A", "影片不在本機，無法重算比對"
    raw = ctx.raw
    idx, avail = raw["_row_idx"], (raw["eye_available"] == 1) & (raw["mouth_available"] == 1)
    W = IDENT_WARMUP
    cs = np.concatenate([[0], np.cumsum(avail)])
    good = [i for i in range(W, len(idx)) if cs[i + 1] - cs[i - W] == W + 1 and idx[i] - idx[i - W] == W]
    if len(good) < 3:
        return "WARN", f"CSV 裡找不到足夠的連續可用段（連續 {W + 1} 幀眼嘴皆可用）來重算比對"
    picks = list(dict.fromkeys(good[int(round(k))] for k in np.linspace(0, len(good) - 1, IDENT_FRAMES)))
    rows = [int(idx[i]) for i in picks]
    try:
        got = replay_ear_mar(video, rows)
    except Exception as e:                  # mediapipe／模型缺失等：無法驗證，不是資料錯
        return "WARN", f"重算失敗（{type(e).__name__}: {e}），無法比對 CSV 與影片"
    samples, used_rows = [], []
    for i in picks:
        g = got.get(int(idx[i]))
        if g:
            used_rows.append(int(idx[i]))
            want = (raw["left_ear"][i], raw["right_ear"][i], raw["mar"][i])
            samples.append([max(abs(a - b) for a, b in zip(v, want)) for v in g])      # 各位移 d 的最大差
    if len(samples) < 3:
        return "WARN", f"可重算的樣本只有 {len(samples)} 個（其餘幀偵測到的臉數不是 1），無法比對"
    diffs = np.array(samples)                                   # (樣本, 位移)
    d = int(np.argmin(diffs[0]))
    worst_at_d = float(diffs[:, d].max())
    ctx.detail["source_identity"] = {"rows": used_rows, "frame_offset": d, "max_abs_diff": worst_at_d}
    if d != int(raw["_warmup"]) and worst_at_d <= IDENT_TOL:
        return "FAIL", (f"CSV 第 i 列實際對應影片第 i+{d} 幀，但 loader 假設暖機 {int(raw['_warmup'])} 幀（sidecar warmup_frames_skipped 或 CameraManager.OPENCV_WARMUP_FRAMES）："
                        "標註會系統性錯位")
    if worst_at_d > IDENT_TOL:
        return "FAIL", (f"CSV 與影片重算不符：{len(samples)} 個樣本列 {used_rows}，在最合的位移 d={d} 上 EAR／MAR 最大差 {worst_at_d:.4g} > {IDENT_TOL:g}"
                        "（CSV 不是從這支影片抽的，或抽取後被改過）")
    return "PASS", f"{len(samples)} 個樣本列 {used_rows} 重算 EAR／MAR 與 CSV 吻合（最大差 {worst_at_d:.2g} <= {IDENT_TOL:g}）；CSV 第 i 列＝影片第 i+{d} 幀"


# ---------------------------------------------------------------- 2 frames
def check_frames(rec: Rec, ctx) -> tuple[str, str]:
    rows, W = int(ctx.raw["_n_rows"]), int(ctx.raw["_warmup"])
    n = int(ctx.raw["_n_frames"])      # 預期影片幀數＝CSV 列數＋抽取時開檔丟掉的暖機幀（fix round 2）
    sts, msgs = [], []
    if rec.kind in ("dmd", "dmd_distraction"):
        total = face_total_frames(rec.ann) if rec.ann and rec.ann.exists() else None
        if total is None:
            sts.append("WARN"); msgs.append("標註檔沒有 total_frames，無法對幀數")
        else:
            ok = abs(total - n) <= FRAME_TOL
            sts.append("PASS" if ok else "FAIL")
            msgs.append(f"標註 total_frames {total} vs CSV 列數 {rows}＋暖機 {W}＝{n}（差 {abs(total - n)}，容許 {FRAME_TOL}）")
    elif rec.kind == "fl3d":
        mx = max(ctx.fl3d_states) if ctx.fl3d_states else None
        if mx is None:
            sts.append("FAIL"); msgs.append("FL3D 沒有這支片的標註幀")
        else:
            ok = mx <= n + FL3D_MAX_FRAME_OVERRUN
            sts.append("PASS" if ok else "FAIL")
            msgs.append(f"FL3D 最大幀號 {mx} vs CSV 列數 {rows}＋暖機 {W}＝{n}（上限 +{FL3D_MAX_FRAME_OVERRUN}）")
    vp = rec.mp4 if rec.kind != "uta" else ctx.uta_video
    vc = video_frame_count(vp) if vp is not None else None
    if vc is None:
        if rec.kind != "uta":
            sts.append("WARN"); msgs.append("cv2 讀不到影片幀數（影片打不開）")
    else:
        ok = abs(vc - n) <= FRAME_TOL
        sts.append("PASS" if ok else "WARN")
        msgs.append(f"cv2 影片幀數 {vc} vs CSV 列數＋暖機 {n}（差 {abs(vc - n)}）")
    return (worst(sts), "；".join(msgs)) if sts else ("N/A", "UTA 無逐幀標註、原影片也不在本機")


# ---------------------------------------------------------------- 3 label_vs_measure
def _frame_sets(rec: Rec, ctx):
    """每個「保留列」的布林陣列 {closed, open, yawn, gaze}；沒有該類標註＝None。UTA 沒有逐幀標註回 None。"""
    raw, idx = ctx.raw, ctx.raw["_frame_idx"]       # 影片原始幀號（列號＋暖機）
    if rec.kind in ("dmd", "dmd_distraction"):
        lab = ctx.labels
        pick = lambda a: None if a is None else np.asarray(a)[idx] > 0
        yawn = [np.asarray(v)[idx] > 0 for k, v in lab.items() if k.startswith(YAWN_PREFIX)]
        return {"closed": pick(lab.get(CLOSE_TYPE)), "open": pick(lab.get(OPEN_TYPE)),
                "yawn": np.any(yawn, axis=0) if yawn else None, "gaze": pick(lab.get(NOT_LOOKING_TYPE))}
    if rec.kind == "fl3d":
        arr = ctx.fl3d_arrays
        return {"closed": arr["microsleep"][idx] > 0, "open": arr["alert"][idx] > 0, "yawn": arr["yawning"][idx] > 0, "gaze": None}
    return None


def check_label_vs_measure(rec: Rec, ctx) -> tuple[str, str]:
    fs, raw = ctx.fs, ctx.raw
    if fs is None:
        return "N/A", "UTA 整段標籤，沒有逐幀標註可比對量測"
    ear = (raw["left_ear"] + raw["right_ear"]) / 2
    eye_ok, mouth_ok = raw["eye_available"] == 1, raw["mouth_available"] == 1
    sts, msgs = [], []
    closed, op = fs["closed"], fs["open"]
    if closed is None or int((closed & eye_ok).sum()) == 0:
        msgs.append("EAR：無閉眼標註 N/A")
    elif int((closed & eye_ok).sum()) < ALIGN_MIN_FRAMES:
        msgs.append(f"EAR：閉眼可信幀只有 {int((closed & eye_ok).sum())} < {ALIGN_MIN_FRAMES}，樣本太少 N/A")
    elif op is None or not (op & eye_ok).any():
        msgs.append("EAR：沒有睜眼（open／alert）標註可當分母 N/A")
    else:
        r = float(np.median(ear[closed & eye_ok]) / np.median(ear[op & eye_ok]))
        s = ear_ratio_status(r)
        sts.append(s)
        msgs.append(f"EAR 閉眼/睜眼中位數比 {r:.2f}（閉眼 {int((closed & eye_ok).sum())} 幀、睜眼 {int((op & eye_ok).sum())} 幀；<=0.5 PASS，<=0.7 WARN）{s}")
    yawn = fs["yawn"]
    if yawn is None or int((yawn & mouth_ok).sum()) == 0:
        msgs.append("MAR：無哈欠標註 N/A")
    elif int((yawn & mouth_ok).sum()) < ALIGN_MIN_FRAMES:
        msgs.append(f"MAR：哈欠可信幀只有 {int((yawn & mouth_ok).sum())} < {ALIGN_MIN_FRAMES}，樣本太少 N/A")
    else:
        alert = mouth_ok & ~yawn & (op if op is not None else True)
        if not alert.any():
            msgs.append("MAR：沒有清醒幀可當分母 N/A")
        else:
            r = float(np.median(raw["mar"][yawn & mouth_ok]) / max(float(np.median(raw["mar"][alert])), 0.02))
            s = mar_ratio_status(r)
            sts.append(s)
            msgs.append(f"MAR 哈欠/清醒中位數比 {r:.2f}（哈欠 {int((yawn & mouth_ok).sum())} 幀；>=2 PASS，>=1.5 WARN）{s}")
    # 2026-10-03修正（路八 監督者）：這項用「被測的量測」去驗證標籤，會把眼鏡／側臉／瞇眼等真實的難樣本判成錯，
    # 若自動排除就是事後挑資料（HARKing）。所以最差只到 WARN，且一律標「需人工裁定」；訓練端不會因它排除（只有結構性 FAIL 才排除）。
    if "FAIL" in sts:
        ctx.detail["manual_review"] = True
        return "WARN", "需人工裁定（比值落在 FAIL 區間，但這項不自動排除）：" + "；".join(msgs)
    return (worst(sts), "；".join(msgs)) if sts else ("N/A", "；".join(msgs))


# ---------------------------------------------------------------- 4 reference
def check_reference(rec: Rec, ctx) -> tuple[str, str]:
    raw = ctx.raw
    try:
        open_ear, closed_mar = whole_clip_reference(raw, person=rec.stem)
    except ValueError as e:
        return "FAIL", f"整片基準算不出來：{e}"
    ctx.detail["reference"] = {"open_eye_ear": open_ear, "closed_mouth_mar": closed_mar}
    problems = []
    if not OPEN_EAR_RANGE[0] <= open_ear <= OPEN_EAR_RANGE[1]:
        problems.append(f"open_eye_ear {open_ear:.3f} 不在 [{OPEN_EAR_RANGE[0]}, {OPEN_EAR_RANGE[1]}]")
    if closed_mar > CLOSED_MAR_MAX:
        problems.append(f"closed_mouth_mar {closed_mar:.3f} > {CLOSED_MAR_MAX}")
    msg = f"整片基準 open_eye_ear {open_ear:.3f}、closed_mouth_mar {closed_mar:.3f}"
    try:
        f_open, f_mar = normal_reference(raw, person=rec.stem)
        ratio = f_mar / closed_mar
        ctx.detail["reference"].update({"first2s_open_eye_ear": f_open, "first2s_closed_mouth_mar": f_mar, "first2s_mar_ratio": ratio})
        msg += f"；CSV 開頭校正值 EAR {f_open:.3f}、MAR {f_mar:.3f}（MAR 比 {ratio:.2f}）"
        if ratio > FIRST2S_MAR_RATIO:
            problems.append(f"開頭 2 秒校正 MAR 是整片值的 {ratio:.1f} 倍 > {FIRST2S_MAR_RATIO:g}（開頭即事件，嘴可能一開始就張著）")
    except ValueError:
        msg += "；CSV 開頭校正值不可用（仍是預設值）"
    return ("WARN", msg + "；" + "；".join(problems)) if problems else ("PASS", msg)


# ---------------------------------------------------------------- 5 availability
def check_availability(rec: Rec, ctx) -> tuple[str, str]:
    raw, n = ctx.raw, int(ctx.raw["_n_rows"])
    sts, msgs = [], []
    for col in ("eye_available", "mouth_available", "face_found"):
        m = float(np.sum(raw[col] == 1)) / n      # 分母用原始列數：NaN 列（人臉消失）也算「不可用」
        s = "PASS" if m >= AVAIL_PASS else "WARN" if m >= AVAIL_WARN else "FAIL"
        sts.append(s)
        msgs.append(f"{col} {m:.2f}" + ("" if s == "PASS" else f" {s}"))
    fps = float((ctx.sidecar or {}).get("source_fps") or 0) or (1.0 / float(np.median(np.diff(raw["t"]))) if len(raw["t"]) > 1 else 0.0)
    ok_fps = FPS_RANGE[0] <= fps <= FPS_RANGE[1]
    sts.append("PASS" if ok_fps else "WARN")
    msgs.append(f"fps {fps:.2f}" + ("" if ok_fps else f" 不在 {FPS_RANGE[0]:g}–{FPS_RANGE[1]:g} WARN"))
    secs = n / fps if fps else 0.0
    if secs < MIN_SECONDS:
        sts.append("WARN")
        msgs.append(f"長度 {secs:.1f} 秒 < {MIN_SECONDS:g} 秒 WARN")
    else:
        msgs.append(f"長度 {secs:.0f} 秒")
    st = worst(sts)
    if st == "FAIL":
        # 2026-10-03修正（路八 fix round 1，I3）：可用率低是量測品質問題，不是結構錯誤；視窗層級已由 window_is_trustworthy 濾掉不可用的幀，
        # 不需要整支丟。最差只到 WARN＋需人工裁定（要排除請寫進 validation_review.json）
        ctx.detail["manual_review"] = True
        return "WARN", "需人工裁定（可用率落在 FAIL 區間，但這項不自動排除）：" + "；".join(msgs)
    return st, "；".join(msgs)


# ---------------------------------------------------------------- 6 labels
def _label_fn(rec: Rec, ctx, ref, seq):
    """與 multi_dataset loader 同一套規則的 label_fn，另外把每個可信視窗的標籤（None＝被規則丟掉）記到 seq。"""
    raw = ctx.raw
    if rec.kind == "uta":
        return lambda s, e, w: (seq.append(rec.uta_label), rec.uta_label)[1]
    _, grid = resampled_matrix(raw, *ref)
    src_idx = np.clip(np.rint(np.interp(grid, raw["t"], raw["_frame_idx"])).astype(int), 0, raw["_n_frames"] - 1)
    if rec.kind == "fl3d":
        on = {k: v[src_idx] for k, v in ctx.fl3d_arrays.items()}
        fn = lambda s, e, w: window_label_fl3d(on, s, e)
    else:
        mode = "distraction" if rec.kind == "dmd_distraction" else "drowsiness"
        on = {k: v[src_idx] for k, v in ctx.labels.items()}
        fn = lambda s, e, w: window_label(on, s, e, mode=mode)

    def label(s, e, w):
        lab = fn(s, e, w)
        lab = lab if lab in CLASSES else None
        seq.append(lab)
        return lab
    return label


def check_labels(rec: Rec, ctx) -> tuple[str, str]:
    raw = ctx.raw
    try:
        ref = ctx.uta_ref if rec.kind == "uta" else _reference(raw, rec.stem, "whole")
    except _Skip as e:
        return "FAIL", f"算不出基準，loader 會跳過這支：{e}"
    if ref is None:
        return "FAIL", "UTA：同一人的 normal（0）段不可用，沒有個人基準，loader 會跳過"
    if rec.kind == "dmd_distraction" and NOT_LOOKING_TYPE not in ctx.labels:
        # 與 loader 同一條規則（_load_dmd）：distraction 標註檔沒有 not_looking_road 就整支跳過（不能默默把整段標成 normal），
        # validator 同樣視為結構性 FAIL，兩邊一致，不會出現「驗證 PASS 卻被 loader 丟掉」
        return "FAIL", f"distraction 標註檔沒有 {NOT_LOOKING_TYPE} 標註：loader 會整支跳過（不能默默標成 normal）"
    seq = []
    _, labs, dropped = _windows(raw, ref, _label_fn(rec, ctx, ref, seq))
    counts = {c: labs.count(c) for c in CLASSES if labs.count(c)}
    # 標籤變化點 ±3 窗：標籤在邊界附近的視窗最可能受幀對齊誤差影響（像控制裡的切換瞬態）
    near = set()
    for i in range(1, len(seq)):
        if seq[i] != seq[i - 1]:
            near.update(range(max(0, i - CHANGE_MARGIN), min(len(seq), i + CHANGE_MARGIN)))
    frac = len(near) / len(seq) if seq else 0.0
    ctx.detail["labels"] = {"windows": counts, "dropped": dropped, "change_frac": frac, "n_trustworthy": len(seq)}
    if not labs:
        return "FAIL", f"沒有任何可用視窗（可信視窗 {len(seq)}、被標籤規則丟掉 {dropped}）"
    fs = ctx.fs
    if rec.kind == "uta":
        expected = [rec.uta_label]
    else:
        expected = ["normal"] + (["drowsiness"] if fs and fs["closed"] is not None and fs["closed"].any() else []) + \
                   (["yawning"] if fs and fs["yawn"] is not None and fs["yawn"].any() else []) + \
                   (["inattention"] if fs and fs["gaze"] is not None and fs["gaze"].any() else [])
    low = [f"{c} 只有 {counts.get(c, 0)} 窗" for c in expected if counts.get(c, 0) < MIN_CLASS_WINDOWS]
    msg = f"視窗 {len(labs)}（" + "、".join(f"{c} {n}" for c, n in counts.items()) + f"）、被標籤規則丟掉 {dropped}、變化點±{CHANGE_MARGIN} 窗內佔 {frac:.0%}"
    return ("WARN", msg + f"；{'、'.join(low)} < {MIN_CLASS_WINDOWS} 窗") if low else ("PASS", msg)


# ---------------------------------------------------------------- 7 integrity
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def group_key(rec: Rec) -> str:
    return dmd_group_key(rec.subject) if rec.kind in ("dmd", "dmd_distraction") else \
        f"nitymed_fl3d:{rec.video}" if rec.kind == "fl3d" else f"uta:{rec.subject}"


def check_integrity(rec: Rec, ctx, shared) -> tuple[str, str]:
    problems, notes = [], []
    if not rec.csv.with_suffix(".json").exists():
        problems.append("缺 sidecar json（特徵抽取可能還沒寫完）")
    dups = [p for p in shared["hash"].get(shared["rec_hash"].get(str(rec.csv.resolve())), []) if p != str(rec.csv.resolve())]
    if dups:
        problems.append(f"CSV 內容 sha256 與 {len(dups)} 個檔案完全相同（例如 {dups[0]}）")
    # 2026-10-03新增（路八 監督者）：同一個 mp4 實體檔被兩筆 CSV 使用＝影片層級重複（CSV 內容雜湊抓不到）
    if rec.mp4 is not None and (rec.mp4.exists() or rec.mp4.is_symlink()):
        same = [c for c in shared["mp4_users"].get(str(rec.mp4.resolve()), []) if c != str(rec.csv.resolve())]
        if same:
            problems.append(f"staged mp4 實體檔與另一筆 CSV 共用（{same[0]}）")
    warns = []
    # 抽取器版本：sidecar 沒有 git hash，只能事後用欄數（16＝舊抽取器、18＝路六A 之後）與 sidecar 欄位推測；同來源混用 -> WARN
    cols = ctx.detail.get("columns")
    mix = shared["col_counts"].get(rec.source, {})
    if cols is not None and len(mix) > 1 and cols != max(mix, key=mix.get):
        warns.append(f"mixed extractor versions：此檔 {cols} 欄，來源 {rec.source} 裡多數是 {max(mix, key=mix.get)} 欄（分布 {dict(sorted(mix.items()))}）")
    gk = group_key(rec)
    ctx.detail["group"] = gk
    if rec.kind in ("dmd", "dmd_distraction"):
        if ctx.sidecar and ctx.sidecar.get("person") != rec.subject:
            problems.append(f"sidecar person {ctx.sidecar.get('person')!r} 與資料夾受試者 {rec.subject!r} 不一致")
        keys = shared["subject_keys"].get(rec.subject, set())
        if len(keys) > 1:
            problems.append(f"同一受試者在不同子集的 group key 不一致：{sorted(keys)}")
        notes.append(f"group key {gk}")
    elif rec.kind == "fl3d":
        ho = rec.video in shared["holdout"]
        ctx.detail["holdout"] = ho
        if ho and rec.video in shared["train"]:
            problems.append("holdout 片同時出現在 annotations_train.json（洩漏）")
        notes.append("holdout 片（評估用，不得進 holdout 評估的訓練端）" if ho else "訓練片")
    else:
        notes.append(f"group key {gk}")
    if problems:
        return "FAIL", "；".join(problems + warns)
    if warns:
        return "WARN", "；".join(warns) + "；其餘：sidecar 在、內容無重複、" + "、".join(notes)
    return "PASS", "sidecar 在、內容無重複、" + "、".join(notes)


# ---------------------------------------------------------------- 8 visual
def _pick_evenly(idx, k):
    if len(idx) == 0 or k <= 0:
        return []
    return [int(idx[int(round(i))]) for i in np.linspace(0, len(idx) - 1, min(k, len(idx)))]


def _tile(img, text):
    w, h = SHEET_TILE
    img = cv2.resize(img, (w, h)) if img is not None else np.full((h, w, 3), 90, np.uint8)
    for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):     # 黑邊白字：任何背景都讀得到
        cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, th, cv2.LINE_AA)
    return img


def _na(v):
    return "N/A" if v is None or v == "" else str(v)


def make_contact_sheet(rec: Rec, ctx, video, out_path: Path) -> tuple[str, str]:
    """事件幀 ×4 ＋ 非事件幀 ×2，3×2 拼成一張 PNG，供人眼確認「標示閉眼的幀真的閉眼」。"""
    raw, fs = ctx.raw, ctx.fs
    rows = np.arange(len(raw["t"]))
    if fs is None:
        ev, pick = rows, [(r, f"clip label: {rec.uta_label}") for r in _pick_evenly(rows, 6)]
    else:
        tags = np.array([""] * len(rows), dtype=object)
        for key, tag in (("gaze", "NOT_LOOKING"), ("closed", "CLOSED"), ("yawn", "YAWN")):    # 後者優先（與視窗規則先看哈欠一致）
            if fs[key] is not None:
                tags[fs[key]] = tag
        ev = np.flatnonzero(tags != "")
        quiet = np.flatnonzero((tags == "") & (fs["open"] if fs["open"] is not None else True))
        pick = [(r, tags[r]) for r in _pick_evenly(ev, 4)] + [(r, "ALERT") for r in _pick_evenly(quiet, 2)]
    if not pick:
        return "WARN", "沒有可取的幀（無事件也無清醒幀）"
    cap = cv2.VideoCapture(str(video)) if video is not None else None
    if cap is None or not cap.isOpened():
        return "WARN", f"影片打不開，無法產生 contact sheet：{video}"
    tiles, vtot = [], video_frame_count(video)
    try:
        for r, tag in pick:
            f = int(raw["_frame_idx"][r])         # 影片原始幀號＝CSV 列號＋暖機
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            tiles.append(_tile(img if ok else None, f"#{f}/{_na(vtot)} {tag}" + ("" if ok else " (unreadable)")))
    finally:
        cap.release()
    while len(tiles) % 3:
        tiles.append(np.zeros((SHEET_TILE[1], SHEET_TILE[0], 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    # 2026-10-03新增（路八 監督者）：頂端資訊列——影片實體檔名、標註檔名與 uri、各種總幀數；沒有的欄位明寫 N/A，
    # 這樣目視時永遠知道自己在看哪支影片、哪份標註（昨天的 sheet 沒印這些，才沒發現黑幀＝標註超出影片長度）
    ann_real = _target_name(rec.ann) if rec.ann is not None and (rec.ann.exists() or rec.ann.is_symlink()) else None
    ann_total = face_total_frames(rec.ann) if ann_real else None
    uri = ctx.detail.get("pairing", {}).get("ann_uri")
    lines = [f"video: {_na(Path(video).resolve().name if video is not None else None)}",
             f"annotation: {_na(ann_real)}  uri: {_na(Path(uri).name if uri else None)}",
             f"total frames  annotation: {_na(ann_total)}  csv rows: {int(raw['_n_rows'])}+{int(raw['_warmup'])} warmup  cv2: {_na(vtot)}"]
    head = np.zeros((SHEET_HEADER_H, sheet.shape[1], 3), np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(head, t[:105], (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    sheet = np.vstack([head, sheet])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), sheet):
        return "WARN", f"contact sheet 寫檔失敗：{out_path}"
    return "PASS", f"{out_path}（{len([p for p in pick if p[1] != 'ALERT'])} 事件幀＋{len([p for p in pick if p[1] == 'ALERT'])} 清醒幀，需人工目視）"


# ---------------------------------------------------------------- 主流程
class Ctx:
    """一筆錄影的共用資料：只讀一次 CSV／標註，各檢查共用；讀不到就記錯誤，讓相關檢查變 FAIL 而不是整支工具崩潰。"""

    def __init__(self, rec: Rec, cfg: Config, shared):
        self.detail, self.raw, self.raw_err, self.sidecar = {}, None, None, None
        self.labels = self.fl3d_states = self.fl3d_arrays = self.fs = self.uta_ref = self.uta_video = None
        self.ann_err = None
        sc = rec.csv.with_suffix(".json")
        try:
            self.sidecar = json.loads(sc.read_text())
        except (OSError, ValueError):
            pass
        # 2026-10-03新增（路八 監督者）：每個 CSV 記欄數（16＝舊抽取器、18＝路六A 之後）與 sidecar 的欄位／frames／seconds，
        # 因為 sidecar 沒有抽取器 git hash，事後只能用這些推測是否混用不同版本的抽取器
        try:
            with rec.csv.open() as fh:
                self.detail["columns"] = len(fh.readline().strip().split(","))
        except OSError:
            pass
        if self.sidecar is not None:
            self.detail["sidecar"] = {"keys": sorted(self.sidecar), "frames": self.sidecar.get("frames"), "seconds": self.sidecar.get("seconds")}
        try:
            self.raw = load_raw(rec.csv)
        except _Skip as e:
            self.raw_err = str(e)
            return
        n = int(self.raw["_n_frames"])
        if rec.kind in ("dmd", "dmd_distraction"):
            try:
                self.labels = load_frame_labels(rec.ann, n)
            except (OSError, KeyError, ValueError) as e:
                self.ann_err = f"{type(e).__name__}: {e}"
        elif rec.kind == "fl3d":
            if shared["fl3d"] is None:
                self.ann_err = shared["fl3d_err"]
            elif rec.video not in shared["fl3d"]:
                self.ann_err = f"video {rec.video} 不在 FL3D 標註裡"
            else:
                self.fl3d_states = shared["fl3d"][rec.video]
                self.fl3d_arrays = frame_label_arrays(self.fl3d_states, n)
        else:
            vp = Path(str((self.sidecar or {}).get("video", "")))
            self.uta_video = vp if vp.is_file() else None
            z = shared["uta_raw"].get(str(rec.csv.parent))
            try:
                self.uta_ref = _reference(z, rec.subject, "whole") if z is not None else None
            except _Skip:
                self.uta_ref = None
        if rec.kind != "fl3d" and rec.kind != "uta" and self.labels is None:
            return
        if rec.kind == "fl3d" and self.fl3d_arrays is None:
            return
        self.fs = _frame_sets(rec, self) if rec.kind != "uta" else None


def _data_checks(rec: Rec, ctx: Ctx) -> dict:
    """CSV／標註讀不到時，需要資料的檢查一律 FAIL（附原因），不能默默略過。"""
    out = {}
    if ctx.raw is None:
        why = f"CSV 不可用：{ctx.raw_err}"
        out = {k: ("FAIL", why) for k in ("frames", "reference", "availability", "labels", "visual")}
        out["label_vs_measure"] = ("WARN", "需人工裁定：" + why)        # 這項最差只到 WARN
        out["frame_alignment"] = ("FAIL", why) if rec.kind == "fl3d" else ("N/A", "只有 FL3D 有 frame<N>.jpg 可比對")
        out["source_identity"] = ("FAIL", why)
        return out
    if ctx.ann_err:
        why = f"標註不可用：{ctx.ann_err}"
        for k in ("frames", "labels"):
            out[k] = ("FAIL", why)
        out["label_vs_measure"] = ("WARN", "需人工裁定：" + why)
    return out


def validate(sources, cfg: Config) -> dict:
    sources = list(sources)
    shared = {"fl3d": None, "fl3d_err": "未驗證 nitymed_fl3d", "holdout": set(), "train": set(), "hash": {}, "rec_hash": {},
              "subject_keys": {}, "uta_raw": {}, "raw_dirs": {}, "mp4_users": {}, "col_counts": {}}
    if "nitymed_fl3d" in sources:
        try:
            shared["fl3d"] = load_fl3d_frame_labels(cfg.fl3d_ann)
        except (OSError, ValueError) as e:
            shared["fl3d_err"] = f"{type(e).__name__}: {e}"
        d = Path(cfg.fl3d_ann).parent
        for name, key in (("annotations_holdout.json", "holdout"), ("annotations_train.json", "train")):
            try:
                shared[key] = set(load_fl3d_frame_labels(d / name))
            except (OSError, ValueError):
                pass
    recs = []
    for s in sources:
        recs += discover(s, cfg, fl3d_videos=None if shared["fl3d"] is None else set(shared["fl3d"]))
    for r in recs:        # 全域資料：內容雜湊、同一受試者跨子集的 group key、UTA 每人 normal 段（個人基準）
        p = str(r.csv.resolve())
        if p not in shared["rec_hash"]:
            h = _sha256(r.csv)
            shared["rec_hash"][p] = h
            shared["hash"].setdefault(h, []).append(p)
        if r.mp4 is not None and (r.mp4.exists() or r.mp4.is_symlink()):
            shared["mp4_users"].setdefault(str(r.mp4.resolve()), []).append(p)
        try:
            with r.csv.open() as fh:
                ncol = len(fh.readline().strip().split(","))
            shared["col_counts"].setdefault(r.source, {}).setdefault(ncol, 0)
            shared["col_counts"][r.source][ncol] += 1
        except OSError:
            pass
        if r.kind in ("dmd", "dmd_distraction"):
            shared["subject_keys"].setdefault(r.subject, set()).add(group_key(r))
        if r.kind == "uta" and r.csv.name == "0.csv":
            try:
                shared["uta_raw"][str(r.csv.parent)] = load_raw(r.csv)
            except _Skip:
                pass
    out = []
    for r in recs:
        ctx = Ctx(r, cfg, shared)
        res = _data_checks(r, ctx)
        if ctx.raw is not None:
            res.setdefault("frames", check_frames(r, ctx) if not ctx.ann_err else None)
            res["source_identity"] = check_source_identity(r, ctx) if cfg.identity else ("N/A", "--no-identity：未重算比對")
            if "frame_alignment" not in res:
                res["frame_alignment"] = check_frame_alignment(r, ctx, cfg) if r.kind == "fl3d" and not ctx.ann_err else \
                    ("N/A", "只有 FL3D 有 frame<N>.jpg 可比對") if r.kind != "fl3d" else ("FAIL", f"標註不可用：{ctx.ann_err}")
            if r.kind == "fl3d" and ctx.fl3d_arrays is not None:
                # loader 自己的對齊檢查（EAR／MAR 比值）會在訓練時跳過這支；validator 只標 WARN＋人工，不自行排除
                ctx.detail["loader_alignment"] = fl3d_alignment_check(ctx.raw, ctx.fl3d_arrays)[0]
            for name, fn in (("label_vs_measure", check_label_vs_measure), ("labels", check_labels)):
                if name not in res:
                    res[name] = fn(r, ctx)
            res["reference"] = check_reference(r, ctx)
            res["availability"] = check_availability(r, ctx)
            if ctx.ann_err and res.get("frames") is None:
                res["frames"] = ("FAIL", f"標註不可用：{ctx.ann_err}")
        res["pairing"] = check_pairing(r, ctx, shared) if ctx.raw is not None or r.kind != "uta" else ("N/A", "UTA")
        res["integrity"] = check_integrity(r, ctx, shared)
        if "visual" not in res:
            if not cfg.sheets:
                res["visual"] = ("N/A", "--no-sheets：未產生 contact sheet")
            elif r.kind == "uta" and ctx.uta_video is None:
                res["visual"] = ("N/A", "UTA 原影片不在本機，無法產生 contact sheet")
            elif ctx.fs is None and r.kind != "uta":
                res["visual"] = ("WARN", "標註不可用，無法挑事件幀")
            else:
                res["visual"] = make_contact_sheet(r, ctx, ctx.uta_video if r.kind == "uta" else r.mp4,
                                                   Path(cfg.sheets_dir) / r.source / f"{r.stem}.png")
        checks = {k: {"status": res[k][0], "reason": res[k][1]} for k in CHECKS}
        out.append({"source": r.source, "subject": r.subject, "stem": r.stem, "csv": str(r.csv.resolve()),
                    "csv_mtime": r.csv.stat().st_mtime, "csv_sha256": shared["rec_hash"][str(r.csv.resolve())], "status": worst(c["status"] for c in checks.values()) if any(
                        c["status"] != "N/A" for c in checks.values()) else "PASS", "checks": checks, "detail": ctx.detail})
    holdout = []
    for v in sorted(shared["holdout"]):
        rr = next((x for x in out if x["source"] == "nitymed_fl3d" and x["subject"] == v), None)
        if rr is None:
            holdout.append({"video": v, "has_csv": False, "status": None, "will_evaluate": False, "reason": "沒有特徵 CSV（未抽特徵或不在 FL3D 標註）"})
            continue
        why = []
        if rr["status"] == "FAIL":
            why.append("驗證 FAIL，訓練閘門會排除：" + "；".join(f"{k}: {c['reason']}" for k, c in rr["checks"].items() if c["status"] == "FAIL"))
        if rr["detail"].get("loader_alignment") == "fail":
            why.append("（註記，不影響評估）EAR／MAR 比值未過，需人工裁定；loader 已不再因此跳過")
        holdout.append({"video": v, "has_csv": True, "status": rr["status"], "will_evaluate": rr["status"] != "FAIL", "reason": "；".join(why) or "可評估"})
    manual = [{"source": r["source"], "stem": r["stem"], "csv": r["csv"],
               "why": "；".join(f"{k}: {c['reason']}" for k, c in r["checks"].items() if c["status"] == "WARN" and c["reason"].startswith("需人工裁定"))
               or "loader 的 fl3d_alignment_check 比值未過（只記錄，不再跳過）"}
              for r in out if r["detail"].get("manual_review") or r["detail"].get("loader_alignment") == "fail"]
    inputs = set()
    for r in recs:
        for q in (r.ann, r.mp4):
            if q is not None and (q.exists() or q.is_symlink()):
                inputs.update({str(q), str(q.resolve())})
    if "nitymed_fl3d" in sources:
        d = Path(cfg.fl3d_ann).parent
        inputs.update(str(d / n) for n in (Path(cfg.fl3d_ann).name, "annotations_holdout.json", "annotations_train.json") if (d / n).exists())
    # I1：訓練來源資料夾下「所有」CSV 的內容 hash（含驗證時刻意不驗的，例如不在 FL3D 標註裡的片）；閘門要求訓練當下集合與此完全相同
    snap = vg.snapshot(cfg.roots, sources)       # fix round 3（C3）：相對路徑→sha256 的完整對照表（CSV 與 sidecar）
    if "nitymed_fl3d" in sources:     # 2026-10-03（fix round 1，I2）：影像資料夾（新增／刪除 frame<N>.jpg）也算輸入
        inputs.update(str(Path(cfg.fl3d_ann).parent / r.video) for r in recs if r.kind == "fl3d")
    offs = {}
    for r in out:
        d = r["detail"].get("source_identity", {}).get("frame_offset")
        if d is not None:
            offs[d] = offs.get(d, 0) + 1
    findings = []
    if any(d != 0 for d in offs):
        findings.append("**系統性發現（frame offset）**：source_identity 重算發現 CSV 第 i 列＝影片第 i+d 幀，位移分布 "
                        f"{dict(sorted(offs.items()))}（d=5：抽取器的 CameraManager 開檔時丟掉開頭 5 幀暖機）。"
                        "loader 與 validator 已改用「標註幀號＝CSV 列號＋暖機（CameraManager.OPENCV_WARMUP_FRAMES 或 sidecar 的 warmup_frames_skipped）」對標籤；"
                        "source_identity 會檢查實測位移＝loader 假設的暖機值。")
    cnt = {k: sum(r["status"] == k for r in out) for k in ("PASS", "WARN", "FAIL")}
    win = {}
    for r in out:
        for c, n in r["detail"].get("labels", {}).get("windows", {}).items():
            for key in ("all", "trainable"):
                if key == "trainable" and r["status"] == "FAIL":
                    continue
                win.setdefault(key, {}).setdefault(r["source"], {}).setdefault(c, 0)
                win[key][r["source"]][c] += n
    return {"generated_at": datetime.now().isoformat(timespec="seconds"), "sources": sources, "recordings": out,
            "summary": {**cnt, "total": len(out), "windows": win}, "holdout": holdout, "manual_review": manual,
            "inputs": sorted(inputs), "sheets": bool(cfg.sheets), "root_csv_hashes": snap["csv"], "root_sidecar_hashes": snap["sidecar"],
            "identity": bool(cfg.identity), "findings": findings}


# ---------------------------------------------------------------- 輸出
def render_markdown(doc: dict) -> str:
    L = ["# 訓練前資料驗證報告（路八）", "", f"- 產生時間：{doc['generated_at']}　來源：{', '.join(doc['sources'])}",
         f"- 錄影總數 {doc['summary']['total']}：PASS {doc['summary']['PASS']}、WARN {doc['summary']['WARN']}、FAIL {doc['summary']['FAIL']}"
         "（一筆錄影的狀態＝十項中最差的；N/A 不計）。FAIL 的錄影，`train_stats_lr` 會自動排除。",
         "- 十項：pairing 配對（含標註 uri 與原始資料夾一對一）／frames 幀數／frame_alignment FL3D 影像對齊（frame<N>.jpg vs 影片第 N±30 幀，0 位移相似度 >=0.95 且最佳位移在 ±1 內）／source_identity（用同一條 MediaPipe 路徑重算 EAR／MAR 與 CSV 比對，容差 1e-3）／"
         "label_vs_measure 標籤與量測／availability 可用率（**這兩項最差只到 WARN，一律需人工裁定，不自動排除**）／reference 基準／labels 視窗標籤／integrity 完整性／visual 目視 contact sheet。",
         "- 排除只來自：結構性 FAIL（pairing、frames、frame_alignment、source_identity、integrity、reference 算不出來、labels 無視窗）與人工裁定檔 `ml/reports/validation_review.json` 的 exclude；其餘一律 WARN 並列出。", "",
         "## 總表（每筆錄影一列；P＝PASS、W＝WARN、F＝FAIL、-＝N/A）", "",
         "| 來源 | 受試者／片 | 錄影 | " + " | ".join(CHECKS) + " | 總評 |", "|---|---|---|" + "---|" * len(CHECKS) + "---|"]
    ab = {"PASS": "P", "WARN": "W", "FAIL": "F", "N/A": "-"}
    for r in doc["recordings"]:
        L.append(f"| {r['source']} | {r['subject']} | {r['stem']} | " + " | ".join(ab[r["checks"][k]["status"]] for k in CHECKS) + f" | {r['status']} |")
    if doc.get("findings"):
        L += ["", "## 系統性發現", ""] + [f"- {f}" for f in doc["findings"]]
    for level, title in (("FAIL", "FAIL 清單"), ("WARN", "WARN 清單")):
        items = [(r, k, c) for r in doc["recordings"] for k, c in r["checks"].items() if c["status"] == level]
        L += ["", f"## {title}（{len(items)} 項）", ""]
        L += [f"- [{r['source']}] **{r['stem']}** · {k}：{c['reason']}" for r, k, c in items] or ["無"]
    L += ["", f"## 需人工裁定（{len(doc.get('manual_review', []))} 筆）", "",
          "label_vs_measure 或 availability 落在 FAIL 區間（或 loader 的 EAR／MAR 比值未過，現在只記錄）；這些**不由驗證自動排除**，請看 contact sheet／影像對齊結果後，把決定寫進 `ml/reports/validation_review.json`。", ""]
    L += [f"- [{m['source']}] **{m['stem']}**：{m['why']}" for m in doc.get("manual_review", [])] or ["無"]
    L += ["", "## FL3D 官方 holdout 名單（驗證當下是否可評估）", "", "| video | 有特徵 CSV | 驗證總評 | 會被評估 | 說明 |", "|---|---|---|---|---|"]
    L += [f"| {h['video']} | {'是' if h['has_csv'] else '否'} | {h['status'] or '-'} | {'是' if h['will_evaluate'] else '否'} | {h['reason']} |" for h in doc.get("holdout", [])] \
        or ["| （本次沒有驗證 nitymed_fl3d） | | | | |"]
    L += ["", "## 數字定義", "",
          "- 「視窗」＝重取樣成 30 fps、跳過每支前 65 幀、90 幀視窗／stride 8、通過可信濾除（window_is_trustworthy）且被標籤規則保留的視窗；被標籤規則丟掉的不計（另列於各檢查理由）。",
          "- 標籤規則與訓練同一套（multi_dataset：DMD 先哈欠幀>=15 再閉眼最長連續>=15；distraction 看 not_looking_road>=15；FL3D window_label_fl3d；UTA 整段標籤）。",
          "- 基準（reference）＝整片可信幀的 EAR 第 80／MAR 第 20 百分位（whole）；CSV 開頭校正值（first2s）只用來對照，上車端實際用 first2s。",
          "- 比值門檻：EAR 閉眼/睜眼 <=0.5 PASS、<=0.7 WARN；MAR 哈欠/清醒 >=2 PASS、>=1.5 WARN。幀數容許差 <=10。可用率 >=0.6 PASS、0.4–0.6 WARN、<0.4 FAIL；fps 28–31；長度 >=10 秒。",
          "- 影像對齊：每支 FL3D 抽 5 張 frame<N>.jpg（臉部裁切），對影片第 N-3..N+3 幀做 matchTemplate，各位移相似度跨張平均，最佳位移必須是 0。",
          f"- 本次 contact sheet：{'有產生' if doc.get('sheets') else '未產生（--no-sheets）'}；每張 sheet 頂端印影片實體檔名、標註檔名與 uri、各總幀數（沒有的欄位印 N/A）。"]
    L += ["", "## 統計：視窗數（各來源、各類別）", "", "all＝所有錄影；trainable＝排除 FAIL 之後（訓練實際會用的）。", "",
          "| 範圍 | 來源 | " + " | ".join(CLASSES) + " | 合計 |", "|---|---|" + "---|" * len(CLASSES) + "---|"]
    for key in ("all", "trainable"):
        for s, cs in sorted(doc["summary"]["windows"].get(key, {}).items()):
            L.append(f"| {key} | {s} | " + " | ".join(str(cs.get(c, 0)) for c in CLASSES) + f" | {sum(cs.values())} |")
    sheets = [r["checks"]["visual"]["reason"].split("（")[0] for r in doc["recordings"] if r["checks"]["visual"]["status"] == "PASS"]
    L += ["", f"## 目視 contact sheet（{len(sheets)} 張，需人工檢查）", ""] + [f"- `{p}`" for p in sheets[:400]]
    return "\n".join(L) + "\n"


def run(sources, cfg: Config, out_md) -> dict:
    # 2026-10-03新增（路八 監督者）：特徵還在抽（CSV 沒寫完、sidecar 還沒落地）時驗證沒有意義，直接拒絕
    if vg.extraction_running([cfg.roots[s] for s in sources if s in cfg.roots]):
        raise SystemExit("拒絕驗證：偵測到 ml.extract_features 還在跑（特徵 CSV 仍在寫入）。等它結束再驗證。")
    doc = validate(sources, cfg)
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(doc))
    out_md.with_suffix(".json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="訓練前資料驗證：每筆錄影十項檢查（PASS／WARN／FAIL）")
    ap.add_argument("--sources", default=DEFAULT_SOURCES, help="逗號分隔：dmd,dmd_distraction,nitymed_fl3d,uta")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Markdown 報告路徑；同名 .json 一併輸出")
    ap.add_argument("--no-sheets", action="store_true", help="不產生 contact sheet（快跑）")
    ap.add_argument("--no-identity", action="store_true", help="略過 source_identity（MediaPipe 重算比對，較慢）")
    ap.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS))
    a = ap.parse_args(argv)
    cfg = Config(sheets=not a.no_sheets, sheets_dir=Path(a.sheets_dir), identity=not a.no_identity)
    doc = run([s.strip() for s in a.sources.split(",") if s.strip()], cfg, a.out)
    s = doc["summary"]
    print(f"錄影 {s['total']}：PASS {s['PASS']}、WARN {s['WARN']}、FAIL {s['FAIL']} -> {a.out}")


if __name__ == "__main__":
    main()
