"""多資料集視窗化（2026-10-02新增（路三））：UTA／NITYMED／YawDD／DMD 共用同一條管線。

比喻：四個資料集像四家供應商，包裝不同（整段一個標籤 / 短片一個標籤 / 逐幀標註），
但進倉庫前都要過同一個「驗收口」：除以該人的清醒基準 -> 30 fps -> 90 幀視窗 -> 濾掉不可信 -> 算 10 個統計量。
每個來源只負責回答兩件事：「基準用誰的」「每個視窗是什麼標籤」。

容錯（特徵抽取還在背景跑）：資料夾不存在就跳過並記錄；CSV 沒有 .json sidecar（還在寫入）就跳過；
任何讀檔／格式錯誤都記到 meta["skipped"]，不讓訓練中斷。訓練可以隨時重跑，資料越多用得越多。
"""

import json
from pathlib import Path

import numpy as np

from ml.dmd_annotations import NOT_LOOKING_TYPE, dmd_awake_frames, face_total_frames, load_frame_labels, window_label
from ml.fl3d_annotations import fl3d_awake_frames, frame_label_arrays, load_fl3d_frame_labels, window_label_fl3d
from src.utils.camera import CameraManager
from ml.train_stats_lr import SKIP_FRAMES, awake2s_reference, normal_reference, resampled_matrix, whole_clip_reference
from ml.windowing import make_windows, window_is_trustworthy
from src.detectors.fatigue_features import CSV_COLUMNS, FEATURE_COLUMNS, LEGACY_CSV_WIDTHS, STRIDE_FRAMES, WINDOW_FRAMES
from src.detectors.window_stats import FEATURE_NAMES, window_features

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_ROOTS = {"uta": DATA_DIR / "features_full", "nitymed": DATA_DIR / "features_nitymed",
                 "yawdd": DATA_DIR / "features_yawdd", "dmd": DATA_DIR / "features_dmd",
                 "dmd_distraction": DATA_DIR / "features_dmd_distraction",   # 2026-10-02新增（路四）
                 "nitymed_fl3d": DATA_DIR / "features_nitymed"}   # 2026-10-02新增（路五）：與 nitymed 同一批 CSV，只是標籤改用 FL3D 逐幀
# 2026-10-02新增（路五）：預設用 FL3D 逐幀標籤的 nitymed_fl3d，不再預設整片標籤 nitymed（有逐幀標籤就不用整片標籤，後者雜訊大）；yawdd 也維持不預設
DEFAULT_SOURCES = ("uta", "nitymed_fl3d", "dmd", "dmd_distraction")
DEFAULT_FL3D_ANNOTATIONS = Path.home() / "Downloads" / "FL3D" / "classification_frames" / "annotations_all.json"
FL3D_MAX_FRAME_OVERRUN = 10    # 2026-10-02修正（路五 fix1）：只有標註最大幀號 > CSV 列數 + 10（標籤跑到影片外）才跳過；標籤提早結束＝尾段沒標，沒問題
ALIGN_MIN_FRAMES = 30          # 對齊檢查至少要這麼多個有標籤的 microsleep（或 yawning）幀才評估
ALIGN_EAR_RATIO_MAX = 0.6      # microsleep 幀 EAR 中位數 / alert 幀 EAR 中位數 必須 <= 0.6（閉眼 EAR 該明顯變小）
ALIGN_MAR_RATIO_MIN = 2.0      # yawning 幀 MAR 中位數 / max(alert 幀 MAR 中位數, 0.02) 必須 >= 2.0（張嘴 MAR 該明顯變大）
DEFAULT_DMD_ANNOTATIONS = Path.home() / "Downloads" / "staged" / "dmd"
DEFAULT_DMD_DISTRACTION_ANNOTATIONS = Path.home() / "Downloads" / "staged" / "dmd_distraction"
ACTION_PREFIX = "driver_actions/"
UTA_LABELS = {"0": "normal", "10": "drowsiness"}      # UTA 檔名 -> 類別
# 2026-10-02新增（路三 fix1，裁定 C）：NITYMED 整片標 yawning，但一支片裡真正張大嘴的只是一小段；
# 視窗內 mar_norm >= 2.5 的幀數 >= 15 才保留 yawning，其餘視窗丟掉（不改標 normal：不知道它們真實是什麼）
NITYMED_MAR_OPEN, NITYMED_MIN_OPEN_FRAMES = 2.5, 15
_COL = {n: i for i, n in enumerate(FEATURE_COLUMNS)}


def validate_sources(sources) -> None:
    """2026-10-02新增（路五）：nitymed（整片標籤）與 nitymed_fl3d（逐幀標籤）是同一批影片的兩種標籤，
    同時啟用會讓同一支片的視窗重複進訓練，且標籤互相矛盾，所以互斥。"""
    if "nitymed" in sources and "nitymed_fl3d" in sources:
        raise ValueError("來源 nitymed（整片標籤）與 nitymed_fl3d（FL3D 逐幀標籤）互斥：兩者是同一批影片，請擇一")


def dmd_group_key(subject: str) -> str:
    """2026-10-03新增（路八）：DMD 分組鍵。兩個子集（drowsiness／distraction）共用，同一人不可分進訓練折與測試折；
    抽成函式讓 validate_dataset 的 integrity 檢查用「同一份」規則核對，不會兩邊各寫一遍而漂移。"""
    return f"dmd-subject:{subject}"


class _Skip(Exception):
    """某支片／某個人不能用；訊息會寫進 meta["skipped"]。"""


def load_raw(csv_path: Path) -> dict:
    """讀一支特徵 CSV 成 {欄位: 陣列}。要求 .json sidecar 已存在（抽特徵工具最後才寫它＝這支片寫完了）。
    2026-10-02（路三 fix1）：含 NaN／inf 的列只丟那一列（人臉消失的列可能是 NaN），不整檔拒收；
    raw["_nan_dropped"]＝丟了幾列、raw["_row_idx"]＝留下的列在原檔的列號、raw["_n_rows"]＝原檔列數
    （DMD 標註是用「原始幀號＝列號」，丟列後必須靠 _row_idx 對回去，否則之後的標籤整體錯位）。"""
    csv_path = Path(csv_path)
    if not csv_path.with_suffix(".json").exists():
        raise _Skip("no sidecar json (still being written?)")
    try:
        arr = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    except (ValueError, OSError) as e:
        raise _Skip(f"unreadable csv: {e}")
    # 2026-10-03新增（路六A）：舊 CSV 只有 16 欄（沒有 blink_left／blink_right），新 CSV 有 18 欄；兩種都收，缺的 blink 補 NaN
    # 2026-10-05新增（視線規則）：再加 gaze 五欄（共 23 欄）；16／18 欄舊檔一樣收，缺的欄補 NaN（gaze_available 補 0＝不可用）
    n_old = LEGACY_CSV_WIDTHS[0]
    if arr.ndim != 2 or arr.shape[1] not in LEGACY_CSV_WIDTHS:
        raise _Skip(f"bad csv shape {getattr(arr, 'shape', None)}")
    if arr.shape[1] < len(CSV_COLUMNS):
        pad = np.full((len(arr), len(CSV_COLUMNS) - arr.shape[1]), np.nan)
        arr = np.column_stack([arr, pad])
        arr[:, CSV_COLUMNS.index("gaze_available")] = np.where(
            np.isnan(arr[:, CSV_COLUMNS.index("gaze_available")]), 0.0, arr[:, CSV_COLUMNS.index("gaze_available")])
    # 為什麼只檢查前 16 欄的有限性：blink／gaze 在沒臉／沒輸出時合法地是 NaN，不能因此丟整列（會讓 DMD 標註錯位）
    ok = np.isfinite(arr[:, :n_old]).all(axis=1)
    if ok.sum() < 2:
        raise _Skip("fewer than 2 finite rows")
    raw = {c: arr[ok, i] for i, c in enumerate(CSV_COLUMNS)}
    raw["_nan_dropped"], raw["_row_idx"], raw["_n_rows"] = int((~ok).sum()), np.flatnonzero(ok), len(arr)
    # 2026-10-03新增（路八 fix round 2）：抽特徵時 CameraManager 開檔丟掉開頭 WARMUP 幀，所以 CSV 第 i 列＝影片原始第 i+WARMUP 幀。
    # 標註（DMD／FL3D）用的是影片原始幀號，必須用 _frame_idx／_n_frames 對標籤；新版 sidecar 記 warmup_frames_skipped，沒有就用常數。
    try:
        side = json.loads(csv_path.with_suffix(".json").read_text())
    except (OSError, ValueError):
        side = {}
    wu = side.get("warmup_frames_skipped", CameraManager.OPENCV_WARMUP_FRAMES)
    raw["_warmup"], raw["_frame_idx"], raw["_n_frames"] = int(wu), raw["_row_idx"] + int(wu), len(arr) + int(wu)
    return raw


REFERENCE_MODES = ("awake2s", "whole", "first2s")   # 2026-10-03（路九）：awake2s 為預設與主評估，whole／first2s 保留為對照
AWAKE_MISSING = "無清醒校正段"                          # 排除原因的固定關鍵字（報告與 meta["awake_excluded"] 靠它辨識）


def _reference(raw: dict, who: str, mode: str = "awake2s", awake_frames=None, acc=None, csv=None) -> tuple[float, float]:
    """基準（個人清醒值）。三種模式（2026-10-03，路九重排）：
    "awake2s"（預設、主評估）＝模仿上車「校正時駕駛清醒」：awake_frames（原始幀軸的清醒布林，由標註算出）裡「往後找」第一段連續 >= 2 秒清醒、且該 2 秒內眼／嘴可信幀各 >= 15 的區間（fix round 1），
      取其前 2 秒可信幀的 80／20 百分位；整支都找不到＝丟 _Skip（理由含「無清醒校正段」），該片不進訓練與評估，並列在報告。上車可得。
    "whole"＝整支影片可信幀的百分位基準（路六B）：用到整片（含事件段）資訊，上車不可得，只當「資料清理後的上限」對照。
    "first2s"＝舊行為，取 CSV 開頭 2 秒校正值（短片若從事件中間開始，基準會被污染）。
    acc／csv 給了就把這支片用的基準與校正區間寫進 acc.meta["calibration"]（報告與測試用）。"""
    seg, used_mode = None, mode
    try:
        if mode == "awake2s":
            try:
                if awake_frames is None:
                    raise _Skip(f"{AWAKE_MISSING}（此來源沒有清醒標註可用）")
                # 標註幀軸 -> CSV 列：與逐幀標籤同一套對應（_frame_idx＝列號＋暖機），不另寫一套
                rows = np.asarray(awake_frames, bool)[raw["_frame_idx"]]
                try:
                    o, c, seg = awake2s_reference(raw, rows, person=who)
                except ValueError as e:
                    raise _Skip(str(e))
                ref = (o, c)
            except _Skip:
                if acc is None or not acc.fallback_first2s:
                    raise
                # 2026-10-03（路九 fix round 1）：敏感度分析用——找不到清醒段的片退回 first2s 基準（只用於評估，主訓練不開）
                ref = normal_reference(raw, person=who)
                used_mode = "first2s(後備)"
                acc.meta["awake_fallback"].append(str(csv))
        elif mode == "whole":
            ref = whole_clip_reference(raw, person=who)
        else:
            ref = normal_reference(raw, person=who)
    except ValueError as e:
        raise _Skip("calibration missing (still default 0.30/0.24)" if mode != "whole" else f"whole-clip reference unavailable: {e}")
    if acc is not None and csv is not None:
        acc.meta["calibration"][str(csv)] = {"mode": used_mode, "reference": [float(ref[0]), float(ref[1])],
                                              "t_start": seg[0] if seg else None, "t_end": seg[1] if seg else None}
    return ref


def _windows(raw: dict, ref: tuple[float, float], label_fn, starts=None):
    """一支片 -> (特徵 (N,10)、標籤 list、丟棄視窗數)。label_fn(s, e, w) -> 類別或 None（None＝丟掉）。
    視窗索引以「重取樣後、跳前 65 幀」的座標算：第 k 個視窗 = 重取樣幀 [65+8k, 65+8k+90)；w 是該視窗 (90, 9)。"""
    X, grid = resampled_matrix(raw, *ref)
    X = X[SKIP_FRAMES:]
    feats, labs, dropped = [], [], 0
    for k, w in enumerate(make_windows(X)):
        if not window_is_trustworthy(w):
            continue
        s = SKIP_FRAMES + k * STRIDE_FRAMES
        lab = label_fn(s, s + WINDOW_FRAMES, w)
        if lab is None:
            dropped += 1
            continue
        feats.append(window_features(w))
        labs.append(lab)
        if starts is not None:
            starts.append(s)     # 2026-10-03新增（路九）：視窗起點（重取樣座標），guard-band 與事件級評估要用
    return (np.array(feats) if feats else np.zeros((0, len(FEATURE_NAMES)))), labs, dropped


class _Acc:
    """收集視窗與 meta。group = '資料集:person'，避免不同資料集的編號撞名。"""

    def __init__(self, reference_mode: str = "whole", exclude_files=None, fallback_first2s: bool = False):
        # 2026-10-03新增（路八）：{CSV 絕對路徑: 原因}。驗證判 FAIL 的檔案在 add() 時一律不納入（像進料檢驗不合格的批次不上產線）
        self.exclude = {str(Path(k).resolve()): v for k, v in (exclude_files or {}).items()}
        self.X, self.y, self.g = [], [], []
        self.reference_mode = reference_mode   # 2026-10-03（路六B）：各 loader 算基準時用哪種模式
        self.fallback_first2s = fallback_first2s   # 2026-10-03（路九 fix round 1）：awake2s 找不到清醒段時是否退回 first2s（敏感度分析專用）
        self.meta = {"dataset": [], "person": [], "file": [], "used": [], "skipped": [], "missing_sources": [],
                     "reference_mode": reference_mode,
                     "dropped_windows": {}, "nan_rows_dropped": 0,
                     "distraction_action_frames": {},   # 2026-10-02（路四）：{driver_action: {視窗標籤: 幀數}}，報告檢討用
                     "alignment_unverified": [], "alignment_failed": [],
                     # 2026-10-03新增（路九）：calibration＝{CSV: 這支用的基準與校正區間}；awake_excluded＝awake2s 找不到清醒校正段而排除的檔；
                     # window_start＝每個視窗的起點（重取樣座標）；grid_masks＝{CSV: 閉眼／哈欠／可算清醒的逐幀布林}（事件級評估用）
                     "calibration": {}, "awake_excluded": [], "awake_fallback": [], "window_start": [], "grid_masks": {}}   # 2026-10-02（路五）：對齊檢查無法驗證（保留）／失敗（跳過，(影片, 原因)）

    def add(self, dataset, person, csv_path, feats, labs, raw=None, dropped=0, group=None, starts=None, masks=None):
        why = self.exclude.get(str(Path(csv_path).resolve()))
        if why is not None:
            self.skip(csv_path, f"排除（路八）：{why}")
            return
        nan = int(raw["_nan_dropped"]) if raw else 0
        self.meta["nan_rows_dropped"] += nan
        if dropped:
            self.meta["dropped_windows"][dataset] = self.meta["dropped_windows"].get(dataset, 0) + dropped
        if len(labs) == 0:
            self.skip(csv_path, "no usable windows" + (f"（{dropped} 個視窗因標籤規則被丟）" if dropped else "（可信視窗為 0）"))
            return
        self.X.append(feats)
        self.y += labs
        self.g += [group or f"{dataset}:{person}"] * len(labs)
        self.meta["dataset"] += [dataset] * len(labs)
        self.meta["window_start"] += list(starts) if starts is not None else [-1] * len(labs)   # -1＝來源沒記起點
        if masks is not None:
            self.meta["grid_masks"][str(csv_path)] = masks
        self.meta["person"] += [person] * len(labs)
        self.meta["file"] += [str(csv_path)] * len(labs)
        self.meta["used"].append({"dataset": dataset, "person": person, "file": str(csv_path), "windows": len(labs), "dropped": dropped, "nan_rows_dropped": nan,
                                  "labels": {c: labs.count(c) for c in sorted(set(labs))}})

    def skip(self, what, reason):
        self.meta["skipped"].append({"what": str(what), "reason": reason})
        if AWAKE_MISSING in reason:
            self.meta["awake_excluded"].append(str(what))   # 2026-10-03（路九）：awake2s 找不到清醒校正段 -> 列入排除清單


def _load_uta(root: Path, acc: _Acc, classes):
    for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
        raws = {}
        for k in UTA_LABELS:
            if not (pdir / f"{k}.csv").exists():
                continue
            try:                                   # 2026-10-02（路三 fix1）：逐檔 try，壞一段只跳那一段並列出原因
                raws[k] = load_raw(pdir / f"{k}.csv")
            except _Skip as e:
                acc.skip(pdir / f"{k}.csv", str(e))
        if "0" not in raws:
            acc.skip(pdir, "no usable normal (0) segment -> no personal reference")
            continue
        try:
            # awake2s：UTA 的 0.csv 是整段「清醒」錄影，第一段連續 2 秒清醒＝CSV 開頭（沒有逐幀標註可用）
            ref = _reference(raws["0"], pdir.name, acc.reference_mode, awake_frames=np.ones(raws["0"]["_n_frames"], bool), acc=acc, csv=pdir / "0.csv")
        except _Skip as e:
            acc.skip(pdir / "0.csv", str(e))
            continue
        for k, raw in raws.items():
            lab = UTA_LABELS[k]
            if lab in classes:
                st = []
                f, labs, dr = _windows(raw, ref, lambda s, e, w, lab=lab: lab, st)
                acc.add("uta", pdir.name, pdir / f"{k}.csv", f, labs, raw, dr, starts=st)


def _load_clips(root: Path, acc: _Acc, classes, dataset: str, normal_ref_per_person: bool):
    """NITYMED／YawDD：檔名前綴＝整片標籤。NITYMED 每片自己的基準；YawDD 優先用同一人第一支有校正的 normal 片。"""
    for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
        clips = sorted(pdir.glob("*.csv"))
        loaded = {}
        for c in clips:
            lab = c.stem.split("_", 1)[0]
            if lab not in classes:
                acc.skip(c, f"label {lab!r} not in classes")
                continue
            try:
                loaded[c] = (lab, load_raw(c))
            except _Skip as e:
                acc.skip(c, str(e))
        person_ref = None
        if normal_ref_per_person:
            for c, (lab, raw) in loaded.items():
                if lab == "normal":
                    try:
                        person_ref = _reference(raw, f"{pdir.name}/{c.stem}", acc.reference_mode, acc=acc, csv=c,
                                                awake_frames=np.ones(raw["_n_frames"], bool))   # normal 片整段清醒：開頭 2 秒
                        break
                    except _Skip:
                        continue
        for c, (lab, raw) in loaded.items():
            try:
                # awake2s：只有 normal 整片標籤的片知道「開頭是清醒」；其他整片標籤（yawning／drowsiness）沒有逐幀資訊 -> 無清醒校正段
                ref = person_ref or _reference(raw, f"{pdir.name}/{c.stem}", acc.reference_mode, acc=acc, csv=c,
                                               awake_frames=np.ones(raw["_n_frames"], bool) if lab == "normal" else None)
            except _Skip as e:
                acc.skip(c, str(e))
                continue
            if dataset == "nitymed" and lab == "yawning":
                def label_fn(s, e, w, lab=lab):
                    # 旗標為 0 的幀 mar_norm 是垃圾值，不算張嘴（與 window_features 一致）
                    open_n = int(((w[:, _COL["mar_norm"]] >= NITYMED_MAR_OPEN) & (w[:, _COL["mouth_available"]] == 1)).sum())
                    return lab if open_n >= NITYMED_MIN_OPEN_FRAMES else None
            else:
                def label_fn(s, e, w, lab=lab):
                    return lab
            st = []
            f, labs, dr = _windows(raw, ref, label_fn, st)
            acc.add(dataset, pdir.name, c, f, labs, raw, dr, starts=st)


def _count_action_frames(on_grid: dict, s: int, lab: str, stats: dict) -> None:
    """2026-10-02（路四 fix1）：把一個視窗的標籤記到每個 driver_action 名下（供報告檢討標籤規則）。
    只計視窗前 STRIDE 幀 [s, s+8)，視窗重疊時每幀只算一次。呼叫端只對「通過可信濾除、跳過前 65 幀」的視窗呼叫，
    所以統計不是整段影片的幀數（報告表頭有註明）。"""
    for k, v in on_grid.items():
        if k.startswith(ACTION_PREFIX):
            n = int(np.sum(v[s:s + STRIDE_FRAMES] > 0))
            if n:
                d = stats.setdefault(k, {})
                d[lab] = d.get(lab, 0) + n


def _load_dmd(root: Path, ann_dir: Path, acc: _Acc, classes, dataset: str = "dmd", mode: str = "drowsiness"):
    """2026-10-02（路四）：dataset／mode 參數化，dmd_distraction 共用同一段程式。group＝受試者（資料夾名），
    同一人的 s1/s2/s3 同組；基準＝各 session 自己 CSV 的校正值。
    2026-10-02（路四 fix1）：group 兩個子集共用 "dmd-subject:<受試者>"（同一人的 drowsiness 與 distraction session
    不可分進訓練折與測試折）；dataset 名稱仍分開，供分資料集報告與樣本權重。"""
    for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
        for c in sorted(pdir.glob("*.csv")):
            stem = c.stem[len("normal_"):] if c.stem.startswith("normal_") else c.stem   # normal_ 只是抽特徵工具的佔位前綴，不是標籤
            ann = Path(ann_dir) / pdir.name / f"{stem}.json"
            try:
                raw = load_raw(c)
                if not ann.exists():
                    raise _Skip(f"no annotation json at {ann}")
                # 2026-10-03新增（路六B）：標註檔宣告的臉部影片總幀數必須與 CSV 原始列數（＝released 影片幀數）一致，
                # 否則逐幀標籤對不上畫面（gB-10／gZ-33／gF-23 差 4–12%，控制者抽幀目視確認「標註閉眼」幀多為睜眼）。
                # 門檻 max(10, 2%)：正常受試者兩者只差 ≤5 幀。標註缺 total_frames 時無從判斷，維持載入。
                total = face_total_frames(ann)
                n_rows = int(raw["_n_frames"])      # 影片原始幀數（CSV 列數＋暖機丟掉的幀）
                if total is not None and abs(total - n_rows) > max(10, 0.02 * n_rows):
                    raise _Skip(f"annotation/video frame count mismatch (json {total} vs csv {n_rows})")
                # CSV 第 i 列＝影片第 i 幀（t≈(i+1)/source_fps）；標註用的是原始幀號，所以先把標籤陣列攤成原始幀軸，
                # 再用「重取樣時間軸」對回去（影片不是 30 fps 時索引會錯位，必須走時間）
                labels = load_frame_labels(ann, raw["_n_frames"])
                if mode == "distraction" and NOT_LOOKING_TYPE not in labels:
                    # 標註檔錯放／格式不同時，不能靜默把整段標成 normal
                    raise _Skip(f"no {NOT_LOOKING_TYPE} annotation in {ann}")
                # 2026-10-03新增（路九）：基準放在標籤之後算——awake2s 需要標註（清醒幀）；用的是同一份 labels（同一套列號＋暖機對應）
                ref = _reference(raw, f"{pdir.name}/{stem}", acc.reference_mode, acc=acc, csv=c,
                                 awake_frames=dmd_awake_frames(labels, raw["_n_frames"], mode))
            except _Skip as e:
                acc.skip(c, str(e))
                continue
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                acc.skip(c, f"annotation unreadable: {type(e).__name__}: {e}")
                continue
            _, grid = resampled_matrix(raw, *ref)
            # 用「留下的列在原檔的列號」內插：丟過 NaN 列時，第 i 列不再是第 i 幀
            src_idx = np.clip(np.rint(np.interp(grid, raw["t"], raw["_frame_idx"])).astype(int), 0, raw["_n_frames"] - 1)
            on_grid = {k: v[src_idx] for k, v in labels.items()}

            def label_fn(s, e, w, on_grid=on_grid):
                lab = window_label(on_grid, s, e, mode=mode)
                if mode == "distraction":
                    _count_action_frames(on_grid, s, lab, acc.meta["distraction_action_frames"])
                return lab if lab in classes else None

            st = []
            f, labs, dr = _windows(raw, ref, label_fn, st)
            n_g = len(grid)
            close = on_grid.get("eyes_state/close")
            yawn = np.zeros(n_g, bool)
            for k_, v_ in on_grid.items():
                if k_.startswith("yawning/"):
                    yawn |= v_ > 0
            masks = {"close": (close > 0) if close is not None else np.zeros(n_g, bool), "yawn": yawn, "alert_ok": np.ones(n_g, bool)}
            acc.add(dataset, pdir.name, c, f, labs, raw, dr, group=dmd_group_key(pdir.name), starts=st, masks=masks)


def fl3d_alignment_check(raw: dict, arrays: dict):
    """2026-10-02新增（路五 fix1）：用 CSV 原始欄位驗證 FL3D 標籤與影片幀真的對得上（資料驅動，不靠幀數推測）。
    比喻：核對「標示閉眼的那幾幀，眼睛真的閉了嗎」；若標籤整體錯位，閉眼幀的 EAR 會跟睜眼幀差不多。
    回 (狀態, 比值)：狀態 "ok"／"fail"／"unverified"（兩個條件都湊不到 30 幀，無法評估，保留該片並註記）。
    1) microsleep 且 eye_available==1 的幀 >= 30：median(左右眼平均 EAR | microsleep) / median(左右眼平均 EAR | alert) <= 0.6；
    2) 否則 yawning 幀 >= 30：median(mar | yawning) / max(median(mar | alert), 0.02) >= 2.0。"""
    idx = raw["_frame_idx"]                                 # 留下的列對應的影片原始幀號（列號＋暖機；丟過 NaN 列時才能對回標籤）
    pick = lambda k: arrays[k][idx] > 0
    alert, micro, yawn = pick("alert"), pick("microsleep"), pick("yawning")
    ear = (raw["left_ear"] + raw["right_ear"]) / 2
    eye_ok = raw["eye_available"] == 1
    micro_eye = micro & eye_ok
    if micro_eye.sum() >= ALIGN_MIN_FRAMES and (alert & eye_ok).any():
        r = float(np.median(ear[micro_eye]) / np.median(ear[alert & eye_ok]))
        return ("ok" if r <= ALIGN_EAR_RATIO_MAX else "fail"), r
    if yawn.sum() >= ALIGN_MIN_FRAMES and alert.any():
        r = float(np.median(raw["mar"][yawn]) / max(float(np.median(raw["mar"][alert])), 0.02))
        return ("ok" if r >= ALIGN_MAR_RATIO_MIN else "fail"), r
    return "unverified", None


def _load_nitymed_fl3d(root: Path, ann_path: Path, acc: _Acc, classes, dataset: str = "nitymed_fl3d"):
    """2026-10-02新增（路五）：NITYMED 的 CSV 配 FL3D 逐幀標籤。FL3D 幀號＝影片原始幀號＝CSV 列號，
    標籤陣列攤到原始幀軸後，用重取樣時間軸對回視窗（與 DMD 同一招，丟過 NaN 列也不錯位）。
    基準＝該片自己的校正值；group＝nitymed_fl3d:<video>（駕駛身分未公開，同一人可能跨影片，分組 CV 偏樂觀）。
    被視窗規則丟掉的視窗（標籤太少或混雜）計入 meta["dropped_windows"]["nitymed_fl3d"]。"""
    try:
        videos = load_fl3d_frame_labels(ann_path)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        acc.skip(ann_path, f"FL3D annotations unreadable: {type(e).__name__}: {e}")
        return
    for video in sorted(videos):
        states = videos[video]
        csvs = sorted((Path(root) / f"n_{video}").glob("*.csv"))
        if not csvs:
            acc.skip(Path(root) / f"n_{video}", "no feature csv for this FL3D video")
            continue
        c = csvs[0]
        try:
            raw = load_raw(c)
        except _Skip as e:
            acc.skip(c, str(e))
            continue
        max_n = max(states)
        if max_n > raw["_n_frames"] + FL3D_MAX_FRAME_OVERRUN:
            print(f"警告：{video} FL3D 最大幀號 {max_n} 超過影片幀數 {raw['_n_frames']} + {FL3D_MAX_FRAME_OVERRUN}，跳過")
            acc.skip(c, f"frame count mismatch: FL3D max frame {max_n} beyond {raw['_n_frames']} video frames")
            continue
        arrays = frame_label_arrays(states, raw["_n_frames"])
        try:
            # 2026-10-03（路九）：基準放在逐幀標籤之後——awake2s 用 alert 標註（眨眼縫隙補齊）找清醒校正段，與標籤同一套幀軸
            ref = _reference(raw, video, acc.reference_mode, awake_frames=fl3d_awake_frames(arrays), acc=acc, csv=c)
        except _Skip as e:
            acc.skip(c, str(e))
            continue
        status, ratio = fl3d_alignment_check(raw, arrays)
        if status == "fail":
            # 2026-10-03修正（路八 fix round 1，C2）：EAR／MAR 比值是「量測 vs 標籤」，量測盲點（低頭、側臉）會讓它誤判，
            # 自動跳過等於事後挑資料（含官方 holdout P1043106）。改為只記錄（診斷用），不再 continue；
            # 真正的對齊把關是 validator 的影像對齊（frame<N>.jpg），排除只來自驗證的結構性 FAIL 與人工裁定檔。
            print(f"註記：{video} EAR／MAR 對齊檢查未過（ratio={ratio:.3f}），仍納入（需人工裁定，見 validation_review.json）")
            acc.meta["alignment_failed"].append((video, f"ratio={ratio:.3f}"))
        if status == "unverified":
            acc.meta["alignment_unverified"].append(video)   # 標籤太少無法驗證：保留該片，報告註記
        _, grid = resampled_matrix(raw, *ref)
        src_idx = np.clip(np.rint(np.interp(grid, raw["t"], raw["_frame_idx"])).astype(int), 0, raw["_n_frames"] - 1)
        on_grid = {k: v[src_idx] for k, v in arrays.items()}

        def label_fn(s, e, w, on_grid=on_grid):
            lab = window_label_fl3d(on_grid, s, e)
            return lab if lab in classes else None

        st = []
        f, labs, dr = _windows(raw, ref, label_fn, st)
        masks = {"close": on_grid["microsleep"] > 0, "yawn": on_grid["yawning"] > 0, "alert_ok": on_grid["alert"] > 0}
        acc.add(dataset, video, c, f, labs, raw, dr, starts=st, masks=masks)


def build_windows(sources, classes=("normal", "drowsiness", "yawning", "inattention"), roots=None, annotations_dir=None,
                  distraction_annotations_dir=None, fl3d_annotations=None, reference: str = "awake2s", exclude_files=None, awake_fallback_first2s: bool = False):
    """sources 例如 ["uta","nitymed","yawdd","dmd"]。回 X (N,10)、y（類別名字串陣列）、groups（'資料集:person'）、meta。
    meta：dataset／person／file（逐視窗）、used（每支片用了幾個視窗）、skipped（跳過與原因）、missing_sources。"""
    roots = {**DEFAULT_ROOTS, **(roots or {})}
    ann_dir = Path(annotations_dir) if annotations_dir else DEFAULT_DMD_ANNOTATIONS
    dd_dir = Path(distraction_annotations_dir) if distraction_annotations_dir else DEFAULT_DMD_DISTRACTION_ANNOTATIONS
    fl3d_path = Path(fl3d_annotations) if fl3d_annotations else DEFAULT_FL3D_ANNOTATIONS
    validate_sources(sources)
    if reference not in REFERENCE_MODES:
        raise ValueError(f"unknown reference mode {reference!r}; expected one of {REFERENCE_MODES}")
    acc = _Acc(reference_mode=reference, exclude_files=exclude_files, fallback_first2s=awake_fallback_first2s)
    for name in sources:
        root = Path(roots[name])
        if not root.is_dir():
            acc.meta["missing_sources"].append(name)
            continue
        if name == "uta":
            _load_uta(root, acc, classes)
        elif name == "nitymed":
            _load_clips(root, acc, classes, "nitymed", normal_ref_per_person=False)
        elif name == "nitymed_fl3d":
            _load_nitymed_fl3d(root, fl3d_path, acc, classes)
        elif name == "yawdd":
            _load_clips(root, acc, classes, "yawdd", normal_ref_per_person=True)
        elif name == "dmd":
            _load_dmd(root, ann_dir, acc, classes)
        elif name == "dmd_distraction":
            _load_dmd(root, dd_dir, acc, classes, dataset="dmd_distraction", mode="distraction")
        else:
            raise ValueError(f"unknown source {name!r}")
    X = np.vstack(acc.X) if acc.X else np.zeros((0, len(FEATURE_NAMES)))
    meta = {k: (np.array(v) if k in ("dataset", "person", "file", "window_start") else v) for k, v in acc.meta.items()}
    return X, np.array(acc.y, dtype=str), np.array(acc.g, dtype=str), meta
