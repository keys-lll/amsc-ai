"""路二（2026-10-02新增）：視窗統計量 + 每人清醒基準 + 邏輯迴歸，訓練並存成純 JSON 模型。

比喻：不是讓神經網路自己從原始訊號悟道，而是先算 10 個「體檢數字」（PERCLOS、閉眼次數…），
再用一條線性判別（像控制裡的線性組合加飽和）給出 0~100 的疲勞指數。
上車端只需要 numpy（係數寫在 JSON 裡），不需要 sklearn。
2026-10-02新增（路三）：多資料集、三類（normal／drowsiness／yawning）、分組交叉驗證、LR 與 GBT 並報。
用法：python -m ml.train_stats_lr --sources uta,nitymed,yawdd,dmd --out models/    （預設＝全部；缺的資料夾自動跳過，可重跑）
預設只寫 models/fatigue_stats_lr.candidate.json（暫存區）；要覆蓋線上載入的 fatigue_stats_lr.json 必須加 --deploy。
"""

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from ml.windowing import make_windows, resample_to_target_fps, window_is_trustworthy
from src.detectors.fatigue_features import (
    CSV_COLUMNS, DEFAULT_CLOSED_MOUTH_MAR, DEFAULT_OPEN_EYE_EAR, FEATURE_COLUMNS, MIN_CLOSED_MOUTH_MAR, STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES,
)
from src.detectors.fatigue_classifier import STATS_CLASSES
from src.detectors.window_stats import FEATURE_NAMES, window_features

SKIP_FRAMES = 65                    # 跳過每段前 65 幀（校正／暖機期，與既有管線一致）
CLASSES = list(STATS_CLASSES)   # 2026-10-02（M-2）：類別清單只在 fatigue_classifier 定義一份
MODEL_NAME = "fatigue_stats_lr.json"                  # 部署檔名（只有 --deploy 才會寫它）
STAGING_MODEL_NAME = "fatigue_stats_lr.candidate.json"   # 預設輸出：不動線上載入的檔案


def normal_reference(raw: dict, person: str = "?") -> tuple[float, float]:
    """該人 normal 段的基準＝CSV 裡 StartupCalibrator 的輸出（80 百分位 EAR／20 百分位 MAR）。
    CSV 前幾幀校正還沒完成，欄位是預設值 0.30／0.24，所以取最後一幀（校正後的真值）。
    閉嘴 MAR 設下限（與上車 features_from_results 相同，防分母爆掉）。"""
    open_ref, closed_ref = float(raw["open_eye_ear"][-1]), float(raw["closed_mouth_mar"][-1])
    # 2026-10-02修正（審查 I-2）：最後一幀仍是預設值＝這段從沒校正成功；拿預設值當「個人基準」會默默污染
    # 兩段影片（像感測器沒歸零就開始量測）。寧可訓練中止，也不要產出錯誤的模型。
    if open_ref == DEFAULT_OPEN_EYE_EAR or closed_ref == DEFAULT_CLOSED_MOUTH_MAR:
        raise ValueError(f"person {person}: normal 段最後一幀仍是未校正預設值 "
                         f"(open_eye_ear={open_ref}, closed_mouth_mar={closed_ref})，不能當個人基準")
    return open_ref, max(closed_ref, MIN_CLOSED_MOUTH_MAR)


WHOLE_REF_MIN_SAMPLES = 15   # 與 StartupCalibrator.min_samples 相同：可信幀少於這個數就不算基準


def whole_clip_reference(raw: dict, person: str = "?") -> tuple[float, float]:
    """2026-10-03新增（路六B）：整支影片百分位基準＝可信幀的 EAR 第 80 百分位、MAR 第 20 百分位（MAR 下限 0.05）。
    與 StartupCalibrator._build_result 同一個算法，只是取樣範圍從「開頭 2 秒」擴大到「整支影片」。
    為什麼：資料集的短片可能從事件中間開始（FL3D 有 5 支一開始就在打哈欠，開頭 2 秒的 MAR 20 百分位 0.31–0.92，
    把張開的嘴當閉嘴基準，之後 mar_norm 全錯）；上車時校正前駕駛一定是清醒的，所以上車端維持開頭 2 秒校正不變。
    可信幀：EAR 看 eye_available==1（有 face_found 欄就也要 ==1），MAR 看 mouth_available==1。"""
    return _percentile_reference(raw, np.ones(len(np.asarray(raw["t"])), bool), person)


def _percentile_reference(raw: dict, rows, person: str = "?") -> tuple[float, float]:
    """2026-10-03新增（路九）：從 rows（布林，哪幾列納入）的可信幀算 (EAR 第 80 百分位, MAR 第 20 百分位並設下限)。
    whole（rows＝整片）與 awake2s（rows＝清醒校正段）共用，算法只此一份，差別只在取樣範圍。"""
    # 可信幀只看各自的可用旗標（eye_available／mouth_available 已含「有臉」的前提），不再另外 AND face_found，
    # 否則眼睛不可信的幀會連帶把嘴巴的樣本也丟掉，MAR 百分位會偏
    rows = np.asarray(rows, bool)
    eye = (np.asarray(raw["eye_available"]) == 1) & rows
    mouth = (np.asarray(raw["mouth_available"]) == 1) & rows
    if eye.sum() < WHOLE_REF_MIN_SAMPLES or mouth.sum() < WHOLE_REF_MIN_SAMPLES:
        raise ValueError(f"person {person}: fewer than {WHOLE_REF_MIN_SAMPLES} trusted frames (eye {int(eye.sum())}, mouth {int(mouth.sum())})，無法算整片基準")
    ear = (np.asarray(raw["left_ear"])[eye] + np.asarray(raw["right_ear"])[eye]) / 2
    return float(np.percentile(ear, 80)), max(float(np.percentile(np.asarray(raw["mar"])[mouth], 20)), MIN_CLOSED_MOUTH_MAR)


AWAKE_CALIB_SECONDS = 2.0   # 與 StartupCalibrator.duration_seconds 相同


def first_awake_segment(t, awake_rows, seconds: float = AWAKE_CALIB_SECONDS, accept=None):
    """2026-10-03新增（路九）：在逐列清醒布林 awake_rows 裡找「第一段連續清醒且涵蓋 >= seconds 秒」的區間，
    回 (列遮罩：該區間開頭 seconds 秒內的列, 起點秒, 終點秒)；找不到回 None。
    2026-10-03（路九 fix round 1）：accept(列遮罩)->bool 給了就「往後找」：第一段不合格（例如可信幀不足）就繼續找下一段，
    回第一個合格的；這與上車校正器「一直等到拿到乾淨的 2 秒」同方向。
    涵蓋秒數＝最後一列時間 − 第一列時間 + 一個幀間隔（60 列 @30 fps 剛好 2.0 秒）。"""
    t = np.asarray(t, float)
    awake = np.asarray(awake_rows, bool)
    if len(t) < 2:
        return None
    dt = float(np.median(np.diff(t)))
    i, n = 0, len(t)
    while i < n:
        if not awake[i]:
            i += 1
            continue
        j = i
        while j < n and awake[j]:
            j += 1
        if t[j - 1] - t[i] + dt >= seconds - 1e-6:
            sel = np.zeros(n, bool)
            sel[i:j] = (t[i:j] < t[i] + seconds - 1e-6)
            if accept is None or accept(sel):
                return sel, float(t[i]), float(t[i] + seconds)
        i = j
    return None


def awake2s_reference(raw: dict, awake_rows, person: str = "?") -> tuple[float, float, tuple[float, float]]:
    """2026-10-03新增（路九，監督者 F9／F10 修正）：模仿上車「校正時駕駛清醒」的基準。
    用標註找出該片第一段（可信幀足夠的）連續 >= 2 秒清醒區間，取其前 2 秒的可信幀算 80／20 百分位（算法同 StartupCalibrator._build_result）。
    上車端同樣是「開機後 2 秒內駕駛清醒」，所以這個基準上車可得；whole 用到整片（含事件段）的資訊，上車不可得。
    回 (open_eye_ear, closed_mouth_mar, (起點秒, 終點秒))；找不到清醒段或段內可信幀不足 -> ValueError（呼叫端排除該片並列在報告）。"""
    def trusted_enough(sel):
        try:
            _percentile_reference(raw, sel, person)
            return True
        except ValueError:
            return False

    # 2026-10-03（fix round 1）：往後找第一段「連續 >= 2 秒清醒、且該 2 秒內眼／嘴可信幀各 >= 15」的區間；整支都沒有才排除
    seg = first_awake_segment(raw["t"], awake_rows, accept=trusted_enough)
    if seg is None:
        raise ValueError(f"person {person}: 無清醒校正段（整支找不到連續 >= {AWAKE_CALIB_SECONDS:g} 秒清醒、且可信幀 >= {WHOLE_REF_MIN_SAMPLES} 的區間）")
    sel, t0, t1 = seg
    ear, mar = _percentile_reference(raw, sel, person)
    return ear, mar, (t0, t1)


def resampled_matrix(raw: dict, open_ref: float, closed_ref: float):
    """2026-10-02新增（路三）：從 segment_windows 抽出「正規化 -> 30 fps 重取樣」這半段，
    讓 DMD 這種要對逐幀標註的來源也能拿到重取樣的時間軸（grid），標籤才對得準畫面。
    回 (X 重取樣後的 (幀數, 9)、grid 每幀的時間秒)，都還沒跳前 65 幀。"""
    cols = {"left_ear_norm": raw["left_ear"] / open_ref, "right_ear_norm": raw["right_ear"] / open_ref,
            "mar_norm": raw["mar"] / closed_ref}
    for k in ("pitch", "yaw", "roll", "eye_available", "mouth_available", "pose_available"):
        cols[k] = raw[k]
    X = np.column_stack([cols[c] for c in FEATURE_COLUMNS])
    t = np.asarray(raw["t"], float)
    grid = np.arange(t[0], t[-1], 1.0 / TARGET_FPS) if len(t) >= 2 else t.copy()
    return resample_to_target_fps(t, X), grid


def segment_windows(raw: dict, open_ref: float, closed_ref: float) -> np.ndarray:
    """一段影片 -> (N, 10) 統計量。用給定的 open_ref／closed_ref 重算正規化（兩段影片共用 normal 段的基準），
    重取樣 30 fps、跳前 65 幀、視窗 90／stride 8、濾掉不可信視窗。"""
    X, _ = resampled_matrix(raw, open_ref, closed_ref)
    # 為什麼跳前 65 幀而上車端不跳（M-6）：這段是校正／暖機期；上車時該期間旗標多為 0，
    # 會被 window_is_trustworthy 擋掉，所以上車不必另外補跳
    X = X[SKIP_FRAMES:]
    out = [window_features(w) for w in make_windows(X) if window_is_trustworthy(w)]
    return np.array(out) if out else np.zeros((0, len(FEATURE_NAMES)))


# ---------------------------------------------------------------------------
# 2026-10-02新增（路三）
# ---------------------------------------------------------------------------
DEFAULT_DATASET_WEIGHT_POWER = 0.5   # 控制者裁定 B′：開根號；1＝各資料集總權重相等，0＝不做資料集加權


def compute_sample_weights(y, datasets, n_classes: int, power: float = DEFAULT_DATASET_WEIGHT_POWER):
    """2026-10-02新增（路三 fix1，裁定 B′）：每個視窗的權重 = 類別權重 × (1/該資料集視窗數)^power，再縮放成平均 1。
    power=1：各資料集總權重相等（原裁定 B，會讓視窗很少的資料集權重過大）；power=0.5（預設）：總權重∝√視窗數，折衷；power=0：關閉。
    為什麼：UTA 佔 96% 視窗，不處理的話決策邊界幾乎只由 UTA 決定，DMD／NITYMED／YawDD 的聲音被淹沒。
    類別權重是 sklearn 'balanced' 的公式 n/(K·count_c)（我們自己算，模型的 class_weight 保持 None：
    sklearn 的 class_weight 與 sample_weight 會相乘，兩邊都給會重複平衡）。
    縮放成平均 1：不改變 LR 的 L2 正則化相對於損失的強度（像控制裡先做增益歸一化）。"""
    y = np.asarray(y)
    datasets = np.asarray(datasets)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    cw = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)   # 缺的類別不會出現在 y，權重值無所謂
    ds_n = {d: float((datasets == d).sum()) for d in set(datasets.tolist())}
    w = cw[y] * np.array([ds_n[d] ** (-power) for d in datasets.tolist()])
    return w / w.mean()


def dataset_weight_summary(y, datasets, n_classes: int, power: float = DEFAULT_DATASET_WEIGHT_POWER) -> dict:
    """報告用：各資料集的視窗數、單窗平均權重、總權重佔比（權重平均 1 的尺度）。"""
    w = compute_sample_weights(y, datasets, n_classes, power)
    out = {}
    for d in sorted(set(np.asarray(datasets).tolist())):
        m = np.asarray(datasets) == d
        out[d] = {"n_windows": int(m.sum()), "mean_window_weight": float(w[m].mean()), "total_weight": float(w[m].sum()),
                  "share": float(w[m].sum() / w.sum())}
    return out


def fit_lr(X, y, w=None):
    """StandardScaler + LogisticRegression。sklearn 1.9 的多類預設就是 multinomial（softmax）。
    平衡靠 sample_weight（呼叫端用 compute_sample_weights 算）；w=None 時只做類別平衡（等價舊的 class_weight='balanced'）。"""
    w = compute_sample_weights(y, np.zeros(len(y), dtype=int), int(np.max(y)) + 1) if w is None else w
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(class_weight=None, max_iter=2000).fit(sc.transform(X), y, sample_weight=w)


def fit_gbt(X, y, w=None):
    """HistGradientBoosting（max_depth 3、lr 0.05、200 iter；平衡靠 sample_weight）。early_stopping 關掉：
    預設 'auto' 在樣本 >10000 會偷偷切驗證集提早停，等於多一個沒寫在規格裡的超參數。不調參。"""
    w = compute_sample_weights(y, np.zeros(len(y), dtype=int), int(np.max(y)) + 1) if w is None else w
    return None, HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight=None,
                                                early_stopping=False, random_state=0).fit(X, y, sample_weight=w)


def _predict(sc, clf, X):
    return clf.predict(sc.transform(X) if sc is not None else X)


def _proba(sc, clf, X, n_classes: int):
    """2026-10-03新增（路九）：機率 (N, n_classes)；訓練折缺的類別補 0 欄（欄位順序固定＝類別編號）。事件級評估要用機率。"""
    p = clf.predict_proba(sc.transform(X) if sc is not None else X)
    out = np.zeros((len(X), n_classes))
    out[:, clf.classes_] = p
    return out


def metrics(y, pred, n_classes: int) -> dict:
    """balanced accuracy（各類召回率平均）、macro-F1、混淆矩陣（列＝真實、欄＝預測，依類別編號）。
    只對「真實標籤裡出現過」的類別平均：某子集沒有 yawning 就不該因為它被扣分。"""
    present = sorted(set(y.tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # 子集只有單一真實類別時 sklearn 會嘮叨「y_pred 含 y_true 沒有的類別」，是預期情況
        ba = float(balanced_accuracy_score(y, pred))
    return {"balanced_acc": ba,
            "macro_f1": float(f1_score(y, pred, average="macro", labels=present, zero_division=0)),
            "confusion": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
            "n_windows": int(len(y)), "class_counts": {int(c): int((y == c).sum()) for c in present}}


def grouped_cv(X, y, groups, datasets, factory, n_classes: int, n_splits: int = 5,
               power: float = DEFAULT_DATASET_WEIGHT_POWER) -> dict:
    """分組交叉驗證（GroupKFold）：同一 group（人／片）的所有視窗只會同時出現在訓練或測試，不會兩邊都有。
    為什麼：相鄰視窗高度重疊，隨機切會把答案洩漏給測試集（像考試前先看過考卷）。
    scaler 與模型每折只用訓練折。回傳整體、各資料集、每 group 的數字（都來自「沒見過該 group」的預測）。"""
    uniq = sorted(set(groups.tolist()))
    pred = np.zeros_like(y)
    proba = np.zeros((len(y), n_classes))      # 2026-10-03新增（路九）：out-of-fold 機率（事件級評估、guard-band 附錄用）
    k = min(n_splits, len(uniq))
    if k < 2:
        raise ValueError("分組交叉驗證至少需要 2 個 group")
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        # 權重只用訓練折自己的資料集／類別計數算（測試折不能影響訓練）
        sc, clf = factory(X[tr], y[tr], compute_sample_weights(y[tr], datasets[tr], n_classes, power))
        pred[te] = _predict(sc, clf, X[te])
        proba[te] = _proba(sc, clf, X[te], n_classes)
    out = {"n_splits": k, "all": metrics(y, pred, n_classes), "by_dataset": {}, "pred": pred, "proba": proba,
           "per_group_acc": {gname: float((pred[groups == gname] == y[groups == gname]).mean()) for gname in uniq}}
    for d in sorted(set(datasets.tolist())):
        m = datasets == d
        out["by_dataset"][d] = metrics(y[m], pred[m], n_classes)
    return out


def loso_subset(X, y, groups, factory, n_classes: int) -> dict:
    """只用傳進來的資料（例如只有 UTA）做留一人交叉驗證，與路二的數字可直接對照。"""
    pred = np.zeros_like(y)
    for gname in sorted(set(groups.tolist())):
        te = groups == gname
        sc, clf = factory(X[~te], y[~te], compute_sample_weights(y[~te], np.zeros((~te).sum(), dtype=int), n_classes))
        pred[te] = _predict(sc, clf, X[te])
    return {"metrics": metrics(y, pred, n_classes),
            "per_group_acc": {gname: float((pred[groups == gname] == y[groups == gname]).mean())
                              for gname in sorted(set(groups.tolist()))}}


def softmax_params(sc, clf, n_classes: int):
    """把 sklearn 的 LR 轉成完整的 K 類 softmax 參數（(K, n) 係數、(K,) 截距），為什麼：
    (1) 二元時 sklearn 只存一列（sigmoid 形式），上車端的 softmax 需要兩列；等價轉換：[-w/2, +w/2]。
    (2) 訓練資料缺某一類時，該類補 0 係數與 -50 截距（機率≈0，永遠不會被選），類別順序仍固定。"""
    n = sc.mean_.shape[0]
    coef = np.zeros((n_classes, n))
    bias = np.full(n_classes, -50.0)
    cls = list(clf.classes_)
    if len(cls) == 2:
        w, b = clf.coef_[0], float(clf.intercept_[0])
        coef[cls[0]], coef[cls[1]] = -w / 2, w / 2
        bias[cls[0]], bias[cls[1]] = -b / 2, b / 2
    else:
        for row, c in enumerate(cls):
            coef[c], bias[c] = clf.coef_[row], clf.intercept_[row]
    return sc.mean_.copy(), sc.scale_.copy(), coef, bias


def model_dict(sc, clf, classes, cv_summary, people, data_summary) -> dict:
    mean, scale, coef, bias = softmax_params(sc, clf, len(classes))
    return {"type": "stats_lr", "feature_names": FEATURE_NAMES, "feature_columns": list(FEATURE_COLUMNS),
            "classes": list(classes), "window_frames": WINDOW_FRAMES, "stride_frames": STRIDE_FRAMES, "fps": TARGET_FPS,
            "scaler_mean": mean.tolist(), "scaler_scale": scale.tolist(), "coef": coef.tolist(), "intercept": bias.tolist(),
            "trained_at": datetime.now().isoformat(timespec="seconds"), "cv": cv_summary, "people": people,
            "data": data_summary}


def model_output_path(out_dir, deploy: bool) -> Path:
    """2026-10-02新增（路三 fix1，裁定 A）：預設寫暫存檔；只有 --deploy 才覆蓋線上載入的檔案。
    為什麼：訓練腳本可以隨時重跑，不該每跑一次就默默換掉車上的模型（曾經因此需要手動還原）。"""
    return Path(out_dir) / (MODEL_NAME if deploy else STAGING_MODEL_NAME)


def gbt_export_decision(lr_acc: float, gbt_acc: float, n_groups: int, n_classes: int, min_groups: int = 3):
    """GBT 是否值得另存：DMD 子集至少 3 個 group（受試者）且出現 >=2 類，且 GBT 贏 LR >= 0.05 才成立。
    為什麼：只有 1 個受試者時兩者的差距就是雜訊，卻會機械地觸發規則（路三審查 I-2）。回 (是否另存, 說明文字)。"""
    if n_groups < min_groups or n_classes < 2:
        return False, (f"insufficient DMD subjects：DMD 子集只有 {n_groups} 個 group、{n_classes} 個類別"
                       f"（需要 >= {min_groups} 個 group 且 >= 2 類）；GBT {gbt_acc:.3f} vs LR {lr_acc:.3f} 不具判斷力，不另存 GBT，部署維持 LR JSON。")
    if gbt_acc - lr_acc >= 0.05:
        return True, f"DMD 子集（{n_groups} 個 group）GBT {gbt_acc:.3f} 贏 LR {lr_acc:.3f} ≥ 0.05：另存 GBT，建議評估是否改部署；上車載入順序未改，由控制者決定。"
    return False, f"DMD 子集（{n_groups} 個 group）GBT {gbt_acc:.3f} vs LR {lr_acc:.3f}，差距 < 0.05：不另存 GBT，部署維持 LR JSON。"


def class_precision_recall(confusion, idx: int):
    """2026-10-02新增（路四）：從混淆矩陣（列＝真實、欄＝預測）取某一類的 (precision, recall)。
    該類沒被預測／沒出現時對應值回 None（不要硬報 0，免得誤導）；兩者都沒有就 (None, None)。"""
    cm = np.asarray(confusion, float)
    tp, pred_n, true_n = cm[idx, idx], cm[:, idx].sum(), cm[idx, :].sum()
    return (float(tp / pred_n) if pred_n else None, float(tp / true_n) if true_n else None)


def _pr_text(confusion, classes, name="inattention") -> str:
    if name not in classes:
        return "n/a"
    p, r = class_precision_recall(confusion, classes.index(name))
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    return f"precision {f(p)} / recall {f(r)}"


def load_fl3d_holdout_videos(ann_path) -> set[str]:
    """2026-10-02新增（路五）：FL3D 官方 holdout 的影片名單＝annotations_holdout.json（與 annotations_all.json 同資料夾）。
    為什麼用官方切法：holdout 含 3 位訓練集沒有的駕駛，才是真正的「跨駕駛」測試。檔案不存在就丟 OSError，由呼叫端決定略過。"""
    from ml.fl3d_annotations import load_fl3d_frame_labels
    return set(load_fl3d_frame_labels(Path(ann_path).parent / "annotations_holdout.json"))


def fl3d_holdout_mask(groups, holdout_videos) -> np.ndarray:
    """group＝'nitymed_fl3d:<video>' 且 video 在 holdout 名單 -> True。其他資料集的 group 永遠 False。"""
    return np.array([g.startswith("nitymed_fl3d:") and g.split(":", 1)[1] in holdout_videos for g in np.asarray(groups).tolist()], dtype=bool)


def group_bootstrap_ci(y, pred, groups, n_classes: int, n_boot: int = 1000, level: float = 0.90, seed: int = 0):
    """2026-10-03新增（路八 fix round 1，I5）：以「影片」為單位的 bootstrap 信賴區間（balanced accuracy）。
    holdout 只有 5 支影片，視窗彼此高度相關（同一支影片的視窗不獨立），所以不能以視窗為單位重抽；
    每次對影片有放回地重抽，把被抽到的影片的視窗併起來算 balanced accuracy，取分位數。回 (下界, 上界)；影片 < 2 支回 None。"""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    vids = sorted(set(groups.tolist()))
    if len(vids) < 2:
        return None
    idx = {v: np.flatnonzero(groups == v) for v in vids}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(vids), size=len(vids), replace=True)
        sel = np.concatenate([idx[vids[k]] for k in pick])
        vals.append(metrics(y[sel], pred[sel], n_classes)["balanced_acc"])
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def fl3d_holdout_eval(X, y, groups, datasets, holdout_videos, n_classes: int):
    """2026-10-02新增（路五）：只用 FL3D（nitymed_fl3d）的 train 片訓練，在 holdout 片上測；LR 與 GBT 各一個 metrics。
    為什麼只用 FL3D：這是「同一資料集、換駕駛」的誠實檢查，不混其他來源。train 或 holdout 任一邊沒有視窗回 None。"""
    fl = np.asarray(datasets) == "nitymed_fl3d"
    ho = fl & fl3d_holdout_mask(groups, holdout_videos)
    tr = fl & ~ho
    if not ho.any() or not tr.any():
        return None
    # 影片數從資料算（不寫死）：官方名單 N 支、實際有視窗的 holdout／train 片數（被對齊檢查等排除的片不在內）
    nv = lambda m: len({g for g in np.asarray(groups)[m].tolist()})
    out = {"videos": {"official_holdout": len(holdout_videos), "holdout": nv(ho), "train": nv(tr)}}
    for name, fac in (("lr", fit_lr), ("gbt", fit_gbt)):
        sc, clf = fac(X[tr], y[tr], compute_sample_weights(y[tr], np.zeros(int(tr.sum()), dtype=int), n_classes))
        pr = _predict(sc, clf, X[ho])
        out[name] = metrics(y[ho], pr, n_classes)
        out[name]["ci90"] = group_bootstrap_ci(y[ho], pr, np.asarray(groups)[ho], n_classes)    # 2026-10-03（路八 fix round 1，I5）
        if name == "lr":
            # 2026-10-03新增（路九）：holdout 每支影片各自的數字（5 支全評；單支視窗少、只含該片出現的類別，僅供檢視、不要單獨解讀）
            gh = np.asarray(groups)[ho]
            out["per_video"] = {v.split(":", 1)[1]: metrics(y[ho][gh == v], pr[gh == v], n_classes) for v in sorted(set(gh.tolist()))}
    return out


def evaluate_reference_mode(X, y, groups, datasets, holdout_videos, n_classes: int, power: float = DEFAULT_DATASET_WEIGHT_POWER, mode: str | None = None) -> dict:
    """2026-10-03新增（路九）：一個基準模式的「乾淨合併集」評估（呼叫端先把 X 等切成 dmd＋nitymed_fl3d）：
    cv_all／cv_by_dataset＝分組 CV（LR）整體與 DMD、FL3D 各自的部分；holdout＝FL3D 官方 holdout（只用 FL3D train 片訓練）含 90% 區間與逐支；
    cv＝完整 grouped_cv 結果（含 out-of-fold 機率，附錄用）。三個模式都用這同一個函式，數字才可比。"""
    cv = grouped_cv(X, y, groups, datasets, fit_lr, n_classes, power=power)
    return {"mode": mode, "cv": cv, "cv_all": cv["all"], "cv_by_dataset": cv["by_dataset"],
            "holdout": fl3d_holdout_eval(X, y, groups, datasets, holdout_videos, n_classes),
            "n_windows": int(len(y)), "n_groups": len(set(np.asarray(groups).tolist())),
            "group_names": sorted(set(np.asarray(groups).tolist())),
            "n_dmd_subjects": len({g for g in np.asarray(groups).tolist() if str(g).startswith("dmd-subject:")})}


MODE_INFO = {   # 校正方式說明與「上車是否可得」（報告每個數字都要附）
    "awake2s": ("標註往後找第一段連續 >= 2 秒清醒、且該 2 秒內眼／嘴可信幀各 >= 15 的區間，取其前 2 秒可信幀的 80／20 百分位", "是（假設校正時駕駛清醒；上車校正器的可信條件更嚴、遇遮擋會重來）"),
    "awake2s+first2s後備": ("同 awake2s；找不到清醒校正段的片改用 first2s 基準（僅評估敏感度，不訓練）", "是（假設校正時清醒；後備片的基準可能被污染）"),
    "whole": ("整片可信幀的 80／20 百分位（用到整片、含事件段的資訊）", "否（非上車可得：上車看不到未來的整段影片）"),
    "first2s": ("CSV 開頭 2 秒的校正值（不管開頭是否清醒）", "是（就是上車做法；但資料集短片可能從事件中間開始，基準被污染）"),
}


def write_mode_comparison(results: dict, primary: str = "awake2s") -> list[str]:
    """2026-10-03新增（路九）：三個基準模式並列的報告段落（回行清單）。主數字＝primary。
    每個數字附：指標、評估方式、視窗數／組數、排除清單、校正方式、是否上車可得；holdout 逐支＋bootstrap 90% 區間。"""
    f = lambda m: f"{m['balanced_acc']:.3f} / {m['macro_f1']:.3f}"
    pr = results.get(primary, {})
    sens = next((r for r in results.values() if r.get("sensitivity")), None)
    L = ["## 三個基準模式並列（主數字＝" + primary + "）", "",
         f"- **主數字的範圍（選擇偏差說明）**：{primary} 主數字只涵蓋「可校正集」（{pr.get('n_groups', '?')} 組、DMD 受試者 {pr.get('n_dmd_subjects', '?')} 人；"
         "整支找不到連續 >= 2 秒清醒、且可信幀 >= 15 的片被排除，名單見下）。被排除的多是難例，所以主數字可能偏樂觀；"
         + (f"敏感度列「全部 {sens['n_groups']} 組」把這些片改用 first2s 後備基準（僅評估、不進訓練）：合併 CV {f(sens['cv_all'])}，供對照。" if sens else "")
         + " **合併 CV 一律偏樂觀**（FL3D 駕駛身分未公開，同一位駕駛可能同時在訓練折與測試折）；最不受這些偏差影響的是 FL3D holdout（官方跨駕駛切法；排除的片不在 holdout 內）。",
         "- 指標一律為 balanced accuracy / macro-F1（LR，4 類標籤集；只對真實標籤出現過的類別平均）。",
         "- 評估方式：合併 CV＝GroupKFold k=5（group＝DMD 受試者／FL3D 影片；FL3D 駕駛身分未公開，CV 偏樂觀）；"
         "holdout＝FL3D 官方 holdout 影片、只用 FL3D train 片訓練（跨駕駛）；資料集權重 p=1.0。",
         "- **whole 用到整片資訊，非上車可得；它只是資料清理後的上限，不能當上車成績。** 主結論看 awake2s。",
         "- 每一列的視窗集合不同（awake2s 會排除找不到清醒校正段的片）；標「同 awake2s 片集」的列是在 awake2s 實際用到的同一批檔案上重算，才能和 awake2s 直接比。", "",
         "| 模式 | 校正方式 | 上車可得 | 視窗數／組數（DMD 受試者） | 合併 CV | 其中 DMD | 其中 FL3D | FL3D holdout（區間 90%） |", "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        how, car = MODE_INFO.get(r.get("mode") or name, ("?", "?"))
        by = r["cv_by_dataset"]
        h = r.get("holdout")
        hs = f"{f(h['lr'])}（{h['videos']['holdout']} 支）[{h['lr']['ci90'][0]:.3f}, {h['lr']['ci90'][1]:.3f}]" if h and h["lr"].get("ci90") else (f"{f(h['lr'])}（{h['videos']['holdout']} 支）區間 n/a" if h else "n/a")
        star = "**" if name == primary else ""
        L.append(f"| {star}{name}{star} | {how} | {car} | {r['n_windows']}／{r['n_groups']}（{r.get('n_dmd_subjects', '?')} 人） | {f(r['cv_all'])} | "
                 f"{f(by['dmd']) if 'dmd' in by else 'n/a'} | {f(by['nitymed_fl3d']) if 'nitymed_fl3d' in by else 'n/a'} | {hs} |")
    L += ["", "### 各模式的排除清單（這個模式的載入器沒用到的檔案與原因）", ""]
    for name, r in results.items():
        ex = r.get("excluded") or []
        L.append(f"- {name}：{len(ex)} 個" + "".join(f"；{e}" for e in ex))
    L += ["", "### FL3D holdout 逐支（LR；單支視窗少、只含該片出現的類別，僅供檢視，請以合併值與區間為準）", ""]
    for name, r in results.items():
        h = r.get("holdout")
        if not h:
            L.append(f"- {name}：holdout 無法評估")
            continue
        L.append(f"- {name}：" + "；".join(f"{v} {f(m)}（{m['n_windows']} 窗）" for v, m in h["per_video"].items()))
    return L


def provenance_meta(gate: dict, exclude: dict, reference: str, sources, git_head: str | None = None, awake_excluded=None,
                    git_dirty: bool | None = None, code_diff_sha256: str | None = None, training_files_sha256: str | None = None) -> dict:
    """2026-10-03新增（路八 fix round 3）：模型 JSON 的出處欄位——哪一版驗證、有沒有跳過、人工裁定檔哪一版、排除了什麼。
    獨立成函式讓測試能直接斷言欄位都會被寫入。"""
    out = {"validation_sha256": gate["validation_sha256"], "validation_skipped": gate["skipped"],
           "adjudication_sha256": gate["review_sha256"], "reference_mode": reference, "sources": list(sources),
           "excluded_csv": [{"file": f, "reason": w} for f, w in sorted(exclude.items())]}
    # 2026-10-03新增（路九）：訓練當下的 git HEAD、以及 awake2s 找不到清醒校正段而排除的檔案（只在有給時才寫，舊呼叫端的欄位不變）
    if git_head is not None:
        out["git_head"] = git_head
    if awake_excluded is not None:
        out["excluded_no_awake_segment"] = list(awake_excluded)
    # 2026-10-03（fix round 1）：訓練用的程式碼是否等於 HEAD（git_dirty＝有未 commit 的修改）、未 commit 修改的 hash、實際用到的訓練檔清單 hash
    if git_dirty is not None:
        out["git_dirty"] = bool(git_dirty)
    if code_diff_sha256 is not None:
        out["code_diff_sha256"] = code_diff_sha256
    if training_files_sha256 is not None:
        out["training_files_sha256"] = training_files_sha256
    return out


def git_state() -> tuple[str | None, bool, str]:
    """2026-10-03新增（fix round 1）：(HEAD, 是否 dirty, `git diff HEAD -- ml src` 輸出的 sha256)。全是唯讀 git 指令。
    dirty＝ml／src 底下有已追蹤檔案的未 commit 修改，或有未追蹤的新檔（ml/data 資料夾除外）。不是 git 倉庫時回 (None, True, 空內容 hash)——無法證明乾淨就當 dirty。"""
    import hashlib
    import subprocess
    root = Path(__file__).resolve().parent.parent
    run = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=root, timeout=60)
    try:
        head = run("rev-parse", "HEAD")
        diff = run("diff", "HEAD", "--", "ml", "src")
        untracked = run("ls-files", "--others", "--exclude-standard", "--", "ml", "src")
    except (OSError, subprocess.SubprocessError):
        return None, True, hashlib.sha256(b"").hexdigest()
    if head.returncode != 0 or diff.returncode != 0:
        return None, True, hashlib.sha256(b"").hexdigest()
    new_files = [x for x in untracked.stdout.splitlines() if x and not x.startswith("ml/data/")]
    return head.stdout.strip(), bool(diff.stdout.strip() or new_files), hashlib.sha256(diff.stdout.encode()).hexdigest()


def training_files_digest(files, base) -> str:
    """2026-10-03新增（fix round 1）：訓練實際用到的 CSV 清單 hash＝排序後的「相對路徑:內容 sha256」逐行串起來再 sha256。
    比 validation json 的整個資料夾 hash 更精確（只含這次進訓練的檔）。"""
    import hashlib
    from ml.validation_gate import sha256_file
    lines = []
    for f in sorted(set(map(str, files))):
        try:
            rel = Path(f).resolve().relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            rel = Path(f).as_posix()
        lines.append(f"{rel}:{sha256_file(f)}")
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def check_deploy_allowed(deploy: bool, git_dirty: bool) -> None:
    """2026-10-03新增（fix round 1）：--deploy 時程式碼必須與 HEAD 一致（先 commit 再部署），否則模型出處的 git_head 對不到實際程式碼。"""
    if deploy and git_dirty:
        raise SystemExit("拒絕部署：ml／src 有未 commit 的修改（或有未追蹤的新檔）。先 commit、重新驗證，再用乾淨的工作樹訓練並 --deploy。")


DEPLOY_REPORT = Path(__file__).parent / "reports" / "stats_lr_model.md"   # --deploy 時正式報告固定寫這裡（不是候選報告）


def holdout_missing_reasons(official, groups, meta) -> dict:
    """2026-10-03新增（路八 監督者）：官方 holdout 裡沒有進評估的影片與原因（不能默默少評幾支）。
    原因來自 build_windows 的 meta：驗證排除／對齊檢查失敗／沒有特徵 CSV／沒有可用視窗。"""
    have = {g.split(":", 1)[1] for g in np.asarray(groups).tolist() if g.startswith("nitymed_fl3d:")}
    out = {}
    for v in sorted(set(official) - have):
        why = [sk["reason"] for sk in meta.get("skipped", []) if f"n_{v}" in sk["what"]]
        out[v] = "；".join(why) or "沒有可用視窗（沒有特徵 CSV，或可信視窗為 0）"
    return out


DMD_DATASETS = ("dmd", "dmd_distraction")   # 2026-10-02（路四）：DMD-only 評估涵蓋兩個 DMD 子集


def _ci(m: dict) -> str:
    c = m.get("ci90")
    return f"[{c[0]:.3f}, {c[1]:.3f}]" if c else "n/a"


def _fmt(m: dict) -> str:
    return f"{m['balanced_acc']:.3f} / {m['macro_f1']:.3f}（{m['n_windows']} 窗）"


def write_report_multi(path: Path, *, classes, meta, y, groups, datasets, results, loso_uta, dmd_only, gbt_decision,
                       model_path, coef, argv_sources, weights=None, dmd_final=None, power=None, fl3d_holdout=None, clean_subset=None, validation_note=None, reference=None, holdout_missing=None, mode_lines=None, appendix_lines=None) -> None:
    """2026-10-02新增（路三）：覆寫報告，含資料清單、每個子集 LR vs GBT 的數字、混淆矩陣、係數。"""
    L = ["# 路三／路四模型報告：多資料集、四類（含 inattention）、乾淨標籤（stats_lr）", "",
         f"- 訓練時間：{datetime.now().isoformat(timespec='seconds')}　來源：{', '.join(argv_sources)}",
         f"- 類別（編號順序）：{', '.join(classes)}",
         f"- 部署模型：`{model_path}`（LR，純 JSON）。fatigue_index = round(100 × (P(drowsiness) + 0.5 × P(yawning)))（inattention 不算疲勞）。",
         "- 視窗 90 幀／stride 8、30 fps、跳前 65 幀、濾不可信視窗；特徵為 `window_stats.window_features` 的 10 維；基準依各來源規則（見下）。",
         "- 評估：GroupKFold（group＝資料集:person／片），scaler 與模型每折只用訓練折；UTA 另做只用 UTA 的 LOSO。未調參，只跑一次。",
         "- 指標一律寫成「balanced accuracy / macro-F1（視窗數）」；只對該子集真實標籤出現過的類別平均。",
         # 2026-10-03新增（路八 監督者）：每個數字都要帶定義——指標、評估方式、基準（校正）模式
         f"- 數字定義：指標＝balanced accuracy／macro-F1；CV＝GroupKFold k=5（group＝資料集:受試者，DMD 兩子集同人同組；FL3D＝影片）；"
         f"holdout＝FL3D 官方名單、只用 FL3D train 片訓練；基準模式＝`{reference or '?'}`"
         "（awake2s＝標註找第一段連續 >= 2 秒清醒區間、取其前 2 秒的 80／20 百分位，上車可得；"
         "whole＝整片可信幀百分位，用到整片資訊、非上車可得，只是資料清理後的上限；first2s＝CSV 開頭 2 秒校正值）。", ""]
    if validation_note:   # 2026-10-03新增（路八）：訓練前資料驗證的結果（或「未驗證」標記）
        L += ["## 訓練前資料驗證（路八）", ""] + list(validation_note) + [""]
    if mode_lines:   # 2026-10-03新增（路九）：三個基準模式並列（主數字＝awake2s）
        L += list(mode_lines) + [""]
    L += ["## 用了哪些資料", ""]
    L += [f"- 缺少的來源資料夾（已跳過）：{', '.join(meta['missing_sources']) or '無'}", "",
          "| 資料集 | 片數 | 組數 | " + " | ".join(classes) + " |", "|---|---|---|" + "---|" * len(classes)]
    for d in sorted(set(datasets.tolist())):
        m = datasets == d
        files = len({u["file"] for u in meta["used"] if u["dataset"] == d})
        L.append(f"| {d} | {files} | {len(set(groups[m].tolist()))} | " +
                 " | ".join(str(int((y[m] == i).sum())) for i in range(len(classes))) + " |")
    dropped = meta.get("dropped_windows", {})
    L += ["", f"- NITYMED（整片標籤版 nitymed）yawning 片的視窗篩選（mar_norm>=2.5 累計 >=15 幀才保留，其餘丟棄不改標）：保留 "
          f"{int(((datasets == 'nitymed') & (y == classes.index('yawning'))).sum()) if 'yawning' in classes else 0} 窗、丟棄 "
          f"{dropped.get('nitymed', 0)} 窗",
          f"- 因 NaN／inf 被丟掉的列：{meta.get('nan_rows_dropped', 0)} 列（只丟該列，不整檔拒收）"]
    if weights:
        L += ["", f"### 資料集樣本權重（權重＝類別權重 × (1/資料集視窗數)^p，本次 p＝{power}，平均縮放為 1；每折訓練與最終擬合皆套用，LR 與 GBT 相同）", "",
              "| 資料集 | 視窗數 | 單窗平均權重 | 總權重佔比 |", "|---|---|---|---|"]
        L += [f"| {d} | {v['n_windows']} | {v['mean_window_weight']:.4f} | {v['share']:.1%} |" for d, v in weights.items()]
    L += ["", f"跳過的檔案／人：{len(meta['skipped'])} 個"]
    L += [f"- `{s['what']}`：{s['reason']}" for s in meta["skipped"][:60]]
    if len(meta["skipped"]) > 60:
        L.append(f"- ……另有 {len(meta['skipped']) - 60} 個")
    L += ["", "## 各子集數字（分組交叉驗證，混合訓練；DMD 含 dmd（drowsiness）與 dmd_distraction 兩個子集，同一受試者同組）", "", "| 子集 | LR | GBT |", "|---|---|---|",
          f"| 全部 | {_fmt(results['lr']['all'])} | {_fmt(results['gbt']['all'])} |"]
    for d in sorted(results["lr"]["by_dataset"]):
        tag = "（乾淨標籤）" if d in DMD_DATASETS else "（FL3D 逐幀標籤；駕駛身分未公開，CV 偏樂觀）" if d == "nitymed_fl3d" else "（整片標籤）" if d != "uta" else "（整段標籤，答案卷天花板）"
        L.append(f"| {d} {tag} | {_fmt(results['lr']['by_dataset'][d])} | {_fmt(results['gbt']['by_dataset'][d])} |")
    if loso_uta:
        L.append(f"| UTA 只用 UTA 訓練的 LOSO | {_fmt(loso_uta['lr']['metrics'])} | {_fmt(loso_uta['gbt']['metrics'])} |")
    if dmd_only:
        L.append(f"| DMD（drowsiness＋distraction 兩子集）只用 DMD 訓練的分組 CV | {_fmt(dmd_only['lr']['all'])} | {_fmt(dmd_only['gbt']['all'])} |")
    # 2026-10-02新增（路五）：FL3D 專屬列與乾淨標籤合併子集（簡報主數字）
    if "nitymed_fl3d" in results["lr"]["by_dataset"]:
        L += ["", "## nitymed_fl3d（FL3D 逐幀標籤）", "",
              "**注意：NITYMED 駕駛身分未公開（21 位駕駛、影片→駕駛對應不明），同一位駕駛可能出現在多支影片；group 是影片，所以分組 CV 的數字偏樂觀（可能高估跨人泛化）。**"
              "下面「FL3D holdout（跨駕駛）」不受此影響（FL3D 文件稱 holdout 含 3 位訓練集沒有的駕駛；實際評估的支數見該列）。", "",
              "| 評估 | LR | GBT |", "|---|---|---|",
              f"| nitymed_fl3d 分組 CV（混合訓練下的該資料集成績） | {_fmt(results['lr']['by_dataset']['nitymed_fl3d'])} | {_fmt(results['gbt']['by_dataset']['nitymed_fl3d'])} |"]
        if fl3d_holdout:
            v = fl3d_holdout["videos"]
            L.append(f"| FL3D holdout（跨駕駛；只用 FL3D train {v['train']} 支訓練，不含其他來源；測 holdout {v['holdout']} 支，官方名單 {v['official_holdout']} 支） | {_fmt(fl3d_holdout['lr'])} | {_fmt(fl3d_holdout['gbt'])} |")
            L.append("- holdout balanced accuracy 90% 區間（以影片為單位 group bootstrap，1000 次重抽，seed 0；只有 "
                     f"{v['holdout']} 支影片、視窗彼此相關，區間很寬，請以區間而非點估計判讀）：LR {_ci(fl3d_holdout['lr'])}；GBT {_ci(fl3d_holdout['gbt'])}")
            L.append(f"- holdout 混淆矩陣：LR {fl3d_holdout['lr']['confusion']}；GBT {fl3d_holdout['gbt']['confusion']}")
        else:
            L.append("| FL3D holdout（跨駕駛） | n/a | n/a |")
        if holdout_missing is not None:   # 2026-10-03新增（路八 監督者）：官方 holdout 沒評到的片逐支列原因，不默默少評
            L.append(f"- 官方 holdout 沒進評估的影片：{len(holdout_missing)} 支" + "".join(f"；{v}：{r}" for v, r in holdout_missing.items()))
        dr = meta.get("dropped_windows", {}).get("nitymed_fl3d", 0)
        kept = int((datasets == "nitymed_fl3d").sum())
        bad = meta.get("alignment_failed", [])
        L.append(f"- 對齊檢查失敗而跳過的影片（左右眼平均 EAR 的 microsleep／alert 中位數比，或 MAR 比，與標籤不符）：{len(bad)} 支" + "".join(f"；{v}：{r}" for v, r in bad))
        L.append(f"- 標籤太少、無法做對齊檢查但保留的影片：{', '.join(meta.get('alignment_unverified', [])) or '無'}")
        L.append(f"- 視窗：保留 {kept}、因標籤規則（標籤太少或混雜）跳過 {dr}（不含先被可信濾除擋掉的視窗）")
    if clean_subset:
        L += ["", "## 乾淨標籤合併子集（簡報主數字）：dmd（drowsiness）＋ nitymed_fl3d", "",
              "兩者都是逐幀標籤。只用這兩個來源訓練並做分組 CV（group＝DMD 受試者／FL3D 影片；FL3D 駕駛身分未公開，數字偏樂觀）。", "",
              "| 子集 | LR | GBT |", "|---|---|---|",
              f"| dmd＋nitymed_fl3d 分組 CV | {_fmt(clean_subset['lr']['all'])} | {_fmt(clean_subset['gbt']['all'])} |"]
        for dname in sorted(clean_subset["lr"]["by_dataset"]):
            L.append(f"| 其中 {dname} | {_fmt(clean_subset['lr']['by_dataset'][dname])} | {_fmt(clean_subset['gbt']['by_dataset'][dname])} |")
    if dmd_final:
        L += ["", "## DMD-only evaluation（最終模型在 DMD 視窗上的成績，逐幀標註為真值）", "",
              "**注意：最終模型是用全部資料（含這些 DMD 視窗）訓練的，所以這是「訓練內」成績，不是泛化能力；"
              "泛化請看上面的分組交叉驗證。** 它的用途是檢查模型在逐幀乾淨標籤上至少學得會、以及各類別的混淆方式。", "",
              f"- 全部 DMD：{_fmt(dmd_final['all'])}；混淆矩陣：{dmd_final['all']['confusion']}"]
        L += [f"- {g}：{_fmt(m)}；混淆矩陣：{m['confusion']}" for g, m in dmd_final["by_group"].items()]
    # 2026-10-02新增（路四）：inattention 的 precision／recall（整體與 dmd_distraction 子集）
    if "inattention" in classes:
        L += ["", "## inattention（分心）precision／recall", ""]
        for name in ("lr", "gbt"):
            L.append(f"- {name.upper()} 全部：{_pr_text(results[name]['all']['confusion'], classes)}")
            if "dmd_distraction" in results[name]["by_dataset"]:
                L.append(f"- {name.upper()} dmd_distraction：{_pr_text(results[name]['by_dataset']['dmd_distraction']['confusion'], classes)}")
        if dmd_final:
            L.append(f"- 最終 LR 在 DMD 視窗（訓練內）：{_pr_text(dmd_final['all']['confusion'], classes)}")
    act = meta.get("distraction_action_frames") or {}
    if act:
        L += ["", "## dmd_distraction：每個 driver_action 被分到哪一類的幀數（供檢討標籤規則）", "",
              "**只計通過可信濾除、且已跳過每支片前 65 幀的視窗**（不是整段影片的幀數）；每個視窗只計它前 8 幀（視窗重疊時每幀只算一次）；視線在路上的 phonecall／drinking 依裁定算 normal，因為特徵只看臉。", "",
              "| driver_action | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
        for k in sorted(act):
            L.append(f"| {k} | " + " | ".join(str(act[k].get(c, 0)) for c in classes) + " |")
    L += ["", "## 混淆矩陣（列＝真實、欄＝預測，順序同類別）", ""]
    for name in ("lr", "gbt"):
        L.append(f"- {name.upper()} 全部：{results[name]['all']['confusion']}")
        for d, m in results[name]["by_dataset"].items():
            L.append(f"- {name.upper()} {d}：{m['confusion']}")
    L += ["", "## 每個 group 的準確率（LR／GBT）", "", "| group | 視窗數 | LR | GBT |", "|---|---|---|---|"]
    for gname in sorted(results["lr"]["per_group_acc"]):
        L.append(f"| {gname} | {int((groups == gname).sum())} | {results['lr']['per_group_acc'][gname]:.3f} | "
                 f"{results['gbt']['per_group_acc'][gname]:.3f} |")
    L += ["", "## GBT 是否取代部署？", "", gbt_decision, "",
          "## 全資料 LR 係數（標準化後，列＝類別）", "", "| 特徵 | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for j, n in enumerate(FEATURE_NAMES):
        L.append(f"| {n} | " + " | ".join(f"{coef[i][j]:+.3f}" for i in range(len(classes))) + " |")
    if appendix_lines:   # 2026-10-03新增（路九）：guard-band、事件級、上車路徑檢查附錄
        L += [""] + list(appendix_lines)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n")


def main():
    from ml.multi_dataset import DEFAULT_FL3D_ANNOTATIONS, DEFAULT_SOURCES, build_windows, validate_sources
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=",".join(DEFAULT_SOURCES), help="逗號分隔：uta,nitymed_fl3d,nitymed,yawdd,dmd,dmd_distraction（nitymed 與 nitymed_fl3d 互斥；缺資料夾自動跳過）")
    ap.add_argument("--out", default="models")
    ap.add_argument("--dataset-weight-power", type=float, default=DEFAULT_DATASET_WEIGHT_POWER,
                    help="資料集權重 (1/n_dataset)^p 的 p：0.5＝開根號（預設）、1＝各資料集總權重相等、0＝關閉")
    ap.add_argument("--deploy", action="store_true",
                    help="覆蓋線上載入的 models/fatigue_stats_lr.json（預設只寫 fatigue_stats_lr.candidate.json）")
    ap.add_argument("--distraction-annotations", default=None, help="DMD distraction 標註根目錄（預設 ~/Downloads/staged/dmd_distraction）")
    ap.add_argument("--fl3d-annotations", default=None, help="FL3D annotations_all.json（預設 ~/Downloads/FL3D/classification_frames/annotations_all.json）")
    ap.add_argument("--reference", choices=("awake2s", "whole", "first2s"), default="awake2s",
                    help="2026-10-03（路九）：資料集基準。awake2s＝標註找第一段連續 >= 2 秒清醒區間、取其前 2 秒（預設、主評估、上車可得）；"
                         "whole＝整片可信幀百分位（用到整片資訊、非上車可得，只對照）；first2s＝CSV 開頭 2 秒校正值（對照）")
    ap.add_argument("--no-compare", action="store_true", help="2026-10-03（路九）：不跑三模式並列與附錄（預設會跑，只影響報告，不影響模型）")
    ap.add_argument("--report", default="ml/reports/stats_lr_model.md")
    # 2026-10-03新增（路八）：訓練前必須有「新鮮的」資料驗證結果；FAIL 的檔案不納入；--skip-validation 強制（報告標記）
    ap.add_argument("--validation", default=None, help="資料驗證結果 json（預設 ml/reports/dataset_validation.json，由 python -m ml.validate_dataset 產生）")
    ap.add_argument("--skip-validation", action="store_true", help="略過驗證閘門強制訓練（不建議；報告會標記「未驗證」）")
    ap.add_argument("--dmd-annotations", default=None, help="DMD OpenLABEL 標註根目錄（預設 ~/Downloads/staged/dmd）")
    a = ap.parse_args()
    head, dirty, diff_sha = git_state()
    try:
        check_deploy_allowed(a.deploy, dirty)       # fix round 1：dirty 工作樹不能部署（放在最前面，不浪費訓練時間）
    except SystemExit as e:
        ap.error(str(e))
    if a.skip_validation and a.deploy:   # 2026-10-03新增（路八 監督者）：沒驗證的資料訓出來的模型不准覆蓋線上模型
        ap.error("--skip-validation 不能與 --deploy 同時使用（未驗證的資料不得部署）")
    sources = [s.strip() for s in a.sources.split(",") if s.strip()]
    try:
        validate_sources(sources)   # 2026-10-02新增（路五）：nitymed 與 nitymed_fl3d 互斥
    except ValueError as e:
        ap.error(str(e))
    classes = list(CLASSES)
    # 2026-10-03新增（路八）：閘門放在最前面（不浪費時間先算視窗）。找不到／過期的驗證結果＝直接拒絕；FAIL 檔案收進 exclude
    from ml.multi_dataset import DEFAULT_ROOTS
    from ml.validation_gate import apply_gate_full
    gate = apply_gate_full(a.validation, sources, DEFAULT_ROOTS, skip=a.skip_validation)
    exclude, validation_note = gate["exclude"], gate["note"]
    Xf, y_names, groups, meta = build_windows(sources, classes=classes, annotations_dir=a.dmd_annotations, exclude_files=exclude,
                                                  distraction_annotations_dir=a.distraction_annotations,
                                                  fl3d_annotations=a.fl3d_annotations, reference=a.reference)
    if len(y_names) == 0:
        raise SystemExit("沒有任何可用視窗（資料夾空的或全被跳過）")
    datasets = np.array(meta["dataset"])
    y = np.array([classes.index(c) for c in y_names])
    K = len(classes)
    print(f"視窗 {len(y)}：", {d: int((datasets == d).sum()) for d in sorted(set(datasets.tolist()))})

    results = {"lr": grouped_cv(Xf, y, groups, datasets, fit_lr, K, power=a.dataset_weight_power), "gbt": grouped_cv(Xf, y, groups, datasets, fit_gbt, K, power=a.dataset_weight_power)}
    loso_uta = dmd_only = None
    u = datasets == "uta"
    if u.any() and len(set(groups[u].tolist())) >= 2:
        loso_uta = {n: loso_subset(Xf[u], y[u], groups[u], f, K) for n, f in (("lr", fit_lr), ("gbt", fit_gbt))}
    d = np.isin(datasets, DMD_DATASETS)   # 2026-10-02（路四）：兩個 DMD 子集合併評估
    if d.any() and len(set(groups[d].tolist())) >= 2 and len(set(y[d].tolist())) >= 2:
        dmd_only = {n: grouped_cv(Xf[d], y[d], groups[d], datasets[d], f, K, power=a.dataset_weight_power) for n, f in (("lr", fit_lr), ("gbt", fit_gbt))}

    # 2026-10-02新增（路五）：FL3D holdout（跨駕駛）與乾淨標籤合併子集（dmd＋nitymed_fl3d）
    fl3d_holdout = clean_subset = None
    if (datasets == "nitymed_fl3d").any():
        ann = Path(a.fl3d_annotations) if a.fl3d_annotations else DEFAULT_FL3D_ANNOTATIONS
        try:
            fl3d_holdout = fl3d_holdout_eval(Xf, y, groups, datasets, load_fl3d_holdout_videos(ann), K)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"FL3D holdout 略過：{e}")
        cs = np.isin(datasets, ("dmd", "nitymed_fl3d"))
        if (datasets == "dmd").any() and len(set(groups[cs].tolist())) >= 2:
            clean_subset = {n: grouped_cv(Xf[cs], y[cs], groups[cs], datasets[cs], f, K, power=a.dataset_weight_power) for n, f in (("lr", fit_lr), ("gbt", fit_gbt))}

    # 2026-10-03新增（路九）：三基準模式並列（同一個 evaluate_reference_mode）、附錄 A／B／C（guard-band、事件級、上車路徑檢查）
    mode_lines = appendix = None
    ann_path = Path(a.fl3d_annotations) if a.fl3d_annotations else DEFAULT_FL3D_ANNOTATIONS
    if not a.no_compare and (datasets == "nitymed_fl3d").any():
        from ml.route9_eval import appendix_lines, onboard_lines, run_mode_comparison
        try:
            hv = load_fl3d_holdout_videos(ann_path)
        except (OSError, ValueError, json.JSONDecodeError):
            hv = set()
        modes = (a.reference,) + tuple(m for m in ("awake2s", "whole", "first2s") if m != a.reference)
        cmp_res, cmp_built = run_mode_comparison(
            sources, classes, dict(annotations_dir=a.dmd_annotations, exclude_files=exclude, distraction_annotations_dir=a.distraction_annotations,
                                   fl3d_annotations=a.fl3d_annotations), hv, K, a.dataset_weight_power, modes=modes, primary=a.reference)
        mode_lines = write_mode_comparison(cmp_res, primary=a.reference)
        if a.reference in cmp_res:
            appendix = appendix_lines(cmp_res[a.reference], cmp_built[a.reference], classes)
            appendix += [""] + onboard_lines(cmp_built[a.reference], classes, hv, ann_path, K, a.dataset_weight_power)
        for name, r in cmp_res.items():
            print("MODE", name, _fmt(r["cv_all"]), "holdout", _fmt(r["holdout"]["lr"]) if r["holdout"] else "n/a",
                  (f"[{r['holdout']['lr']['ci90'][0]:.3f}, {r['holdout']['lr']['ci90'][1]:.3f}]" if r["holdout"] and r["holdout"]["lr"].get("ci90") else ""))

    holdout_missing = None
    if (datasets == "nitymed_fl3d").any():
        try:
            official = load_fl3d_holdout_videos(Path(a.fl3d_annotations) if a.fl3d_annotations else DEFAULT_FL3D_ANNOTATIONS)
            holdout_missing = holdout_missing_reasons(official, groups, meta)
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    # 最終模型：LR，全部資料（同樣套用樣本權重）
    w_all = compute_sample_weights(y, datasets, K, a.dataset_weight_power)
    weights = dataset_weight_summary(y, datasets, K, a.dataset_weight_power)
    sc, clf = fit_lr(Xf, y, w_all)
    dmd_final = None
    if d.any():
        pr = _predict(sc, clf, Xf[d])
        dmd_final = {"all": metrics(y[d], pr, K),
                     "by_group": {g: metrics(y[d][groups[d] == g], pr[groups[d] == g], K) for g in sorted(set(groups[d].tolist()))}}
    cv_summary = {"lr": {"all": results["lr"]["all"], "by_dataset": results["lr"]["by_dataset"]},
                  "gbt": {"all": results["gbt"]["all"], "by_dataset": results["gbt"]["by_dataset"]}}
    data_summary = {"sources": sources, "missing_sources": meta["missing_sources"],
                    "windows": {ds: int((datasets == ds).sum()) for ds in sorted(set(datasets.tolist()))},
                    "files": len(meta["used"]), "skipped": len(meta["skipped"]), "sample_weights": weights}
    model = model_dict(sc, clf, classes, cv_summary, sorted(set(groups.tolist())), data_summary)
    # 2026-10-03新增（路八 fix round 1，I5）：模型可追溯到「用了哪一版驗證、有沒有跳過、排除了什麼、人工裁定檔是哪一版」
    model["meta"] = provenance_meta(gate, exclude, a.reference, sources, git_head=head, awake_excluded=meta.get("awake_excluded", []),
                                  git_dirty=dirty, code_diff_sha256=diff_sha,
                                  training_files_sha256=training_files_digest(sorted(set(meta["file"].tolist())), Path(__file__).resolve().parent.parent))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_path = model_output_path(out, a.deploy)
    model_path.write_text(json.dumps(model, ensure_ascii=False, indent=1))

    # GBT 只有在 DMD 子集 >=3 個 group、>=2 類、且贏 LR 至少 0.05 才另存；不改上車載入順序（控制者決定）
    # 2026-10-02（路四 fix1）：只在 dmd_only 有算（DMD 兩子集合併 >=2 group 且 >=2 類）時才比較；否則直接宣告不足
    if dmd_only:
        export, gbt_decision = gbt_export_decision(
            dmd_only["lr"]["all"]["balanced_acc"], dmd_only["gbt"]["all"]["balanced_acc"],
            n_groups=len(set(groups[d].tolist())), n_classes=len(set(y[d].tolist())))
        if export:
            import joblib
            _, gclf = fit_gbt(Xf, y, w_all)
            joblib.dump({"model": gclf, "classes": classes, "feature_names": FEATURE_NAMES}, out / "fatigue_stats_gbt.joblib")
    else:
        gbt_decision = "DMD 子集 group／類別不足（或沒有 DMD 資料），無法判斷；部署維持 LR。"
    report_path = DEPLOY_REPORT if a.deploy else Path(a.report)   # fix round 1：部署時重產正式報告 stats_lr_model.md（內容來自這次部署的訓練）
    write_report_multi(report_path, classes=classes, meta=meta, y=y, groups=groups, datasets=datasets, results=results,
                       loso_uta=loso_uta, dmd_only=dmd_only, gbt_decision=gbt_decision, model_path=model_path,
                       coef=np.array(model["coef"]), argv_sources=sources, weights=weights, dmd_final=dmd_final, power=a.dataset_weight_power,
                       fl3d_holdout=fl3d_holdout, clean_subset=clean_subset, validation_note=validation_note,
                       reference=a.reference, holdout_missing=holdout_missing, mode_lines=mode_lines, appendix_lines=appendix)
    for n in ("lr", "gbt"):
        print(n.upper(), "all", _fmt(results[n]["all"]), {k: _fmt(v) for k, v in results[n]["by_dataset"].items()})
    print(gbt_decision)
    if fl3d_holdout:
        # 2026-10-02修正：holdout 字典除了 lr／gbt 指標還有混淆矩陣等非指標項，只印有 balanced_acc 的
        print("FL3D holdout", {n: _fmt(m) for n, m in fl3d_holdout.items() if isinstance(m, dict) and "balanced_acc" in m})
    if clean_subset:
        print("clean subset", {n: _fmt(clean_subset[n]["all"]) for n in ("lr", "gbt")})


if __name__ == "__main__":
    main()
