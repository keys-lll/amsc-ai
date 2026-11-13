"""訓練 1D-CNN、跟 baseline 比、存模型與報告。執行：.venv/bin/python -m ml.train_fatigue"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

from ml.dataset import build_window_dataset, load_recordings, split_by_person
from ml.windowing import baseline_label, window_is_trustworthy
from src.detectors.fatigue_features import CLASSES, FEATURE_COLUMNS, STRIDE_FRAMES, WINDOW_FRAMES
from src.detectors.fatigue_model import FatigueCNN, save_bundle

FLAG_COLUMNS = [FEATURE_COLUMNS.index(n) for n in ("eye_available", "mouth_available", "pose_available")]


def _normalisation(X_train: np.ndarray):
    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-6
    mean[FLAG_COLUMNS] = 0.0   # 旗標本來就是 0/1，不正規化
    std[FLAG_COLUMNS] = 1.0
    return mean, std


def _predict(model, X: np.ndarray, mean, std) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.tensor((X - mean) / std, dtype=torch.float32))
    return logits.argmax(dim=1).numpy()


def _matrix_md(matrix) -> list[str]:
    lines = ["| 真實＼預測 | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for label, row in zip(CLASSES, matrix):
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    return lines


def train(X, y, groups, *, mar_ref=None, epochs=30, seed=42, out_dir=Path("models"), report_path=Path("ml/reports/fatigue_eval.md"),
          batch_size=64, lr=1e-3) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_idx, val_idx, test_idx = split_by_person(groups, seed=seed)
    mean, std = _normalisation(X[train_idx])

    def tensor(idx):
        return (torch.tensor((X[idx] - mean) / std, dtype=torch.float32), torch.tensor(y[idx], dtype=torch.long))

    x_tr, y_tr = tensor(train_idx)
    x_va, y_va = tensor(val_idx)

    # 類別權重：某一類視窗少（例如打哈欠只有幾分鐘）時，不讓模型靠「全猜 normal」混過去
    counts = np.bincount(y[train_idx], minlength=len(CLASSES)).astype(float)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) / len(CLASSES), dtype=torch.float32)

    model = FatigueCNN(n_features=X.shape[-1], n_classes=len(CLASSES))
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    # 2026-10-02修正（計畫 3 最終審查 I-1）：只對「資料裡真的有的類別」算 macro-F1。
    # 缺類（例如只有 normal／drowsiness 兩類資料時的 yawning／inattention）在四類平均會被算 0 分，
    # 把分數拉低一半，且與兩類平均的 baseline 數字不能比；模型、baseline、checkpoint 選擇全用同一組 labels
    present = sorted(set(y[test_idx].tolist()) | set(y[train_idx].tolist()))
    best_f1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        for start in range(0, len(perm), batch_size):
            batch = perm[start:start + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(x_tr[batch]), y_tr[batch])
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(x_va).argmax(dim=1).numpy()
        val_f1 = f1_score(y[val_idx], val_pred, labels=present, average="macro", zero_division=0)
        print(f"epoch {epoch:3d}  loss {loss.item():.3f}  val macro-F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    # 測試集：模型 vs baseline（同一批視窗）
    y_test = y[test_idx]
    model_pred = _predict(model, X[test_idx], mean, std)
    # 2026-10-02修正（I-2）：baseline 帶入每個視窗的 MAR 分母，才能還原與即時一致的原始 MAR 門檻
    refs = mar_ref[test_idx] if mar_ref is not None else [None] * len(test_idx)
    baseline_pred = np.array([CLASSES.index(baseline_label(w, mar_ref=r)) for w, r in zip(X[test_idx], refs)])
    # 舊版「四類平均、缺類算 0」的數字只留作附註（test_macro_f1）；標題用 present 版本
    test_f1 = f1_score(y_test, model_pred, average="macro", zero_division=0)
    baseline_f1 = f1_score(y_test, baseline_pred, average="macro", zero_division=0)
    test_f1_present = f1_score(y_test, model_pred, labels=present, average="macro", zero_division=0)
    baseline_f1_present = f1_score(y_test, baseline_pred, labels=present, average="macro", zero_division=0)
    present_names = [CLASSES[i] for i in present]
    # 只看可信視窗（照審查者做法）：balanced accuracy 與 drowsy recall，模型 vs baseline
    trust = np.array([window_is_trustworthy(w) for w in X[test_idx]], dtype=bool)
    drowsy = CLASSES.index("drowsiness")

    def trust_stats(pred):
        if not trust.any():
            return float("nan"), float("nan")
        yt, yp = y_test[trust], pred[trust]
        is_d = yt == drowsy
        recall = float((yp[is_d] == drowsy).mean()) if is_d.any() else float("nan")
        return float(balanced_accuracy_score(yt, yp)), recall

    model_bacc, model_drecall = trust_stats(model_pred)
    base_bacc, base_drecall = trust_stats(baseline_pred)
    labels = list(range(len(CLASSES)))
    model_report = classification_report(y_test, model_pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0)
    baseline_report = classification_report(y_test, baseline_pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0)

    meta = {
        "feature_columns": list(FEATURE_COLUMNS), "classes": list(CLASSES),
        "window_frames": WINDOW_FRAMES, "stride_frames": STRIDE_FRAMES,
        "norm_mean": mean.tolist(), "norm_std": std.tolist(),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "val_macro_f1": float(best_f1),  # 2026-10-02修正（I-1）：已改成 present-classes 版
        "present_classes": present_names,
        "test_macro_f1_present": float(test_f1_present), "baseline_test_macro_f1_present": float(baseline_f1_present),
        "test_macro_f1": float(test_f1), "baseline_test_macro_f1": float(baseline_f1),  # 舊：四類平均、缺類算 0，僅作附註
        "trustworthy_test_windows": int(trust.sum()),
        "trustworthy_balanced_accuracy": model_bacc, "baseline_trustworthy_balanced_accuracy": base_bacc,
        "trustworthy_drowsy_recall": model_drecall, "baseline_trustworthy_drowsy_recall": base_drecall,
        "n_windows_train": int(len(train_idx)), "n_windows_val": int(len(val_idx)), "n_windows_test": int(len(test_idx)),
        "people_train": sorted(set(groups[train_idx].tolist())), "people_val": sorted(set(groups[val_idx].tolist())),
        "people_test": sorted(set(groups[test_idx].tolist())), "epochs": epochs, "seed": seed,
    }
    out_dir = Path(out_dir)
    save_bundle(model, meta, out_dir / "fatigue_cnn.pt", out_dir / "fatigue_cnn.json")

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join([
        "# 大腦① 駕駛狀態分類器評估（模型 vs baseline）", "",
        f"- 訓練時間：{meta['trained_at']}；視窗 {WINDOW_FRAMES} 幀／stride {STRIDE_FRAMES}；epochs {epochs}",
        f"- 視窗數：train {len(train_idx)}／val {len(val_idx)}／test {len(test_idx)}（**照人切分**）",
        f"- 人：train {meta['people_train']}；val {meta['people_val']}；test {meta['people_test']}",
        f"- **測試集 macro-F1（只算資料裡有的類別 {present_names}）：模型 {test_f1_present:.3f} vs baseline（門檻＋計時）{baseline_f1_present:.3f}**",
        f"- 附註（舊算法）：四類 macro-F1 缺類算 0 → 模型 {test_f1:.3f} vs baseline {baseline_f1:.3f}；此數字被缺類拉低，兩類與四類不能互比，僅供對照。", "",
        "## 只看可信視窗（window_is_trustworthy）的結果",
        f"- 測試視窗 {int(trust.sum())}／{len(test_idx)} 個可信（訓練資料預設已濾掉不可信視窗，所以通常等於全部）",
        f"- balanced accuracy：模型 {model_bacc:.3f} vs baseline {base_bacc:.3f}",
        f"- drowsy recall：模型 {model_drecall:.3f} vs baseline {base_drecall:.3f}", "",
        "## 模型（1D-CNN）", "```", model_report, "```", "### 混淆矩陣", *_matrix_md(confusion_matrix(y_test, model_pred, labels=labels)), "",
        "## Baseline（現有門檻＋計時規則）", "```", baseline_report, "```", "### 混淆矩陣", *_matrix_md(confusion_matrix(y_test, baseline_pred, labels=labels)), "",
    ]), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="ml/data/features")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out", default="models")
    parser.add_argument("--report", default="ml/reports/fatigue_eval.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    recordings = load_recordings(Path(args.features))
    X, y, groups, mar_ref = build_window_dataset(recordings)
    print(f"錄影段 {len(recordings)}；視窗 {len(X)}；人 {sorted(set(groups.tolist()))}")
    for ci, name in enumerate(CLASSES):
        print(f"  {name}: {(y == ci).sum()} 個視窗")
    meta = train(X, y, groups, epochs=args.epochs, seed=args.seed, out_dir=Path(args.out), report_path=Path(args.report), mar_ref=mar_ref)
    print(f"test macro-F1（{meta['present_classes']}）模型 {meta['test_macro_f1_present']:.3f} vs baseline {meta['baseline_test_macro_f1_present']:.3f}")


if __name__ == "__main__":
    main()
