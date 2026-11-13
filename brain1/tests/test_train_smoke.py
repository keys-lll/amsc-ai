"""合成資料煙霧測試：驗證訓練流程與模型能遠勝隨機亂猜。"""

import json

import numpy as np
import torch

from ml.train_fatigue import train
from src.detectors.fatigue_features import CLASSES
from src.detectors.fatigue_model import FatigueCNN, load_bundle


def _synthetic(n_per_class=40, people=("a", "b", "c", "d", "e")):
    # 用簡單可分的假曲線：每類把某一欄拉開，模型幾個 epoch 就該學得到
    rng = np.random.default_rng(0)
    X, y, g = [], [], []
    for ci, _ in enumerate(CLASSES):
        for k in range(n_per_class):
            w = rng.normal(0, 0.05, size=(90, 9))
            w[:, 0:2] += 1.0; w[:, 2] += 1.0; w[:, 6:9] = 1.0
            if ci == 1: w[:, 0:2] -= 0.7
            if ci == 2: w[:, 2] += 2.0
            if ci == 3: w[:, 4] += 40.0
            X.append(w); y.append(ci); g.append(people[k % len(people)])
    return np.stack(X), np.array(y), np.array(g)


def test_forward_shape():
    # 驗證模型輸入輸出形狀及參數規模
    model = FatigueCNN()
    out = model(torch.zeros(5, 90, 9))
    assert out.shape == (5, 4)
    assert sum(p.numel() for p in model.parameters()) < 100_000


def test_train_writes_bundle_and_report_and_beats_chance(tmp_path):
    # 完整訓練流程：合成資料 → 模型與 baseline 並跑 → 驗證模型打敗 baseline 且報告齊全
    X, y, g = _synthetic()
    result = train(X, y, g, epochs=5, seed=0, out_dir=tmp_path, report_path=tmp_path / "eval.md")
    assert (tmp_path / "fatigue_cnn.pt").exists() and (tmp_path / "fatigue_cnn.json").exists()
    meta = json.loads((tmp_path / "fatigue_cnn.json").read_text())
    assert meta["classes"] == list(CLASSES) and len(meta["norm_mean"]) == 9
    assert result["test_macro_f1"] > 0.5
    model, loaded_meta = load_bundle(tmp_path / "fatigue_cnn.pt", tmp_path / "fatigue_cnn.json")
    assert loaded_meta["val_macro_f1"] == meta["val_macro_f1"]
    report = (tmp_path / "eval.md").read_text(encoding="utf-8")
    assert "baseline" in report.lower() and "混淆矩陣" in report


def test_headline_f1_uses_present_classes_only_and_report_has_trustworthy_section(tmp_path):
    # 2026-10-02修正（計畫 3 最終審查 I-1）：資料裡只有 2 類時，標題 macro-F1 不能把缺的 2 類當 0 分平均進去
    X, y, g = _synthetic()
    keep = np.isin(y, [0, 1])
    X, y, g = X[keep], y[keep], g[keep]
    mar_ref = np.full(len(X), 0.24)
    meta = train(X, y, g, epochs=5, seed=0, out_dir=tmp_path, report_path=tmp_path / "eval.md", mar_ref=mar_ref)
    assert meta["present_classes"] == ["normal", "drowsiness"]
    assert meta["test_macro_f1_present"] > 0.5
    assert meta["test_macro_f1_present"] >= meta["test_macro_f1"]      # 舊算法會把「被預測卻沒真實樣本」的類別算 0，不會更高
    assert "baseline_test_macro_f1_present" in meta
    report = (tmp_path / "eval.md").read_text(encoding="utf-8")
    assert "可信視窗" in report and "balanced accuracy" in report and "drowsy recall" in report
    assert "缺類算 0" in report
