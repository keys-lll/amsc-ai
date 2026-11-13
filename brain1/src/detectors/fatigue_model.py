"""1D-CNN 定義與存／讀：訓練（ml/train_fatigue.py）與推論（fatigue_classifier.py）共用。"""

import json
from pathlib import Path

import torch
from torch import nn


class FatigueCNN(nn.Module):
    # 2026-10-02新增（設計文件§2.1）：把 3 秒的特徵曲線當成一段「訊號」，
    # 用一維卷積找局部模式（例如 EAR 連續下墜、MAR 隆起），全域平均池化後分四類。
    # 刻意很小（約 1.2 萬參數（實際 12,228）），CPU 幾分鐘訓練完、推論不到 1 ms
    def __init__(self, n_features: int = 9, n_classes: int = 4, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, padding=2), nn.BatchNorm1d(hidden * 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 進來是 (batch, 時間, 特徵)，Conv1d 要 (batch, 特徵, 時間)
        return self.net(x.transpose(1, 2))


def save_bundle(model: FatigueCNN, meta: dict, model_path: Path, meta_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_bundle(model_path: Path, meta_path: Path) -> tuple[FatigueCNN, dict]:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    model = FatigueCNN(n_features=len(meta["feature_columns"]), n_classes=len(meta["classes"]))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model, meta
