"""Tests for visible-light RGB enhancement."""

import cv2
import numpy as np
import pytest

from src.utils.camera import CameraManager


def test_dim_rgb_is_brightened_without_changing_shape_or_type():
    camera = CameraManager(low_light_threshold=70.0, low_light_target=88.0)
    frame = np.full((120, 160, 3), (18, 25, 32), dtype=np.uint8)
    cv2.rectangle(frame, (55, 35), (105, 90), (32, 42, 55), -1)

    enhanced = camera.prepare_rgb(frame)

    assert enhanced.shape == frame.shape
    assert enhanced.dtype == np.uint8
    assert camera.low_light_active
    assert np.median(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)) > 55


def test_bright_rgb_is_not_modified():
    camera = CameraManager(low_light_threshold=70.0)
    frame = np.full((120, 160, 3), 140, dtype=np.uint8)

    enhanced = camera.prepare_rgb(frame)

    assert not camera.low_light_active
    assert enhanced is frame


def test_low_light_enhancement_can_be_disabled():
    camera = CameraManager(enable_low_light_enhancement=False)
    frame = np.full((120, 160, 3), 15, dtype=np.uint8)

    enhanced = camera.prepare_rgb(frame)

    assert not camera.low_light_active
    assert enhanced is frame


def test_low_light_configuration_is_validated():
    with pytest.raises(ValueError):
        CameraManager(low_light_threshold=300)
    with pytest.raises(ValueError):
        CameraManager(low_light_target=0)


# 2026-10-02合併（0924加強版）：確認沒裝 pyrealsense2（Mac 常態）時，
# auto 模式會安靜退回 OpenCV，realsense 模式則明確回報失敗而不是丟例外
def test_missing_pyrealsense2_falls_back_cleanly(monkeypatch):
    import sys
    from src.utils.camera import CameraManager

    # 把 pyrealsense2 的匯入強制變成 ImportError（None 放進 sys.modules 即可）
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    auto_cam = CameraManager(backend="auto")
    assert auto_cam._initialize_realsense() is False
    strict_cam = CameraManager(backend="realsense")
    assert strict_cam.initialize() is False
