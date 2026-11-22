"""RK3588 NPU drop-in replacement for MediaPipe FaceLandmarker using rknn-toolkit-lite2.

Runs BlazeFace short-range (128x128) + FaceLandmarker v2 (256x256, 478 landmarks)
on the RK3588 3-core NPU via FP16 .rknn models extracted from face_landmarker.task.
Outputs the exact same 478 normalized (x, y, z) landmark order as MediaPipe.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class _LandmarkPoint:
    x: float
    y: float
    z: float


@dataclass
class _FaceLandmarkerResult:
    face_landmarks: List[List[_LandmarkPoint]]
    face_blendshapes: Optional[List] = None


def _build_blazeface_anchors() -> np.ndarray:
    """Standard MediaPipe BlazeFace short-range 128x128 anchors (512 + 384 = 896)."""
    anchors = []
    for stride, count in ((8, 2), (16, 6)):
        grid = 128 // stride
        for y in range(grid):
            cy = (y + 0.5) / grid
            for x in range(grid):
                cx = (x + 0.5) / grid
                for _ in range(count):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


class RknnFaceLandmarker:
    """Drop-in replacement for mediapipe.tasks.python.vision.FaceLandmarker on RK3588 NPU."""

    def __init__(
        self,
        detector_rknn: Path,
        landmarks_rknn: Path,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
    ):
        from rknnlite.api import RKNNLite

        self._min_det_conf = min_face_detection_confidence
        self._min_pres_conf = min_face_presence_confidence
        self._anchors = _build_blazeface_anchors()
        self._tracked_roi: Optional[Tuple[float, float, float, float]] = None  # (cx, cy, size_px, angle_rad)

        self._det = RKNNLite(verbose=False)
        if self._det.load_rknn(str(detector_rknn)) != 0:
            raise RuntimeError(f"Failed to load RKNN detector: {detector_rknn}")
        if self._det.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
            raise RuntimeError("Failed to init RKNN detector runtime on RK3588 NPU")

        self._lm = RKNNLite(verbose=False)
        if self._lm.load_rknn(str(landmarks_rknn)) != 0:
            raise RuntimeError(f"Failed to load RKNN landmarks: {landmarks_rknn}")
        if self._lm.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
            raise RuntimeError("Failed to init RKNN landmarks runtime on RK3588 NPU")

        logger.info("RknnFaceLandmarker initialized on RK3588 3-core NPU")

    def _detect_face_roi(self, rgb: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        """Run BlazeFace 128x128 on NPU and return (cx, cy, size_px, angle_rad) in pixel coords."""
        h, w = rgb.shape[:2]
        scale = min(128.0 / w, 128.0 / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (128 - nw) // 2
        pad_y = (128 - nh) // 2
        canvas = np.zeros((128, 128, 3), dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)

        outs = self._det.inference(inputs=[canvas[np.newaxis, ...]], data_format="nhwc")
        raw_boxes = outs[0][0]   # (896, 16)
        raw_scores = outs[1][0, :, 0]  # (896,)

        scores = _sigmoid(raw_scores)
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) < self._min_det_conf:
            return None

        ax, ay = self._anchors[best_idx]
        b = raw_boxes[best_idx]
        cx_128 = ax * 128.0 + b[0]
        cy_128 = ay * 128.0 + b[1]
        bw_128 = b[2]
        bh_128 = b[3]

        # Keypoints 0 (right eye) and 1 (left eye) for face roll alignment
        re_x = ax * 128.0 + b[4]
        re_y = ay * 128.0 + b[5]
        le_x = ax * 128.0 + b[6]
        le_y = ay * 128.0 + b[7]
        angle = math.atan2(le_y - re_y, le_x - re_x)

        cx = (cx_128 - pad_x) / scale
        cy = (cy_128 - pad_y) / scale
        size_px = max(bw_128, bh_128) / scale * 1.55
        if size_px < 16.0:
            return None
        return (cx, cy, size_px, angle)

    def _run_landmarks(
        self, rgb: np.ndarray, roi: Tuple[float, float, float, float]
    ) -> Optional[List[_LandmarkPoint]]:
        h, w = rgb.shape[:2]
        cx, cy, size_px, angle = roi
        angle_deg = math.degrees(angle)
        scale = 256.0 / max(size_px, 1.0)

        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
        M[0, 2] += 128.0 - cx
        M[1, 2] += 128.0 - cy

        crop = cv2.warpAffine(
            rgb, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        outs = self._lm.inference(inputs=[crop[np.newaxis, ...]], data_format="nhwc")
        raw_lm = outs[0].reshape(-1, 3)  # (478, 3)
        raw_pres = float(outs[1].reshape(-1)[0])
        # MediaPipe FaceLandmarker v2 outputs either logit or probability; handle both safely
        pres = raw_pres if 0.0 <= raw_pres <= 1.0 else float(_sigmoid(np.array([raw_pres], dtype=np.float32))[0])
        if pres < self._min_pres_conf:
            return None

        inv_M = cv2.invertAffineTransform(M)
        pts_xy = raw_lm[:, :2]  # in [0, 256]
        ones = np.ones((pts_xy.shape[0], 1), dtype=np.float32)
        hom = np.concatenate([pts_xy, ones], axis=1)
        orig_xy = hom @ inv_M.T  # (478, 2) in original image pixel coords

        xs = orig_xy[:, 0] / float(w)
        ys = orig_xy[:, 1] / float(h)
        zs = raw_lm[:, 2] / (256.0 * (w / max(size_px, 1.0)))

        # Update tracked ROI for next frame directly from landmarks (skip detector next frame!)
        min_x, max_x = float(np.min(orig_xy[:, 0])), float(np.max(orig_xy[:, 0]))
        min_y, max_y = float(np.min(orig_xy[:, 1])), float(np.max(orig_xy[:, 1]))
        next_cx = 0.5 * (min_x + max_x)
        next_cy = 0.5 * (min_y + max_y)
        next_size = max(max_x - min_x, max_y - min_y) * 1.5
        # Eye outer corners: right eye outer 33, left eye outer 263
        next_angle = math.atan2(
            float(orig_xy[263, 1] - orig_xy[33, 1]),
            float(orig_xy[263, 0] - orig_xy[33, 0]),
        )
        self._tracked_roi = (next_cx, next_cy, max(next_size, 32.0), next_angle)

        return [_LandmarkPoint(float(xs[i]), float(ys[i]), float(zs[i])) for i in range(raw_lm.shape[0])]

    def detect(self, image) -> _FaceLandmarkerResult:
        """Accept either an RGB numpy array or mediapipe.Image."""
        rgb = image.numpy_view() if hasattr(image, "numpy_view") else image
        if rgb is None or rgb.size == 0:
            return _FaceLandmarkerResult(face_landmarks=[])

        landmarks = None
        if self._tracked_roi is not None:
            landmarks = self._run_landmarks(rgb, self._tracked_roi)
            if landmarks is None:
                self._tracked_roi = None

        if landmarks is None:
            roi = self._detect_face_roi(rgb)
            if roi is not None:
                landmarks = self._run_landmarks(rgb, roi)

        return _FaceLandmarkerResult(face_landmarks=[landmarks] if landmarks is not None else [])

    def close(self) -> None:
        for model in (self._det, self._lm):
            try:
                model.release()
            except Exception:
                pass
