"""RGB camera abstraction with Intel RealSense and low-light enhancement."""

import os
import logging
from typing import Any, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraManager:
    """Capture RGB frames and enhance usable, dim visible-light images."""

    def __init__(
        self,
        source: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto",
        enable_low_light_enhancement: bool = True,
        low_light_threshold: float = 70.0,
        low_light_target: float = 88.0,
        low_light_clahe_clip_limit: float = 1.6,
    ) -> None:
        backend = os.environ.get("CABIN_CAMERA_BACKEND", backend)
        if backend not in {"auto", "opencv", "realsense", "android"}:
            raise ValueError("backend must be auto, opencv, realsense or android")
        if not 0.0 <= low_light_threshold <= 255.0:
            raise ValueError("low-light threshold must be between 0 and 255")
        if not 1.0 <= low_light_target <= 255.0:
            raise ValueError("low-light target must be between 1 and 255")

        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend
        self.enable_low_light_enhancement = enable_low_light_enhancement
        self.low_light_threshold = float(low_light_threshold)
        self.low_light_target = float(low_light_target)
        self._android_camera = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._rs: Optional[Any] = None
        self._rs_pipeline: Optional[Any] = None
        self._frame_count = 0
        self._backend_name = "uninitialised"
        self._last_brightness = 0.0
        self._low_light_active = False
        self._clahe = cv2.createCLAHE(
            clipLimit=float(low_light_clahe_clip_limit), tileGridSize=(8, 8)
        )

    # 2026-10-03新增（路八 fix round 2）：OpenCV 開檔／開機後丟掉開頭幾幀暖機（自動曝光穩定）。離線抽特徵時這代表
    # CSV 第 i 列＝影片第 i+OPENCV_WARMUP_FRAMES 幀；任何把「影片原始幀號」（DMD／FL3D 標註）對回 CSV 列的程式都必須用這個常數，不可寫死 5。
    OPENCV_WARMUP_FRAMES = 5

    def initialize(self) -> bool:
        """Open the selected RGB backend, preferring RealSense in auto mode."""
        if self.backend == "android":
            from .android_camera import AndroidCamera
            self._android_camera = AndroidCamera()
            self._backend_name = "android"
            return True
        if self.backend in {"auto", "realsense"}:
            try:
                if self._initialize_realsense():
                    return True
            except Exception as exc:
                logger.warning("RealSense initialisation failed: %s", exc)
                self._stop_realsense()
            if self.backend == "realsense":
                logger.error("RealSense backend was requested but is unavailable")
                return False
        return self._initialize_opencv()

    def _initialize_opencv(self) -> bool:
        logger.info("Initialising OpenCV camera (source=%s)", self.source)
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            logger.error("Failed to open camera source: %s", self.source)
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        for _ in range(self.OPENCV_WARMUP_FRAMES):
            self._cap.read()
        self._backend_name = "opencv"
        logger.info(
            "OpenCV RGB camera ready: %dx%d @ %.1f fps",
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._cap.get(cv2.CAP_PROP_FPS),
        )
        return True

    def _initialize_realsense(self) -> bool:
        try:
            import pyrealsense2 as rs
        except ImportError:
            if self.backend == "realsense":
                logger.error("pyrealsense2 is not installed")
            return False

        context = rs.context()
        devices = context.query_devices()
        if len(devices) == 0:
            return False
        pipeline = rs.pipeline(context)
        config = rs.config()
        device = devices[0]
        serial = device.get_info(rs.camera_info.serial_number)
        name = device.get_info(rs.camera_info.name)
        config.enable_device(serial)
        config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )
        profile = pipeline.start(config)

        # Permit longer RGB exposures in dim visible light. IR/depth streams
        # and the projector are deliberately not started.
        color_sensor = profile.get_device().first_color_sensor()
        if color_sensor.supports(rs.option.enable_auto_exposure):
            color_sensor.set_option(rs.option.enable_auto_exposure, 1)
        if color_sensor.supports(rs.option.auto_exposure_priority):
            color_sensor.set_option(rs.option.auto_exposure_priority, 1)
        if color_sensor.supports(rs.option.enable_auto_white_balance):
            color_sensor.set_option(rs.option.enable_auto_white_balance, 1)

        self._rs = rs
        self._rs_pipeline = pipeline
        self._backend_name = "realsense"
        for _ in range(15):
            pipeline.wait_for_frames(5000)
        logger.info(
            "RealSense RGB ready: %s (%s), %dx%d @ %d fps",
            name, serial, self.width, self.height, self.fps,
        )
        return True

    @staticmethod
    def _brightness(frame: np.ndarray) -> float:
        """Measure central luminance without bright edges dominating it."""
        height, width = frame.shape[:2]
        roi = frame[
            height // 6:height * 5 // 6,
            width // 4:width * 3 // 4,
        ]
        return float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))

    def prepare_rgb(self, frame: np.ndarray) -> np.ndarray:
        """Return an edge-preserving, exposure-normalised RGB frame."""
        self._last_brightness = self._brightness(frame)
        self._low_light_active = (
            self.enable_low_light_enhancement
            and self._last_brightness < self.low_light_threshold
        )
        if not self._low_light_active:
            return frame

        # Reduce coloured sensor speckle without blurring facial edges.
        y, cr, cb = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb))
        cr = cv2.GaussianBlur(cr, (5, 5), 0)
        cb = cv2.GaussianBlur(cb, (5, 5), 0)
        y = cv2.bilateralFilter(y, 5, 22, 5)

        median = max(1.0, self._last_brightness)
        gamma = np.log(self.low_light_target / 255.0) / np.log(median / 255.0)
        gamma = float(np.clip(gamma, 0.55, 1.0))
        lut = np.clip(
            ((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0,
            0, 255,
        ).astype(np.uint8)
        y = self._clahe.apply(cv2.LUT(y, lut))
        return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return a BGR frame suitable for display and face analysis."""
        if self._backend_name == "android":
            ret, frame = self._android_camera.read()
            if not ret:
                return False, None
        elif self._backend_name == "realsense":
            try:
                frames = self._rs_pipeline.wait_for_frames(5000)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    return False, None
                frame = np.asanyarray(color_frame.get_data())
            except Exception as exc:
                logger.warning("RealSense RGB frame read failed: %s", exc)
                return False, None
        else:
            if self._cap is None or not self._cap.isOpened():
                return False, None
            ret, frame = self._cap.read()
            if not ret:
                return False, None

        self._frame_count += 1
        return True, self.prepare_rgb(frame)

    def _stop_realsense(self) -> None:
        if self._rs_pipeline is not None:
            try:
                self._rs_pipeline.stop()
            except Exception:
                pass
        self._rs_pipeline = None
        self._rs = None

    def release(self) -> None:
        if self._android_camera is not None:
            self._android_camera.close()
            self._android_camera = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._stop_realsense()
        logger.info("Camera released after %d frames", self._frame_count)

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def is_open(self) -> bool:
        if self._backend_name == "android":
            return self._android_camera is not None and not self._android_camera.closed
        if self._backend_name == "realsense":
            return self._rs_pipeline is not None
        return self._cap is not None and self._cap.isOpened()

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def low_light_active(self) -> bool:
        return self._low_light_active

    @property
    def last_brightness(self) -> float:
        return self._last_brightness

    def __enter__(self) -> "CameraManager":
        self.initialize()
        return self

    def __exit__(self, *_) -> None:
        self.release()
