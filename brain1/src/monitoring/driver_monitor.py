"""
src/monitoring/driver_monitor.py
==================================
Main orchestrator for the Driver Monitoring System.

Ties together the camera, MediaPipe FaceMesh, all detectors,
the alert manager, and the HUD drawing utilities into a single
``DriverMonitor`` class with a clean ``run()`` loop.
"""

import logging
import time
from dataclasses import dataclass, field, replace
from typing import Dict, Any, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config.settings import AppConfig
from src.alerts.alert_manager import AlertManager, AlertType
from src.detectors.eye_detector import EyeDetector
from src.detectors.head_pose_detector import HeadPoseDetector
from src.detectors.mouth_detector import MouthDetector
from src.detectors.fatigue_features import features_from_results
from src.detectors.fatigue_classifier import load_classifier
from src.detectors.fatigue_gauge import FatigueGauge
from src.detectors.gaze import GazeDistractionRule, compute_gaze, merge_gaze_into_pose
from src.monitoring.startup_calibrator import StartupCalibrator
from src.monitoring.detection_quality import (
    DetectionQualityEvaluator,
)
from src.monitoring.hand_occlusion import (
    DetectionAvailability,
    HandOcclusionEvaluator,
)
from src.monitoring.eye_visibility import EyeVisibilityEvaluator
from src.monitoring.face_occlusion import FaceOcclusionEvaluator
from src.monitoring.driver_face_tracker import DriverFaceTracker
from src.monitoring.fatigue_fusion import FatigueFusion
from src.integrations.fatigue_bridge import build_teammate_fatigue
from src.integrations.ai_agent_client import (
    AiAgentClient,
    ContinuousDetectionTimer,
    SENSOR_BLIND_SECONDS,
    SensorBlindnessTracker,
    build_detection_payload,
    build_detection_payload_from_prediction,
    build_sensor_blind_payload,
)
from src.utils.camera import CameraManager
from src.utils import drawing

logger = logging.getLogger(__name__)


class _LegacyLandmarkList:
    """
    2026-09-22 相容轉接器：新版 Tasks API（FaceLandmarker / HandLandmarker）
    回傳的關鍵點是一個 list，但這個檔案以外的所有偵測器程式碼
    （eye_detector.py / mouth_detector.py / head_pose_detector.py /
    hand_occlusion.py）都是照舊版 Solutions API 的介面寫的，
    用 `face_landmarks.landmark[idx]` 這種寫法存取關鍵點。
    這個小類別只做一件事：把新版的 list 包一層 `.landmark` 屬性，
    讓外面看起來還是舊版的格式，其他檔案完全不用改一行。
    """

    __slots__ = ("landmark",)

    def __init__(self, points):
        self.landmark = points


def blink_scores(blendshapes) -> tuple[float, float]:
    """2026-10-03新增（路六A）：從一張臉的 blendshapes（Category 清單）取 eyeBlinkLeft／eyeBlinkRight（0=睜 1=閉）。
    為什麼獨立成純函式：不依賴 MediaPipe 實物就能測；找不到（舊版 mediapipe／模型沒輸出／該臉沒有）一律回 NaN，
    讓下游知道「沒量到」而不是「眼睛睜開(0)」。"""
    left = right = float("nan")
    for c in blendshapes or ():
        if c.category_name == "eyeBlinkLeft":
            left = float(c.score)
        elif c.category_name == "eyeBlinkRight":
            right = float(c.score)
    return left, right


# 2026-10-02合併（0924加強版）：隊友新增的校正幀判定 helper，
# 獨立成純函式所以不依賴 MediaPipe 版本，可直接沿用
def calibration_frame_status(
    availability: DetectionAvailability,
    eye_visibility: Any,
    face_occlusion: Any,
    pose_result: Dict[str, Any],
    upper_face_points: Any,
) -> Tuple[bool, bool]:
    """Return ``(ready, obstructed)`` for strict full-face calibration."""
    eyes_clear = (
        eye_visibility is not None
        and eye_visibility.left_reliable_now
        and eye_visibility.right_reliable_now
    )
    obstructed = (
        availability.hand_over_face
        or not availability.fully_available
        or not eyes_clear
        or (
            face_occlusion is not None
            and face_occlusion.candidate
        )
    )
    ready = (
        not obstructed
        and upper_face_points is not None
        and pose_result.get("quality_valid", False)
    )
    return ready, obstructed


@dataclass
class SessionStats:
    """Accumulated statistics for a monitoring session."""
    start_time: float = field(default_factory=time.monotonic)
    # 2026-10-02修正（T2 審查）：elapsed_seconds 要和 start_time 用同一個時鐘，否則離線會算出荒謬的時間差
    clock: Any = time.monotonic
    total_frames: int = 0
    faces_detected: int = 0
    drowsy_events: int = 0
    yawn_events: int = 0
    distraction_events: int = 0

    # State trackers to count transitions (not per-frame)
    _prev_drowsy: bool = False
    _prev_yawning: bool = False
    _prev_distracted: bool = False

    def update(
        self,
        face_found: bool,
        eye_result: Dict[str, Any],
        mouth_result: Dict[str, Any],
        pose_result: Dict[str, Any],
        reliable: bool = True,
        eye_available: bool = True,
        mouth_available: bool = True,
        pose_available: bool = True,
    ) -> None:
        self.total_frames += 1
        if face_found:
            self.faces_detected += 1
        if not reliable:
            return

        # Count rising edges only (event onset)
        drowsy = eye_result.get("is_drowsy", False) if eye_available else self._prev_drowsy
        yawning = mouth_result.get("is_yawning", False) if mouth_available else self._prev_yawning
        distracted = pose_result.get("is_distracted", False) if pose_available else self._prev_distracted

        if drowsy and not self._prev_drowsy:
            self.drowsy_events += 1
        if yawning and not self._prev_yawning:
            self.yawn_events += 1
        if distracted and not self._prev_distracted:
            self.distraction_events += 1

        self._prev_drowsy = drowsy
        self._prev_yawning = yawning
        self._prev_distracted = distracted

    @property
    def elapsed_seconds(self) -> float:
        return self.clock() - self.start_time

    def summary(self) -> str:
        elapsed = self.elapsed_seconds
        fps = self.total_frames / elapsed if elapsed > 0 else 0
        return (
            f"\n{'='*50}\n"
            f"  SESSION SUMMARY\n"
            f"{'='*50}\n"
            f"  Duration         : {elapsed:.1f}s\n"
            f"  Frames processed : {self.total_frames} ({fps:.1f} fps)\n"
            f"  Frames with face : {self.faces_detected}\n"
            f"  Drowsy events    : {self.drowsy_events}\n"
            f"  Yawn events      : {self.yawn_events}\n"
            f"  Distraction evts : {self.distraction_events}\n"
            f"{'='*50}\n"
        )


class DriverMonitor:
    """
    Real-time driver monitoring system.

    Detects:
        - Drowsiness via Eye Aspect Ratio (EAR)
        - Yawning via Mouth Aspect Ratio (MAR)
        - Inattention via 3-DOF head pose estimation

    Usage::

        monitor = DriverMonitor(AppConfig())
        monitor.run()
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        headless: bool = False,
        clock=time.monotonic,
        feature_sink=None,
    ) -> None:
        # 2026-10-02新增（設計文件§2.1）：三個注入點讓同一套管線能離線跑影片抽特徵——
        # headless 不開視窗、clock 用影片時間（校正與計時才跟即時一致）、
        # feature_sink 每幀把特徵交出去
        self._headless = headless
        self._clock = clock
        self._feature_sink = feature_sink
        self.config = config
        t = config.thresholds
        a = config.alerts
        self._default_ear_threshold = t.ear_threshold
        self._default_mar_threshold = t.mar_threshold

        self._camera = CameraManager(
            source=config.camera.source,
            width=config.camera.width,
            height=config.camera.height,
            fps=config.camera.fps,
            backend=config.camera.backend,
            enable_low_light_enhancement=(
                config.camera.enable_low_light_enhancement
            ),
            low_light_threshold=config.camera.low_light_threshold,
            low_light_target=config.camera.low_light_target,
            low_light_clahe_clip_limit=(
                config.camera.low_light_clahe_clip_limit
            ),
        )
        self._eye_det = EyeDetector(
            t.ear_threshold, t.ear_duration_seconds, t.ear_recovery_seconds,
            t.ear_reopen_margin, t.ear_smoothing_alpha,
            t.single_eye_duration_multiplier,
            t.observation_gap_reset_seconds,
            clock=clock,  # 2026-10-02新增（設計文件§2.1）：離線時用影片時間，不然計時全用牆上時間會亂
        )
        self._mouth_det = MouthDetector(
            t.mar_threshold, t.mar_duration_seconds, t.mar_recovery_seconds,
            t.mar_close_margin, t.mar_smoothing_alpha,
            t.observation_gap_reset_seconds,
            clock=clock,  # 2026-10-02新增（設計文件§2.1）：同上，注入影片時鐘
        )
        self._head_det = HeadPoseDetector(
            t.pitch_threshold, t.yaw_threshold,
            t.roll_threshold, t.head_pose_duration_seconds,
            t.head_pose_recovery_seconds, t.head_pose_hysteresis_degrees,
            t.head_pose_smoothing_alpha, t.max_pose_reprojection_error_ratio,
            t.observation_gap_reset_seconds,
            clock=clock,  # 2026-10-02新增（設計文件§2.1）：同上，注入影片時鐘
        )
        q = config.quality
        self._quality = DetectionQualityEvaluator(
            q.min_face_width_ratio, q.min_face_height_ratio,
            q.edge_margin_ratio, q.min_brightness, q.max_brightness,
            q.min_blur_variance,
        )
        self._hand_occlusion = HandOcclusionEvaluator(
            q.hand_region_overlap_threshold,
            q.min_hand_face_area_ratio,
        )
        self._eye_visibility = EyeVisibilityEvaluator(
            q.eye_min_brightness_ratio,
            q.eye_max_dark_pixel_ratio,
            q.eye_max_glare_pixel_ratio,
            q.eye_visibility_trigger_seconds,
            q.eye_visibility_recovery_seconds,
            clock=clock,  # 2026-10-02修正（T2 審查）：眼睛可見度遲滯也要用影片時間，否則離線 eye_available 與即時不一致
        )
        self._face_occlusion = FaceOcclusionEvaluator(
            q.unknown_occlusion_min_skin_ratio,
            q.unknown_occlusion_chroma_distance,
            q.unknown_occlusion_min_pixels,
            q.unknown_occlusion_max_cool_fraction,
            q.unknown_occlusion_cool_chroma_delta,
            q.unknown_occlusion_trigger_seconds,
            q.unknown_occlusion_recovery_seconds,
            clock=clock,  # 2026-10-02合併（0924加強版）審查：遮擋偵測的 0.3/0.45 秒遲滯也要用注入時鐘，離線與即時才一致
        )
        tracking = config.driver_tracking
        self._driver_face_tracker = DriverFaceTracker(
            tracking.max_center_jump_ratio,
            tracking.min_area_ratio_change,
            tracking.max_area_ratio_change,
            tracking.reacquire_timeout_seconds,
            clock=clock,  # 2026-10-02修正（T2 審查）：換人鎖定逾時也要用影片時間
        )
        self._fatigue_fusion = FatigueFusion(clock=clock)  # 2026-10-02新增（設計文件§2.1）：注入時鐘
        self._alert_mgr = AlertManager(
            enable_audio=a.enable_audio,
            cooldown_seconds=a.cooldown_seconds,
            alert_duration_ms=a.alert_duration_ms,
        )
        self._stats = SessionStats(start_time=clock(), clock=clock)  # 2026-10-02新增（設計文件§2.1）：起點也要用注入的時鐘
        self._ai_agent = AiAgentClient(
            config.ai_agent.endpoint,
            enabled=config.ai_agent.enabled,
            timeout_seconds=config.ai_agent.request_timeout_seconds,
            clock=clock,  # 2026-10-03必修（P4-2）：心跳時間桶跟著注入的時鐘
        )
        # 2026-10-06新增：要不要多帶隊友判斷端規格的 fatigue 物件（見 fatigue_bridge.py）
        self._teammate_fatigue = bool(config.ai_agent.teammate_fatigue)
        self._fatigue_model_enabled = bool(config.fatigue_model.enabled)
        # 2026-10-03必修（P4-1）：臉／眼連續看不到的看門狗計時器，≥3 秒改送 inattention
        self._blind_tracker = SensorBlindnessTracker(clock=clock)
        # 2026-10-02新增（設計文件§2.1）：ML 分類器；模型缺／壞時自動退回門檻路徑，不影響啟動
        self._fatigue_classifier = load_classifier(enabled=config.fatigue_model.enabled)  # 2026-10-02（路二）：優先載統計量LR儀表模型
        # 2026-10-04新增：疲勞儀表合成器（60 秒閉眼趨勢 + 事件峰值）；送出的 fatigue_index 改由它決定，警示時機不受影響
        self._gauge = FatigueGauge(config.fatigue_gauge, clock=clock)
        self._frame_blink = (float("nan"), float("nan"))  # 2026-10-03新增（路六A）：本幀駕駛的眨眼係數
        # 2026-10-05新增（視線規則）：虹膜視線比例＋「視線離開路面」計時規則；基準由 StartupCalibrator 開機 2 秒給
        self._gaze_rule = GazeDistractionRule(
            t.gaze_dx_threshold, t.gaze_dy_threshold, t.gaze_duration_seconds,
            t.gaze_max_head_yaw, t.observation_gap_reset_seconds, clock=clock,
        )
        self._frame_gaze = None   # 本幀的 GazeSample（None＝沒算出來）
        self._gaze_state = None   # 本幀規則輸出（_emit_features 每幀更新一次）
        self._last_prediction = None  # 2026-10-02修正（T5 審查）：本幀 push 的結果
        self._last_ml_payload = None   # 非 stride 幀沿用上一次的 ML payload
        self._current_path = ""        # 目前走哪條路徑，只在切換時寫 log
        self._path_logged_at = {}      # 2026-10-02修正（Minor）：各路徑原因上次寫 log 的時間，60 秒內不重印
        # 2026-10-02修正（計畫 3 最終審查 I-4）：每 10 秒記錄有效 fps，事後才知道視窗跨度是否合理
        self._fps_started_at = clock()
        self._fps_frames = 0
        logger.info(
            "ML gauge: %s",  # 2026-10-02（路二）：模型只當疲勞指數儀表，警示仍由規則決定
            "on" if self._fatigue_classifier.available
            else f"off（{self._fatigue_classifier.fallback_reason}）",
        )
        self._agent_detection_timer = ContinuousDetectionTimer(
            {
                "drowsiness": t.ear_duration_seconds,
                "yawning": t.mar_duration_seconds,
                "inattention": t.head_pose_duration_seconds,
            },
            clock=clock,  # 2026-10-02新增（設計文件§2.1）：同上，注入影片時鐘
        )

        self._calibrator = self._create_calibrator()

        # MediaPipe FaceMesh／Hands：2026-09-22 改用新版 Tasks API
        # （舊版 mp.solutions 在目前這台電腦裝到的 mediapipe 版本已經不存在了）。
        # 模型檔案需要自己下載，放在 brain1/models/ 底下
        import pathlib

        models_dir = pathlib.Path(__file__).resolve().parent.parent.parent / "models"

        # 2026-10-03修正（路六A fix1）：output_face_blendshapes 是新版 mediapipe 才有的參數（requirements 釘 0.10.30 支援）。
        # 為什麼 try/except：萬一環境裝到舊版，直接 TypeError 會讓整個即時系統起不來；
        # 退回「不要 blendshapes」照常運作，只是 CSV 的 blink 欄一律 NaN（驗證實驗用，不影響上車的 9 欄契約）。
        face_kwargs = dict(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(models_dir / "face_landmarker.task")
            ),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=tracking.max_num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        try:
            face_options = mp_vision.FaceLandmarkerOptions(output_face_blendshapes=True, **face_kwargs)
        except TypeError:
            logger.warning("此版 mediapipe 不支援 output_face_blendshapes，改為不輸出；CSV 的 blink 欄將全為 NaN")
            face_options = mp_vision.FaceLandmarkerOptions(**face_kwargs)
        rknn_det = models_dir / "face_detector_rk3588.rknn"
        rknn_lm = models_dir / "face_landmarks_rk3588.rknn"
        self._face_landmarker = None
        import os
        if os.environ.get("USE_RKNN_FACE") == "1" and rknn_det.is_file() and rknn_lm.is_file():
            try:
                from .rknn_face_landmarker import RknnFaceLandmarker
                self._face_landmarker = RknnFaceLandmarker(rknn_det, rknn_lm)
                logger.info("Using RK3588 NPU RknnFaceLandmarker (64 FPS)")
            except Exception as exc:
                logger.warning("RKNN NPU init failed (%s); falling back to CPU MediaPipe", exc)
        if self._face_landmarker is None:
            self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)
        self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(models_dir / "hand_landmarker.task")
                ),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=q.hand_detection_confidence,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=q.hand_tracking_confidence,
            )
        )

    def _create_calibrator(self) -> StartupCalibrator:
        c = self.config.calibration
        return StartupCalibrator(
            duration_seconds=c.duration_seconds,
            min_samples=c.min_samples,
            missing_grace_seconds=c.missing_grace_seconds,
            ear_threshold_ratio=c.ear_threshold_ratio,
            ear_threshold_min=c.ear_threshold_min,
            ear_threshold_max=c.ear_threshold_max,
            mar_threshold_ratio=c.mar_threshold_ratio,
            mar_threshold_min=c.mar_threshold_min,
            mar_threshold_max=c.mar_threshold_max,
            clock=self._clock,  # 2026-10-02新增（設計文件§2.1）：校正的 2 秒要跟著影片時間走
        )

    def _reset_for_new_driver(self) -> None:
        """Discard person-specific state before monitoring a different face."""
        self._eye_det.set_ear_threshold(self._default_ear_threshold)
        self._mouth_det.set_mar_threshold(self._default_mar_threshold)
        self._head_det.clear_calibration()
        self._eye_visibility.reset()
        self._face_occlusion.reset()
        self._fatigue_fusion.reset()
        self._calibrator = self._create_calibrator()
        # 2026-10-02新增（§2.1）：換人了，舊視窗與舊 ML 結果都屬於上一個人，清掉
        self._fatigue_classifier.reset()
        self._gauge.reset()  # 2026-10-04新增：舊駕駛的閉眼歷史與事件峰值不屬於新駕駛
        self._gaze_rule.clear_baseline()  # 2026-10-05新增：看路基準是上一個人的
        self._last_prediction = None
        self._last_ml_payload = None
        logger.info("Driver face changed; restarting personal calibration")

    # Main loop

    def run(self):
        """Start the monitoring loop. Press 'q' to quit.

        2026-10-02新增（設計文件§2.1）：headless 下回傳處理的幀數（int）。
        """
        logger.info("Starting %s v%s", self.config.app_name, self.config.version)

        if not self._camera.initialize():
            logger.error("Cannot open camera — aborting.")
            return 0 if self._headless else None

        try:
            self._loop()
        finally:
            self._shutdown()
        # 2026-10-02新增（設計文件§2.1）：離線抽特徵要知道實際處理了幾幀
        return self._stats.total_frames if self._headless else None

    def _loop(self) -> None:
        empty_eye = {"is_drowsy": False, "avg_ear": 0.0,
                     "left_ear": 0.0, "right_ear": 0.0,
                     "closed_duration_seconds": 0.0,
                     "closure_trigger_seconds": self.config.thresholds.ear_duration_seconds}
        empty_mouth = {"is_yawning": False, "mar": 0.0,
                       "yawn_duration_seconds": 0.0,
                       "yawn_trigger_seconds": self.config.thresholds.mar_duration_seconds}
        empty_pose = {"success": False, "is_distracted": False,
                      "pose_mode": "unavailable",
                      "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                      "distracted_duration_seconds": 0.0,
                      "distraction_trigger_seconds":
                          self.config.thresholds.head_pose_duration_seconds}

        while True:
            ret, frame = self._camera.read_frame()
            if not ret or frame is None:
                self._eye_det.handle_missing_observation()
                self._mouth_det.handle_missing_observation()
                self._head_det.handle_missing_observation()
                self._eye_visibility.pause()
                self._face_occlusion.pause()
                self._calibrator.handle_missing_face()
                if self._camera.backend_name == 'android':
                    last_ts = getattr(self, '_last_android_frame_ts', 0.0)
                    if last_ts > 0.0 and (time.monotonic() - last_ts) > 3.0 and self._gauge.value > 0:
                        self._gauge.reset()
                    if not self._calibrator.is_complete or last_ts == 0.0 or (time.monotonic() - last_ts) > 3.0:
                        self._publish_calibrating_heartbeat()
                if self._headless and self._camera.backend_name != "android":
                    # 2026-10-02新增（設計文件§2.1）：離線跑影片，讀不到幀＝影片結束，
                    # 正常收工，不是攝影機故障（用 break 不用 continue，否則會無窮迴圈）
                    break
                if not self._headless and self._camera.backend_name == "android":
                    last_ts = getattr(self, "_last_android_frame_ts", 0.0)
                    if last_ts == 0.0 or (time.monotonic() - last_ts) > 4.0:
                        if not hasattr(self, "_waiting_frame"):
                            import numpy as _np
                            wf = _np.zeros((480, 640, 3), dtype=_np.uint8)
                            wf[:] = (24, 18, 12)
                            cv2.putText(wf, "AMSC AI - Waiting for Android HMI Camera", (48, 220),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 220, 200), 2, cv2.LINE_AA)
                            cv2.putText(wf, "Listening on :5002/camera/frame", (135, 265),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 210, 140), 2, cv2.LINE_AA)
                            self._waiting_frame = wf
                        cv2.imshow(self.config.display.window_title, self._waiting_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    continue
                logger.warning("Frame read failed — skipping.")
                continue

            self._last_android_frame_ts = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            face_result = self._face_landmarker.detect(mp_image)
            self._hand_tick = getattr(self, "_hand_tick", 0) + 1
            if self._hand_tick % 3 == 1 or not hasattr(self, "_last_hand_result"):
                self._last_hand_result = self._hand_landmarker.detect(mp_image)
            hand_result = self._last_hand_result
            # 用 _LegacyLandmarkList 把新版API的資料包成舊版格式，
            # 讓下面所有程式碼完全不用知道底層換過API
            detected_faces = [
                _LegacyLandmarkList(points) for points in (face_result.face_landmarks or [])
            ]
            multi_hand_landmarks = [
                _LegacyLandmarkList(points) for points in (hand_result.hand_landmarks or [])
            ]
            selection = self._driver_face_tracker.select(detected_faces)
            # 2026-10-03新增（路六A）：駕駛那張臉在 detected_faces 的序號 -> 對應的 blendshapes；
            # 沒選到／沒輸出一律 NaN。存成實例屬性讓 _emit_features 取用（不改它的簽名）
            self._frame_blink = (float("nan"), float("nan"))
            if selection.face is not None:
                for i, f in enumerate(detected_faces):
                    if f is selection.face:
                        shapes = getattr(face_result, "face_blendshapes", None) or []
                        if i < len(shapes):
                            self._frame_blink = blink_scores(shapes[i])
                        break
            if selection.identity_changed:
                self._reset_for_new_driver()
            driver_face = selection.face

            eye_res, mouth_res, pose_res = empty_eye, empty_mouth, empty_pose
            self._frame_gaze = None  # 2026-10-05新增：每幀先清空，只有可信且眼睛可用時才算
            face_found = False
            calibrating = not self._calibrator.is_complete
            features_emitted = False  # 2026-10-02修正（T5 審查）：確保每幀只 push 一次進分類器
            quality = self._quality.no_driver()
            availability = DetectionAvailability()
            degradation_reason = ""
            eye_visibility = None
            face_occlusion = None
            upper_face_points = None
            calibration_ready = False

            if driver_face is not None:
                face_found = True
                landmarks = driver_face
                shape = frame.shape
                quality = self._quality.evaluate(frame, landmarks)

                if quality.is_reliable:
                    try:
                        upper_face_points = self._head_det.extract_upper_face_points(
                            landmarks, shape
                        )
                    except ValueError:
                        upper_face_points = None
                    availability = self._hand_occlusion.evaluate(
                        landmarks, multi_hand_landmarks
                    )
                    if not availability.fully_available:
                        degradation_reason = "Hand is covering a face region"
                    hand_hulls = self._hand_occlusion.usable_hand_hulls(
                        landmarks, multi_hand_landmarks
                    )
                    face_occlusion = self._face_occlusion.evaluate(
                        frame, landmarks, hand_hulls
                    )
                    if face_occlusion.is_occluded:
                        # Face Mesh may hallucinate believable nose/mouth
                        # landmarks on top of a mask.  Do not consume them.
                        availability = replace(
                            availability, mouth=False, nose=False
                        )
                        degradation_reason = face_occlusion.reason
                    elif calibrating and face_occlusion.candidate:
                        # Calibration is intentionally stricter than normal
                        # monitoring: never learn from even a preliminary
                        # obstruction candidate.
                        degradation_reason = face_occlusion.reason
                    eye_visibility = self._eye_visibility.evaluate(frame, landmarks)
                    availability = replace(
                        availability,
                        left_eye=(availability.left_eye
                                  and eye_visibility.left_visible),
                        right_eye=(availability.right_eye
                                   and eye_visibility.right_visible),
                    )
                    if eye_visibility.reason:
                        degradation_reason = eye_visibility.reason
                    elif calibrating and not (
                        eye_visibility.left_reliable_now
                        and eye_visibility.right_reliable_now
                    ):
                        degradation_reason = (
                            "Both eyes must be clearly visible for calibration"
                        )

                    if availability.head_pose:
                        use_hand_mouth_fallback = (
                            not calibrating
                            and self._head_det.has_upper_face_calibration
                            and not availability.mouth
                        )
                        if use_hand_mouth_fallback:
                            candidate_pose = self._head_det.process_upper_face(
                                landmarks, shape,
                                ignore_eye_landmarks=not availability.eye,
                                arrow_origin=(
                                    "nose" if availability.nose else "eyes"
                                ),
                            )
                        else:
                            candidate_pose = self._head_det.process(landmarks, shape)
                        if candidate_pose.get("quality_valid", False):
                            pose_res = candidate_pose
                        else:
                            # Startup calibration can still learn an upper-face
                            # neutral shape when lower-face PnP anchors are hidden.
                            if not (calibrating and upper_face_points is not None):
                                availability = replace(availability, head_pose=False)
                                degradation_reason = candidate_pose.get(
                                    "quality_reason", "Head pose is unstable"
                                )
                                self._head_det.handle_missing_observation()
                    else:
                        self._head_det.handle_missing_observation()

                    # 2026-10-05新增（視線規則）：在「極端頭角暫停 EAR」之前算視線——那道閘（raw |yaw|>25 等）是為了
                    # 眼皮透視變形保護 EAR；虹膜位置在 25～30 度仍可用，頭轉多大不可信改由視線規則自己的 |yaw|>30 判斷。
                    # 手遮眼、眼睛反光／太暗（每眼可見度）照樣不算。
                    if availability.eye:
                        self._frame_gaze = compute_gaze(
                            landmarks, shape,
                            use_left_eye=availability.left_eye,
                            use_right_eye=availability.right_eye,
                        )

                    # Looking steeply upward/downward foreshortens the eyelid
                    # landmarks and can make open eyes look closed. Head pose
                    # remains the trustworthy signal in that geometry.
                    if (
                        pose_res.get("quality_valid", False)
                        and (
                            abs(pose_res.get("raw_pitch", 0.0))
                            > self.config.thresholds.max_ear_pitch_deviation
                            or abs(pose_res.get("raw_yaw", 0.0))
                            > self.config.thresholds.max_ear_yaw_deviation
                            or abs(pose_res.get("raw_roll", 0.0))
                            > self.config.thresholds.max_ear_roll_deviation
                        )
                    ):
                        availability = replace(
                            availability, left_eye=False, right_eye=False
                        )
                        degradation_reason = (
                            "Eye closure paused at an extreme head angle"
                        )

                    if availability.eye:
                        eye_res = self._eye_det.process(
                            landmarks, shape,
                            use_left_eye=availability.left_eye,
                            use_right_eye=availability.right_eye,
                        )
                    else:
                        self._eye_det.handle_missing_observation()

                    if availability.mouth:
                        mouth_res = self._mouth_det.process(landmarks, shape)
                    else:
                        self._mouth_det.handle_missing_observation()

                    # 2026-10-02修正（T5 審查）：特徵提前到這裡交出，讓本幀的
                    # _last_prediction 是最新的（消除一幀落後）；校正中的幀也餵進分類器，
                    # 視窗才跟訓練時「每一幀都在」一致（校正完成時會 reset，見 _apply_calibration）
                    self._emit_features(
                        face_found, eye_res, mouth_res, pose_res, availability, quality.is_reliable
                    )
                    features_emitted = True
                    # 2026-10-02合併（0924加強版）：校正「就緒／被遮擋」改用隊友的
                    # calibration_frame_status，因為它把口罩、眼睛不清楚也算進去，
                    # 避免用被遮住的臉學到錯的個人基準線
                    calibration_ready, calibration_obstructed = (
                        calibration_frame_status(
                            availability,
                            eye_visibility,
                            face_occlusion,
                            pose_res,
                            upper_face_points,
                        )
                    )
                    if calibrating:
                        if calibration_ready:
                            calibration_pose = {
                                **pose_res,
                                "upper_face_points": upper_face_points,
                            }
                            gaze = self._frame_gaze
                            if self._calibrator.observe(
                                eye_res, mouth_res, calibration_pose,
                                use_eye=True,
                                use_mouth=True,
                                use_pose=True,
                                gaze=None if gaze is None else (gaze.h, gaze.v),  # 2026-10-05新增：看路基準
                            ):
                                self._apply_calibration()
                        else:
                            if calibration_obstructed:
                                self._calibrator.reject_obstructed_face()
                            else:
                                self._calibrator.handle_missing_face()
                        self._publish_calibrating_heartbeat()
                    else:
                        # 2026-10-02新增（設計文件§2.1）：headless 不觸發警報（離線不該響聲音）
                        if availability.eye and eye_res["is_drowsy"] and not self._headless:
                            self._alert_mgr.trigger(AlertType.DROWSINESS)
                        if (
                            availability.mouth
                            and self._fatigue_fusion.observe(
                                mouth_res["is_yawning"], eye_res["is_drowsy"]
                            )
                            and not self._headless
                        ):
                            self._alert_mgr.trigger(AlertType.YAWNING)
                        # 2026-10-05新增（視線規則）：頭轉 OR 視線離開路面 → 同一個 inattention（頭轉成立時以頭轉為準）
                        payload_pose, payload_pose_ok = merge_gaze_into_pose(
                            pose_res, availability.head_pose, self._gaze_state
                        )
                        if payload_pose_ok and payload_pose["is_distracted"] and not self._headless:
                            self._alert_mgr.trigger(AlertType.HEAD_POSE)

                        # 2026-10-02新增（§2.1）：模型可信就用模型的結果，否則走原本的門檻路徑（安全網）
                        agent_payload = self._choose_agent_payload(
                            self._last_prediction, eye_res, mouth_res, payload_pose,
                            replace(availability, head_pose=payload_pose_ok),
                        )
                        # 2026-10-03必修（P4-1）：眼睛連續不可用 ≥3 秒（頭轉太大、手遮眼、墨鏡…）
                        # 不能當成「沒事」送 detected=False，改送 inattention
                        agent_payload = self._apply_sensor_blindness(
                            agent_payload, self._blind_tracker.update(availability.eye)
                        )
                        self._ai_agent.publish(
                            self._agent_detection_timer.update(agent_payload)
                        )
                else:
                    self._eye_det.handle_missing_observation()
                    self._mouth_det.handle_missing_observation()
                    self._head_det.handle_missing_observation()
                    self._eye_visibility.pause()
                    self._face_occlusion.pause()
                    self._publish_blind_if_needed(calibrating)  # 2026-10-03必修（P4-1）：臉在但不可信

                # 2026-10-02新增（§2.1）：不管在校正中、可信或不可信，每幀都交出一份特徵，
                # 讓離線抽特徵與即時分類器拿到的是同一條資料流
                if not features_emitted:  # 不可信的幀還沒交過
                    self._emit_features(
                        face_found, eye_res, mouth_res, pose_res, availability, quality.is_reliable
                    )

                if not quality.is_reliable and calibrating:
                    self._calibrator.handle_missing_face()

                if not self._headless:  # 2026-10-02新增（§2.1）：離線不畫圖
                    if quality.is_reliable and self.config.display.show_landmarks:
                        drawing.draw_eye_landmarks(frame, eye_res)
                        drawing.draw_mouth_landmarks(frame, mouth_res)
                    if (quality.is_reliable and availability.head_pose
                            and self.config.display.show_head_axes):
                        drawing.draw_head_pose_axis(frame, pose_res)
            else:
                self._eye_det.handle_missing_observation()
                self._mouth_det.handle_missing_observation()
                self._head_det.handle_missing_observation()
                self._eye_visibility.pause()
                # 2026-10-02合併（0924加強版）：沒臉時也要暫停遮擋評估器，避免舊計時殘留
                self._face_occlusion.pause()
                self._publish_blind_if_needed(calibrating)  # 2026-10-03必修（P4-1）：完全找不到臉（低頭、趴方向盤）
                # 2026-10-02新增（§2.1）：沒臉的幀也要交一份（全 0、face_found=0）
                self._emit_features(False, eye_res, mouth_res, pose_res, availability, False)
                if calibrating:
                    self._calibrator.handle_missing_face()

            display_eye, display_mouth, display_pose = eye_res, mouth_res, pose_res
            if calibrating:
                # Calibration measurements may cross the uncalibrated default
                # thresholds, but they must never look like active warnings.
                display_eye = {**eye_res, "is_drowsy": False}
                display_mouth = {**mouth_res, "is_yawning": False}
                display_pose = {**pose_res, "is_distracted": False}

            # 2026-10-02新增（§2.1）：所有 drawing / imshow / waitKey 只在非 headless 時執行；
            # 統計（stats.update）不包，headless 也要累計
            if not self._headless:
                face_count = len(detected_faces)
                drawing.draw_face_count(frame, face_count)
                # 2026-10-02合併（0924加強版）：顯示相機後端與低光增強狀態；
                # 屬於畫圖，所以放在 headless 閘門內
                drawing.draw_camera_mode(
                    frame, self._camera.backend_name,
                    low_light=self._camera.low_light_active,
                )

                if self.config.display.show_stats_panel:
                    drawing.draw_stats_panel(
                        frame, display_eye, display_mouth, display_pose,
                        gauge=None if calibrating else {
                            "value": self._gauge.value, "perclos": self._gauge.perclos,
                            "warming_up": self._gauge.warming_up,
                        },
                    )

                if calibrating:
                    drawing.draw_calibration_overlay(
                        frame,
                        progress=self._calibrator.progress,
                        remaining_seconds=self._calibrator.remaining_seconds,
                        face_ready=(
                            quality.is_reliable
                            and calibration_ready
                        ),
                        complete=self._calibrator.is_complete,
                        status_reason=(
                            quality.reason
                            or degradation_reason
                        ),
                    )
                elif not quality.is_reliable:
                    drawing.draw_detection_status(frame, quality.state.value, quality.reason)
                else:
                    drawing.draw_alert_banners(frame, eye_res, mouth_res, pose_res)
                    if not availability.fully_available:
                        drawing.draw_degraded_status(
                            frame, availability.paused_functions, degradation_reason
                        )

            self._stats.update(
                face_found, display_eye, display_mouth, display_pose,
                reliable=quality.is_reliable and not calibrating,
                eye_available=availability.eye,
                mouth_available=availability.mouth,
                pose_available=availability.head_pose,
            )

            if not self._headless:
                cv2.imshow(self.config.display.window_title, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Quit requested by user.")
                    break

    def _emit_features(self, face_found, eye_res, mouth_res, pose_res, availability, reliable) -> None:
        # 2026-10-02新增（設計文件§2.1）：把這一幀的偵測結果整理成固定格式的特徵交給 sink。
        # 為什麼：離線抽特徵（訓練）與即時分類器（推論）必須吃同一條資料流，否則訓練/推論不一致。
        # 2026-10-02改：分類器屬性現在一定存在，不再需要 hasattr 的過渡判斷。
        # 即時推論永遠要用特徵，所以每幀都組（成本很小）
        result = self._calibrator.result
        # 2026-10-05新增（視線規則）：每個交出的幀剛好更新一次規則（沒臉／不可信的幀 gaze=None → 計時暫停）
        pose_ok = bool(face_found and reliable and availability.head_pose)
        if self.config.thresholds.gaze_rule_enabled:
            self._gaze_state = self._gaze_rule.update(
                self._frame_gaze, yaw=float(pose_res.get("yaw", 0.0)), pose_available=pose_ok,
            )
        else:
            self._gaze_state = None
        g = self._frame_gaze
        dx, dy = self._gaze_rule.offsets(g)
        gaze_tuple = None if g is None else (g.h, g.v, dx, dy)
        open_eye_ear = result.open_eye_ear if (result is not None and result.ear_calibrated) else 0.0
        closed_mouth_mar = result.closed_mouth_mar if (result is not None and result.mar_calibrated) else 0.0
        features = features_from_results(
            self._clock(), eye_res, mouth_res, pose_res,
            eye_available=bool(face_found and reliable and availability.eye),
            mouth_available=bool(face_found and reliable and availability.mouth),
            pose_available=bool(face_found and reliable and availability.head_pose),
            face_found=bool(face_found), open_eye_ear=open_eye_ear, closed_mouth_mar=closed_mouth_mar,
            blink_left=self._frame_blink[0], blink_right=self._frame_blink[1],  # 2026-10-03新增（路六A）
            gaze=gaze_tuple,  # 2026-10-05新增：視線五欄（接在 CSV 最後）
        )
        # 2026-10-02修正（T5 審查）：每個交出的幀（含無臉、不可信、校正中）都 push，
        # 與訓練資料「每幀都在」一致；不可信比例太高由 window_is_trustworthy 擋掉
        self._last_prediction = self._fatigue_classifier.push(features)
        # 2026-10-04新增：儀表趨勢值每幀餵一次（校正中不餵）。沒臉／不可信／眼睛不可用的幀 eye_available=False，
        # 只算總幀數、不算閉眼；ear_norm 與模型吃的是同一套 StartupCalibrator 正規化
        if self._calibrator.is_complete:
            self._gauge.push(
                features.t, (features.left_ear_norm + features.right_ear_norm) / 2.0,
                bool(face_found and reliable and availability.eye),
            )
        self._tick_fps()
        if self._feature_sink is not None:
            self._feature_sink(features)

    def _choose_agent_payload(self, prediction, eye_res, mouth_res, pose_res, availability):
        """2026-10-02改寫（路二）：payload 永遠由門檻規則組成（signal_type／detected／duration_sec 不受模型影響）；
        2026-10-04 起 fatigue_index＝儀表合成值（FatigueGauge），一律送出；gauge_ready＝趨勢是否已可用（前 60 秒或從未有趨勢為 False）；
        confidence 照舊來自模型（非 stride 幀沿用上一次，模型不可用或退回時不加）。比喻：規則是警報器，儀表板指針是 60 秒閉眼趨勢＋事件殘光。"""
        classifier = self._fatigue_classifier
        payload = build_detection_payload(
            eye_res, mouth_res, pose_res,
            eye_available=availability.eye,
            mouth_available=availability.mouth,
            pose_available=availability.head_pose,
        )
        # 2026-10-04新增：儀表合成器吃規則事件（睏 100／哈欠 50；分心不推高）與模型的哈欠判斷（50）；峰值快升慢降
        self._gauge.note_event(payload["signal_type"], bool(payload["detected"]))
        if prediction is not None:
            self._gauge.note_prediction(prediction.label)
            self._last_ml_payload = {"confidence": float(prediction.confidence)}   # 只存 confidence；指數由儀表決定
            self._note_path("ml gauge")
        elif not (classifier.available and classifier.fallback_reason == "" and self._last_ml_payload is not None):
            self._last_ml_payload = None
            self._note_path(f"threshold only ({classifier.fallback_reason or 'warming up'})")
        if self._last_ml_payload is not None:
            payload["confidence"] = self._last_ml_payload["confidence"]  # confidence 照舊來自模型
        # 欄位名不變，值改成儀表合成值；模型不可用（退回門檻）時儀表照常運作，只是沒有模型峰值
        payload["fatigue_index"] = self._gauge.value
        payload["gauge_ready"] = self._gauge.ready   # false＝儀表只反映事件，車機應顯示「計算中」而不是「清醒」
        # 2026-10-06新增：同一份儀表讀數，再附一張隊友判斷端規格的 fatigue 物件（組不出合格的就不附）
        self._attach_teammate_fatigue(
            payload, prediction,
            # 兩眼都可見才算 eye_valid（對方模型契約）；測試的簡化物件沒有 left/right 時退回 eye
            eye_valid=bool(getattr(availability, "left_eye", availability.eye) and getattr(availability, "right_eye", availability.eye)),
            calibrating=False,
        )
        return payload

    def _attach_teammate_fatigue(self, payload, prediction, *, eye_valid: bool, calibrating: bool) -> None:
        if not self._teammate_fatigue:
            return
        data = build_teammate_fatigue(
            self._gauge, prediction, self._fatigue_classifier,
            eye_valid=eye_valid, calibrating=calibrating, model_enabled=self._fatigue_model_enabled,
        )
        if data is not None:
            payload["fatigue"] = data

    def _apply_sensor_blindness(self, payload, blind_seconds: float):
        """2026-10-03必修（P4-1）：眼睛連續不可用 ≥ 3 秒且沒有其他偵測事件時，把「清醒」改成 inattention。
        已經有事件（如哈欠、頭轉）就保留原事件，不覆蓋。confidence、fatigue_index、gauge_ready 照常保留。"""
        if blind_seconds < SENSOR_BLIND_SECONDS or payload.get("detected"):
            return payload
        merged = build_sensor_blind_payload(blind_seconds)
        for key in ("confidence", "fatigue_index", "gauge_ready", "fatigue"):
            if key in payload:
                merged[key] = payload[key]
        return merged

    def _publish_calibrating_heartbeat(self) -> None:
        """校正中或暫無臉部基準時仍維持每 2 秒一次存活心跳，避免車機誤判視覺端離線。"""
        payload = {
            'signal_type': 'drowsiness',
            'detected': False,
            'duration_sec': 0.0,
            'fatigue_index': self._gauge.value,
            'gauge_ready': False,
        }
        self._attach_teammate_fatigue(payload, None, eye_valid=False, calibrating=True)
        self._ai_agent.publish(self._agent_detection_timer.update(payload))

    def _publish_blind_if_needed(self, calibrating: bool) -> None:
        """2026-10-03必修（P4-1）：臉不可信或完全沒臉的幀。不到 3 秒維持舊行為（什麼都不送）；
        ≥3 秒送 inattention。校正中不累計，但送存活心跳維持連線狀態。"""
        if calibrating:
            self._blind_tracker.reset()
            self._publish_calibrating_heartbeat()
            return
        blind = self._blind_tracker.update(False)
        if blind >= SENSOR_BLIND_SECONDS:
            payload = build_sensor_blind_payload(blind)
            # 2026-10-05（審查 I-1／I-3）：看不到臉時儀表維持最後狀態（趨勢沿用＋峰值衰減），不能掉成 0（綠色）
            payload["fatigue_index"] = self._gauge.value
            payload["gauge_ready"] = self._gauge.ready
            self._attach_teammate_fatigue(payload, None, eye_valid=False, calibrating=False)
            self._ai_agent.publish(self._agent_detection_timer.update(payload))

    def _note_path(self, name: str) -> None:
        # 2026-10-02新增（§2.1）：路徑切換才寫 log（不是每幀），現場一眼看出何時退回門檻
        # 只比對括號前的名稱，避免 fallback 原因文字微變造成洗版
        key = name.split(" (")[0]
        if key != self._current_path:
            self._current_path = key
            # 2026-10-02修正（Minor）：路徑在 ml／threshold 之間來回抖動時，同一原因 60 秒內不重印
            now = self._clock()
            last = self._path_logged_at.get(name)
            if last is None or now - last >= 60.0:
                self._path_logged_at[name] = now
                logger.info("Detection path -> %s", name)

    def _tick_fps(self) -> None:
        # 2026-10-02修正（I-4）：數交出的特徵幀，每 10 秒（注入時鐘）寫一次有效 fps；headless（離線影片）不印
        self._fps_frames += 1
        now = self._clock()
        elapsed = now - self._fps_started_at
        if elapsed >= 10.0:
            if not self._headless:
                logger.info("Effective fps: %.1f", self._fps_frames / elapsed)
            self._fps_started_at, self._fps_frames = now, 0

    def _apply_calibration(self) -> None:
        """Apply adaptive thresholds and camera-mount pose compensation."""
        # 2026-10-02新增（§2.1）：校正完成後重新累積視窗，校正期間的特徵不該進模型
        self._fatigue_classifier.reset()
        self._last_prediction = None
        self._last_ml_payload = None
        result = self._calibrator.result
        if result is None:
            return

        if result.ear_calibrated:
            self._eye_det.set_eye_thresholds(
                result.left_ear_threshold, result.right_ear_threshold
            )
        if result.mar_calibrated:
            self._mouth_det.set_mar_threshold(result.mar_threshold)
        if result.pose_calibrated:
            self._head_det.set_neutral_rotation(result.neutral_rotation)
        if result.neutral_upper_face is not None:
            self._head_det.set_neutral_upper_face(result.neutral_upper_face)
        # 2026-10-05新增（視線規則）：沒拿到足夠的視線樣本就不啟用視線規則（頭轉規則照常）
        if result.gaze_calibrated:
            self._gaze_rule.set_baseline(result.gaze_h_baseline, result.gaze_v_baseline)
        else:
            self._gaze_rule.clear_baseline()

        logger.info(
            "Calibration complete: EAR %s (%d); MAR %s (%d); "
            "full pose %s (%d); upper pose %s (%d)",
            (f"{result.open_eye_ear:.3f} -> {result.ear_threshold:.3f}"
             if result.ear_calibrated else "unavailable (default retained)"),
            result.ear_sample_count,
            (f"{result.closed_mouth_mar:.3f} -> {result.mar_threshold:.3f}"
             if result.mar_calibrated else "unavailable (default retained)"),
            result.mar_sample_count,
            "calibrated" if result.pose_calibrated else "default retained",
            result.pose_sample_count,
            ("calibrated" if result.neutral_upper_face is not None
             else "unavailable"),
            result.upper_face_sample_count,
        )
    # Shutdown

    def _shutdown(self) -> None:
        self._ai_agent.close()
        self._camera.release()
        self._face_landmarker.close()
        self._hand_landmarker.close()
        cv2.destroyAllWindows()
        print(self._stats.summary())
        logger.info("Session ended.%s", self._stats.summary())
