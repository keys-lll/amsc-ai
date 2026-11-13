"""
config/settings.py
==================
Centralised configuration for the Driver Monitoring System.
All thresholds, camera settings, and display options live here.
"""

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    """Camera capture settings."""
    source: int | str = 0    # 0 = default webcam；2026-10-02新增（設計文件§2.1）：也可填影片路徑字串供離線抽特徵
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "android"   # android, auto, opencv, realsense
    enable_low_light_enhancement: bool = True
    low_light_threshold: float = 70.0
    low_light_target: float = 88.0
    low_light_clahe_clip_limit: float = 1.6


@dataclass
class DetectionThresholds:
    """
    Thresholds that govern alert triggering.

    EAR (Eye Aspect Ratio):  lower value = more closed.
    MAR (Mouth Aspect Ratio): higher value = more open.
    Head pose angles are in degrees.
    Duration thresholds debounce instantaneous noise independently of FPS.
    """
    # -- Eye / Drowsiness --
    ear_threshold: float = 0.25
    ear_duration_seconds: float = 0.5
    ear_recovery_seconds: float = 0.3
    ear_reopen_margin: float = 0.03
    ear_smoothing_alpha: float = 0.35
    max_ear_pitch_deviation: float = 25.0
    max_ear_yaw_deviation: float = 25.0
    max_ear_roll_deviation: float = 18.0
    single_eye_duration_multiplier: float = 1.5
    observation_gap_reset_seconds: float = 0.40

    # -- Mouth / Yawning --
    mar_threshold: float = 0.60
    mar_duration_seconds: float = 1.2
    mar_recovery_seconds: float = 0.4
    mar_close_margin: float = 0.05
    mar_smoothing_alpha: float = 0.35

    # -- Head Pose --
    pitch_threshold: float = 20.0           # nodding down / up
    yaw_threshold: float = 30.0             # turning left / right
    roll_threshold: float = 20.0            # tilting sideways
    head_pose_duration_seconds: float = 1.0
    head_pose_recovery_seconds: float = 0.5
    head_pose_hysteresis_degrees: float = 5.0
    head_pose_smoothing_alpha: float = 0.30
    max_pose_reprojection_error_ratio: float = 0.20

    # -- Gaze（虹膜視線）2026-10-05新增：|gaze_dx|>dx 或 gaze_dy>dy（往下看）連續 >= 秒數 → 視線離開路面，與頭轉規則 OR 成同一個 inattention
    # 2026-10-05 主控裁定：預設關閉（不上線）。LOSO 命中只 +3 點、誤報 127→215/h（含看不到眼 136→225/h），
    # 依事先約定「新規則沒有比較好就不上線」。關閉時視線五欄照常計算寫進 CSV（供日後研究），只是不推 inattention。
    gaze_rule_enabled: bool = False
    # 預設值＝ml/eval_gaze_rule.py 留一人選擇中最常被選中的一組（6 次中 4 次；brief 起始值為 0.12／0.10／1.0），見 ml/reports/gaze_rule_eval.md
    gaze_dx_threshold: float = 0.08          # 水平偏移（眼角連線比例，相對開機基準）
    gaze_dy_threshold: float = 0.12          # 往下偏移（眼高比例，相對開機基準）
    gaze_duration_seconds: float = 1.5
    gaze_max_head_yaw: float = 30.0          # |yaw| 超過此值虹膜不可信，交給頭轉規則


@dataclass
class DetectionQualityConfig:
    """Conservative checks that prevent low-quality frames becoming alerts."""
    # A driver at a realistic dashboard-camera distance occupies less of a
    # wide 16:9 frame than a desktop webcam user. These limits still leave
    # enough landmark pixels for EAR/MAR while accepting that wider framing.
    min_face_width_ratio: float = 0.08
    min_face_height_ratio: float = 0.13
    edge_margin_ratio: float = 0.005
    min_brightness: float = 15.0
    max_brightness: float = 250.0
    min_blur_variance: float = 20.0
    hand_region_overlap_threshold: float = 0.12
    min_hand_face_area_ratio: float = 0.04
    hand_detection_confidence: float = 0.70
    hand_tracking_confidence: float = 0.70
    eye_min_brightness_ratio: float = 0.40
    eye_max_dark_pixel_ratio: float = 0.80
    eye_max_glare_pixel_ratio: float = 0.40
    eye_visibility_trigger_seconds: float = 0.30
    eye_visibility_recovery_seconds: float = 0.50
    unknown_occlusion_min_skin_ratio: float = 0.48
    unknown_occlusion_chroma_distance: float = 24.0
    unknown_occlusion_min_pixels: int = 80
    unknown_occlusion_max_cool_fraction: float = 0.38
    unknown_occlusion_cool_chroma_delta: float = 12.0
    unknown_occlusion_trigger_seconds: float = 0.30
    unknown_occlusion_recovery_seconds: float = 0.45


@dataclass
class CalibrationConfig:
    """Automatic per-driver and camera-mount startup calibration."""
    duration_seconds: float = 2.0
    min_samples: int = 15
    missing_grace_seconds: float = 0.35
    ear_threshold_ratio: float = 0.72
    ear_threshold_min: float = 0.10
    ear_threshold_max: float = 0.35
    mar_threshold_ratio: float = 2.5
    mar_threshold_min: float = 0.35
    mar_threshold_max: float = 0.80


@dataclass
class DriverTrackingConfig:
    """Continuity rules that keep monitoring locked to the same driver."""
    max_num_faces: int = 2
    max_center_jump_ratio: float = 0.22
    min_area_ratio_change: float = 0.45
    max_area_ratio_change: float = 2.20
    reacquire_timeout_seconds: float = 1.25


@dataclass
class AlertConfig:
    """Audio and visual alert settings."""
    enable_audio: bool = False  # 2026-10-02改（A-2）：HMI 是車內唯一聲音來源，大腦①嗶聲預設關
    enable_visual: bool = True
    cooldown_seconds: float = 2.0           # min time between same-type alerts

    # Beep frequencies (Hz) — different tone per event type
    drowsiness_freq: int = 880
    yawn_freq: int = 660
    head_pose_freq: int = 440
    alert_duration_ms: int = 500


@dataclass
class DisplayConfig:
    """HUD / overlay display settings."""
    show_landmarks: bool = True
    show_face_mesh: bool = False
    show_head_axes: bool = True
    show_stats_panel: bool = True
    window_title: str = "Driver Monitoring System"


@dataclass
class LoggingConfig:
    """Logging behaviour."""
    log_dir: str = "logs"
    log_level: str = "INFO"
    log_to_file: bool = True


@dataclass
class AiAgentConfig:
    """Connection settings for the Hybrid AI warning service."""
    enabled: bool = True
    endpoint: str = "http://127.0.0.1:5001/detect"
    # 2026-10-05修正（第二輪比較 debug #5）：90 秒 → 2 秒。判斷端 /detect 本來就毫秒回應，
    # 90 秒只會讓它卡住時這邊跟著卡、恢復後一口氣補送舊警示
    request_timeout_seconds: float = 2.0
    # 2026-10-06新增：payload 多帶一份隊友判斷端（Yu3632 整合版）規格的 `fatigue` 物件，
    # 讓我們的攝影機也能餵他的儀表；我們自己的判斷端會忽略這個欄位。不想送就設 False
    teammate_fatigue: bool = True


@dataclass
class FatigueModelConfig:
    """ML fatigue classifier (2026-10-02, design §2.1)."""
    enabled: bool = True


@dataclass
class FatigueGaugeConfig:
    """疲勞儀表合成器（2026-10-04，負責人裁定）：送給判斷端的 fatigue_index = max(60 秒閉眼趨勢, 事件峰值)。
    比喻：趨勢值像「油表」（慢慢往下掉的累積量），事件峰值像「警示燈殘光」（事件一來立刻亮、再慢慢暗）。"""
    window_seconds: float = 60.0                  # 趨勢值看最近幾秒（以時間戳計，不以幀數）
    closed_ear_norm: float = 0.70                 # ear_norm（已除以個人睜眼基準）< 此值算閉眼
    min_available_ratio: float = 0.70             # 視窗內「眼睛可用幀 / 總幀數」低於此值，趨勢沿用上一次
    perclos_points: tuple = (0.0, 0.05, 0.10, 0.20)   # PERCLOS 分段線性的橫軸端點
    score_points: tuple = (0.0, 40.0, 70.0, 100.0)    # 對應的儀表分數（> 最後一個端點＝100）
    peak_half_life_seconds: float = 20.0          # 事件峰值的半衰期
    drowsiness_peak: float = 100.0   # 規則 drowsiness detected=True 的峰值下限（2026-10-04 主控 85→100：urgent 維持期內指針保持紅色）
    yawning_peak: float = 50.0   # 規則 yawning detected=True，或上線模型 label=="yawning" 時的峰值下限


@dataclass
class AppConfig:
    """Root application configuration — compose all sub-configs here."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    thresholds: DetectionThresholds = field(default_factory=DetectionThresholds)
    quality: DetectionQualityConfig = field(default_factory=DetectionQualityConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    driver_tracking: DriverTrackingConfig = field(default_factory=DriverTrackingConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    ai_agent: AiAgentConfig = field(default_factory=AiAgentConfig)
    fatigue_model: FatigueModelConfig = field(default_factory=FatigueModelConfig)  # 2026-10-02新增（§2.1）
    fatigue_gauge: FatigueGaugeConfig = field(default_factory=FatigueGaugeConfig)  # 2026-10-04新增：疲勞儀表合成器

    app_name: str = "Driver Monitoring System"
    version: str = "2.0.0"
