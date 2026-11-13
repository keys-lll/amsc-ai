import argparse
import logging
import logging.handlers
import sys
from pathlib import Path

from config.settings import AlertConfig, AppConfig, CameraConfig
from src.monitoring.driver_monitor import DriverMonitor


def _configure_logging(log_dir: str, level: str, to_file: bool) -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout)]

    if to_file:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            Path(log_dir) / "session.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handlers.append(fh)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="driver-monitor",
        description="Real-time Driver Monitoring System — drowsiness, yawn & head-pose detection",
    )
    parser.add_argument(
        "--source", type=int, default=0,
        metavar="INT",
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Capture width in pixels (default: 1280)",
    )
    parser.add_argument(
        "--height", type=int, default=720,
        help="Capture height in pixels (default: 720)",
    )
    parser.add_argument(
        "--camera-backend", default="android",
        choices=["android", "auto", "opencv", "realsense"],
        help="Camera backend; android receives frames on port 5002 (default)",
    )
    parser.add_argument(
        "--no-low-light-enhancement", action="store_true",
        help="Disable automatic enhancement of dim RGB frames",
    )
    parser.add_argument(
        "--low-light-threshold", type=float, default=70.0,
        help="Enhance RGB below this median brightness (default: 70)",
    )
    parser.add_argument(
        "--low-light-target", type=float, default=88.0,
        help="Target RGB median brightness after enhancement (default: 88)",
    )
    parser.add_argument(
        "--ear-thresh", type=float, default=0.25,
        metavar="FLOAT",
        help="EAR threshold for eye closure (default: 0.25)",
    )
    parser.add_argument(
        "--mar-thresh", type=float, default=0.60,
        metavar="FLOAT",
        help="MAR threshold for yawning (default: 0.60)",
    )
    parser.add_argument(
        "--ear-duration", type=float, default=0.5,
        metavar="SECONDS",
        help="Eye-closure duration before alert (default: 0.5)",
    )
    parser.add_argument(
        "--mar-duration", type=float, default=1.2,
        metavar="SECONDS",
        help="Mouth-open duration before yawn evidence (default: 1.2)",
    )
    parser.add_argument(
        "--head-pose-duration", type=float, default=1.0,
        metavar="SECONDS",
        help="Head-pose deviation duration before alert (default: 1.0)",
    )
    parser.add_argument(
        "--audio", action="store_true",
        help="Enable local beep alerts (default off; the HMI is the voice)",  # 2026-10-02改（A-2）
    )
    parser.add_argument(
        "--no-ml", action="store_true",
        help="Disable the ML fatigue classifier and use thresholds only",  # 2026-10-02新增（§2.1）
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--agent-url",
        default="http://127.0.0.1:5001/detect",
        help="Hybrid AI Agent /detect URL",
    )
    parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Disable sending detections to the Hybrid AI Agent",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    config = AppConfig()
    config.camera = CameraConfig(
        source=args.source,
        width=args.width,
        height=args.height,
        backend=args.camera_backend,
        enable_low_light_enhancement=not args.no_low_light_enhancement,
        low_light_threshold=args.low_light_threshold,
        low_light_target=args.low_light_target,
    )
    config.thresholds.ear_threshold = args.ear_thresh
    config.thresholds.mar_threshold = args.mar_thresh
    config.thresholds.ear_duration_seconds = args.ear_duration
    config.thresholds.mar_duration_seconds = args.mar_duration
    config.thresholds.head_pose_duration_seconds = args.head_pose_duration
    config.alerts = AlertConfig(enable_audio=args.audio)
    config.fatigue_model.enabled = not args.no_ml
    config.logging.log_level = args.log_level
    config.ai_agent.endpoint = args.agent_url
    config.ai_agent.enabled = not args.no_agent

    _configure_logging(
        config.logging.log_dir,
        config.logging.log_level,
        config.logging.log_to_file,
    )

    logger = logging.getLogger(__name__)
    logger.info("Driver Monitoring System v%s — press 'q' to quit", config.version)

    monitor = DriverMonitor(config)
    monitor.run()


if __name__ == "__main__":
    main()
