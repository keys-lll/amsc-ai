"""
src/utils/drawing.py
=====================
All OpenCV overlay / HUD drawing helpers.

Keeping drawing logic in one place makes it easy to restyle the
HUD without touching detector or monitoring logic.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CLR_GREEN = (0, 220, 100)
CLR_RED = (0, 60, 220)
CLR_AMBER = (0, 165, 255)
CLR_WHITE = (255, 255, 255)
CLR_BLACK = (0, 0, 0)
CLR_CYAN = (255, 220, 0)
CLR_PANEL_BG = (20, 20, 20)

FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_SM = 0.45
FONT_MD = 0.60
FONT_LG = 0.80

def _text_with_shadow(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    scale: float = FONT_MD,
    colour: Tuple[int, int, int] = CLR_WHITE,
    thickness: int = 1,
) -> None:
    """Draw text with a dark shadow for readability on any background."""
    x, y = pos
    cv2.putText(frame, text, (x + 1, y + 1), FONT, scale, CLR_BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, scale, colour, thickness, cv2.LINE_AA)


def _draw_eye_hull(
    frame: np.ndarray,
    coords: List[Tuple[float, float]],
    colour: Tuple[int, int, int],
) -> None:
    pts = np.array(coords, dtype=np.int32).reshape((-1, 1, 2))
    hull = cv2.convexHull(pts)
    cv2.drawContours(frame, [hull], -1, colour, 1, cv2.LINE_AA)


def draw_stats_panel(
    frame: np.ndarray,
    eye_result: Dict[str, Any],
    mouth_result: Dict[str, Any],
    pose_result: Dict[str, Any],
    gauge: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Render a semi-transparent stats panel in the top-left corner.

    Displays EAR, MAR and head-pose angles with colour-coded values.
    gauge（2026-10-04新增）：疲勞儀表 {"value", "perclos", "warming_up"}；給了就多畫一行疲勞指數
    （與送給判斷端的 fatigue_index 同一個數字）和一行 60 秒閉眼比例，warming up 時顯示 calculating。
    cv2.putText 不能畫中文，所以用英文：「60s 閉眼 x%」＝ "60s eyes closed: x%"、「計算中」＝ "calculating".
    """
    panel_w, panel_h = 450, 162 + (66 if gauge is not None else 0)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), CLR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 8 + panel_h), CLR_CYAN, 1, cv2.LINE_AA)

    ear = eye_result.get("avg_ear", 0.0)
    mar = mouth_result.get("mar", 0.0)
    pitch = pose_result.get("pitch", 0.0)
    yaw = pose_result.get("yaw", 0.0)
    roll = pose_result.get("roll", 0.0)
    closed_s = eye_result.get("closed_duration_seconds", 0.0)
    yawn_s = mouth_result.get("yawn_duration_seconds", 0.0)
    distracted_s = pose_result.get("distracted_duration_seconds", 0.0)
    closure_trigger_s = eye_result.get("closure_trigger_seconds", 0.0)
    yawn_trigger_s = mouth_result.get("yawn_trigger_seconds", 0.0)
    distraction_trigger_s = pose_result.get("distraction_trigger_seconds", 0.0)
    eye_phase = "Recovery" if eye_result.get("timer_phase") == "recovery" else "Closure"
    mouth_phase = "Recovery" if mouth_result.get("timer_phase") == "recovery" else "Yawn"
    pose_phase = "Recovery" if pose_result.get("timer_phase") == "recovery" else "Deviation"
    pose_mode = {
        "full_face": "Full face",
        "upper_face": "Upper face",
        "unavailable": "Unavailable",
    }.get(pose_result.get("pose_mode"), "Unavailable")

    ear_clr = CLR_RED if eye_result.get("is_drowsy") else CLR_GREEN
    mar_clr = CLR_RED if mouth_result.get("is_yawning") else CLR_GREEN
    pose_clr = CLR_RED if pose_result.get("is_distracted") else CLR_GREEN

    lines = [
        (f"EAR: {ear:.3f}  {eye_phase}: {closed_s:.2f}/{closure_trigger_s:.2f}s", ear_clr),
        (f"MAR: {mar:.3f}  {mouth_phase}: {yawn_s:.2f}/{yawn_trigger_s:.2f}s", mar_clr),
        (f"Pitch: {pitch:+.1f}°  Yaw: {yaw:+.1f}°  Roll: {roll:+.1f}°", pose_clr),
        (
            f"Head {pose_phase}: {distracted_s:.2f}/{distraction_trigger_s:.2f}s  Mode: {pose_mode}",
            pose_clr,
        ),
    ]

    if gauge is not None:
        v = int(gauge["value"])
        gauge_clr = CLR_GREEN if v < 40 else (CLR_AMBER if v <= 70 else CLR_RED)   # 與車機介面同色階：<40 綠、40–70 黃、>70 紅
        perclos = gauge.get("perclos")
        closed_txt = ("calculating" if gauge.get("warming_up") or perclos is None
                      else f"{perclos * 100:.0f}%")
        lines.append((f"Fatigue index: {v}", gauge_clr))
        lines.append((f"60s eyes closed: {closed_txt}", gauge_clr))

    for i, (txt, clr) in enumerate(lines):
        _text_with_shadow(frame, txt, (16, 34 + i * 32), FONT_SM, clr)


def draw_alert_banners(
    frame: np.ndarray,
    eye_result: Dict[str, Any],
    mouth_result: Dict[str, Any],
    pose_result: Dict[str, Any],
) -> None:
    """
    Draw bold alert banners along the top of the frame when an event is active.
    """
    h, w = frame.shape[:2]
    banners = []

    if eye_result.get("is_drowsy"):
        banners.append(("⚠  DROWSINESS DETECTED", CLR_RED))
    if mouth_result.get("is_yawning"):
        banners.append(("⚠  YAWNING DETECTED", CLR_AMBER))
    if pose_result.get("is_distracted"):
        banners.append(("⚠  HEAD POSE ALERT", CLR_AMBER))

    for idx, (msg, clr) in enumerate(banners):
        y_pos = h - 30 - idx * 36
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y_pos - 24), (w, y_pos + 8), CLR_PANEL_BG, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        (tw, _), _ = cv2.getTextSize(msg, FONT, FONT_LG, 2)
        _text_with_shadow(frame, msg, ((w - tw) // 2, y_pos), FONT_LG, clr, 2)


def draw_calibration_overlay(
    frame: np.ndarray,
    progress: float,
    remaining_seconds: float,
    face_ready: bool,
    complete: bool = False,
    status_reason: str = "",
) -> None:
    """Show clear startup-calibration instructions and progress."""
    h, w = frame.shape[:2]
    box_w = min(620, w - 40)
    box_h = 150
    x1 = (w - box_w) // 2
    y1 = max(190, (h - box_h) // 2)
    x2, y2 = x1 + box_w, y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), CLR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_CYAN, 2, cv2.LINE_AA)

    if complete:
        title = "CALIBRATION COMPLETE"
        instruction = "Adaptive face parameters and camera angle are ready"
    elif not face_ready:
        title = "WAITING FOR A CLEAR FACE"
        instruction = status_reason or "Show your full face to restart calibration"
    else:
        title = "CALIBRATING DRIVER"
        instruction = "Look at the road ahead - eyes open - mouth closed"

    _text_with_shadow(frame, title, (x1 + 20, y1 + 34), FONT_LG, CLR_CYAN, 2)
    _text_with_shadow(
        frame, instruction, (x1 + 20, y1 + 68), FONT_SM, CLR_WHITE
    )

    bar_x1, bar_y1 = x1 + 20, y1 + 95
    bar_x2, bar_y2 = x2 - 20, y1 + 119
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), CLR_WHITE, 1)
    fill_x = bar_x1 + int((bar_x2 - bar_x1) * max(0.0, min(1.0, progress)))
    if fill_x > bar_x1:
        cv2.rectangle(
            frame, (bar_x1, bar_y1), (fill_x, bar_y2), CLR_GREEN, -1
        )

    timer = "Ready" if complete else f"Hold still: {remaining_seconds:.1f}s"
    _text_with_shadow(frame, timer, (x1 + 20, y1 + 142), FONT_SM, CLR_WHITE)


def draw_detection_status(frame: np.ndarray, state: str, reason: str) -> None:
    """Show an observation-quality state separately from safety warnings."""
    labels = {
        "no_driver": "NO DRIVER DETECTED",
        "face_occluded": "FULL FACE NOT VISIBLE",
        "low_quality": "DETECTION QUALITY INSUFFICIENT",
    }
    title = labels.get(state, "DETECTION PAUSED")
    h, w = frame.shape[:2]
    y = h - 70
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y - 28), (w, h), CLR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    (tw, _), _ = cv2.getTextSize(title, FONT, FONT_LG, 2)
    _text_with_shadow(frame, title, ((w - tw) // 2, y), FONT_LG, CLR_AMBER, 2)
    if reason:
        (rw, _), _ = cv2.getTextSize(reason, FONT, FONT_SM, 1)
        _text_with_shadow(
            frame, reason, (max(10, (w - rw) // 2), y + 26), FONT_SM, CLR_WHITE
        )


def draw_degraded_status(
    frame: np.ndarray, paused_functions: List[str], reason: str = ""
) -> None:
    """Show which functions are paused while unaffected detectors continue."""
    if not paused_functions:
        return
    title = "PARTIAL DETECTION"
    detail = "Limited: " + ", ".join(paused_functions)
    x = max(12, frame.shape[1] - 430)
    y = 56
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 8, y - 24), (frame.shape[1] - 8, y + 34), CLR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    _text_with_shadow(frame, title, (x, y), FONT_SM, CLR_AMBER, 1)
    explanation = f"{detail} ({reason})" if reason else detail
    _text_with_shadow(frame, explanation, (x, y + 24), FONT_SM, CLR_WHITE, 1)


def draw_eye_landmarks(
    frame: np.ndarray,
    eye_result: Dict[str, Any],
) -> None:
    """Draw convex hull outlines around each eye."""
    colour = CLR_RED if eye_result.get("is_drowsy") else CLR_GREEN
    visible_keys = []
    if eye_result.get("left_eye_visible", True):
        visible_keys.append("left_eye_coords")
    if eye_result.get("right_eye_visible", True):
        visible_keys.append("right_eye_coords")
    for key in visible_keys:
        coords = eye_result.get(key)
        if coords:
            _draw_eye_hull(frame, coords, colour)


def draw_mouth_landmarks(
    frame: np.ndarray,
    mouth_result: Dict[str, Any],
) -> None:
    """Draw convex hull around the mouth region."""
    colour = CLR_RED if mouth_result.get("is_yawning") else CLR_GREEN
    hull_coords = mouth_result.get("hull_coords")
    if hull_coords:
        _draw_eye_hull(frame, hull_coords, colour)

def draw_head_pose_axis(
    frame: np.ndarray,
    pose_result: Dict[str, Any],
) -> None:
    """Draw a nose-direction arrow to visualise head pose."""
    if not pose_result.get("success"):
        return

    image_pts = pose_result.get("image_points")
    nose_end = pose_result.get("nose_end_2d")
    arrow_start = pose_result.get("arrow_start_2d")

    if nose_end is None or (image_pts is None and arrow_start is None):
        return

    if arrow_start is not None:
        p1 = (int(arrow_start[0][0]), int(arrow_start[0][1]))
    else:
        p1 = (int(image_pts[0][0]), int(image_pts[0][1]))
    p2 = (int(nose_end[0][0][0]), int(nose_end[0][0][1]))

    colour = CLR_RED if pose_result.get("is_distracted") else CLR_CYAN
    cv2.arrowedLine(frame, p1, p2, colour, 2, cv2.LINE_AA, tipLength=0.3)

def draw_face_count(frame: np.ndarray, count: int) -> None:
    """Small badge showing how many faces are detected."""
    label = f"Faces: {count}"
    _text_with_shadow(frame, label, (frame.shape[1] - 130, 28), FONT_SM, CLR_CYAN)


def draw_camera_mode(
    frame: np.ndarray, backend: str, low_light: bool = False
) -> None:
    """Show the RGB backend and whether dim-frame enhancement is active."""
    mode_label = "RGB Low-light" if low_light else "RGB"
    label = f"Camera: {backend} / {mode_label}"
    (text_width, _), _ = cv2.getTextSize(label, FONT, FONT_SM, 1)
    _text_with_shadow(
        frame, label, (max(10, frame.shape[1] - text_width - 14), 52),
        FONT_SM, CLR_CYAN,
    )
