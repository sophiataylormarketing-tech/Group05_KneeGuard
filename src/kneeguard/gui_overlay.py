"""
gui_overlay.py — KneeGuard Medical HUD, Ghost Silhouette & Instructions Overlay.

Provides high-performance, glassmorphic OpenCV rendering routines for:
1. Glassmorphic Translucent Panels (NumPy ROI alpha-blending).
2. Live Telemetry & Fusion Alignment Cards.
3. Foot Weight-Bearing Bar with Warning Thresholds.
4. Repetition State Machine HUD & Dynamic Coaching Prompts.
5. On-Screen Ghost / Alignment Silhouette:
   - Anatomical Sensor Placement Guide (Seated silhouette with BNO055 & FSR locations).
   - Augmented Reality Target Ghost Line (Projects 70° target flexion from detected knee).
6. Exercise Instructions Modal ([I] key toggleable):
   - Pass conditions, fail/flag conditions, and keyboard controls.
"""

import math
from typing import Optional, Tuple, Dict, Any, List
import cv2
import numpy as np


# Palette definition (BGR format for OpenCV)
COLOR_BG_DARK = (18, 22, 28)           # Translucent dark charcoal
COLOR_CARD_BORDER = (55, 68, 82)        # Subtle slate border
COLOR_ACCENT_CYAN = (255, 215, 0)       # Electric cyan (BGR: 0, 215, 255 inverted or BGR: 255, 215, 0)
COLOR_NEON_GREEN = (0, 240, 100)        # Biofeedback green
COLOR_WARNING_AMBER = (0, 165, 255)     # Amber warning
COLOR_ALERT_RED = (40, 40, 245)         # Critical alert red
COLOR_TEXT_WHITE = (245, 245, 245)      # Crisp white
COLOR_TEXT_MUTED = (160, 170, 180)      # Muted slate text
COLOR_SENSOR_THIGH = (255, 140, 0)      # Blue/Orange for Thigh
COLOR_SENSOR_SHANK = (0, 230, 120)      # Green for Shank
COLOR_SENSOR_FOOT = (0, 215, 255)       # Yellow/Gold for Foot FSR


def draw_glass_panel(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    bg_color: Tuple[int, int, int] = COLOR_BG_DARK,
    border_color: Tuple[int, int, int] = COLOR_CARD_BORDER,
    alpha: float = 0.82,
    border_thickness: int = 1
) -> None:
    """
    Renders an anti-aliased, semi-transparent glass panel using fast NumPy ROI alpha blending.
    Modifies img in-place with zero memory allocation for full-frame copies.
    """
    img_h, img_w, _ = img.shape
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    if x2 <= x1 or y2 <= y1:
        return

    sub_roi = img[y1:y2, x1:x2]
    color_block = np.full_like(sub_roi, bg_color, dtype=np.uint8)
    img[y1:y2, x1:x2] = cv2.addWeighted(sub_roi, 1.0 - alpha, color_block, alpha, 0.0)

    if border_thickness > 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, border_thickness, cv2.LINE_AA)


def draw_hud_header(
    img: np.ndarray,
    screen_w: int,
    patient_name: str,
    patient_id: str,
    operated_leg: str,
    elapsed_sec: float,
    is_live_imu: bool,
    is_mock: bool = False
) -> None:
    """Renders the top medical status bar with patient metadata and session duration."""
    header_h = 55
    draw_glass_panel(img, 0, 0, screen_w, header_h, bg_color=(14, 17, 22), border_color=(45, 55, 68), alpha=0.9)

    # Brand Title
    cv2.putText(img, "KNEEGUARD", (25, 36), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "REHABILITATION MONITOR", (200, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # Center Patient Info Badge
    badge_str = f"PATIENT: {patient_name.upper()} ({patient_id}) | {operated_leg.upper()} KNEE"
    cv2.putText(img, badge_str, (screen_w // 2 - 220, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # Elapsed Session Timer
    minutes = int(elapsed_sec) // 60
    seconds = int(elapsed_sec) % 60
    time_str = f"TIME: {minutes:02d}:{seconds:02d}"
    cv2.putText(img, time_str, (screen_w - 360, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # Live Hardware Status Indicator
    if is_mock:
        status_x = screen_w - 180
        cv2.circle(img, (status_x, 32), 6, COLOR_WARNING_AMBER, -1, cv2.LINE_AA)
        cv2.putText(img, "SIMULATION", (status_x + 14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WARNING_AMBER, 2, cv2.LINE_AA)
    elif is_live_imu:
        status_x = screen_w - 140
        cv2.circle(img, (status_x, 32), 6, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(img, "ONLINE", (status_x + 14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        status_x = screen_w - 150
        cv2.circle(img, (status_x, 32), 6, (0, 100, 255), -1, cv2.LINE_AA)
        cv2.putText(img, "OFFLINE", (status_x + 14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 255), 2, cv2.LINE_AA)


def draw_angle_card(
    img: np.ndarray,
    x: int,
    y: int,
    imu_angle: Optional[float],
    vision_angle: Optional[float],
    is_live_imu: bool,
    is_mock: bool = False
) -> None:
    """Renders the joint kinematics card showing dual-modality angles and fusion status."""
    card_w, card_h = 390, 140
    draw_glass_panel(img, x, y, card_w, card_h, alpha=0.85)

    cv2.putText(img, "JOINT KINEMATICS", (x + 18, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # IMU Angle Display
    if is_mock and imu_angle is not None:
        cv2.putText(img, "IMU (Sim)", (x + 18, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WARNING_AMBER, 1, cv2.LINE_AA)
        cv2.putText(img, f"{imu_angle:5.1f} deg", (x + 145, y + 59), cv2.FONT_HERSHEY_DUPLEX, 0.75, COLOR_WARNING_AMBER, 2, cv2.LINE_AA)
    elif is_live_imu and imu_angle is not None:
        cv2.putText(img, "IMU Sensor", (x + 18, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, f"{imu_angle:5.1f} deg", (x + 145, y + 59), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 235, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "IMU Sensor: [OFFLINE - Connect USB]", (x + 18, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 140, 255), 1, cv2.LINE_AA)

    # Vision Angle Display
    if vision_angle is not None:
        cv2.putText(img, "Vision Pose", (x + 18, y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, f"{vision_angle:5.1f} deg", (x + 145, y + 89), cv2.FONT_HERSHEY_DUPLEX, 0.75, COLOR_NEON_GREEN, 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "Vision Pose: [Position Leg in View]", (x + 18, y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # Sensor Fusion Cross-Check
    if (is_live_imu or is_mock) and imu_angle is not None and vision_angle is not None:
        diff = abs(imu_angle - vision_angle)
        aligned = diff < 15.0
        status_txt = f"Fusion Check: PASS (Diff {diff:.1f} deg)" if aligned else f"Fusion Check: DIFF ({diff:.1f} deg)"
        status_col = COLOR_NEON_GREEN if aligned else COLOR_WARNING_AMBER
        cv2.putText(img, status_txt, (x + 18, y + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_col, 2, cv2.LINE_AA)
    elif is_mock:
        cv2.putText(img, "Fusion Check: Synthetic Simulation Active", (x + 18, y + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_WARNING_AMBER, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "Fusion Check: Dual Stream Active", (x + 18, y + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)


def draw_foot_load_card(
    img: np.ndarray,
    x: int,
    y: int,
    load_pct: float,
    max_limit: float = 30.0,
    is_live_imu: bool = True,
    is_mock: bool = False
) -> None:
    """Renders the weight-bearing force card with color-graded load bar and limit marker."""
    card_w, card_h = 390, 140
    draw_glass_panel(img, x, y, card_w, card_h, alpha=0.85)

    cv2.putText(img, "WEIGHT-BEARING FORCE", (x + 18, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    if not is_live_imu and not is_mock:
        cv2.putText(img, "0.0%", (x + 18, y + 68), cv2.FONT_HERSHEY_DUPLEX, 1.15, COLOR_TEXT_MUTED, 2, cv2.LINE_AA)
        limit_txt = f"Prescribed Ceiling: {max_limit:.1f}% Body Wt"
        cv2.putText(img, limit_txt, (x + 140, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(img, "[HARDWARE OFFLINE]", (x + 140, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 140, 255), 1, cv2.LINE_AA)

        bar_x = x + 18
        bar_y = y + 102
        bar_w = card_w - 36
        bar_h = 16
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 48, 58), -1, cv2.LINE_AA)
        limit_x = bar_x + int((min(max_limit, 100.0) / 100.0) * bar_w)
        cv2.line(img, (limit_x, bar_y - 4), (limit_x, bar_y + bar_h + 4), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "LIMIT", (limit_x - 16, bar_y + bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        return

    is_overloaded = load_pct > max_limit
    val_color = COLOR_ALERT_RED if is_overloaded else (COLOR_WARNING_AMBER if load_pct > max_limit * 0.8 else COLOR_NEON_GREEN)

    # Main Load Display
    cv2.putText(img, f"{load_pct:4.1f}%", (x + 18, y + 68), cv2.FONT_HERSHEY_DUPLEX, 1.15, val_color, 2, cv2.LINE_AA)
    limit_txt = f"Prescribed Ceiling: {max_limit:.1f}% Body Wt"
    cv2.putText(img, limit_txt, (x + 140, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    if is_overloaded:
        cv2.putText(img, "[OVERLOAD DETECTED]", (x + 140, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ALERT_RED, 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "[SAFE PARTIAL LOAD]", (x + 140, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_NEON_GREEN, 1, cv2.LINE_AA)

    # Graphical Progress Bar
    bar_x = x + 18
    bar_y = y + 102
    bar_w = card_w - 36
    bar_h = 16

    # Background bar
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 48, 58), -1, cv2.LINE_AA)

    # Fill bar
    fill_ratio = min(max(load_pct, 0.0), 100.0) / 100.0
    fill_w = int(fill_ratio * bar_w)
    if fill_w > 0:
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), val_color, -1, cv2.LINE_AA)

    # Prescribed Limit Threshold Line
    limit_x = bar_x + int((min(max_limit, 100.0) / 100.0) * bar_w)
    cv2.line(img, (limit_x, bar_y - 4), (limit_x, bar_y + bar_h + 4), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "LIMIT", (limit_x - 16, bar_y + bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)


def draw_coaching_banner(
    img: np.ndarray,
    screen_w: int,
    screen_h: int,
    rep_stats: Dict[str, Any],
    prescribed_reps: int,
    state_name: str,
    cue_text: str,
    target_min_rom: float = 70.0
) -> None:
    """Renders the bottom full-width clinical coaching banner and quick controls."""
    banner_h = 115
    y_start = screen_h - banner_h
    draw_glass_panel(img, 0, y_start, screen_w, banner_h, bg_color=(12, 15, 20), border_color=(45, 55, 68), alpha=0.92)
    cv2.line(img, (0, y_start), (screen_w, y_start), (0, 225, 255), 2, cv2.LINE_AA)

    # 1. Repetition Counter
    valid_reps = rep_stats.get('valid_reps', 0)
    if valid_reps >= prescribed_reps:
        rep_str = f"REPS: {prescribed_reps} / {prescribed_reps} (COMPLETED)"
    else:
        rep_str = f"REPS: {valid_reps} / {prescribed_reps}"
    cv2.putText(img, rep_str, (30, y_start + 45), cv2.FONT_HERSHEY_DUPLEX, 1.15, COLOR_NEON_GREEN, 2, cv2.LINE_AA)

    # 2. State Badge (Dynamically positioned right after Rep Counter)
    (rep_w, _), _ = cv2.getTextSize(rep_str, cv2.FONT_HERSHEY_DUPLEX, 1.15, 2)
    state_x = 30 + rep_w + 35
    state_colors = {
        "SETUP": (255, 215, 0),
        "PAUSED": (0, 165, 255),
        "REST": (180, 180, 180),
        "FLEXING": (0, 225, 255),
        "PEAK_HOLD": (0, 240, 100),
        "EXTENDING": (255, 180, 0),
        "COMPLETED": (0, 255, 120),
        "OFFLINE": (0, 140, 255)
    }
    col = state_colors.get(state_name, (200, 200, 200))
    cv2.rectangle(img, (state_x, y_start + 18), (state_x + 135, y_start + 50), (30, 36, 44), -1, cv2.LINE_AA)
    cv2.rectangle(img, (state_x, y_start + 18), (state_x + 135, y_start + 50), col, 1, cv2.LINE_AA)
    cv2.putText(img, state_name, (state_x + 12, y_start + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    # 3. Dynamic Coaching Cue (Positioned after State Badge)
    cue_x = state_x + 155
    is_caution = "CAUTION" in cue_text or "OVERLOAD" in cue_text or "OFFLINE" in cue_text
    is_setup_ready = state_name in ("SETUP", "PAUSED") and cue_text.startswith("READY")
    cue_color = COLOR_ALERT_RED if is_caution else (COLOR_NEON_GREEN if is_setup_ready else COLOR_TEXT_WHITE)
    cv2.putText(img, cue_text, (cue_x, y_start + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, cue_color, 2, cv2.LINE_AA)

    # 4. Bottom Keyboard Shortcuts Helper Strip
    controls_str = (
        "[SPACE / Click] Start Exercise  |  [P] Pause/Setup  |  [V] Sync Camera  |  "
        "[C] Zero Straight  |  [T] Tare Foot  |  [I] Instructions  |  [G] Guide  |  [Q] Exit"
    )
    cv2.putText(img, controls_str, (30, y_start + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 190, 200), 1, cv2.LINE_AA)


def draw_setup_start_card(
    img: np.ndarray,
    x: int,
    y: int,
    imu_angle: Optional[float],
    vision_angle: Optional[float],
    rest_threshold_deg: float = 30.0,
    is_live_imu: bool = False,
    is_mock: bool = False,
    is_paused: bool = False,
    is_hovered: bool = False
) -> Tuple[int, int, int, int]:
    """
    Renders the interactive Pre-Exercise Setup & Calibration card with a live
    resting-zone gauge (from rest_threshold_deg) and clickable [START EXERCISE] button.
    Returns button bounding box (x1, y1, x2, y2) in frame pixel coordinates.
    """
    card_w, card_h = 435, 325
    hw_ready = is_live_imu or is_mock
    angle_val = float(imu_angle) if (hw_ready and imu_angle is not None) else None
    in_rest_zone = angle_val is not None and angle_val <= rest_threshold_deg
    is_ready = hw_ready and in_rest_zone

    border_col = COLOR_NEON_GREEN if is_ready else (0, 225, 255)
    draw_glass_panel(
        img, x, y, card_w, card_h,
        bg_color=(14, 20, 28),
        border_color=border_col,
        alpha=0.90,
        border_thickness=2
    )

    # Header bar
    cv2.rectangle(img, (x + 2, y + 2), (x + card_w - 2, y + 42), (20, 30, 42), -1)
    cv2.line(img, (x, y + 42), (x + card_w, y + 42), border_col, 1, cv2.LINE_AA)
    header_title = "EXERCISE PAUSED - SETUP" if is_paused else "PRE-EXERCISE SETUP"
    cv2.putText(img, header_title, (x + 16, y + 28), cv2.FONT_HERSHEY_DUPLEX, 0.58, (0, 240, 255), 1, cv2.LINE_AA)

    lock_badge_x = x + card_w - 134
    cv2.rectangle(img, (lock_badge_x, y + 10), (x + card_w - 14, y + 33), (28, 38, 52), -1, cv2.LINE_AA)
    cv2.rectangle(img, (lock_badge_x, y + 10), (x + card_w - 14, y + 33), COLOR_WARNING_AMBER, 1, cv2.LINE_AA)
    cv2.putText(img, "REPS LOCKED", (lock_badge_x + 10, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_WARNING_AMBER, 1, cv2.LINE_AA)

    # Step 1: Wear & Calibrate Sensors
    cv2.putText(img, "STEP 1: WEAR SENSORS & SYNC ANGLE", (x + 16, y + 66),
                cv2.FONT_HERSHEY_DUPLEX, 0.48, (0, 225, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "Press [V] to sync with Camera (or [C] straight, [T] foot)", (x + 16, y + 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    if hw_ready and angle_val is not None and vision_angle is not None:
        diff = abs(angle_val - float(vision_angle))
        if diff < 15.0:
            sync_txt = f"[OK] IMU & Camera Synced (Diff {diff:.1f} deg)"
            sync_col = COLOR_NEON_GREEN
        else:
            sync_txt = f"[!] Diff {diff:.1f} deg -> Place leg in view & press [V]"
            sync_col = COLOR_WARNING_AMBER
    elif hw_ready:
        sync_txt = "Position leg in camera view & press [V] to sync"
        sync_col = COLOR_TEXT_WHITE
    else:
        sync_txt = "[!] Connect ESP32 USB cable to activate sensors"
        sync_col = (0, 140, 255)
    cv2.putText(img, sync_txt, (x + 16, y + 111), cv2.FONT_HERSHEY_SIMPLEX, 0.45, sync_col, 1, cv2.LINE_AA)

    cv2.line(img, (x + 16, y + 124), (x + card_w - 16, y + 124), (40, 52, 66), 1, cv2.LINE_AA)

    # Step 2: Visual Starting Zone Finder (rest_threshold_deg - 10 .. rest_threshold_deg)
    ideal_low = max(0.0, rest_threshold_deg - 10.0)
    cv2.putText(img, f"STEP 2: SET LEG IN {ideal_low:.0f}-{rest_threshold_deg:.0f} deg STARTING ZONE",
                (x + 16, y + 147), cv2.FONT_HERSHEY_DUPLEX, 0.48, (0, 225, 255), 1, cv2.LINE_AA)

    bar_x = x + 18
    bar_y = y + 162
    bar_w = card_w - 36
    bar_h = 22
    # Scale grows with the rest zone (seated rest is about 90 deg)
    max_scale_deg = max(90.0, rest_threshold_deg + 40.0)

    # Full 0..max_scale_deg background bar
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (32, 40, 50), -1, cv2.LINE_AA)

    # Safe resting zone 0..rest_threshold_deg
    rest_w = int(min(1.0, rest_threshold_deg / max_scale_deg) * bar_w)
    if rest_w > 0:
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + rest_w, bar_y + bar_h), (24, 85, 48), -1, cv2.LINE_AA)

    # Highlighted natural rest band
    low_x = bar_x + int(min(1.0, ideal_low / max_scale_deg) * bar_w)
    if bar_x + rest_w > low_x:
        cv2.rectangle(img, (low_x, bar_y), (bar_x + rest_w, bar_y + bar_h), (28, 145, 76), -1, cv2.LINE_AA)

    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (75, 90, 108), 1, cv2.LINE_AA)
    cv2.line(img, (bar_x + rest_w, bar_y - 4), (bar_x + rest_w, bar_y + bar_h + 4), COLOR_NEON_GREEN, 2, cv2.LINE_AA)

    # Live IMU angle needle on the Starting Zone bar
    if angle_val is not None:
        clamped_deg = max(0.0, min(max_scale_deg, angle_val))
        marker_x = bar_x + int((clamped_deg / max_scale_deg) * bar_w)
        marker_col = COLOR_NEON_GREEN if in_rest_zone else COLOR_WARNING_AMBER
        cv2.circle(img, (marker_x, bar_y + bar_h // 2), 8, marker_col, -1, cv2.LINE_AA)
        cv2.circle(img, (marker_x, bar_y + bar_h // 2), 10, (255, 255, 255), 2, cv2.LINE_AA)

    # Scale labels under bar
    cv2.putText(img, "0 deg", (bar_x, bar_y + bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, f"{ideal_low:.0f}-{rest_threshold_deg:.0f} deg START ZONE",
                (max(bar_x + 38, bar_x + rest_w - 65), bar_y + bar_h + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_NEON_GREEN, 1, cv2.LINE_AA)
    cv2.putText(img, f"{max_scale_deg:.0f}+ deg", (bar_x + bar_w - 60, bar_y + bar_h + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # Live zone readiness status message
    if not hw_ready:
        zone_msg = "Waiting for ESP32 sensor stream..."
        zone_col = (0, 140, 255)
    elif in_rest_zone:
        zone_msg = f"READY! Leg set at {angle_val:.1f} deg (<= {rest_threshold_deg:.0f} deg)"
        zone_col = COLOR_NEON_GREEN
    else:
        zone_msg = f"Leg at {angle_val:.1f} deg -> Move to {ideal_low:.0f}-{rest_threshold_deg:.0f} deg & press [V]"
        zone_col = COLOR_WARNING_AMBER
    cv2.putText(img, zone_msg, (x + 16, y + 228), cv2.FONT_HERSHEY_SIMPLEX, 0.44, zone_col, 2 if is_ready else 1, cv2.LINE_AA)

    # Step 3: Interactive Clickable [START EXERCISE] Button
    btn_x1 = x + 18
    btn_y1 = y + 246
    btn_x2 = x + card_w - 18
    btn_y2 = y + 306

    if is_ready:
        btn_bg = (28, 200, 96) if is_hovered else (18, 155, 72)
        btn_border = (180, 255, 210) if is_hovered else (0, 255, 120)
        cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_bg, -1, cv2.LINE_AA)
        cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_border, 2, cv2.LINE_AA)
        action_word = "RESUME EXERCISE" if is_paused else "START EXERCISE"
        btn_label = f">  {action_word}  <"
        (tw, _), _ = cv2.getTextSize(btn_label, cv2.FONT_HERSHEY_DUPLEX, 0.68, 2)
        cv2.putText(img, btn_label, (btn_x1 + (btn_x2 - btn_x1 - tw) // 2, btn_y1 + 31),
                    cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        sub_label = "Click Here with Mouse  or  Press [SPACE]"
        (sw, _), _ = cv2.getTextSize(sub_label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(img, sub_label, (btn_x1 + (btn_x2 - btn_x1 - sw) // 2, btn_y1 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 255, 235), 1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), (34, 40, 50), -1, cv2.LINE_AA)
        cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), COLOR_WARNING_AMBER, 1, cv2.LINE_AA)
        lock_label = f"SET LEG <= {rest_threshold_deg:.0f} deg TO UNLOCK START"
        (tw, _), _ = cv2.getTextSize(lock_label, cv2.FONT_HERSHEY_DUPLEX, 0.52, 1)
        cv2.putText(img, lock_label, (btn_x1 + (btn_x2 - btn_x1 - tw) // 2, btn_y1 + 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.52, COLOR_WARNING_AMBER, 1, cv2.LINE_AA)
        sub_label = f"Step 1: Straight leg + [C]   |   Step 2: Rest at <= {rest_threshold_deg:.0f} deg"
        (sw, _), _ = cv2.getTextSize(sub_label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(img, sub_label, (btn_x1 + (btn_x2 - btn_x1 - sw) // 2, btn_y1 + 49),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    return (btn_x1, btn_y1, btn_x2, btn_y2)


def draw_sensor_placement_guide(
    img: np.ndarray,
    x: int,
    y: int,
    is_live_imu: bool = True,
    is_mock: bool = False
) -> None:
    """
    Renders an anatomical graphic card showing a seated patient silhouette
    and the exact clinical placement of the two BNO055 IMUs and Foot FSR.
    """
    w, h = 390, 240
    draw_glass_panel(img, x, y, w, h, alpha=0.88)

    cv2.putText(img, "SENSOR ALIGNMENT GUIDE", (x + 18, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 225, 255), 1, cv2.LINE_AA)

    # Anatomical Seated Silhouette Drawing
    cx = x + 95
    cy = y + 50

    # Torso & Head
    cv2.circle(img, (cx, cy), 15, (120, 130, 145), 2, cv2.LINE_AA)                  # Head
    cv2.line(img, (cx, cy + 15), (cx - 5, cy + 65), (120, 130, 145), 3, cv2.LINE_AA)  # Spine/Torso
    # Chair Seat / Bench Line
    cv2.line(img, (cx - 30, cy + 65), (cx + 50, cy + 65), (70, 80, 95), 2, cv2.LINE_AA)

    # Hip, Knee, Ankle, Foot
    p_hip = (cx - 5, cy + 65)
    p_knee = (cx + 65, cy + 65)
    p_ankle = (cx + 65, cy + 130)
    p_toe = (cx + 100, cy + 130)

    # Leg skeleton lines
    cv2.line(img, p_hip, p_knee, (170, 180, 195), 4, cv2.LINE_AA)   # Thigh
    cv2.line(img, p_knee, p_ankle, (170, 180, 195), 4, cv2.LINE_AA) # Shank
    cv2.line(img, p_ankle, p_toe, (170, 180, 195), 4, cv2.LINE_AA)  # Foot

    # Sensor Placement Points & Labels:
    # 1. Thigh IMU (Mid-Lateral Thigh)
    thigh_sensor_pt = (cx + 30, cy + 65)
    cv2.circle(img, thigh_sensor_pt, 7, COLOR_SENSOR_THIGH, -1, cv2.LINE_AA)
    cv2.circle(img, thigh_sensor_pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, thigh_sensor_pt, (x + 205, cy + 45), COLOR_SENSOR_THIGH, 1, cv2.LINE_AA)
    cv2.putText(img, "Thigh IMU (0x28)", (x + 210, cy + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "Mid-lateral strap", (x + 210, cy + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # 2. Shank IMU (Anterior-Medial Tibia)
    shank_sensor_pt = (cx + 65, cy + 100)
    cv2.circle(img, shank_sensor_pt, 7, COLOR_SENSOR_SHANK, -1, cv2.LINE_AA)
    cv2.circle(img, shank_sensor_pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, shank_sensor_pt, (x + 205, cy + 95), COLOR_SENSOR_SHANK, 1, cv2.LINE_AA)
    cv2.putText(img, "Shank IMU (0x29)", (x + 210, cy + 93), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "Medial tibia surface", (x + 210, cy + 107), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # 3. Foot FSR 406 (Heel / Ball of Foot)
    foot_sensor_pt = (cx + 78, cy + 130)
    cv2.circle(img, foot_sensor_pt, 7, COLOR_SENSOR_FOOT, -1, cv2.LINE_AA)
    cv2.circle(img, foot_sensor_pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, foot_sensor_pt, (x + 205, cy + 145), COLOR_SENSOR_FOOT, 1, cv2.LINE_AA)
    cv2.putText(img, "Foot FSR 406", (x + 210, cy + 143), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "Insole heel contact", (x + 210, cy + 157), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    # Bottom status tag
    if is_mock:
        status_msg = "[G] Guide Active | Sensors: SIMULATION"
        col = COLOR_WARNING_AMBER
    elif is_live_imu:
        status_msg = "[G] Guide Active | Sensors: ONLINE"
        col = COLOR_NEON_GREEN
    else:
        status_msg = "[G] Guide Active | Sensors: OFFLINE (Connect USB)"
        col = (0, 140, 255)
    cv2.putText(img, status_msg, (x + 18, y + 222), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)


def draw_ar_target_ghost(
    img: np.ndarray,
    p_hip: np.ndarray,
    p_knee: np.ndarray,
    p_ankle: np.ndarray,
    target_rom: float = 70.0,
    current_angle: Optional[float] = None
) -> None:
    """
    Renders an Augmented Reality "Ghost Target Limb" anchored to the patient's detected knee joint.
    Shows the exact 70° target flexion depth as a ghost trajectory to match.
    """
    # Vector of thigh
    v_thigh = p_knee.astype(float) - p_hip.astype(float)
    thigh_len = np.linalg.norm(v_thigh)
    if thigh_len < 10.0:
        return

    # Vector of shank for length estimation
    v_shank = p_ankle.astype(float) - p_knee.astype(float)
    shank_len = np.linalg.norm(v_shank)
    if shank_len < 10.0:
        shank_len = thigh_len * 0.95

    # Compute base angle of thigh in image coordinates
    thigh_angle_rad = math.atan2(v_thigh[1], v_thigh[0])

    # In anatomical flexion, knee flexion angle theta bends the shank relative to the thigh line
    # Determine bend direction based on current ankle relative to hip-knee line
    cross_z = v_thigh[0] * v_shank[1] - v_thigh[1] * v_shank[0]
    sign = -1.0 if cross_z < 0 else 1.0

    target_shank_angle = thigh_angle_rad + sign * (math.pi - math.radians(target_rom))
    target_ankle_x = int(p_knee[0] + shank_len * math.cos(target_shank_angle))
    target_ankle_y = int(p_knee[1] + shank_len * math.sin(target_shank_angle))
    p_target_ankle = (target_ankle_x, target_ankle_y)

    # Ghost Target Line (Semi-transparent neon cyan / glowing dotted line)
    overlay = img.copy()
    cv2.line(overlay, tuple(p_knee), p_target_ankle, (255, 220, 0), 4, cv2.LINE_AA)
    cv2.circle(overlay, p_target_ankle, 14, (255, 220, 0), -1, cv2.LINE_AA)
    cv2.circle(overlay, p_target_ankle, 18, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0.0, img)

    # Target Label Badge at target foot position
    badge_x = min(img.shape[1] - 170, max(20, target_ankle_x + 15))
    badge_y = max(40, target_ankle_y)
    draw_glass_panel(img, badge_x, badge_y - 22, 160, 36, alpha=0.8)
    cv2.putText(img, f"GHOST: {target_rom:.0f} deg", (badge_x + 10, badge_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 2, cv2.LINE_AA)

    # If patient is near target (within 6 deg), show visual alignment flash
    if current_angle is not None and abs(current_angle - target_rom) <= 6.0:
        cv2.circle(img, tuple(p_knee), 24, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.putText(img, "TARGET REACHED!", (badge_x, badge_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)


def draw_exercise_instructions_modal(
    img: np.ndarray,
    screen_w: int,
    screen_h: int,
    target_min_rom: float = 70.0,
    target_max_rom: float = 95.0,
    max_load: float = 30.0,
    min_duration: float = 1.2,
    rest_threshold_deg: float = 30.0
) -> None:
    """
    Renders an interactive, comprehensive Exercise Instructions modal overlay.
    Triggered / dismissed by pressing the [I] key.
    """
    modal_w = min(960, screen_w - 40)
    modal_h = min(640, screen_h - 80)
    mx = (screen_w - modal_w) // 2
    my = (screen_h - modal_h) // 2

    # High-opacity glassmorphic backdrop
    draw_glass_panel(img, mx, my, modal_w, modal_h, bg_color=(12, 16, 22), border_color=(0, 225, 255), alpha=0.94, border_thickness=2)

    # Header Banner
    cv2.rectangle(img, (mx, my), (mx + modal_w, my + 52), (18, 26, 38), -1)
    cv2.line(img, (mx, my + 52), (mx + modal_w, my + 52), (0, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "EXERCISE INSTRUCTIONS & CLINICAL RULES", (mx + 25, my + 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 240, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "Press [I] to Close", (mx + modal_w - 180, my + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

    curr_y = my + 82

    # Section 1: Exercise Identification
    cv2.putText(img, "EXERCISE: Seated Knee Flexion & Extension (Heel Slides)", (mx + 25, curr_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
    curr_y += 24
    cv2.putText(img, "Sit upright on a stable chair. Smoothly slide your heel backwards along the floor,", (mx + 25, curr_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    curr_y += 20
    cv2.putText(img, "bending the knee into target flexion, hold briefly, then extend back to straight.", (mx + 25, curr_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    curr_y += 32

    # Section 2: Repetition Pass Criteria (GREEN)
    cv2.putText(img, "CONDITIONS TO COUNT 1 VALID REPETITION (PASS):", (mx + 25, curr_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.58, COLOR_NEON_GREEN, 2, cv2.LINE_AA)
    curr_y += 24

    pass_rules = [
        ("1. CALIBRATE & START", f"Straighten leg & press [C], rest leg at <= {rest_threshold_deg:.0f} deg, then click [START]."),
        ("2. TARGET FLEXION", f"Slide heel backward to reach at least {target_min_rom:.0f} deg (Safe Zone: {target_min_rom:.0f} - {target_max_rom:.0f} deg)."),
        ("3. WEIGHT LIMIT", f"Keep foot weight light: Load must remain UNDER {max_load:.0f}% Body Weight."),
        ("4. CONTROLLED PACE", f"Move smoothly without jerking: Movement duration >= {min_duration:.1f}s."),
        ("5. FULL EXTENSION", f"Return leg to resting zone (<= {rest_threshold_deg:.0f} deg) to complete rep.")
    ]
    for tag, desc in pass_rules:
        cv2.putText(img, f"[PASS]  {tag}:", (mx + 30, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_NEON_GREEN, 2, cv2.LINE_AA)
        cv2.putText(img, desc, (mx + 280, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        curr_y += 22

    curr_y += 14

    # Section 3: Repetition Fail / Flag Criteria (RED)
    cv2.putText(img, "CONDITIONS THAT CAUSE A REPETITION TO FAIL (FLAGGED):", (mx + 25, curr_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.58, COLOR_ALERT_RED, 2, cv2.LINE_AA)
    curr_y += 24

    fail_rules = [
        ("SHALLOW BEND", f"Knee bent < {target_min_rom:.0f} deg (incomplete range of motion, doesn't meet target)."),
        ("OVERLOAD EXCEEDED", f"Foot load exceeded {max_load:.0f}% body weight (violates post-op bone healing limits)."),
        ("TOO FAST / JERKY", f"Rep completed in < {min_duration:.1f}s (rushing or swinging leg without muscular control).")
    ]
    for tag, desc in fail_rules:
        cv2.putText(img, f"[FAIL]  {tag}:", (mx + 30, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_ALERT_RED, 2, cv2.LINE_AA)
        cv2.putText(img, desc, (mx + 280, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        curr_y += 22

    curr_y += 14

    # Section 4: Hotkey Controls Legend
    cv2.line(img, (mx + 20, curr_y), (mx + modal_w - 20, curr_y), (45, 55, 68), 1, cv2.LINE_AA)
    curr_y += 24
    cv2.putText(img, "KEYBOARD SHORTCUTS:", (mx + 25, curr_y), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 225, 255), 1, cv2.LINE_AA)
    curr_y += 22

    shortcuts = [
        ("[SPACE / Click]", "Start / Resume Counting (in <=30 deg)"),
        ("[P]", "Pause Counting to Adjust Sensors"),
        ("[V]", "Auto-Sync IMU Angle to Camera Vision"),
        ("[C]", "Zero / Tare IMU at Straight Pose (0 deg)"),
        ("[T]", "Tare Foot FSR Load Sensor Baseline"),
        ("[I] / [G]", "Toggle Instructions / Sensor Guide"),
        ("[R] / [F]", "Reset Calib / Toggle Fullscreen"),
        ("[Q] / [ESC]", "Finish Session & Save to Database")
    ]

    col1 = shortcuts[:4]
    col2 = shortcuts[4:]
    for idx, (key, desc) in enumerate(col1):
        y_pos = curr_y + idx * 20
        cv2.putText(img, key, (mx + 30, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 2, cv2.LINE_AA)
        cv2.putText(img, desc, (mx + 175, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    for idx, (key, desc) in enumerate(col2):
        y_pos = curr_y + idx * 20
        cv2.putText(img, key, (mx + 495, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 2, cv2.LINE_AA)
        cv2.putText(img, desc, (mx + 615, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # Footer prompt
    cv2.rectangle(img, (mx, my + modal_h - 40), (mx + modal_w, my + modal_h), (18, 24, 34), -1)
    cv2.putText(img, "PRESS [I] TO DISMISS THIS SCREEN AND RESUME EXERCISE", (mx + modal_w // 2 - 230, my + modal_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 240, 255), 2, cv2.LINE_AA)


def draw_session_completed_modal(
    img: np.ndarray,
    screen_w: int,
    screen_h: int,
    session_id: int,
    valid_reps: int,
    prescribed_reps: int,
    mean_rom: float,
    csv_path: str = ""
) -> None:
    """
    Renders an on-screen celebration modal informing the patient that
    the exercise is complete and showing exactly where data is saved.
    """
    modal_w = min(880, screen_w - 60)
    modal_h = min(440, screen_h - 100)
    mx = (screen_w - modal_w) // 2
    my = (screen_h - modal_h) // 2

    # High-opacity glassmorphic backdrop with glowing green border
    draw_glass_panel(img, mx, my, modal_w, modal_h, bg_color=(10, 20, 16), border_color=(0, 255, 120), alpha=0.96, border_thickness=3)

    # Header Bar
    cv2.rectangle(img, (mx, my), (mx + modal_w, my + 56), (16, 38, 28), -1)
    cv2.line(img, (mx, my + 56), (mx + modal_w, my + 56), (0, 255, 120), 2, cv2.LINE_AA)
    cv2.putText(img, "[ TARGET REACHED ] EXERCISE COMPLETED!", (mx + 30, my + 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.84, (0, 255, 120), 2, cv2.LINE_AA)

    curr_y = my + 92
    cv2.putText(img, f"Prescribed Target Achieved: {valid_reps} / {prescribed_reps} Clinically Valid Repetitions!",
                (mx + 30, curr_y), cv2.FONT_HERSHEY_DUPLEX, 0.62, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
    curr_y += 28
    cv2.putText(img, f"Session Summary: Mean ROM: {mean_rom:.1f} deg  |  Adherence: 100.0%  |  Session #{session_id}",
                (mx + 30, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    curr_y += 32

    # Inner Glass Card for File Storage Locations
    inner_w = modal_w - 60
    inner_h = 168
    draw_glass_panel(img, mx + 30, curr_y, inner_w, inner_h, bg_color=(15, 24, 34), border_color=(0, 225, 255), alpha=0.85, border_thickness=1)

    cv2.putText(img, "YOUR EXERCISE DATA HAS BEEN SAVED TO:", (mx + 50, curr_y + 26),
                cv2.FONT_HERSHEY_DUPLEX, 0.54, (0, 240, 255), 1, cv2.LINE_AA)

    display_csv = csv_path if csv_path else f"data/sessions/session_{session_id}.csv"
    cv2.putText(img, f"[CSV File]   {display_csv}", (mx + 50, curr_y + 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"[Database]   kneeguard.db (SQLite3 Table: repetitions)", (mx + 50, curr_y + 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 210, 220), 1, cv2.LINE_AA)

    cv2.putText(img, "To view your repetition table anytime, run in terminal:", (mx + 50, curr_y + 114),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, ">> python3 scripts/view_session_data.py", (mx + 70, curr_y + 144),
                cv2.FONT_HERSHEY_DUPLEX, 0.54, (0, 255, 120), 2, cv2.LINE_AA)

    # Footer Prompt
    foot_y = my + modal_h - 45
    cv2.rectangle(img, (mx, foot_y), (mx + modal_w, my + modal_h), (16, 28, 22), -1)
    cv2.putText(img, "PRESS [Q] OR [ESC] TO FINALIZE SESSION & EXIT", (mx + modal_w // 2 - 215, foot_y + 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 255, 120), 2, cv2.LINE_AA)

