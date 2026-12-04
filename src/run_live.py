#!/usr/bin/env python3
"""
run_live.py — Main KneeGuard Edge Rehabilitation Monitoring Engine.

Runs on the Laptop:
- Reads ESP32 serial telemetry ($KG stream: 2 x BNO055 + FSR 406).
- Computes relative 3D knee kinematics and filters with SciPy Butterworth.
- Measures foot weight-bearing percentage.
- Executes rule-based Repetition State Machine against doctor's YAML limits.
- Renders the RTMPose (or MediaPipe) leg skeleton and live coaching HUD in a full-screen window.
- Records session and rep metrics into local SQLite database.
"""

import argparse
import sys
import os
import time
import select
import subprocess
import re
import cv2
import numpy as np

# Ensure local package import
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from kneeguard.kinematics import (
    extract_knee_flexion_deg,
    relative_orientation,
    apply_angle_trim,
    compute_camera_trim,
    RealtimeButterworthFilter,
)
from kneeguard.serial_reader import KneeGuardSerialReader, TelemetrySample
from kneeguard.rep_state_machine import KneeRepStateMachine
from kneeguard.vision_tracker import KneeVisionTracker
from kneeguard.calibration import (
    load_patient_config,
    load_calibration,
    raw_to_load_percent,
    load_percent_to_raw,
    save_calibration,
    FootLoadFilter
)
from kneeguard.storage import (
    init_db,
    upsert_patient,
    create_session,
    reset_session_start_time,
    save_repetition,
    finish_session,
    update_live_telemetry,
)
from kneeguard.camera_utils import find_best_camera_index, list_available_cameras, LatestFrameReader
from kneeguard.gui_overlay import (
    draw_glass_panel,
    draw_hud_header,
    draw_angle_card,
    draw_foot_load_card,
    draw_coaching_banner,
    draw_setup_start_card,
    draw_sensor_placement_guide,
    draw_exercise_instructions_modal,
    draw_session_completed_modal
)


def get_screen_resolution() -> tuple:
    """Detect current physical desktop resolution using xrandr."""
    try:
        out = subprocess.check_output(["xrandr"], stderr=subprocess.DEVNULL).decode('utf-8')
        m = re.search(r"current\s+(\d+)\s+x\s+(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return 1920, 1080


def main():
    parser = argparse.ArgumentParser(description="KneeGuard Live Edge Monitoring Engine")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (e.g. 0 for internal, 2/4 for AUKEY)")
    parser.add_argument("--port", type=str, default=None, help="Serial port for ESP32 (e.g. /dev/ttyUSB0)")
    parser.add_argument("--mock", action="store_true", help="Run with synthetic simulated telemetry (mock mode)")
    parser.add_argument("--list-cameras", action="store_true", help="List all connected cameras and exit")
    parser.add_argument("--pose-model", choices=["rtmpose", "mediapipe"], default=None,
                        help="Camera pose model: rtmpose or mediapipe (default: pose_model in config.yaml)")
    parser.add_argument("--rtm-mode", choices=["lightweight", "balanced", "performance"], default=None,
                        help="RTMPose size: lightweight, balanced, performance (default: rtm_mode in config.yaml)")
    args = parser.parse_args()

    if args.list_cameras:
        print("\n=== Connected Video Devices ===")
        cams = list_available_cameras()
        for c in cams:
            ext = "[External USB]" if c["is_external"] else "[Integrated]"
            print(f"  Index {c['index']}: {c['name']} ({c['path']}) {ext}")
        print()
        sys.exit(0)

    print("=" * 65)
    print("     KneeGuard: Smart Recovery Monitoring — Live Edge Engine")
    print("=" * 65)

    # 1. Detect Desktop Resolution
    screen_w, screen_h = get_screen_resolution()
    print(f"[+] Detected Desktop Resolution: {screen_w} x {screen_h}")

    # 2. Load Configurations
    cfg = load_patient_config()
    calib = load_calibration()
    q_neutral = np.array(calib.get("q_neutral", [1.0, 0.0, 0.0, 0.0]))
    angle_offset_deg = float(calib.get("angle_offset_deg", 0.0))
    fsr_tare = calib.get("fsr_tare", 0)
    fsr_full_scale = calib.get("fsr_full_scale", 3500)

    calib_feedback_text = ""
    calib_feedback_time = 0.0
    calib_feedback_is_warn = False
    vision_angle = None
    show_instructions = False  # Starts hidden; toggled with 'i'
    show_guide = True          # Shows anatomical sensor placement guide; toggled with 'g'
    exercise_started = False   # Gated OFF during sensor setup & calibration until [START]
    has_started_once = False
    session_start_time = time.time()
    ui_mouse_state = {
        "hover": (0, 0),
        "clicked": False,
        "btn_rect": (0, 0, 0, 0),
    }

    print(f"[+] Loaded Profile: {cfg.get('patient_name')} ({cfg.get('patient_id')})")
    print(f"    - Target ROM: {cfg.get('target_min_rom_deg')} deg to {cfg.get('target_max_rom_deg')} deg")
    print(f"    - Max Weight-Bearing Limit: {cfg.get('max_weight_bearing_percent')}% Body Weight")
    print(f"    - Prescribed Reps: {cfg.get('prescribed_reps')}")

    # 3. Initialize Database & Session
    init_db()
    upsert_patient(cfg)
    session_id = create_session(cfg.get('patient_id', 'DEMO'), prescription=cfg)  # store the targets used
    print(f"[+] SQLite Session #{session_id} opened (WAL concurrent-read mode active).")

    # 4. Initialize Filters & State Machine
    filter_engine = RealtimeButterworthFilter(cutoff_hz=float(cfg.get('imu_filter_cutoff_hz', 3.5)),
                                              fs_hz=float(cfg.get('stream_fps', 50)))
    fsr_filter = FootLoadFilter(alpha=float(cfg.get('fsr_filter_alpha', 0.25)), tare=fsr_tare, full_scale=fsr_full_scale,
                                deadband_pct=float(cfg.get('fsr_deadband_pct', 5.0)))
    fsm = KneeRepStateMachine(
        target_min_rom=cfg.get('target_min_rom_deg', 50.0),
        target_max_rom=cfg.get('target_max_rom_deg', 60.0),
        max_allowed_load_pct=cfg.get('max_weight_bearing_percent', 40.0),
        rest_threshold_deg=cfg.get('rest_threshold_deg', 30.0),
        prescribed_reps=cfg.get('prescribed_reps', 10),
        min_rep_duration_sec=float(cfg.get('min_rep_duration_sec', 1.2)),
    )

    # 5. Initialize Serial Streamer (ESP32)
    serial_port = args.port or cfg.get('serial_port', '/dev/ttyUSB0')
    # Synthetic mode follows the prescription: knee swings from (rest - 10) to (target min + 5) deg,
    # and foot load stays at 20-60 % of the load limit, so mock reps can pass.
    rest_deg = float(cfg.get('rest_threshold_deg', 30.0))
    target_deg = float(cfg.get('target_min_rom_deg', 50.0))
    load_limit = float(cfg.get('max_weight_bearing_percent', 40.0))
    deadband = float(cfg.get('fsr_deadband_pct', 5.0))
    mock_fsr_range = (load_percent_to_raw(0.2 * load_limit, fsr_tare, fsr_full_scale, deadband),
                      load_percent_to_raw(0.6 * load_limit, fsr_tare, fsr_full_scale, deadband))
    reader = KneeGuardSerialReader(port=serial_port, baudrate=cfg.get('baud_rate', 115200), mock_mode=args.mock,
                                   liveness_timeout_sec=float(cfg.get('imu_liveness_timeout_sec', 0.4)),
                                   mock_angle_range=(max(0.0, rest_deg - 10.0), target_deg + 5.0),
                                   mock_fsr_range=mock_fsr_range)
    reader.start()

    # 6. Initialize Camera (Auto-detect AUKEY / External Webcam)
    camera_idx = args.camera if args.camera is not None else find_best_camera_index(cfg.get('camera_index', 'auto'))
    print(f"[+] Opening Camera Index: {camera_idx}")

    cap = cv2.VideoCapture(camera_idx)
    WINDOW_NAME = "KneeGuard - Live Recovery Monitor"
    is_fullscreen = True

    def on_mouse_event(event, mx, my, _flags, _param):
        ui_mouse_state["hover"] = (mx, my)
        if event == cv2.EVENT_LBUTTONDOWN:
            bx1, by1, bx2, by2 = ui_mouse_state["btn_rect"]
            if bx1 <= mx <= bx2 and by1 <= my <= by2:
                ui_mouse_state["clicked"] = True

    if not cap.isOpened():
        print(f"[!] Warning: Camera index {camera_idx} could not be opened. Running in sensor-only mode.")
        vision_tracker = None
    else:
        # Request high resolution from AUKEY webcam
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # Always use the NEWEST frame (no seconds of lag when the pose model is slow)
        cap = LatestFrameReader(cap)

        # Create borderless fullscreen window
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WINDOW_NAME, on_mouse_event)

        pose_model = args.pose_model or cfg.get('pose_model', 'rtmpose')
        vision_tracker = KneeVisionTracker(
            operated_leg=cfg.get('operated_leg', 'right'),
            backend=pose_model,
            rtm_mode=args.rtm_mode or cfg.get('rtm_mode', 'lightweight'),
            min_score=float(cfg.get('pose_min_score', 0.3)),
            det_frequency=int(cfg.get('pose_det_frequency', 7)),
        )
        print(f"[+] Vision Tracker initialized with pose model: {pose_model} (True Fullscreen).")

    print("\n[+] System running in PRE-EXERCISE SETUP mode (Repetition counting LOCKED)!")
    print("    1. Wear sensors, straighten leg fully & press 'c' (IMU zero). 't' tares foot.")
    print("       Optional: press 'v' to trim the IMU to the camera (zero is kept).")
    print(f"    2. Rest leg in starting zone (<= {float(cfg.get('rest_threshold_deg', 30.0)):.0f} deg).")
    print("    3. Click [START EXERCISE] on screen or press [SPACE] / 's' to start counting reps!")
    print("    - Press 'p' anytime during exercise to pause counting & re-adjust sensors.")
    print("    - Press 'i' for Exercise Instructions | 'g' for Sensor Guide | 'f' Fullscreen | 'q' Exit.\n")

    def try_activate_exercise(current_filtered_angle: float, hw_active: bool, rest_limit: float) -> None:
        nonlocal exercise_started, has_started_once, session_start_time
        nonlocal calib_feedback_text, calib_feedback_time, calib_feedback_is_warn

        if not hw_active:
            calib_feedback_text = "CANNOT START: Connect ESP32 USB first!"
            calib_feedback_is_warn = True
            calib_feedback_time = time.time()
            print("\n[SETUP] Cannot start yet — ESP32 sensors are offline.")
            return

        if current_filtered_angle > rest_limit:
            calib_feedback_text = (
                f"SET LEG <= {rest_limit:.0f} deg FIRST (Now {current_filtered_angle:.1f} deg)"
            )
            calib_feedback_is_warn = True
            calib_feedback_time = time.time()
            print(
                f"\n[SETUP] Hold on: Leg is at {current_filtered_angle:.1f} deg (> {rest_limit:.0f} deg). "
                f"Move leg into the <= {rest_limit:.0f} deg rest zone before starting!"
            )
            return

        if not has_started_once:
            fsm.reset_session()
            session_start_time = time.time()
            reset_session_start_time(session_id)
            has_started_once = True
            calib_feedback_text = f"EXERCISE STARTED! Counting active ({current_filtered_angle:.1f} deg)"
            print(f"\n[START] Exercise started at {current_filtered_angle:.1f} deg! Rep counting unlocked.")
        else:
            fsm.reset_current_rep()
            calib_feedback_text = f"EXERCISE RESUMED! Counting active ({current_filtered_angle:.1f} deg)"
            print(f"\n[RESUME] Exercise resumed at {current_filtered_angle:.1f} deg!")

        exercise_started = True
        calib_feedback_is_warn = False
        calib_feedback_time = time.time()

    try:
        last_print = 0.0
        last_live_sync = 0.0
        filtered_angle = 0.0
        load_pct = 0.0
        while True:
            # A. Fetch latest serial sample
            sample = reader.get_latest()
            if sample is None:
                # Hardware offline fallback: keep loop running so camera and UI render
                sample = TelemetrySample(
                    timestamp_ms=0,
                    q_thigh=np.array([1.0, 0.0, 0.0, 0.0]),
                    q_shank=np.array([1.0, 0.0, 0.0, 0.0]),
                    fsr_raw=0,
                    direct_angle=0.0,
                    reception_time=time.time(),
                    is_live_sensor=False,
                    is_thigh_live=False,
                    is_shank_live=False,
                    is_mock=False
                )

            is_hardware_active = sample.is_live_sensor or sample.is_mock
            rest_thresh = float(cfg.get('rest_threshold_deg', 30.0))

            # B. Compute & filter IMU knee angle for EVERY new sample (50 Hz), once each.
            #    The camera loop is slower (~25 fps): using only the latest sample would
            #    skip samples and make the 50 Hz Butterworth filter lag (wrong cutoff).
            new_samples = reader.drain_new()
            fsm_inputs = []  # (filtered angle, load %) for each new sample, in order
            if is_hardware_active:
                for s_new in new_samples:
                    raw_angle = extract_knee_flexion_deg(s_new.q_thigh, s_new.q_shank, q_neutral=q_neutral)
                    # Apply the camera-sync trim from [V] (0.0 after [C])
                    raw_angle = apply_angle_trim(raw_angle, angle_offset_deg)
                    filtered_angle = filter_engine.filter(raw_angle)
                    load_pct = fsr_filter.filter_raw(s_new.fsr_raw)
                    fsm_inputs.append((filtered_angle, load_pct))
            else:
                filtered_angle = 0.0
                load_pct = 0.0

            # D. Update Repetition State Machine (Gated until patient finishes setup & clicks START)
            if not is_hardware_active:
                completed_rep = None
                fsm_state_name = "OFFLINE"
                fsm_cue_text = "HARDWARE OFFLINE - Connect ESP32 via USB to start monitoring"
            elif not exercise_started:
                completed_rep = None
                fsm_state_name = "PAUSED" if has_started_once else "SETUP"
                if filtered_angle <= rest_thresh:
                    fsm_cue_text = (
                        f"READY ({filtered_angle:.1f} deg in <= {rest_thresh:.0f} deg zone)! "
                        f"Click [START EXERCISE] or press [SPACE]."
                    )
                else:
                    fsm_cue_text = (
                        f"SETUP: Place leg in <= {rest_thresh:.0f} deg rest zone "
                        f"(Now {filtered_angle:.1f} deg) before Starting."
                    )
            else:
                for fa, lp in fsm_inputs:
                    # vision_angle = latest camera angle (from the previous frame), stored at the rep peak
                    completed_rep = fsm.update(fa, lp, vision_angle=vision_angle)
                    if not completed_rep:
                        continue
                    save_repetition(session_id, completed_rep)
                    print(f"\n>>> [REP COMPLETED] #{completed_rep.rep_number} | "
                          f"Peak ROM: {completed_rep.peak_angle_deg} deg | "
                          f"Max Load: {completed_rep.max_load_percent}% | "
                          f"Valid: {completed_rep.is_valid} | "
                          f"Flags: {completed_rep.error_flags}")
                    stats = fsm.get_summary_stats()
                    prescribed = cfg.get('prescribed_reps', 10)
                    if stats.get('valid_reps', 0) >= prescribed:
                        print("\n" + "=" * 68)
                        print("          ★ TARGET REACHED: EXERCISE COMPLETED! ★")
                        print("=" * 68)
                        print(f"Congratulations! {stats.get('valid_reps')} / {prescribed} Prescribed Repetitions Completed.")
                        print(f"Data saved to: data/sessions/session_{session_id}.csv")
                        print("To view your session data anytime, run:")
                        print("  python3 scripts/view_session_data.py")
                        print("Press [Q] or [ESC] to finalize and exit.")
                        print("=" * 68 + "\n")
                fsm_state_name = fsm.state.value
                fsm_cue_text = fsm.current_coaching_cue

            # E. Process Camera Frame (if available)
            if cap.isOpened() and vision_tracker:
                ret, frame = cap.read()
                if ret:
                    # Detect the leg on the CAMERA frame (faster, true pixel geometry), then
                    # scale to the full desktop resolution (e.g. 1920x1080) for display.
                    imu_display_val = filtered_angle if is_hardware_active else None
                    frame, vision_angle = vision_tracker.process_frame(
                        frame, imu_angle_deg=imu_display_val, display_size=(screen_w, screen_h)
                    )

                    # --- 1. TOP MEDICAL HUD HEADER ---
                    elapsed_sec = (time.time() - session_start_time) if has_started_once else 0.0
                    draw_hud_header(
                        frame,
                        screen_w,
                        patient_name=cfg.get('patient_name', 'Patient'),
                        patient_id=cfg.get('patient_id', 'DEMO'),
                        operated_leg=cfg.get('operated_leg', 'right'),
                        elapsed_sec=elapsed_sec,
                        is_live_imu=sample.is_live_sensor,
                        is_mock=sample.is_mock
                    )

                    # --- 2. TOP-LEFT JOINT KINEMATICS CARD ---
                    draw_angle_card(
                        frame,
                        25,
                        68,
                        imu_display_val,
                        vision_angle,
                        is_live_imu=sample.is_live_sensor,
                        is_mock=sample.is_mock
                    )

                    # --- 3. CALIBRATION / SETUP NOTIFICATION BANNER (if active) ---
                    if time.time() - calib_feedback_time < 3.8 and calib_feedback_text:
                        banner_col = (0, 165, 255) if calib_feedback_is_warn else (0, 255, 0)
                        banner_bg = (24, 20, 14) if calib_feedback_is_warn else (15, 26, 20)
                        draw_glass_panel(frame, 25, 218, 600, 40, bg_color=banner_bg, border_color=banner_col, alpha=0.92, border_thickness=2)
                        cv2.putText(frame, calib_feedback_text, (38, 244), cv2.FONT_HERSHEY_SIMPLEX, 0.52, banner_col, 2, cv2.LINE_AA)

                    # --- 4. TOP-RIGHT FOOT FORCE CARD ---
                    card_w = 390
                    max_limit = cfg.get('max_weight_bearing_percent', 40.0)
                    draw_foot_load_card(
                        frame,
                        screen_w - card_w - 25,
                        68,
                        load_pct,
                        max_limit=max_limit,
                        is_live_imu=sample.is_live_sensor,
                        is_mock=sample.is_mock
                    )

                    # --- 5. ON-SCREEN SENSOR PLACEMENT GUIDE ---
                    if show_guide:
                        guide_y = max(265, screen_h - 115 - 235)
                        draw_sensor_placement_guide(
                            frame,
                            25,
                            guide_y,
                            is_live_imu=sample.is_live_sensor,
                            is_mock=sample.is_mock
                        )

                    # --- 5B. PRE-EXERCISE SETUP & CLICKABLE [START EXERCISE] CARD ---
                    if not exercise_started:
                        setup_w = 435
                        setup_x = screen_w - setup_w - 25
                        setup_y = 222
                        hx, hy = ui_mouse_state["hover"]
                        bx1, by1, bx2, by2 = ui_mouse_state["btn_rect"]
                        is_hovered = (not show_instructions) and (bx1 <= hx <= bx2 and by1 <= hy <= by2)
                        btn_rect = draw_setup_start_card(
                            frame,
                            setup_x,
                            setup_y,
                            imu_angle=imu_display_val,
                            vision_angle=vision_angle,
                            rest_threshold_deg=rest_thresh,
                            is_live_imu=sample.is_live_sensor,
                            is_mock=sample.is_mock,
                            is_paused=has_started_once,
                            is_hovered=is_hovered
                        )
                        ui_mouse_state["btn_rect"] = (0, 0, 0, 0) if show_instructions else btn_rect
                    else:
                        ui_mouse_state["btn_rect"] = (0, 0, 0, 0)

                    # --- 6. BOTTOM FULL-WIDTH CLINICAL COACHING BANNER ---
                    rep_stats = fsm.get_summary_stats()
                    draw_coaching_banner(
                        frame,
                        screen_w,
                        screen_h,
                        rep_stats=rep_stats,
                        prescribed_reps=cfg.get('prescribed_reps', 10),
                        state_name=fsm_state_name,
                        cue_text=fsm_cue_text,
                        target_min_rom=cfg.get('target_min_rom_deg', 50.0)
                    )

                    # --- 7. EXERCISE INSTRUCTIONS MODAL ([I] key toggle) ---
                    if show_instructions:
                        draw_exercise_instructions_modal(
                            frame,
                            screen_w,
                            screen_h,
                            target_min_rom=cfg.get('target_min_rom_deg', 50.0),
                            target_max_rom=cfg.get('target_max_rom_deg', 60.0),
                            max_load=cfg.get('max_weight_bearing_percent', 40.0),
                            min_duration=cfg.get('min_rep_duration_sec', 1.2),
                            rest_threshold_deg=rest_thresh
                        )

                    # --- 8. SESSION COMPLETED CELEBRATION MODAL ---
                    stats = fsm.get_summary_stats()
                    prescribed = cfg.get('prescribed_reps', 10)
                    if stats.get('valid_reps', 0) >= prescribed:
                        csv_file_display = f"data/sessions/session_{session_id}.csv"
                        draw_session_completed_modal(
                            frame,
                            screen_w,
                            screen_h,
                            session_id=session_id,
                            valid_reps=stats.get('valid_reps', 0),
                            prescribed_reps=prescribed,
                            mean_rom=stats.get('mean_rom', 0.0),
                            csv_path=csv_file_display
                        )

                    cv2.imshow(WINDOW_NAME, frame)

                    # Handle clickable [START EXERCISE] mouse event
                    if ui_mouse_state["clicked"]:
                        ui_mouse_state["clicked"] = False
                        if not exercise_started and not show_instructions:
                            try_activate_exercise(filtered_angle, is_hardware_active, rest_thresh)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # 'q' or Esc to quit
                        break
                    elif key in (ord(' '), ord('s'), ord('S'), 10, 13):  # SPACE / S / Enter to Start Exercise
                        if not exercise_started:
                            try_activate_exercise(filtered_angle, is_hardware_active, rest_thresh)
                    elif key in (ord('p'), ord('P')):  # 'p' to Pause counting for sensor adjustment
                        if exercise_started and fsm.state.value != "COMPLETED":
                            exercise_started = False
                            fsm.reset_current_rep()
                            calib_feedback_text = "PAUSED: Rep counting locked for sensor setup."
                            calib_feedback_is_warn = True
                            calib_feedback_time = time.time()
                            print("\n[PAUSE] Rep counting paused. Adjust sensors & press [SPACE] to resume.")
                    elif key == ord('i'):  # 'i' to toggle Exercise Instructions modal
                        show_instructions = not show_instructions
                    elif key == ord('g'):  # 'g' to toggle Sensor Placement Guide
                        show_guide = not show_guide
                    elif key == ord('f'):  # 'f' to toggle fullscreen
                        is_fullscreen = not is_fullscreen
                        prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)
                    elif key == ord('t'):  # 't' to Tare Foot FSR load sensor
                        fsr_tare = sample.fsr_raw
                        fsr_filter.tare = fsr_tare
                        save_calibration(q_neutral, fsr_tare, fsr_full_scale, angle_offset_deg)
                        calib_feedback_text = f"CALIBRATED: FOOT FSR TARED (Baseline: {fsr_tare})"
                        calib_feedback_is_warn = False
                        calib_feedback_time = time.time()
                        print(f"\n[CALIBRATION] Foot FSR Tared to raw count {fsr_tare}.")
                    elif key == ord('c'):  # 'c' to Tare / Zero neutral straight leg pose
                        if is_hardware_active:
                            q_neutral = relative_orientation(sample.q_thigh, sample.q_shank)
                            angle_offset_deg = 0.0
                            save_calibration(q_neutral, fsr_tare, fsr_full_scale, 0.0)
                            filter_engine.reset()
                            fsm.reset_current_rep()
                            calib_feedback_text = "CALIBRATED: IMU ZEROED AT STRAIGHT POSE (0.0 deg)"
                            calib_feedback_is_warn = False
                            calib_feedback_time = time.time()
                            print(f"\n[CALIBRATION] IMU Zeroed at Straight Pose. q_neutral set to {np.round(q_neutral, 3)}.")
                    elif key == ord('v'):  # 'v' to Auto-Sync IMU with Camera Vision Angle
                        if not is_hardware_active:
                            calib_feedback_text = "CANNOT SYNC: Connect ESP32 USB first!"
                            calib_feedback_is_warn = True
                            calib_feedback_time = time.time()
                        elif vision_angle is None:
                            calib_feedback_text = "CAMERA POSE NOT DETECTED: Step leg into view or press [C]"
                            calib_feedback_is_warn = True
                            calib_feedback_time = time.time()
                        elif np.allclose(q_neutral, [1.0, 0.0, 0.0, 0.0]):
                            # No straight-leg zero yet: a trim alone cannot make the IMU correct.
                            calib_feedback_text = "SYNC NEEDS ZERO: Straighten leg & press [C] first"
                            calib_feedback_is_warn = True
                            calib_feedback_time = time.time()
                        else:
                            # Only set a trim so that IMU = camera at this pose.
                            # NEVER move q_neutral here: it must stay the [C] straight-leg zero.
                            # (The IMU angle is an unsigned rotation size. A zero at a bent pose
                            # makes the angle grow again when the leg straightens.)
                            angle_offset_deg = compute_camera_trim(
                                sample.q_thigh, sample.q_shank, q_neutral, float(vision_angle)
                            )
                            save_calibration(q_neutral, fsr_tare, fsr_full_scale, angle_offset_deg)
                            filter_engine.reset()
                            fsm.reset_current_rep()
                            calib_feedback_text = f"AUTO-SYNCED: IMU MATCHED CAMERA ({vision_angle:.1f} deg)"
                            calib_feedback_is_warn = False
                            calib_feedback_time = time.time()
                            print(
                                f"\n[CALIBRATION] IMU Synced to Camera at {vision_angle:.1f} deg "
                                f"(Trim: {angle_offset_deg:.1f} deg). Straight-leg zero kept."
                            )
                    elif key == ord('r'):  # 'r' to Reset calibration offset
                        q_neutral = np.array([1.0, 0.0, 0.0, 0.0])
                        angle_offset_deg = 0.0
                        save_calibration(q_neutral, fsr_tare, fsr_full_scale, 0.0)
                        filter_engine.reset()
                        fsr_filter.reset()
                        fsm.reset_current_rep()
                        calib_feedback_text = "CALIBRATION RESET TO RAW"
                        calib_feedback_is_warn = True
                        calib_feedback_time = time.time()
                        print("\n[CALIBRATION] Reset to raw uncalibrated orientation.")
            else:
                # Sensor-only headless fallback (no camera window): allow Enter / 's' in terminal to Start
                if not exercise_started and sys.stdin.isatty():
                    rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
                    if rlist:
                        _ = sys.stdin.readline()
                        try_activate_exercise(filtered_angle, is_hardware_active, rest_thresh)
                time.sleep(0.02)

            # F. Live Dashboard Heartbeat (100 ms / 10 Hz) & Terminal Printout (200 ms)
            now = time.time()
            if now - last_live_sync >= 0.10:
                last_live_sync = now
                stats = fsm.get_summary_stats()
                update_live_telemetry(
                    session_id=session_id,
                    patient_id=cfg.get('patient_id', 'KNEEGUARD_DEMO_01'),
                    imu_angle_deg=filtered_angle,
                    vision_angle_deg=vision_angle,
                    foot_load_pct=load_pct,
                    fsm_state=fsm_state_name,
                    valid_reps=stats['valid_reps'],
                    total_reps=stats['total_reps'],
                    prescribed_reps=cfg.get('prescribed_reps', 10),
                    coaching_cue=fsm_cue_text,
                    is_hardware_active=is_hardware_active,
                    is_mock=sample.is_mock,
                )

            if now - last_print >= 0.2:
                last_print = now
                stats = fsm.get_summary_stats()
                sys.stdout.write(
                    f"\r[State: {fsm_state_name:8s}] Angle: {filtered_angle:5.1f}° | "
                    f"Load: {load_pct:4.1f}% | "
                    f"Valid Reps: {stats['valid_reps']}/{cfg.get('prescribed_reps')} | "
                    f"Cue: {fsm_cue_text[:35]}   "
                )
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n[!] Session interrupted by user.")
    finally:
        # 7. Cleanup & Finalize
        print("\n\nFinalizing session...")
        reader.close()
        if cap.isOpened():
            cap.release()
            cv2.destroyAllWindows()
        if vision_tracker:
            vision_tracker.release()

        stats = fsm.get_summary_stats()
        update_live_telemetry(
            session_id=session_id,
            patient_id=cfg.get('patient_id', 'KNEEGUARD_DEMO_01'),
            imu_angle_deg=0.0,
            vision_angle_deg=None,
            foot_load_pct=0.0,
            fsm_state="IDLE",
            valid_reps=stats.get('valid_reps', 0),
            total_reps=stats.get('total_reps', 0),
            prescribed_reps=cfg.get('prescribed_reps', 10),
            coaching_cue="Session finalized. Ready for physiotherapist review.",
            is_hardware_active=False,
        )
        csv_file = finish_session(session_id, stats)

        print("\n" + "=" * 68)
        print("                 SESSION REHABILITATION SUMMARY")
        print("=" * 68)
        print(f"Total Repetitions Attempted : {stats.get('total_reps', 0)}")
        print(f"Clinically Valid Repetitions: {stats.get('valid_reps', 0)} / {cfg.get('prescribed_reps', 10)}")
        print(f"Adherence Rate             : {round((stats.get('valid_reps', 0) / max(1, cfg.get('prescribed_reps', 10))) * 100, 1)}%")
        print(f"Mean Peak Range of Motion   : {stats.get('mean_rom', 0.0)} deg")
        print(f"Max Peak Range of Motion    : {stats.get('max_rom', 0.0)} deg")
        print("-" * 68)
        print(f"📁 CSV Report Saved At: {csv_file}")
        print(f"📁 SQLite Database:     data/kneeguard.db (Session #{session_id})")
        print("To view your repetition table anytime, run:")
        print("  python3 scripts/view_session_data.py")
        print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
