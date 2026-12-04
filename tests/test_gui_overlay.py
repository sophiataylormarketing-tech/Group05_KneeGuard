"""
test_gui_overlay.py — Unit tests for KneeGuard medical HUD and overlay graphics.
"""

import numpy as np
import pytest
from kneeguard.gui_overlay import (
    draw_glass_panel,
    draw_hud_header,
    draw_angle_card,
    draw_foot_load_card,
    draw_coaching_banner,
    draw_setup_start_card,
    draw_sensor_placement_guide,
    draw_ar_target_ghost,
    draw_exercise_instructions_modal,
    draw_session_completed_modal
)


@pytest.fixture
def dummy_frame():
    """Generates a dummy 1920x1080 3-channel BGR test image."""
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _draw_glass_panel(dummy_frame):
    # Standard inside boundary
    draw_glass_panel(dummy_frame, 10, 10, 200, 100, alpha=0.5)
    # Edge case: partial clipping outside boundary
    draw_glass_panel(dummy_frame, -50, -50, 100, 100, alpha=0.5)
    # Edge case: fully outside boundary (should safely return without error)
    draw_glass_panel(dummy_frame, 3000, 3000, 100, 100, alpha=0.5)
    assert dummy_frame.shape == (1080, 1920, 3)


def _draw_hud_header(dummy_frame):
    draw_hud_header(
        dummy_frame,
        screen_w=1920,
        patient_name="Test Patient",
        patient_id="TEST_01",
        operated_leg="right",
        elapsed_sec=125.0,
        is_live_imu=True
    )
    # Offline IMU indicator
    draw_hud_header(
        dummy_frame,
        screen_w=1920,
        patient_name="Test Patient",
        patient_id="TEST_01",
        operated_leg="left",
        elapsed_sec=0.0,
        is_live_imu=False
    )


def _draw_angle_card(dummy_frame):
    # None values
    draw_angle_card(dummy_frame, 20, 70, imu_angle=None, vision_angle=None, is_live_imu=False)
    # Live IMU only
    draw_angle_card(dummy_frame, 20, 70, imu_angle=45.0, vision_angle=None, is_live_imu=True)
    # Both active and aligned (< 15 deg)
    draw_angle_card(dummy_frame, 20, 70, imu_angle=45.0, vision_angle=46.5, is_live_imu=True)
    # Both active and divergent (> 15 deg)
    draw_angle_card(dummy_frame, 20, 70, imu_angle=80.0, vision_angle=40.0, is_live_imu=True)


def _draw_foot_load_card(dummy_frame):
    # Safe low load
    draw_foot_load_card(dummy_frame, 1400, 70, load_pct=10.0, max_limit=30.0)
    # Warning near limit
    draw_foot_load_card(dummy_frame, 1400, 70, load_pct=26.0, max_limit=30.0)
    # Overload
    draw_foot_load_card(dummy_frame, 1400, 70, load_pct=45.0, max_limit=30.0)
    # Extreme > 100%
    draw_foot_load_card(dummy_frame, 1400, 70, load_pct=120.0, max_limit=30.0)


def _draw_coaching_banner(dummy_frame):
    stats = {"valid_reps": 4, "total_reps": 5}
    for state in ["SETUP", "PAUSED", "REST", "FLEXING", "PEAK_HOLD", "EXTENDING"]:
        draw_coaching_banner(
            dummy_frame,
            screen_w=1920,
            screen_h=1080,
            rep_stats=stats,
            prescribed_reps=10,
            state_name=state,
            cue_text="Smooth movement towards target.",
            target_min_rom=70.0
        )


def _draw_setup_start_card(dummy_frame):
    # 1. Offline sensors (locked button)
    rect1 = draw_setup_start_card(
        dummy_frame, 1475, 222,
        imu_angle=None, vision_angle=None,
        rest_threshold_deg=30.0, is_live_imu=False, is_mock=False
    )
    assert len(rect1) == 4
    assert rect1[2] > rect1[0] and rect1[3] > rect1[1]

    # 2. Live sensors but leg bent above 30 deg (locked button)
    rect2 = draw_setup_start_card(
        dummy_frame, 1475, 222,
        imu_angle=68.5, vision_angle=25.0,
        rest_threshold_deg=30.0, is_live_imu=True, is_mock=False
    )
    assert rect2 == rect1

    # 3. Live sensors, synced, leg in 20-30 deg starting zone (unlocked + hovered)
    rect3 = draw_setup_start_card(
        dummy_frame, 1475, 222,
        imu_angle=24.5, vision_angle=25.0,
        rest_threshold_deg=30.0, is_live_imu=True, is_mock=False,
        is_paused=False, is_hovered=True
    )
    assert rect3 == rect1


def _draw_sensor_placement_guide(dummy_frame):
    draw_sensor_placement_guide(dummy_frame, 25, 700, is_live_imu=True)
    draw_sensor_placement_guide(dummy_frame, 25, 700, is_live_imu=False)


def _draw_ar_target_ghost(dummy_frame):
    hip = np.array([500, 400])
    knee = np.array([700, 400])
    ankle = np.array([700, 600])

    # Normal target
    draw_ar_target_ghost(dummy_frame, hip, knee, ankle, target_rom=70.0, current_angle=45.0)
    # Aligned flash
    draw_ar_target_ghost(dummy_frame, hip, knee, ankle, target_rom=70.0, current_angle=70.5)
    # Degenerate zero-length vector
    draw_ar_target_ghost(dummy_frame, hip, hip, hip, target_rom=70.0, current_angle=0.0)


def _draw_exercise_instructions_modal(dummy_frame):
    draw_exercise_instructions_modal(
        dummy_frame,
        screen_w=1920,
        screen_h=1080,
        target_min_rom=70.0,
        target_max_rom=95.0,
        max_load=30.0,
        min_duration=1.2
    )

    # Smaller screen (e.g. 1280x720)
    frame_720p = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_exercise_instructions_modal(
        frame_720p,
        screen_w=1280,
        screen_h=720,
        target_min_rom=70.0,
        target_max_rom=95.0,
        max_load=30.0,
        min_duration=1.2
    )


def _draw_session_completed_modal(dummy_frame):
    draw_session_completed_modal(
        dummy_frame,
        screen_w=1920,
        screen_h=1080,
        session_id=18,
        valid_reps=10,
        prescribed_reps=10,
        mean_rom=54.2,
        csv_path="data/sessions/session_18.csv"
    )



def test_all_hud_panels_draw(dummy_frame):
    _draw_glass_panel(dummy_frame)
    _draw_hud_header(dummy_frame)
    _draw_angle_card(dummy_frame)
    _draw_foot_load_card(dummy_frame)
    _draw_coaching_banner(dummy_frame)
    _draw_setup_start_card(dummy_frame)
    _draw_sensor_placement_guide(dummy_frame)
    _draw_ar_target_ghost(dummy_frame)
    _draw_exercise_instructions_modal(dummy_frame)
    _draw_session_completed_modal(dummy_frame)
