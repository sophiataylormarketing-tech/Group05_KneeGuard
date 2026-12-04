"""
test_kinematics.py — Unit tests for quaternion calculations and digital filtering.
"""

import math
import numpy as np
import pytest
from kneeguard.kinematics import (
    quat_conjugate,
    quat_multiply,
    relative_orientation,
    quat_to_angle_deg,
    extract_knee_flexion_deg,
    RealtimeButterworthFilter
)






def _relative_angle_pure_rotation():
    # Thigh is neutral
    q_thigh = np.array([1.0, 0.0, 0.0, 0.0])

    # Shank is rotated 90 deg around Y-axis (cos(45)=0.7071, sin(45)=0.7071)
    half_angle = math.radians(45.0)
    q_shank = np.array([math.cos(half_angle), 0.0, math.sin(half_angle), 0.0])

    angle = extract_knee_flexion_deg(q_thigh, q_shank)
    assert pytest.approx(angle, abs=0.5) == 90.0


def _neutral_pose_calibration_offset():
    # Simulate a 15-degree mounting misalignment
    half_offset = math.radians(7.5)
    q_mounting_offset = np.array([math.cos(half_offset), 0.0, math.sin(half_offset), 0.0])

    q_thigh = np.array([1.0, 0.0, 0.0, 0.0])
    q_shank_standing = q_mounting_offset  # When patient stands straight, sensors show 15 deg

    # Without calibration, reads 15 deg
    raw_angle = extract_knee_flexion_deg(q_thigh, q_shank_standing)
    assert pytest.approx(raw_angle, abs=0.5) == 15.0

    # With neutral calibration applied, straight standing zeros to 0 deg!
    calibrated_angle = extract_knee_flexion_deg(q_thigh, q_shank_standing, q_neutral=q_mounting_offset)
    assert pytest.approx(calibrated_angle, abs=0.5) == 0.0


def test_butterworth_filter_removes_noise():
    filt = RealtimeButterworthFilter(cutoff_hz=3.0, fs_hz=50.0)

    # Constant signal with alternating +/- 5.0 deg noise spikes
    clean_val = 60.0
    noisy_stream = [clean_val + (5.0 if i % 2 == 0 else -5.0) for i in range(50)]

    filtered_vals = [filt.filter(v) for v in noisy_stream]

    # After initial settling (first 20 samples), variance should be drastically reduced
    steady_state = filtered_vals[20:]
    assert np.std(steady_state) < 1.0  # High-frequency jitter suppressed


def _unnormalized_quaternion_dead_zone_prevention():
    # Simulate quantization noise from IMU registers where norm > 1.0
    q_unnormalized = np.array([1.02, 0.05, 0.0, 0.0])
    angle = quat_to_angle_deg(q_unnormalized)
    # Expected angle is ~5.6 degrees, should never be clamped to 0.0
    assert angle > 5.0
    assert pytest.approx(angle, abs=0.2) == 5.62


def _zero_quaternion_handling():
    q_zero = np.array([0.0, 0.0, 0.0, 0.0])
    assert quat_to_angle_deg(q_zero) == 0.0


def _quaternion_double_cover_negative_antipodal():
    # In SO(3), q and -q represent the exact same rotation (0 relative angle)
    q1 = np.array([0.7071, 0.7071, 0.0, 0.0])
    q2 = -q1  # antipodal representation
    angle = extract_knee_flexion_deg(q1, q2)
    assert pytest.approx(angle, abs=1e-3) == 0.0


def _180_degree_rotation_boundary():
    # 180 deg rotation about Y-axis: cos(90) = 0, sin(90) = 1 -> [0, 0, 1, 0]
    q_thigh = np.array([1.0, 0.0, 0.0, 0.0])
    q_shank = np.array([0.0, 0.0, 1.0, 0.0])
    angle = extract_knee_flexion_deg(q_thigh, q_shank)
    assert pytest.approx(angle, abs=0.1) == 180.0





# --- [V] camera sync must keep the [C] straight-leg zero (regression) ---

def _qx(deg):
    """Rotation about the knee hinge (x) axis."""
    h = math.radians(deg) / 2.0
    return np.array([math.cos(h), math.sin(h), 0.0, 0.0])


def _camera_sync_keeps_straight_leg_zero():
    from kneeguard.kinematics import compute_camera_trim, apply_angle_trim

    q_thigh = np.array([0.7071, 0.0, 0.0, 0.7071])

    def q_shank(true_deg):
        return quat_multiply(q_thigh, _qx(true_deg))

    # [C]: leg straight -> zero
    q_neutral = relative_orientation(q_thigh, q_shank(0.0))
    # [V]: leg at 25 deg, camera also reads 25 deg
    trim = compute_camera_trim(q_thigh, q_shank(25.0), q_neutral, camera_deg=25.0)

    for true_deg in (0.0, 6.0, 25.0, 60.0, 90.0, 120.0):
        raw = extract_knee_flexion_deg(q_thigh, q_shank(true_deg), q_neutral=q_neutral)
        shown = apply_angle_trim(raw, trim)
        assert shown == pytest.approx(true_deg, abs=0.5), f"true {true_deg} shown {shown}"


def _camera_sync_removes_constant_imu_error():
    from kneeguard.kinematics import compute_camera_trim, apply_angle_trim

    q_thigh = np.array([1.0, 0.0, 0.0, 0.0])
    q_neutral = relative_orientation(q_thigh, _qx(0.0))
    # IMU reads 95 deg, camera reads 90 deg -> trim 5 deg
    trim = compute_camera_trim(q_thigh, _qx(95.0), q_neutral, camera_deg=90.0)
    assert trim == pytest.approx(5.0, abs=0.5)
    raw = extract_knee_flexion_deg(q_thigh, _qx(125.0), q_neutral=q_neutral)
    assert apply_angle_trim(raw, trim) == pytest.approx(120.0, abs=0.5)


# --- Knee angle from 2D or 3D joint points ---

def _knee_flexion_from_points_2d_side_view():
    from kneeguard.kinematics import knee_flexion_from_points
    hip, knee, ankle = np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([1.0, 1.0])
    assert knee_flexion_from_points(hip, knee, ankle) == pytest.approx(90.0, abs=0.1)


def _knee_flexion_from_points_3d_front_view_seated():
    from kneeguard.kinematics import knee_flexion_from_points
    # Seated, seen from the front: thigh points at the camera (z), shank points down (y).
    hip = np.array([0.0, 0.0, 0.45])
    knee = np.array([0.0, 0.02, 0.0])
    ankle = np.array([0.0, 0.45, 0.0])
    # The flat x-y image hides the bend. The 3D points show it.
    assert knee_flexion_from_points(hip[:2], knee[:2], ankle[:2]) < 10.0
    assert knee_flexion_from_points(hip, knee, ankle) == pytest.approx(87.5, abs=3.0)



def test_relative_angle_and_neutral_calibration():
    _relative_angle_pure_rotation()
    _neutral_pose_calibration_offset()


def test_quaternion_edge_cases():
    _unnormalized_quaternion_dead_zone_prevention()
    _zero_quaternion_handling()
    _quaternion_double_cover_negative_antipodal()
    _180_degree_rotation_boundary()


def test_camera_sync_keeps_zero_and_trims_imu():
    _camera_sync_keeps_straight_leg_zero()
    _camera_sync_removes_constant_imu_error()


def test_knee_flexion_from_2d_and_3d_points():
    _knee_flexion_from_points_2d_side_view()
    _knee_flexion_from_points_3d_front_view_seated()
