"""
kinematics.py — Quaternion algebra, joint angle extraction, and digital filtering.

Calculates relative knee angle from thigh and shank IMU quaternions,
applies neutral standing pose calibration, and filters sensor noise with SciPy.
"""

import math
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return conjugate of unit quaternion [w, x, y, z] -> [w, -x, -y, -z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions q1 * q2."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.array([w, x, y, z], dtype=np.float64)


def relative_orientation(q_thigh: np.ndarray, q_shank: np.ndarray) -> np.ndarray:
    """
    Compute relative orientation quaternion between thigh and shank.
    q_rel = q_thigh_conj * q_shank
    """
    q_thigh_conj = quat_conjugate(q_thigh)
    return quat_multiply(q_thigh_conj, q_shank)


def quat_to_angle_deg(q: np.ndarray) -> float:
    """Convert quaternion to angle of rotation in degrees: angle = 2 * acos(|w| / norm(q))."""
    norm = float(np.linalg.norm(q))
    if norm < 1e-6:
        return 0.0
    w = abs(float(q[0])) / norm
    w = max(0.0, min(1.0, w))  # Clamp to [0, 1] to avoid domain error
    return math.degrees(2.0 * math.acos(w))


def extract_knee_flexion_deg(q_thigh: np.ndarray, q_shank: np.ndarray, q_neutral: np.ndarray = None) -> float:
    """
    Calculate the anatomical knee flexion angle (degrees).
    If a neutral pose quaternion (q_neutral) is supplied from calibration,
    it zeros the sensor mounting offset so neutral standing is 0.0 degrees.
    """
    # 1. Raw relative orientation
    q_rel = relative_orientation(q_thigh, q_shank)

    # 2. Subtract neutral standing offset if available
    if q_neutral is not None:
        q_calibrated = quat_multiply(quat_conjugate(q_neutral), q_rel)
    else:
        q_calibrated = q_rel

    # 3. Compute 3D flexion angle
    return quat_to_angle_deg(q_calibrated)


def apply_angle_trim(raw_deg: float, trim_deg: float) -> float:
    """Subtract the camera-sync trim from the IMU angle. The result is never below 0."""
    return max(0.0, float(raw_deg) - float(trim_deg))


def compute_camera_trim(q_thigh: np.ndarray, q_shank: np.ndarray, q_neutral: np.ndarray, camera_deg: float) -> float:
    """
    Return the trim that makes the IMU angle equal the camera angle at this pose.

    The straight-leg zero (q_neutral from [C]) is NOT changed. The IMU angle is an
    unsigned rotation size, so it is only correct when the zero is the straight leg.
    If the zero moves to a bent pose, the angle grows again when the leg straightens.
    """
    imu_deg = extract_knee_flexion_deg(q_thigh, q_shank, q_neutral=q_neutral)
    return imu_deg - float(camera_deg)


def knee_flexion_from_points(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> float:
    """
    Knee flexion (deg) from hip, knee and ankle points: 0 = straight, 90 = right angle.
    Accepts 2D image points or 3D world points. Use 3D points for a front camera view,
    because a 2D front view hides the bend (the thigh points at the camera).
    """
    v_thigh = np.asarray(hip, dtype=np.float64) - np.asarray(knee, dtype=np.float64)
    v_shank = np.asarray(ankle, dtype=np.float64) - np.asarray(knee, dtype=np.float64)
    denom = float(np.linalg.norm(v_thigh) * np.linalg.norm(v_shank))
    if denom < 1e-9:
        return 0.0
    cos_theta = float(np.clip(np.dot(v_thigh, v_shank) / denom, -1.0, 1.0))
    return max(0.0, 180.0 - math.degrees(math.acos(cos_theta)))


class RealtimeButterworthFilter:
    """
    Real-time 2nd-order low-pass Butterworth filter for continuous telemetry streams.
    Filters out tremor and high-frequency sensor noise sample-by-sample without phase lag spikes.
    """

    def __init__(self, cutoff_hz: float = 4.0, fs_hz: float = 50.0, order: int = 2):
        nyquist = 0.5 * fs_hz
        normal_cutoff = min(cutoff_hz / nyquist, 0.99)
        self.b, self.a = butter(order, normal_cutoff, btype='low', analog=False)
        self.zi = None

    def filter(self, value: float) -> float:
        """Process a single incoming sample and return the filtered value."""
        if self.zi is None:
            # Initialize filter steady-state with the first reading
            self.zi = lfilter_zi(self.b, self.a) * value

        filtered, self.zi = lfilter(self.b, self.a, [value], zi=self.zi)
        return float(filtered[0])

    def reset(self):
        """Reset internal filter state."""
        self.zi = None
