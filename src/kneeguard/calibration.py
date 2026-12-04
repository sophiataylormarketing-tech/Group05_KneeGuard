"""
calibration.py — Calibration routines for neutral standing pose and foot force scaling.

Saves offsets to YAML to remove physical mounting variations and calibrate per-patient body weight.
"""

import os
import yaml
import numpy as np
from typing import Dict, Any, Optional

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "../config.yaml")
CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "../../data/calibration.yaml")


def load_patient_config(config_path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load per-patient targets and limits set by the physician."""
    if not os.path.exists(config_path):
        # Default fallback (marked EXAMPLE ONLY per clinical constraint)
        return {
            "patient_id": "PT_001",
            "body_weight_kg": 75.0,
            "target_min_rom_deg": 50.0,
            "target_max_rom_deg": 60.0,
            "max_weight_bearing_percent": 40.0,  # e.g. 40% partial weight bearing
            "prescribed_reps": 10,
            "exercise_type": "seated_knee_flexion"
        }

    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_calibration(calib_path: str = CALIBRATION_PATH) -> Dict[str, Any]:
    """Load neutral pose quaternion and FSR tare from YAML."""
    if not os.path.exists(calib_path):
        return {
            "q_neutral": [1.0, 0.0, 0.0, 0.0],
            "angle_offset_deg": 0.0,
            "fsr_tare": 0,
            "fsr_full_scale": 3500
        }

    with open(calib_path, 'r') as f:
        data = yaml.safe_load(f) or {}
        if "angle_offset_deg" not in data:
            data["angle_offset_deg"] = 0.0
        if "fsr_tare" not in data:
            data["fsr_tare"] = 0
        if "fsr_full_scale" not in data:
            data["fsr_full_scale"] = 3500
        return data


def save_calibration(q_neutral: np.ndarray, fsr_tare: int, fsr_full_scale: int, angle_offset_deg: float = 0.0, calib_path: str = CALIBRATION_PATH):
    """Save calibration parameters to YAML."""
    os.makedirs(os.path.dirname(calib_path), exist_ok=True)
    data = {
        "q_neutral": [float(x) for x in q_neutral],
        "angle_offset_deg": float(angle_offset_deg),
        "fsr_tare": int(fsr_tare),
        "fsr_full_scale": int(fsr_full_scale)
    }
    with open(calib_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"[+] Calibration successfully saved to {calib_path}")


def raw_to_load_percent(
    raw_fsr: int,
    tare: int = 0,
    full_scale: int = 3500,
    deadband_pct: float = 5.0,
    smooth_scale: bool = True
) -> float:
    """
    Convert raw 12-bit ADC reading into percentage of full load (0 - 100%).
    Accounts for baseline tare, enforces deadband floor (rejecting unpressed noise),
    and smoothly scales genuine foot presses from 0% to 100%.
    """
    if raw_fsr <= tare or raw_fsr <= 25:
        return 0.0
    effective_val = raw_fsr - tare
    dynamic_range = max(1, full_scale - tare)
    raw_pct = (effective_val / float(dynamic_range)) * 100.0
    if raw_pct < deadband_pct:
        return 0.0
    if smooth_scale and deadband_pct < 100.0:
        pct = ((raw_pct - deadband_pct) / (100.0 - deadband_pct)) * 100.0
    else:
        pct = raw_pct
    return min(100.0, max(0.0, round(pct, 1)))


def load_percent_to_raw(load_pct: float, tare: int = 0, full_scale: int = 3500, deadband_pct: float = 5.0) -> int:
    """Inverse of raw_to_load_percent (smooth_scale=True): the raw ADC value that shows load_pct."""
    raw_pct = deadband_pct + float(load_pct) * (100.0 - deadband_pct) / 100.0
    return int(round(tare + raw_pct / 100.0 * max(1, full_scale - tare)))


class ExponentialMovingAverage:
    """Standard 1st-order IIR / Exponential Moving Average (EMA) filter."""

    def __init__(self, alpha: float = 0.25, initial_value: Optional[float] = None):
        self.alpha = float(alpha)
        self.value = initial_value

    def filter(self, x: float) -> float:
        if self.value is None:
            self.value = float(x)
        else:
            self.value = self.alpha * float(x) + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self, initial_value: Optional[float] = None):
        self.value = initial_value


class FootLoadFilter:
    """
    Stabilizes real-time foot force telemetry using Exponential Moving Average (EMA)
    and empirical deadband floor filtering.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        tare: int = 1500,
        full_scale: int = 4095,
        deadband_pct: float = 5.0
    ):
        self.alpha = float(alpha)
        self.tare = int(tare)
        self.full_scale = int(full_scale)
        self.deadband_pct = float(deadband_pct)
        self.current_load: Optional[float] = None

    def filter_raw(self, raw_fsr: int) -> float:
        """Process raw 12-bit ADC reading into filtered load percentage."""
        instant_pct = raw_to_load_percent(
            raw_fsr,
            tare=self.tare,
            full_scale=self.full_scale,
            deadband_pct=self.deadband_pct
        )
        return self.filter_percent(instant_pct)

    def filter_percent(self, load_pct: float) -> float:
        """Filter an already computed load percentage."""
        target = 0.0 if load_pct < self.deadband_pct else float(load_pct)
        if self.current_load is None:
            self.current_load = target
        else:
            self.current_load = self.alpha * target + (1.0 - self.alpha) * self.current_load

        # Ensure unweighted foot drops cleanly and solidly to 0.0%
        if target == 0.0 and self.current_load < 0.5:
            self.current_load = 0.0

        return min(100.0, max(0.0, round(self.current_load, 1)))

    def reset(self, initial_value: Optional[float] = None):
        """Reset internal filter state."""
        self.current_load = initial_value

