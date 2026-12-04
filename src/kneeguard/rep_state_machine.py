"""
rep_state_machine.py — Explainable finite state machine for repetition counting & clinical validation.

Validates:
1. Target Range of Motion (ROM) compliance.
2. Weight-bearing limit compliance (% body weight).
3. Movement duration & fatigue tracking.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import time


class RepState(Enum):
    REST = "REST"
    FLEXING = "FLEXING"
    PEAK_HOLD = "PEAK_HOLD"
    EXTENDING = "EXTENDING"
    COMPLETED = "COMPLETED"


@dataclass
class RepResult:
    rep_number: int
    is_valid: bool
    peak_angle_deg: float
    duration_sec: float
    max_load_percent: float
    error_flags: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    start_angle_deg: float = 0.0                 # lowest rest angle before the bend
    rom_deg: float = 0.0                         # peak - start: how far the knee moved
    vision_peak_deg: Optional[float] = None      # camera angle at the IMU peak (None = leg not seen)
    imu_vision_diff_deg: Optional[float] = None  # IMU peak - camera angle at that moment


class KneeRepStateMachine:
    """
    Deterministic rule-based state machine for exercise rep counting.
    Translates raw angles and foot loading into clinical compliance metrics.
    """

    def __init__(
        self,
        target_min_rom: float = 70.0,      # Target flexion threshold (deg)
        target_max_rom: float = 95.0,      # Safe ceiling threshold (deg)
        max_allowed_load_pct: float = 40.0,# Doctor-set max % body weight allowed
        rest_threshold_deg: float = 30.0,  # Below this angle is considered relaxed resting pose (20-30 deg)
        min_rep_duration_sec: float = 1.2, # Reject jitter / false triggers under 1.2s
        prescribed_reps: int = 10          # Target repetitions prescribed by physician
    ):
        self.target_min_rom = target_min_rom
        self.target_max_rom = target_max_rom
        self.max_allowed_load_pct = max_allowed_load_pct
        self.rest_threshold_deg = rest_threshold_deg
        self.min_rep_duration_sec = min_rep_duration_sec
        self.prescribed_reps = prescribed_reps

        self.state = RepState.REST
        self.current_rep_start_time = 0.0
        self.current_peak_angle = 0.0
        self.current_max_load = 0.0
        self.current_vision_at_peak: Optional[float] = None
        self.current_start_angle = 0.0
        self.rest_min_angle: Optional[float] = None  # lowest angle seen while resting

        self.completed_reps: List[RepResult] = []
        self.current_coaching_cue = "Ready to start. Bend your knee smoothly."

    def reset_current_rep(self) -> None:
        """
        Discard any in-progress movement transient (e.g. during sensor calibration
        or setup adjustment) without erasing already-completed repetitions.
        """
        self.current_rep_start_time = 0.0
        self.current_peak_angle = 0.0
        self.current_max_load = 0.0
        self.current_vision_at_peak = None
        self.rest_min_angle = None
        if self.state != RepState.COMPLETED:
            self.state = RepState.REST
            self.current_coaching_cue = "Ready to start. Bend your knee smoothly."

    def reset_session(self) -> None:
        """Clear all session repetitions and reset state machine cleanly to REST."""
        self.completed_reps = []
        self.state = RepState.REST
        self.reset_current_rep()

    def update(self, current_angle_deg: float, current_load_pct: float,
               vision_angle: Optional[float] = None) -> Optional[RepResult]:
        """
        Process the current filtered angle and foot load.
        vision_angle: latest camera knee angle (None if the camera did not see the leg).
        Returns a RepResult when a rep finishes, else None.
        """
        now = time.time()
        result: Optional[RepResult] = None

        # Once targeted prescribed reps are reached, lock in COMPLETED state
        if self.state == RepState.COMPLETED:
            self.current_coaching_cue = f"TARGET COMPLETED ({self.prescribed_reps}/{self.prescribed_reps} Reps). Exercise Finished! Press [Q] to Save."
            return None

        # Track peak metrics during an active repetition
        if self.state != RepState.REST:
            if current_angle_deg > self.current_peak_angle:
                self.current_peak_angle = current_angle_deg
                self.current_vision_at_peak = vision_angle
            if current_load_pct > self.current_max_load:
                self.current_max_load = current_load_pct

        # Check for immediate real-time clinical warnings
        if current_load_pct > self.max_allowed_load_pct:
            self.current_coaching_cue = "CAUTION: Too much weight on operated leg!"
        elif self.state == RepState.REST:
            self.current_coaching_cue = "Bend knee smoothly towards target."

        # State Transitions:
        if self.state == RepState.REST:
            if current_angle_deg <= self.rest_threshold_deg and (self.rest_min_angle is None or current_angle_deg < self.rest_min_angle):
                self.rest_min_angle = current_angle_deg
            # Transition to FLEXING when angle crosses rest threshold
            if current_angle_deg > self.rest_threshold_deg:
                self.state = RepState.FLEXING
                self.current_rep_start_time = now
                self.current_start_angle = self.rest_min_angle if self.rest_min_angle is not None else self.rest_threshold_deg
                self.current_peak_angle = current_angle_deg
                self.current_vision_at_peak = vision_angle
                self.current_max_load = current_load_pct
                self.current_coaching_cue = "Bending... aim for target angle."

        elif self.state == RepState.FLEXING:
            if current_angle_deg >= self.target_min_rom:
                self.state = RepState.PEAK_HOLD
                self.current_coaching_cue = "Great depth! Hold briefly, then return."
            elif current_angle_deg < (self.current_peak_angle - 5.0):
                # Started extending before reaching full target
                self.state = RepState.EXTENDING
                self.current_coaching_cue = "Returning to start position."

        elif self.state == RepState.PEAK_HOLD:
            # Transition to EXTENDING once angle starts decreasing
            if current_angle_deg < (self.current_peak_angle - 4.0):
                self.state = RepState.EXTENDING
                self.current_coaching_cue = "Smoothly straighten leg back to rest."

        elif self.state == RepState.EXTENDING:
            # Rep finishes when returning to resting straight position
            if current_angle_deg <= self.rest_threshold_deg:
                rep_duration = now - self.current_rep_start_time

                # Evaluate clinical rules
                error_flags = []
                is_valid = True

                if self.current_peak_angle < self.target_min_rom:
                    is_valid = False
                    error_flags.append("SHALLOW_REP: Did not reach target angle")

                if self.current_max_load > self.max_allowed_load_pct:
                    is_valid = False
                    error_flags.append(f"OVERLOAD: Load reached {self.current_max_load:.1f}% (Limit: {self.max_allowed_load_pct}%)")

                if self.current_peak_angle > self.target_max_rom:
                    is_valid = False
                    error_flags.append(f"OVER_CEILING: Peak {self.current_peak_angle:.1f} deg above safe ceiling {self.target_max_rom:.0f} deg")

                if rep_duration < self.min_rep_duration_sec:
                    is_valid = False
                    error_flags.append("TOO_FAST: Movement completed too quickly")

                # Record rep result
                rep_num = len(self.completed_reps) + 1
                result = RepResult(
                    rep_number=rep_num,
                    is_valid=is_valid,
                    peak_angle_deg=round(self.current_peak_angle, 1),
                    duration_sec=round(rep_duration, 2),
                    max_load_percent=round(self.current_max_load, 1),
                    error_flags=error_flags,
                    timestamp=now,
                    start_angle_deg=round(self.current_start_angle, 1),
                    rom_deg=round(self.current_peak_angle - self.current_start_angle, 1),
                    vision_peak_deg=None if self.current_vision_at_peak is None else round(self.current_vision_at_peak, 1),
                    imu_vision_diff_deg=None if self.current_vision_at_peak is None
                    else round(self.current_peak_angle - self.current_vision_at_peak, 1),
                )
                self.rest_min_angle = None  # next rep measures its own start angle
                self.completed_reps.append(result)

                # Check if target repetitions achieved
                valid_count = sum(1 for r in self.completed_reps if r.is_valid)
                if valid_count >= self.prescribed_reps:
                    self.state = RepState.COMPLETED
                    self.current_coaching_cue = f"TARGET REACHED! {self.prescribed_reps}/{self.prescribed_reps} Reps Completed. Exercise Finished! Press [Q] to Save."
                else:
                    self.state = RepState.REST
                    if is_valid:
                        self.current_coaching_cue = f"Rep {valid_count}/{self.prescribed_reps} completed successfully! Good job."
                    else:
                        self.current_coaching_cue = f"Rep {rep_num} flagged: {', '.join(error_flags)}"

        return result

    def get_summary_stats(self) -> Dict[str, Any]:
        """Compute adherence and fatigue trends across the session."""
        total = len(self.completed_reps)
        if total == 0:
            return {
                "total_reps": 0,
                "valid_reps": 0,
                "invalid_reps": 0,
                "mean_rom": 0.0,
                "max_rom": 0.0,
                "mean_duration": 0.0,
                "reps_history": []
            }

        valid_count = sum(1 for r in self.completed_reps if r.is_valid)
        roms = [r.peak_angle_deg for r in self.completed_reps]
        durations = [r.duration_sec for r in self.completed_reps]

        return {
            "total_reps": total,
            "valid_reps": valid_count,
            "invalid_reps": total - valid_count,
            "mean_rom": round(sum(roms) / total, 1),
            "max_rom": round(max(roms), 1),
            "mean_duration": round(sum(durations) / total, 2),
            "reps_history": self.completed_reps
        }
