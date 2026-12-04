"""
test_state_machine.py — Unit tests for repetition state machine and clinical rule evaluation.
"""

import time
import pytest
from kneeguard.rep_state_machine import KneeRepStateMachine, RepState


def _valid_repetition_sequence():
    fsm = KneeRepStateMachine(target_min_rom=70.0, rest_threshold_deg=20.0, min_rep_duration_sec=0.05)

    # 1. At Rest
    fsm.update(10.0, 15.0)
    assert fsm.state == RepState.REST

    # 2. Start Flexion
    fsm.update(35.0, 18.0)
    assert fsm.state == RepState.FLEXING

    # 3. Reach Peak Target
    fsm.update(85.0, 20.0)
    assert fsm.state == RepState.PEAK_HOLD

    # Simulate slight time passage for duration check
    time.sleep(0.06)

    # 4. Return / Extension
    fsm.update(50.0, 15.0)
    assert fsm.state == RepState.EXTENDING

    # 5. Finish back at rest
    res = fsm.update(15.0, 10.0)
    assert res is not None
    assert res.is_valid is True
    assert res.peak_angle_deg == 85.0
    assert len(res.error_flags) == 0


def _shallow_rep_flagged():
    fsm = KneeRepStateMachine(target_min_rom=70.0, rest_threshold_deg=20.0, min_rep_duration_sec=0.01)

    # Starts flexing but peaks only at 55 deg (target is 70)
    fsm.update(10.0, 10.0)
    fsm.update(35.0, 12.0)
    fsm.update(55.0, 12.0)
    time.sleep(0.02)
    fsm.update(45.0, 10.0)
    res = fsm.update(15.0, 10.0)

    assert res is not None
    assert res.is_valid is False
    assert any("SHALLOW_REP" in f for f in res.error_flags)


def _overload_flagged():
    fsm = KneeRepStateMachine(target_min_rom=70.0, max_allowed_load_pct=30.0, rest_threshold_deg=20.0, min_rep_duration_sec=0.01)

    # Reaches 80 deg, but foot load reached 45% (limit is 30%)
    fsm.update(10.0, 10.0)
    fsm.update(40.0, 25.0)
    fsm.update(80.0, 45.0)
    time.sleep(0.02)
    fsm.update(50.0, 20.0)
    res = fsm.update(15.0, 10.0)

    assert res is not None
    assert res.is_valid is False
    assert any("OVERLOAD" in f for f in res.error_flags)


def _relaxed_resting_range_30_deg():
    # Target 50-60 deg ROM, relaxed 20-30 deg resting starting pose (threshold 30.0)
    fsm = KneeRepStateMachine(target_min_rom=50.0, target_max_rom=60.0, rest_threshold_deg=30.0, min_rep_duration_sec=0.02)

    # 1. Sitting comfortably in relaxed rest zone (25 deg)
    fsm.update(25.0, 10.0)
    assert fsm.state == RepState.REST

    # 2. Slide heel back past 30 deg -> enters FLEXING
    fsm.update(34.0, 12.0)
    assert fsm.state == RepState.FLEXING

    # 3. Reach target flexion (55 deg)
    fsm.update(55.0, 15.0)
    assert fsm.state == RepState.PEAK_HOLD

    time.sleep(0.03)

    # 4. Slide forward / extending
    fsm.update(45.0, 12.0)
    assert fsm.state == RepState.EXTENDING

    # 5. Return to relaxed resting zone (28 deg <= 30 deg)
    res = fsm.update(28.0, 8.0)
    assert res is not None
    assert res.is_valid is True
    assert res.peak_angle_deg == 55.0


def _completed_state_locks_at_prescribed_reps():
    # Prescribe 2 reps
    fsm = KneeRepStateMachine(target_min_rom=50.0, target_max_rom=60.0, rest_threshold_deg=30.0, min_rep_duration_sec=0.01, prescribed_reps=2)

    # Rep 1
    fsm.update(25.0, 10.0)
    fsm.update(35.0, 10.0)
    fsm.update(55.0, 10.0)
    time.sleep(0.02)
    fsm.update(40.0, 10.0)
    res1 = fsm.update(25.0, 10.0)
    assert res1 is not None and res1.is_valid is True
    assert fsm.state == RepState.REST

    # Rep 2 (reaches prescribed 2 reps)
    fsm.update(35.0, 10.0)
    fsm.update(55.0, 10.0)
    time.sleep(0.02)
    fsm.update(40.0, 10.0)
    res2 = fsm.update(25.0, 10.0)
    assert res2 is not None and res2.is_valid is True
    assert fsm.state == RepState.COMPLETED

    # 11th attempt (or 3rd in this test): state machine should NOT count extra rep
    fsm.update(35.0, 10.0)
    fsm.update(55.0, 10.0)
    res3 = fsm.update(25.0, 10.0)
    assert res3 is None  # Does not produce a 3rd rep
    assert fsm.state == RepState.COMPLETED
    stats = fsm.get_summary_stats()
    assert stats["valid_reps"] == 2
    assert stats["total_reps"] == 2


def _reset_current_rep_prevents_false_calibration_rep():
    """
    Simulates uncalibrated sensor reading ~97 deg during strapping, followed by
    pressing [V]/[C] which resets the state machine before dropping to 24 deg rest.
    Ensures zero false repetitions are recorded while preserving prior valid reps.
    """
    fsm = KneeRepStateMachine(
        target_min_rom=50.0,
        target_max_rom=70.0,
        rest_threshold_deg=30.0,
        min_rep_duration_sec=0.01,
        prescribed_reps=5
    )

    # First complete 1 genuine valid rep
    fsm.update(25.0, 5.0)
    fsm.update(40.0, 5.0)
    fsm.update(58.0, 5.0)
    time.sleep(0.02)
    fsm.update(40.0, 5.0)
    rep1 = fsm.update(24.0, 5.0)
    assert rep1 is not None and rep1.is_valid is True

    # Strap slips -> raw angle jumps to 97 deg (enters PEAK_HOLD)
    fsm.update(45.0, 0.0)
    fsm.update(97.1, 0.0)
    assert fsm.state == RepState.PEAK_HOLD

    # User presses [V] to re-sync -> reset_current_rep() discards in-flight transient
    fsm.reset_current_rep()
    assert fsm.state == RepState.REST

    # Angle drops to 24 deg resting zone -> MUST NOT complete a fake 97.1 deg rep!
    res_after_sync = fsm.update(24.0, 0.0)
    assert res_after_sync is None
    assert len(fsm.completed_reps) == 1


def _reset_session_clears_all_reps():
    fsm = KneeRepStateMachine(
        target_min_rom=50.0,
        target_max_rom=70.0,
        rest_threshold_deg=30.0,
        min_rep_duration_sec=0.01,
        prescribed_reps=5
    )
    fsm.update(24.0, 0.0)
    fsm.update(55.0, 0.0)
    time.sleep(0.02)
    fsm.update(40.0, 0.0)
    fsm.update(24.0, 0.0)
    assert len(fsm.completed_reps) == 1

    fsm.reset_session()
    assert len(fsm.completed_reps) == 0
    assert fsm.state == RepState.REST
    assert fsm.get_summary_stats()["total_reps"] == 0



def _seated_fsm():
    return KneeRepStateMachine(target_min_rom=100.0, target_max_rom=110.0, rest_threshold_deg=80.0,
                               max_allowed_load_pct=100.0, min_rep_duration_sec=0.0)


def _rep_records_start_angle_rom_and_camera_peak():
    fsm = _seated_fsm()
    r = None
    for imu, cam in [(78, 70.0), (75, 71.0), (85, None), (104, 95.0), (97, None), (79, None)]:
        r = fsm.update(imu, 0.0, vision_angle=cam)
    assert r is not None and r.is_valid
    assert r.start_angle_deg == pytest.approx(75.0)      # lowest rest angle before the bend
    assert r.rom_deg == pytest.approx(29.0)              # 104 - 75
    assert r.vision_peak_deg == pytest.approx(95.0)      # camera angle at the IMU peak
    assert r.imu_vision_diff_deg == pytest.approx(9.0)   # 104 - 95


def _rep_above_safe_ceiling_is_flagged():
    fsm = _seated_fsm()
    r = None
    for imu in [78, 90, 115, 105, 79]:
        r = fsm.update(imu, 0.0)
    assert r is not None and not r.is_valid
    assert any(f.startswith("OVER_CEILING") for f in r.error_flags)


def test_valid_repetition_sequence_and_rest_zone():
    _valid_repetition_sequence()
    _relaxed_resting_range_30_deg()
    _rep_records_start_angle_rom_and_camera_peak()


def test_shallow_overload_and_over_ceiling_reps_are_flagged():
    _shallow_rep_flagged()
    _overload_flagged()
    _rep_above_safe_ceiling_is_flagged()


def test_completion_lock_and_resets():
    _completed_state_locks_at_prescribed_reps()
    _reset_current_rep_prevents_false_calibration_rep()
    _reset_session_clears_all_reps()
