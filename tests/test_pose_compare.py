"""
test_pose_compare.py — Summary numbers used to compare RTMPose and MediaPipe.
"""

import pytest

from kneeguard.pose_compare import summarize_model


def _detection_rate_counts_missing_frames():
    s = summarize_model([90.0, None, 92.0, None], [10.0, 10.0, 10.0, 10.0])
    assert s["detected_pct"] == pytest.approx(50.0)


def _speed_from_frame_times():
    s = summarize_model([90.0, 90.0], [20.0, 30.0])
    assert s["mean_ms"] == pytest.approx(25.0)
    assert s["fps"] == pytest.approx(40.0)


def _jitter_is_median_frame_to_frame_change():
    # changes: 2, 2, 10 -> median 2
    s = summarize_model([90.0, 92.0, 90.0, 100.0], [1.0] * 4)
    assert s["jitter_deg"] == pytest.approx(2.0)


def _error_against_reference_angle():
    s = summarize_model([88.0, 92.0, 95.0], [1.0] * 3, reference_deg=90.0)
    assert s["mae_deg"] == pytest.approx((2 + 2 + 5) / 3)
    assert s["bias_deg"] == pytest.approx((-2 + 2 + 5) / 3)


def _no_detections_gives_none_values():
    s = summarize_model([None, None], [5.0, 5.0], reference_deg=90.0)
    assert s["detected_pct"] == 0.0
    assert s["mean_deg"] is None
    assert s["mae_deg"] is None
    assert s["jitter_deg"] is None



def test_summary_numbers():
    _detection_rate_counts_missing_frames()
    _speed_from_frame_times()
    _jitter_is_median_frame_to_frame_change()
    _error_against_reference_angle()
    _no_detections_gives_none_values()
