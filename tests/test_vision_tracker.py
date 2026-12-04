"""
test_vision_tracker.py — Camera knee-angle tests for both pose backends.

- RTMPose (default): 2D COCO-17 keypoints from rtmlib. Needs a SIDE camera view.
- MediaPipe (comparison): uses 3D world landmarks when they are available.

Fake models are injected, so no model weights are downloaded during tests.
"""

from types import SimpleNamespace
import numpy as np
import pytest

from kneeguard.vision_tracker import KneeVisionTracker, select_patient

# COCO-17 indices used by RTMPose
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16


def _coco_person(hip, knee, ankle, leg="right", score=0.9):
    """One person in COCO-17 layout with only the chosen leg filled in."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros(17, dtype=np.float32)
    idx = (R_HIP, R_KNEE, R_ANKLE) if leg == "right" else (L_HIP, L_KNEE, L_ANKLE)
    for i, pt in zip(idx, (hip, knee, ankle)):
        kpts[i] = pt
        scores[i] = score
    return kpts, scores


class FakeRTM:
    """Stands in for rtmlib: call(frame) -> (keypoints[N,17,2], scores[N,17])."""

    def __init__(self, people):
        self.people = people

    def __call__(self, frame):
        if not self.people:
            return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
        k = np.stack([p[0] for p in self.people])
        s = np.stack([p[1] for p in self.people])
        return k, s


def _frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


# ---------------- RTMPose backend (default) ----------------



def _rtmpose_side_view_right_angle_knee():
    # Side view, seated: thigh horizontal, shank vertical -> 90 deg
    person = _coco_person(hip=(100, 200), knee=(300, 200), ankle=(300, 400))
    tracker = KneeVisionTracker("right", pose_model=FakeRTM([person]))
    _, angle = tracker.process_frame(_frame())
    assert angle == pytest.approx(90.0, abs=0.5)
    assert tracker.last_joints is not None


def _rtmpose_uses_left_leg_keypoints_for_left_knee():
    person = _coco_person(hip=(100, 100), knee=(100, 300), ankle=(100, 500), leg="left")  # straight
    tracker = KneeVisionTracker("left", pose_model=FakeRTM([person]))
    _, angle = tracker.process_frame(_frame())
    assert angle == pytest.approx(0.0, abs=0.5)


def _rtmpose_low_confidence_leg_gives_no_angle():
    person = _coco_person(hip=(100, 200), knee=(300, 200), ankle=(300, 400), score=0.1)
    tracker = KneeVisionTracker("right", pose_model=FakeRTM([person]))
    _, angle = tracker.process_frame(_frame())
    assert angle is None
    assert tracker.last_joints is None


def _rtmpose_no_person_gives_no_angle():
    tracker = KneeVisionTracker("right", pose_model=FakeRTM([]))
    _, angle = tracker.process_frame(_frame())
    assert angle is None




# ---------------- Patient selection (more than one person in view) ----------------

def _select_patient_prefers_the_person_with_the_largest_visible_leg():
    observer = _coco_person(hip=(600, 300), knee=(610, 330), ankle=(615, 360))   # small, at edge
    patient = _coco_person(hip=(200, 200), knee=(300, 300), ankle=(300, 450))
    k = np.stack([observer[0], patient[0]])
    s = np.stack([observer[1], patient[1]])
    assert select_patient(k, s, (R_HIP, R_KNEE, R_ANKLE), min_score=0.3) == 1


def _select_patient_skips_person_whose_leg_is_not_visible():
    hidden = _coco_person(hip=(0, 0), knee=(300, 300), ankle=(300, 900), score=0.1)  # big but low score
    visible = _coco_person(hip=(200, 200), knee=(250, 260), ankle=(250, 330))
    k = np.stack([hidden[0], visible[0]])
    s = np.stack([hidden[1], visible[1]])
    assert select_patient(k, s, (R_HIP, R_KNEE, R_ANKLE), min_score=0.3) == 1


def _select_patient_returns_none_when_no_leg_is_visible():
    p = _coco_person(hip=(200, 200), knee=(250, 260), ankle=(250, 330), score=0.05)
    assert select_patient(p[0][None], p[1][None], (R_HIP, R_KNEE, R_ANKLE), min_score=0.3) is None


# ---------------- MediaPipe backend (kept for comparison) ----------------

def _lm(x, y, z=0.0, vis=0.99):
    return SimpleNamespace(x=x, y=y, z=z, visibility=vis)


class FakeMP:
    """Stands in for mediapipe Pose: process(rgb) -> results."""

    def __init__(self, results):
        self.results = results

    def process(self, rgb):
        return self.results

    def close(self):
        pass






def test_mediapipe_backend_does_not_load_gtk():
    """mediapipe imports matplotlib. A GTK matplotlib backend + OpenCV's Qt window = segfault."""
    import os, subprocess, sys
    env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
    code = (
        "import sys\n"
        "from kneeguard.vision_tracker import KneeVisionTracker\n"
        "KneeVisionTracker('right', backend='mediapipe').release()\n"
        "print('GTK_LOADED' if 'gi' in sys.modules else 'GTK_NOT_LOADED')\n"
    )
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                         capture_output=True, text=True, timeout=120).stdout
    assert "GTK_NOT_LOADED" in out, out



def test_rtmpose_angle_uses_operated_leg():
    _rtmpose_side_view_right_angle_knee()
    _rtmpose_uses_left_leg_keypoints_for_left_knee()


def test_rtmpose_missing_or_low_confidence_leg_gives_no_angle():
    _rtmpose_low_confidence_leg_gives_no_angle()
    _rtmpose_no_person_gives_no_angle()


def test_select_patient():
    _select_patient_prefers_the_person_with_the_largest_visible_leg()
    _select_patient_skips_person_whose_leg_is_not_visible()
    _select_patient_returns_none_when_no_leg_is_visible()


def test_angle_uses_camera_pixels_when_display_is_stretched():
    # 640x480 camera frame, 45 deg bend. Stretch to 1920x1080 must not change the angle.
    k = np.zeros((1, 17, 2), np.float32); s = np.zeros((1, 17), np.float32)
    k[0, 12], k[0, 14], k[0, 16] = (100, 100), (300, 100), (441.42, 241.42)
    s[0, [12, 14, 16]] = 0.9
    t = KneeVisionTracker("right", pose_model=FakeRTM([(k[0], s[0])]))
    out, angle = t.process_frame(np.zeros((480, 640, 3), np.uint8), display_size=(1920, 1080))
    assert out.shape[:2] == (1080, 1920)
    assert angle == pytest.approx(45.0, abs=0.5)
    assert tuple(t.last_joints["knee"]) == (900, 225)   # drawn at display scale


def test_default_rtmpose_tracker_turns_tracking_off(monkeypatch):
    import rtmlib
    seen = {}
    monkeypatch.setattr(rtmlib, "PoseTracker", lambda *a, **kw: seen.update(kw) or FakeRTM([]))
    KneeVisionTracker("right", backend="rtmpose")
    assert seen.get("tracking") is False
