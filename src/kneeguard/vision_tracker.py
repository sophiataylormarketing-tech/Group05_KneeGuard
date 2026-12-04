"""
vision_tracker.py — Camera knee angle tracking and IMU cross-checking.

Two pose backends:
- "rtmpose" (default): RTMPose via rtmlib + onnxruntime (CPU). 2D COCO-17 keypoints.
  It measures the knee bend correctly only from a SIDE camera view.
- "mediapipe": BlazePose. Kept so that both models can be compared on the same video.

Privacy by Design: Frames are processed in volatile RAM only. No video leaves the device or is saved.
"""

import os

# mediapipe imports matplotlib. On this system matplotlib picks a GTK backend,
# and GTK + OpenCV's Qt window in one process = segmentation fault on cv2.imshow.
# Force a non-GUI matplotlib backend before mediapipe can be imported.
os.environ.setdefault("MPLBACKEND", "Agg")

from typing import Tuple, Optional, Sequence  # noqa: E402
import cv2  # noqa: E402
import numpy as np

from kneeguard.kinematics import knee_flexion_from_points

BACKENDS = ("rtmpose", "mediapipe")

# COCO-17 keypoint indices (RTMPose body models)
COCO_LEG = {
    "right": (12, 14, 16),  # hip, knee, ankle
    "left": (11, 13, 15),
}
COCO_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]

# MediaPipe BlazePose landmark indices
MP_LEG = {
    "right": (24, 26, 28),
    "left": (23, 25, 27),
}


def select_patient(keypoints: np.ndarray, scores: np.ndarray, leg_idx: Sequence[int], min_score: float = 0.3) -> Optional[int]:
    """
    Pick the patient when more than one person is in view.
    Only people whose hip, knee and ankle all have score >= min_score are candidates.
    Of these, the person with the longest visible leg (thigh + shank, in pixels) is chosen,
    because the patient is nearest the camera. Returns the person index, or None.
    """
    best_idx, best_len = None, -1.0
    h_i, k_i, a_i = leg_idx
    for n in range(len(keypoints)):
        if min(scores[n][h_i], scores[n][k_i], scores[n][a_i]) < min_score:
            continue
        hip, knee, ankle = keypoints[n][h_i], keypoints[n][k_i], keypoints[n][a_i]
        leg_len = float(np.linalg.norm(hip - knee) + np.linalg.norm(ankle - knee))
        if leg_len > best_len:
            best_idx, best_len = n, leg_len
    return best_idx


class KneeVisionTracker:
    """
    Tracks lower limb joint positions and computes the camera knee flexion angle.
    pose_model can be given to inject a model (used by tests). If not given, the
    backend model is loaded (RTMPose weights download on first use).
    """

    def __init__(
        self,
        operated_leg: str = "right",
        backend: str = "rtmpose",
        pose_model=None,
        rtm_mode: str = "lightweight",
        min_score: float = 0.3,
        det_frequency: int = 7,
    ):
        self.operated_leg = "left" if operated_leg.lower() == "left" else "right"
        self.backend = backend.lower()
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown pose backend '{backend}'. Use one of: {', '.join(BACKENDS)}")
        self.min_score = float(min_score)
        self.last_joints = None

        if self.backend == "rtmpose":
            self.hip_idx, self.knee_idx, self.ankle_idx = COCO_LEG[self.operated_leg]
            if pose_model is None:
                from rtmlib import PoseTracker, Body
                # Person detection every det_frequency-th frame, keypoints from the last boxes between: fast on a CPU.
                # tracking=False: track IDs are not used (select_patient picks the patient), so skip that work.
                pose_model = PoseTracker(
                    Body, det_frequency=int(det_frequency), mode=rtm_mode, tracking=False,
                    backend="onnxruntime", device="cpu", to_openpose=False,
                )
            self.pose = pose_model
        else:
            self.hip_idx, self.knee_idx, self.ankle_idx = MP_LEG[self.operated_leg]
            if pose_model is None:
                import mediapipe as mp
                pose_model = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            self.pose = pose_model

    # ------------------------------------------------------------------ backends

    def _detect_rtmpose(self, frame_bgr: np.ndarray):
        """Return (p_hip, p_knee, p_ankle, angle, bones) in camera pixels, or None."""
        keypoints, scores = self.pose(frame_bgr)
        keypoints = np.asarray(keypoints)
        scores = np.asarray(scores)
        if keypoints.ndim != 3 or len(keypoints) == 0:
            return None
        leg = (self.hip_idx, self.knee_idx, self.ankle_idx)
        n = select_patient(keypoints, scores, leg, self.min_score)
        if n is None:
            return None

        kp, sc = keypoints[n], scores[n]
        bones = [(kp[a], kp[b]) for a, b in COCO_SKELETON
                 if sc[a] >= self.min_score and sc[b] >= self.min_score]

        p_hip, p_knee, p_ankle = (kp[i].astype(np.float64) for i in leg)
        angle = knee_flexion_from_points(p_hip, p_knee, p_ankle)
        return p_hip, p_knee, p_ankle, angle, bones

    def _detect_mediapipe(self, frame_bgr: np.ndarray):
        """Return (p_hip, p_knee, p_ankle, angle, bones) in camera pixels, or None."""
        h, w, _ = frame_bgr.shape
        results = self.pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not results.pose_landmarks:
            return None
        lms = results.pose_landmarks.landmark
        leg = (self.hip_idx, self.knee_idx, self.ankle_idx)
        if min(lms[i].visibility for i in leg) <= 0.4:
            return None
        p_hip, p_knee, p_ankle = (np.array([lms[i].x * w, lms[i].y * h], dtype=np.float64) for i in leg)

        # Use 3D world landmarks when available (better from the front); else 2D.
        world = getattr(results, "pose_world_landmarks", None)
        if world is not None:
            wl = world.landmark
            w_hip, w_knee, w_ankle = (np.array([wl[i].x, wl[i].y, wl[i].z], dtype=np.float64) for i in leg)
            angle = knee_flexion_from_points(w_hip, w_knee, w_ankle)
        else:
            angle = knee_flexion_from_points(p_hip, p_knee, p_ankle)
        return p_hip, p_knee, p_ankle, angle, []

    # ------------------------------------------------------------------ public

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        imu_angle_deg: Optional[float] = None,
        display_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, Optional[float]]:
        """
        Find the operated leg in the CAMERA frame and compute the knee angle there.
        If display_size (width, height) is given, the frame is resized to it AFTER
        detection, and the skeleton is drawn at display scale. Detection on the small
        camera frame is faster, and a stretched display cannot change the angle.
        Returns (frame to show, camera knee angle or None).
        """
        if self.backend == "rtmpose":
            found = self._detect_rtmpose(frame_bgr)
        else:
            found = self._detect_mediapipe(frame_bgr)

        src_h, src_w = frame_bgr.shape[:2]
        out = frame_bgr
        if display_size is not None and (display_size[0], display_size[1]) != (src_w, src_h):
            out = cv2.resize(frame_bgr, (int(display_size[0]), int(display_size[1])), interpolation=cv2.INTER_LINEAR)
        h, w = out.shape[:2]
        scale = np.array([w / src_w, h / src_h], dtype=np.float64)

        if found is None:
            self.last_joints = None
            return out, None

        p_hip, p_knee, p_ankle, optical_angle, bones = found

        def to_px(p):
            return tuple(int(round(v)) for v in (np.asarray(p, dtype=np.float64) * scale))

        # Patient skeleton (thin lines)
        for a, b in bones:
            cv2.line(out, to_px(a), to_px(b), (180, 140, 20), 2)

        d_hip, d_knee, d_ankle = to_px(p_hip), to_px(p_knee), to_px(p_ankle)

        # Highlight the OPERATED LEG with thick lines and joint circles
        cv2.line(out, d_hip, d_knee, (0, 255, 255), 5)    # Thigh
        cv2.line(out, d_knee, d_ankle, (0, 255, 0), 5)    # Shank
        for pt, col in [(d_hip, (255, 120, 0)), (d_knee, (0, 0, 255)), (d_ankle, (255, 0, 255))]:
            cv2.circle(out, pt, 12, col, -1)
            cv2.circle(out, pt, 14, (255, 255, 255), 2)

        # Floating knee angle badge
        badge_x = int(min(w - 180, d_knee[0] + 25))
        badge_y = int(max(40, d_knee[1] - 10))
        cv2.rectangle(out, (badge_x - 5, badge_y - 25), (badge_x + 185, badge_y + 12), (20, 20, 20), -1)
        cv2.rectangle(out, (badge_x - 5, badge_y - 25), (badge_x + 185, badge_y + 12), (0, 255, 0), 2)
        cv2.putText(out, f"Knee: {optical_angle:.1f} deg", (badge_x + 5, badge_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        self.last_joints = {"hip": np.array(d_hip), "knee": np.array(d_knee), "ankle": np.array(d_ankle)}
        return out, optical_angle

    def release(self):
        """Release model resources."""
        close = getattr(self.pose, "close", None)
        if callable(close):
            close()
