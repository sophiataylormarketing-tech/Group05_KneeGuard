"""
pose_compare.py — Summary numbers to compare camera pose models (RTMPose vs MediaPipe).
"""

from typing import List, Optional, Dict, Any
import numpy as np


def summarize_model(
    angles: List[Optional[float]],
    frame_ms: List[float],
    reference_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """
    angles: camera knee angle per frame (None = leg not found).
    frame_ms: processing time per frame in milliseconds.
    reference_deg: a known angle (e.g. goniometer) while the leg is held still.

    Returns detected_pct, mean_ms, fps, mean_deg, jitter_deg (median frame-to-frame
    change), and mae_deg / bias_deg against reference_deg when it is given.
    """
    found = np.array([a for a in angles if a is not None], dtype=np.float64)
    n = len(angles)
    mean_ms = float(np.mean(frame_ms)) if len(frame_ms) else None

    out: Dict[str, Any] = {
        "frames": n,
        "detected_pct": (100.0 * len(found) / n) if n else 0.0,
        "mean_ms": mean_ms,
        "fps": (1000.0 / mean_ms) if mean_ms else None,
        "mean_deg": float(found.mean()) if len(found) else None,
        "jitter_deg": float(np.median(np.abs(np.diff(found)))) if len(found) >= 2 else None,
        "mae_deg": None,
        "bias_deg": None,
    }
    if reference_deg is not None and len(found):
        err = found - float(reference_deg)
        out["mae_deg"] = float(np.mean(np.abs(err)))
        out["bias_deg"] = float(np.mean(err))
    return out
