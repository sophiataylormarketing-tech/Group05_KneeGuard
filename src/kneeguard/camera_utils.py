"""
camera_utils.py — Helper utilities for detecting and selecting USB webcams on Linux.
"""

import subprocess
import re
from typing import List, Dict, Any, Optional
import cv2


def list_available_cameras() -> List[Dict[str, Any]]:
    """
    Query system for connected V4L2 video devices and their human-readable names.
    Returns a list of dicts with device names, paths, and OpenCV camera indices.
    """
    cameras = []
    try:
        output = subprocess.check_output(["v4l2-ctl", "--list-devices"], stderr=subprocess.DEVNULL).decode('utf-8')
        lines = output.split('\n')
        current_name = None

        for line in lines:
            if line and not line.startswith('\t') and not line.startswith(' '):
                # Header line e.g. "Integrated_Webcam_HD: Integrate (usb-...):" or "AUKEY-PC-W3: (usb-...):"
                current_name = line.strip().rstrip(':')
            elif line.strip().startswith('/dev/video'):
                dev_path = line.strip()
                # Extract number from /dev/videoN
                match = re.search(r'/dev/video(\d+)', dev_path)
                if match:
                    idx = int(match.group(1))
                    # Only take even device indices (V4L2 typically creates metadata streams on odd numbers)
                    if idx % 2 == 0:
                        cameras.append({
                            "name": current_name or "Unknown Camera",
                            "path": dev_path,
                            "index": idx,
                            "is_external": "integrate" not in (current_name or "").lower()
                        })
    except Exception:
        # Fallback probe if v4l2-ctl is unavailable
        for idx in range(6):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cameras.append({
                    "name": f"Camera Index {idx}",
                    "path": f"/dev/video{idx}",
                    "index": idx,
                    "is_external": idx > 0
                })
                cap.release()

    return cameras


def find_best_camera_index(preferred: str = "auto") -> int:
    """
    Automatically select the external webcam (e.g. AUKEY) if plugged in.
    If no external camera is detected, falls back to camera 0.
    """
    if isinstance(preferred, int):
        return preferred

    cams = list_available_cameras()
    if not cams:
        return 0

    # Look for external camera (anything not "Integrated_Webcam")
    for cam in cams:
        if cam["is_external"]:
            print(f"[+] Detected External Webcam: {cam['name']} (Index {cam['index']})")
            return cam["index"]

    print(f"[-] No external webcam detected. Using default: {cams[0]['name']} (Index {cams[0]['index']})")
    return cams[0]["index"]


class LatestFrameReader:
    """
    Reads the camera in a background thread and keeps ONLY the newest frame.
    Without this, cap.read() returns old buffered frames when the pose model is
    slower than the camera, and the screen lags by seconds.
    Same read()/isOpened()/release() calls as cv2.VideoCapture.
    """

    def __init__(self, cap):
        import threading
        self.cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            with self._lock:
                self._ok, self._frame = ok, frame

    def read(self):
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
