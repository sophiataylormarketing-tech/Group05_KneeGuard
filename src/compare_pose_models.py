#!/usr/bin/env python3
"""
compare_pose_models.py — Run RTMPose and MediaPipe on the SAME frames and compare them.

Examples:
  # Live webcam, 300 frames, right leg
  python3 scripts/compare_pose_models.py --camera 0 --frames 300

  # Recorded video
  python3 scripts/compare_pose_models.py --video side_view.mp4

  # Accuracy test: hold the leg still at an angle measured with a goniometer (e.g. 90 deg)
  python3 scripts/compare_pose_models.py --camera 0 --frames 150 --reference-deg 90

Nothing is saved unless you give --csv or --save-video.
"""

import argparse
import csv
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from kneeguard.vision_tracker import KneeVisionTracker  # noqa: E402
from kneeguard.pose_compare import summarize_model  # noqa: E402
from kneeguard.camera_utils import LatestFrameReader  # noqa: E402


def _fmt(v, unit=""):
    return "-" if v is None else f"{v:.1f}{unit}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare RTMPose and MediaPipe knee angles on the same frames")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Video file to read")
    src.add_argument("--camera", type=int, help="Camera index")
    src.add_argument("--image", nargs="+", help="One or more still images")
    ap.add_argument("--leg", default="right", choices=["right", "left"])
    ap.add_argument("--frames", type=int, default=300, help="Max frames to process (video/camera)")
    ap.add_argument("--rtm-mode", default="lightweight", choices=["lightweight", "balanced", "performance"])
    ap.add_argument("--reference-deg", type=float, default=None, help="Known knee angle while the leg is held still")
    ap.add_argument("--csv", help="Write per-frame angles to this CSV file")
    ap.add_argument("--save-video", help="Write a side-by-side annotated video to this file")
    ap.add_argument("--show", action="store_true", help="Show the side-by-side view in a window")
    args = ap.parse_args()

    print("[*] Loading models (RTMPose weights download on first run)...")
    trackers = {
        "rtmpose": KneeVisionTracker(args.leg, backend="rtmpose", rtm_mode=args.rtm_mode),
        "mediapipe": KneeVisionTracker(args.leg, backend="mediapipe"),
    }

    if args.image:
        frames_iter = (cv2.imread(p) for p in args.image)
        max_frames = len(args.image)
    else:
        cap = cv2.VideoCapture(args.video if args.video else args.camera)
        if not cap.isOpened():
            print("[!] Cannot open video source.")
            return 1
        if args.camera is not None:
            cap = LatestFrameReader(cap)  # live camera: always the newest frame, no lag
            while not cap.read()[0]:
                time.sleep(0.01)

        def _gen():
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield f
        frames_iter = _gen()
        max_frames = args.frames

    angles = {k: [] for k in trackers}
    times = {k: [] for k in trackers}
    rows = []
    writer = None

    for i, frame in enumerate(frames_iter):
        if i >= max_frames or frame is None:
            break
        views = []
        row = {"frame": i}
        for name, tr in trackers.items():
            img = frame.copy()
            t0 = time.perf_counter()
            img, ang = tr.process_frame(img)
            ms = (time.perf_counter() - t0) * 1000.0
            if i > 0 or args.image:  # first frame includes model warm-up
                times[name].append(ms)
            angles[name].append(ang)
            row[f"{name}_deg"] = "" if ang is None else round(ang, 2)
            row[f"{name}_ms"] = round(ms, 1)
            cv2.putText(img, f"{name.upper()}: {_fmt(ang, ' deg')}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            views.append(img)
        rows.append(row)

        both = cv2.hconcat(views)
        if args.save_video:
            if writer is None:
                h, w = both.shape[:2]
                writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(both)
        if args.show:
            cv2.imshow("RTMPose (left) vs MediaPipe (right)", cv2.resize(both, None, fx=0.5, fy=0.5))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        print(f"\r  frame {i:4d} | rtmpose {_fmt(angles['rtmpose'][-1]):>6} | mediapipe {_fmt(angles['mediapipe'][-1]):>6}",
              end="", flush=True)

    print()
    for tr in trackers.values():
        tr.release()
    if writer is not None:
        writer.release()
    if not args.image:
        cap.release()
    cv2.destroyAllWindows()

    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[+] Per-frame angles written to {args.csv}")

    print("\n" + "=" * 78)
    print(f"{'Model':<11}{'Frames':>7}{'Found %':>9}{'ms/frame':>10}{'FPS':>7}{'Mean deg':>10}{'Jitter':>8}{'MAE':>7}{'Bias':>7}")
    print("-" * 78)
    for name in trackers:
        s = summarize_model(angles[name], times[name], args.reference_deg)
        print(f"{name:<11}{s['frames']:>7}{s['detected_pct']:>8.0f}%{_fmt(s['mean_ms']):>10}{_fmt(s['fps']):>7}"
              f"{_fmt(s['mean_deg']):>10}{_fmt(s['jitter_deg']):>8}{_fmt(s['mae_deg']):>7}{_fmt(s['bias_deg']):>7}")
    print("=" * 78)
    print("Jitter = median change between frames (lower is steadier).")
    if args.reference_deg is None:
        print("MAE/Bias need --reference-deg (hold the leg still at a goniometer-measured angle).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
