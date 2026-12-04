#!/usr/bin/env python3
"""
view_session_data.py — CLI viewer for KneeGuard session history and repetition metrics.

Usage:
  python3 scripts/view_session_data.py           # Views latest session report
  python3 scripts/view_session_data.py --list    # Lists all historical sessions
  python3 scripts/view_session_data.py -s <id>   # Views specific session ID
  python3 scripts/view_session_data.py --open    # Opens the CSV report in default system app
"""

import sys
import os
import argparse
import datetime
import subprocess

# Ensure local package import
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from kneeguard.storage import get_all_sessions, get_session_repetitions, export_session_to_csv, export_session_summary_text, DATA_SESSIONS_DIR, DB_PATH


def format_table(session_id: int):
    """Print an attractive summary table of a rehabilitation session."""
    sessions = get_all_sessions()
    target_session = None
    for s in sessions:
        if s["session_id"] == session_id:
            target_session = s
            break

    if not target_session:
        print(f"[!] Session #{session_id} not found in database ({DB_PATH}).")
        return

    reps = get_session_repetitions(session_id)
    total_reps = len(reps)
    valid_reps = sum(1 for r in reps if r["is_valid"])
    adherence = round(valid_reps / max(1, total_reps) * 100, 1) if total_reps > 0 else 0.0

    start_dt = datetime.datetime.fromtimestamp(target_session["start_time"]).strftime("%Y-%m-%d %H:%M:%S") if target_session["start_time"] else "N/A"
    end_dt = datetime.datetime.fromtimestamp(target_session["end_time"]).strftime("%Y-%m-%d %H:%M:%S") if target_session["end_time"] else "In Progress"

    csv_path = os.path.join(DATA_SESSIONS_DIR, f"session_{session_id}.csv")
    txt_path = os.path.join(DATA_SESSIONS_DIR, f"session_{session_id}_report.txt")
    if not os.path.exists(csv_path):
        csv_path = export_session_to_csv(session_id)
        txt_path = export_session_summary_text(session_id)

    print("\n" + "=" * 76)
    print(f"       \033[1;36mKNEEGUARD: REHABILITATION REPETITION REPORT (SESSION #{session_id})\033[0m")
    print("=" * 76)
    print(f"  Patient ID : \033[1m{target_session['patient_id']}\033[0m")
    print(f"  Start Time : {start_dt}   |   End Time: {end_dt}")
    print(f"  Target Reps: \033[1;32m{valid_reps} / {total_reps} Valid Reps Completed ({adherence}% Adherence)\033[0m")
    print(f"  Mean ROM   : {target_session['mean_rom']} deg   |   Peak ROM: {target_session['max_rom']} deg")
    print("-" * 76)
    print(f" {'Rep #':^7} | {'Result':^8} | {'Peak ROM':^11} | {'Duration':^10} | {'Foot Load':^11} | {'Clinical Flags'}")
    print("-" * 76)

    for r in reps:
        if r["is_valid"]:
            status_badge = "\033[1;32m PASS \033[0m"
        else:
            status_badge = "\033[1;31m FAIL \033[0m"
        
        flags_color = "\033[0;32mOK\033[0m" if r["error_flags"] == "OK" else f"\033[0;33m{r['error_flags']}\033[0m"
        print(f" {r['rep_number']:^7} | {status_badge:^16} | {r['peak_angle_deg']:>8.1f}°  | {r['duration_sec']:>7.2f}s  | {r['max_load_percent']:>8.1f}%  | {flags_color}")

    print("=" * 76)
    print(f" \033[1;34m📁 CSV File Saved At:\033[0m  {csv_path}")
    print(f" \033[1;34m📁 TXT Report At:    \033[0m  {txt_path}")
    print(f" \033[1;34m📁 SQLite Database:  \033[0m  {os.path.abspath(DB_PATH)}")
    print("=" * 76 + "\n")


def list_sessions():
    """List all recorded sessions in database."""
    sessions = get_all_sessions()
    if not sessions:
        print("[!] No recorded sessions found in database.")
        return

    print("\n" + "=" * 75)
    print("                   KNEEGUARD HISTORICAL SESSIONS")
    print("=" * 75)
    print(f" {'ID':^5} | {'Date & Time':^19} | {'Patient ID':^15} | {'Valid/Total':^13} | {'Mean ROM'}")
    print("-" * 75)
    for s in sessions:
        dt = datetime.datetime.fromtimestamp(s["start_time"]).strftime("%Y-%m-%d %H:%M") if s["start_time"] else "N/A"
        reps_str = f"{s['valid_reps']} / {s['total_reps']}"
        print(f" #{s['session_id']:^4} | {dt:^19} | {s['patient_id']:^15} | {reps_str:^13} | {s['mean_rom']} deg")
    print("=" * 75 + "\n")


def main():
    parser = argparse.ArgumentParser(description="KneeGuard Session Data Viewer")
    parser.add_argument("-s", "--session", type=int, default=None, help="Specific Session ID to display")
    parser.add_argument("-l", "--list", action="store_true", help="List all historical sessions")
    parser.add_argument("-o", "--open", action="store_true", help="Open CSV report in default system application")
    args = parser.parse_args()

    if args.list:
        list_sessions()
        return

    sessions = get_all_sessions()
    if not sessions:
        print("[!] No sessions recorded yet. Run `python3 scripts/run_live.py` to start.")
        return

    sid = args.session if args.session is not None else sessions[0]["session_id"]
    format_table(sid)

    if args.open:
        csv_file = os.path.join(DATA_SESSIONS_DIR, f"session_{sid}.csv")
        if os.path.exists(csv_file):
            print(f"[+] Opening {csv_file} in default application...")
            subprocess.Popen(["xdg-open", csv_file])


if __name__ == "__main__":
    main()
