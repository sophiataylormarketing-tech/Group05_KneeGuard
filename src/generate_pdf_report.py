#!/usr/bin/env python3
"""
generate_pdf_report.py — CLI utility to generate a one-page clinical PDF report for the physiotherapist.

Usage:
  python3 scripts/generate_pdf_report.py             # Generates PDF for latest session with repetitions
  python3 scripts/generate_pdf_report.py -s 18       # Generates PDF for Session #18
  python3 scripts/generate_pdf_report.py --open      # Opens the generated PDF in the desktop viewer
"""

import os
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from kneeguard.pdf_report import generate_session_pdf_report


def main():
    parser = argparse.ArgumentParser(description="KneeGuard Physiotherapist One-Page PDF Report Generator")
    parser.add_argument("-s", "--session", type=int, default=None, help="Session ID to export (defaults to latest active session)")
    parser.add_argument("-o", "--output", type=str, default=None, help="Optional custom output file path")
    parser.add_argument("--open", action="store_true", help="Open the PDF report in the default desktop viewer")
    args = parser.parse_args()

    pdf_path = generate_session_pdf_report(session_id=args.session, output_path=args.output)
    print(f"[+] Physiotherapist 1-page PDF report generated successfully:")
    print(f"    {pdf_path}")

    if args.open:
        subprocess.Popen(["xdg-open", pdf_path])


if __name__ == "__main__":
    main()
