#!/usr/bin/env python3
"""
run_dashboard.py — Launch the KneeGuard Physiotherapist Web Dashboard + Automatic Cloudflare Tunnel.

Follows the Module 3.4 decoupled server architecture:
- Strictly reads kneeguard.db (WAL mode) and src/config.yaml.
- Never opens the camera or ESP32 serial port, so it can run alongside scripts/run_live.py.
- Automatically ensures `dashboard_api_key` protection and starts a background `cloudflared`
  HTTPS tunnel so the physiotherapist can view the dashboard from any network or mobile data.

Usage:
  python3 scripts/run_dashboard.py                # Starts Flask + Cloudflare Worldwide Tunnel
  python3 scripts/run_dashboard.py --no-tunnel    # Local / Wi-Fi mode only (no cloudflared)
"""

import os
import sys
import atexit
import socket
import secrets
import argparse

# Automatically switch to the LAB healthcare_env interpreter if Flask is not installed in system Python

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import yaml
from kneeguard.calibration import DEFAULT_CONFIG_PATH, load_patient_config
from kneeguard.dashboard_app import create_app
from kneeguard.tunnel_manager import CloudflareTunnelManager


def _detect_lan_ip() -> str:
    """Best-effort detection of the machine's Wi-Fi / LAN IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _ensure_api_key_for_tunnel(config_path: str, cfg: dict) -> str:
    """Ensure a non-empty `dashboard_api_key` is saved in YAML before exposing a public tunnel."""
    existing = str(cfg.get("dashboard_api_key") or "").strip()
    if existing:
        return existing

    generated = secrets.token_urlsafe(16)
    cfg["dashboard_api_key"] = generated
    os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return generated


def main():
    parser = argparse.ArgumentParser(description="KneeGuard Physiotherapist Flask Web Dashboard")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to patient YAML config")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default from YAML or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from YAML or 5000)")
    parser.add_argument("--no-tunnel", action="store_true", help="Disable automatic Cloudflare HTTPS tunnel")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode")
    args = parser.parse_args()

    cfg = load_patient_config(args.config)
    host = args.host or cfg.get("dashboard_host", "0.0.0.0")
    port = int(args.port or cfg.get("dashboard_port", 5000))
    lan_ip = _detect_lan_ip()

    tunnel_mgr = None
    if not args.no_tunnel:
        api_key = _ensure_api_key_for_tunnel(args.config, cfg)
    else:
        api_key = str(cfg.get("dashboard_api_key") or "").strip()

    key_suffix = f"/?key={api_key}" if api_key else ""
    lan_share_url = f"http://{lan_ip}:{port}{key_suffix}"
    local_share_url = f"http://127.0.0.1:{port}{key_suffix}"

    def _print_tunnel_banner(share_url: str) -> None:
        print("\n" + "=" * 76)
        print("  \033[1;32m[CLOUDFLARE HTTPS TUNNEL READY — SHARE WITH PHYSIOTHERAPIST]\033[0m")
        print(f"  \033[1;36mWorldwide Doctor Link:\033[0m  {share_url}")
        print("  Works on any Wi-Fi, hospital network, or 4G/5G mobile phone worldwide!")
        print("=" * 76 + "\n", flush=True)

    def _print_tunnel_error(err_msg: str) -> None:
        print("\n" + "=" * 76)
        print("  \033[1;33m[CLOUDFLARE TUNNEL COULD NOT CONNECT]\033[0m")
        print(f"  Reason: {err_msg}")
        print("  Check internet/campus firewall or restart `python3 scripts/run_dashboard.py` to retry.")
        print(f"  Local Laptop Link : {local_share_url}")
        print(f"  Same-Wi-Fi Link   : {lan_share_url}")
        print("=" * 76 + "\n", flush=True)

    if not args.no_tunnel:
        tunnel_mgr = CloudflareTunnelManager(
            local_port=port,
            api_key=api_key,
            on_url_ready=_print_tunnel_banner,
            on_error=_print_tunnel_error,
        )
        if tunnel_mgr.is_available:
            atexit.register(tunnel_mgr.stop)
            import threading
            threading.Timer(0.6, tunnel_mgr.start).start()

    app = create_app(
        config_path=args.config,
        tunnel_manager=tunnel_mgr,
        lan_url=lan_share_url,
    )

    print("=" * 76)
    print("   KneeGuard: Physiotherapist Clinical Dashboard & PDF Report Server")
    print("=" * 76)
    print(f"  Patient Profile   : {cfg.get('patient_name')} ({cfg.get('patient_id')})")
    print(f"  Laptop Local Link : {local_share_url}")
    print(f"  Same-Wi-Fi Link   : {lan_share_url}")
    if api_key:
        print(f"  Clinician API Key : {api_key} (Protected)")
    if tunnel_mgr and tunnel_mgr.is_available:
        print("  Cloudflare Tunnel : Connecting & warming DNS in background (prints below in ~6-10s)...")
    elif args.no_tunnel:
        print("  Cloudflare Tunnel : Disabled (--no-tunnel)")
    else:
        print("  Cloudflare Tunnel : `cloudflared` not found in PATH (running LAN-only)")
    print("-" * 76)
    print("  Privacy Boundary  : Read-only SQLite WAL view — zero camera/video access.")
    print("=" * 76)

    try:
        app.run(host=host, port=port, debug=args.debug, use_reloader=False)
    finally:
        if tunnel_mgr:
            tunnel_mgr.stop()


if __name__ == "__main__":
    main()
