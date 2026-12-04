"""
dashboard_app.py — Read-only Flask web dashboard & REST API for KneeGuard physiotherapist review.

Follows the Module 3.4 (VIGIL) decoupled edge architecture:
- Never opens the camera or serial port; strictly reads SQLite (WAL mode) & YAML config.
- Zero raw video or camera images ever cross the privacy boundary.
- Supports optional API-key authentication (/?key=<SECRET> or X-API-Key header) for remote/tunnel use.
- Serves live exercise telemetry, multi-session ROM & adherence trends, fatigue curves,
  alert acknowledgements, prescription tuning, and one-page clinical PDF report downloads.
"""

import os
import hmac
import time
import yaml
from typing import Optional, Dict, Any
from flask import (
    Flask,
    render_template,
    jsonify,
    request,
    send_file,
    make_response,
    abort,
)

from kneeguard.calibration import DEFAULT_CONFIG_PATH, load_patient_config
from kneeguard.storage import (
    DB_PATH,
    init_db,
    get_all_sessions,
    get_live_telemetry,
    acknowledge_rep_alert,
    compute_session_clinical_analytics,
    compute_patient_progression,
    export_session_to_csv,
)
from kneeguard.pdf_report import generate_session_pdf_report, generate_all_sessions_pdf_report

APP_START_TIME = time.time()


def create_app(
    config_path: str = DEFAULT_CONFIG_PATH,
    db_path: str = DB_PATH,
    tunnel_manager: Any = None,
    lan_url: str = "",
) -> Flask:
    """Create and configure the KneeGuard Flask application."""
    template_dir = os.path.join(os.path.dirname(__file__), "templates")
    static_dir = os.path.join(os.path.dirname(__file__), "static")

    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
    app.config["KNEEGUARD_CONFIG_PATH"] = os.path.abspath(config_path)
    app.config["KNEEGUARD_DB_PATH"] = os.path.abspath(db_path)
    app.config["TUNNEL_MANAGER"] = tunnel_manager
    app.config["LAN_SHARE_URL"] = lan_url

    init_db(app.config["KNEEGUARD_DB_PATH"])

    def _get_cfg() -> Dict[str, Any]:
        return load_patient_config(app.config["KNEEGUARD_CONFIG_PATH"])

    def _expected_api_key() -> str:
        cfg = _get_cfg()
        return str(cfg.get("dashboard_api_key") or "").strip()

    def _get_tunnel_snapshot() -> Dict[str, Any]:
        tm = app.config.get("TUNNEL_MANAGER")
        key = _expected_api_key()
        if tm is not None:
            tm.api_key = key
            snap = tm.get_status()
        else:
            snap = {
                "installed": False,
                "is_active": False,
                "is_starting": False,
                "public_url": None,
                "share_url": None,
                "api_key_protected": bool(key),
                "error": None,
            }
        snap["lan_share_url"] = app.config.get("LAN_SHARE_URL") or ""
        return snap

    def _is_authorized() -> bool:
        expected = _expected_api_key()
        if not expected:
            return True
        provided = (
            request.args.get("key")
            or request.headers.get("X-API-Key")
            or request.cookies.get("kneeguard_api_key")
            or ""
        )
        return hmac.compare_digest(str(provided), expected)

    @app.before_request
    def _enforce_api_key():
        if request.path.startswith("/static/"):
            return None
        if not _is_authorized():
            if request.path.startswith("/api/"):
                return jsonify({"error": "Missing or invalid API key."}), 401
            return make_response(render_template("auth.html"), 401)
        return None

    @app.after_request
    def _persist_key_cookie(response):
        expected = _expected_api_key()
        query_key = request.args.get("key", "")
        if expected and query_key and hmac.compare_digest(query_key, expected):
            response.set_cookie(
                "kneeguard_api_key",
                query_key,
                httponly=True,
                samesite="Lax",
            )
        return response

    @app.route("/")
    def index():
        cfg = _get_cfg()
        return render_template(
            "dashboard.html",
            patient_cfg=cfg,
            api_key_enabled=bool(_expected_api_key()),
        )

    @app.route("/api/health")
    def api_health():
        db_file = app.config["KNEEGUARD_DB_PATH"]
        live = get_live_telemetry(db_path=db_file)
        sessions = get_all_sessions(db_path=db_file)
        return jsonify({
            "status": "ok",
            "uptime_sec": round(time.time() - APP_START_TIME, 1),
            "monitor_running": live["is_monitor_running"],
            "hardware_active": live["is_hardware_active"],
            "total_sessions_in_db": len(sessions),
        })

    @app.route("/api/tunnel")
    def api_tunnel():
        """Return live Cloudflare Tunnel URL and shareable clinician link."""
        return jsonify(_get_tunnel_snapshot())

    @app.route("/api/live")
    def api_live():
        """Ultra-low-latency (~0.3 ms) endpoint polled every 500 ms for real-time gauges & fusion check."""
        cfg = _get_cfg()
        live = get_live_telemetry(db_path=app.config["KNEEGUARD_DB_PATH"])
        return jsonify({
            "live": live,
            "tunnel": _get_tunnel_snapshot(),
            "patient": {
                "patient_id": cfg.get("patient_id", "KNEEGUARD_DEMO_01"),
                "patient_name": cfg.get("patient_name", "Demo Patient"),
                "operated_leg": cfg.get("operated_leg", "right"),
                "body_weight_kg": float(cfg.get("body_weight_kg", 72.0)),
                "target_min_rom_deg": float(cfg.get("target_min_rom_deg", 50.0)),
                "target_max_rom_deg": float(cfg.get("target_max_rom_deg", 60.0)),
                "max_weight_bearing_percent": float(cfg.get("max_weight_bearing_percent", 40.0)),
                "prescribed_reps": int(cfg.get("prescribed_reps", 10)),
                "rest_threshold_deg": float(cfg.get("rest_threshold_deg", 30.0)),
                "min_rep_duration_sec": float(cfg.get("min_rep_duration_sec", 1.2)),
            },
        })

    @app.route("/api/overview")
    def api_overview():
        cfg = _get_cfg()
        db_file = app.config["KNEEGUARD_DB_PATH"]
        include_empty = request.args.get("include_empty", "0") == "1"
        requested_session_id = request.args.get("session_id", type=int)

        live = get_live_telemetry(db_path=db_file)
        progression = compute_patient_progression(
            cfg=cfg,
            include_empty=include_empty,
            db_path=db_file,
        )

        selected_id: Optional[int] = requested_session_id
        if selected_id is None:
            if live["is_monitor_running"] and live.get("session_id"):
                selected_id = int(live["session_id"])
            elif progression["sessions"]:
                selected_id = int(progression["sessions"][0]["session_id"])
            else:
                all_s = get_all_sessions(db_path=db_file)
                if all_s:
                    selected_id = int(all_s[0]["session_id"])

        selected_session = (
            compute_session_clinical_analytics(selected_id, cfg=cfg, db_path=db_file)
            if selected_id is not None else None
        )

        return jsonify({
            "patient": {
                "patient_id": cfg.get("patient_id", "KNEEGUARD_DEMO_01"),
                "patient_name": cfg.get("patient_name", "Demo Patient"),
                "operated_leg": cfg.get("operated_leg", "right"),
                "body_weight_kg": float(cfg.get("body_weight_kg", 72.0)),
                "target_min_rom_deg": float(cfg.get("target_min_rom_deg", 50.0)),
                "target_max_rom_deg": float(cfg.get("target_max_rom_deg", 60.0)),
                "max_weight_bearing_percent": float(cfg.get("max_weight_bearing_percent", 40.0)),
                "prescribed_reps": int(cfg.get("prescribed_reps", 10)),
                "rest_threshold_deg": float(cfg.get("rest_threshold_deg", 30.0)),
                "min_rep_duration_sec": float(cfg.get("min_rep_duration_sec", 1.2)),
            },
            "live": live,
            "tunnel": _get_tunnel_snapshot(),
            "progression": progression,
            "selected_session": selected_session,
            "server_uptime_sec": round(time.time() - APP_START_TIME, 1),
        })

    @app.route("/api/session/<int:session_id>")
    def api_session_detail(session_id: int):
        cfg = _get_cfg()
        db_file = app.config["KNEEGUARD_DB_PATH"]
        analytics = compute_session_clinical_analytics(session_id, cfg=cfg, db_path=db_file)
        if analytics is None:
            return jsonify({"error": f"Session #{session_id} not found."}), 404
        return jsonify(analytics)

    @app.route("/api/alerts/<int:rep_id>/acknowledge", methods=["POST"])
    def api_acknowledge_alert(rep_id: int):
        payload = request.get_json(silent=True) or {}
        reviewer = str(payload.get("reviewer") or "Physiotherapist")[:64]
        note = str(payload.get("note") or "")[:200]
        ok = acknowledge_rep_alert(
            rep_id=rep_id,
            reviewer=reviewer,
            note=note,
            db_path=app.config["KNEEGUARD_DB_PATH"],
        )
        if not ok:
            return jsonify({"error": f"Repetition #{rep_id} not found."}), 404
        return jsonify({"status": "acknowledged", "rep_id": rep_id, "reviewer": reviewer})

    @app.route("/api/prescription", methods=["POST"])
    def api_update_prescription():
        """Allow the physiotherapist to update prescribed clinical movement thresholds in YAML."""
        payload = request.get_json(silent=True) or {}
        cfg_path = app.config["KNEEGUARD_CONFIG_PATH"]
        cfg = _get_cfg()

        try:
            min_rom = float(payload.get("target_min_rom_deg", cfg.get("target_min_rom_deg", 50.0)))
            max_rom = float(payload.get("target_max_rom_deg", cfg.get("target_max_rom_deg", 60.0)))
            max_load = float(payload.get("max_weight_bearing_percent", cfg.get("max_weight_bearing_percent", 40.0)))
            reps = int(payload.get("prescribed_reps", cfg.get("prescribed_reps", 10)))
            rest_deg = float(payload.get("rest_threshold_deg", cfg.get("rest_threshold_deg", 30.0)))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid numeric values in prescription payload."}), 400

        if not (10.0 <= min_rom <= 140.0) or not (min_rom < max_rom <= 150.0):
            return jsonify({"error": "Target ROM must satisfy 10 <= min < max <= 150 degrees."}), 400
        if not (5.0 <= max_load <= 100.0):
            return jsonify({"error": "Weight-bearing ceiling must be between 5% and 100%."}), 400
        if not (1 <= reps <= 100):
            return jsonify({"error": "Prescribed repetitions must be between 1 and 100."}), 400
        if not (5.0 <= rest_deg < min_rom):
            return jsonify({"error": "Resting pose threshold must be >= 5 deg and below target min ROM."}), 400

        cfg["target_min_rom_deg"] = round(min_rom, 1)
        cfg["target_max_rom_deg"] = round(max_rom, 1)
        cfg["max_weight_bearing_percent"] = round(max_load, 1)
        cfg["prescribed_reps"] = reps
        cfg["rest_threshold_deg"] = round(rest_deg, 1)

        if "patient_name" in payload and str(payload["patient_name"]).strip():
            cfg["patient_name"] = str(payload["patient_name"]).strip()[:60]

        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        return jsonify({"status": "updated", "prescription": cfg})

    @app.route("/api/report/pdf")
    @app.route("/api/session/<int:session_id>/pdf")
    def api_download_pdf(session_id: Optional[int] = None):
        if session_id is None:
            session_id = request.args.get("session_id", type=int)
        inline = request.args.get("inline", "0") == "1"
        cfg = _get_cfg()
        db_file = app.config["KNEEGUARD_DB_PATH"]
        try:
            pdf_path = generate_session_pdf_report(
                session_id=session_id,
                cfg=cfg,
                db_path=db_file,
            )
        except ValueError as exc:
            abort(404, description=str(exc))

        filename = os.path.basename(pdf_path)
        return send_file(
            pdf_path,
            mimetype="application/pdf",
            as_attachment=not inline,
            download_name=filename,
        )

    @app.route("/api/report/all-sessions/pdf")
    def api_download_all_sessions_pdf():
        inline = request.args.get("inline", "0") == "1"
        cfg = _get_cfg()
        db_file = app.config["KNEEGUARD_DB_PATH"]
        pdf_path = generate_all_sessions_pdf_report(cfg=cfg, db_path=db_file)
        return send_file(
            pdf_path,
            mimetype="application/pdf",
            as_attachment=not inline,
            download_name="kneeguard_all_sessions_history.pdf",
        )

    @app.route("/api/session/<int:session_id>/csv")
    def api_download_csv(session_id: int):
        db_file = app.config["KNEEGUARD_DB_PATH"]
        cfg = _get_cfg()
        if compute_session_clinical_analytics(session_id, cfg=cfg, db_path=db_file) is None:
            abort(404, description=f"Session #{session_id} not found.")
        csv_path = export_session_to_csv(session_id, db_path=db_file)
        return send_file(
            csv_path,
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"kneeguard_session_{session_id}.csv",
        )

    return app
