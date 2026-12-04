"""
test_dashboard_and_pdf.py — Automated synthetic tests for Flask dashboard, REST API, and PDF generator.

Runs completely hardware-free against isolated temporary SQLite databases and YAML configs.
"""

import os
import re
import time
import yaml
import pytest

from kneeguard.rep_state_machine import RepResult
from kneeguard.storage import (
    init_db,
    upsert_patient,
    create_session,
    save_repetition,
    finish_session,
    update_live_telemetry,
    get_live_telemetry,
    get_session_by_id,
    get_session_repetitions,
    compute_session_clinical_analytics,
)
from kneeguard.pdf_report import generate_session_pdf_report
from kneeguard.dashboard_app import create_app


def _build_env(tmp_path):
    """Create an isolated SQLite DB and patient YAML config populated with synthetic sessions."""
    db_path = str(tmp_path / "test_kneeguard.db")
    cfg_path = str(tmp_path / "patient_test.yaml")

    cfg = {
        "patient_id": "PT_TEST_01",
        "patient_name": "Test Rehab Patient",
        "operated_leg": "right",
        "body_weight_kg": 74.0,
        "target_min_rom_deg": 50.0,
        "target_max_rom_deg": 60.0,
        "max_weight_bearing_percent": 40.0,
        "prescribed_reps": 10,
        "rest_threshold_deg": 30.0,
        "dashboard_host": "127.0.0.1",
        "dashboard_port": 5055,
        "dashboard_api_key": "",
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    init_db(db_path)
    upsert_patient(cfg, db_path=db_path)

    # Session 1: 4 valid reps + 1 overloaded rep + 1 shallow rep
    s1 = create_session("PT_TEST_01", db_path=db_path)
    now = time.time()
    sample_reps = [
        RepResult(1, True, 52.5, 4.2, 18.0, [], now - 50),
        RepResult(2, True, 55.0, 4.5, 22.0, [], now - 40),
        RepResult(3, False, 54.0, 4.8, 52.5, ["OVERLOAD: Load reached 52.5% (Limit: 40.0%)"], now - 30),
        RepResult(4, False, 39.0, 3.9, 15.0, ["SHALLOW_REP: Did not reach target angle"], now - 20),
        RepResult(5, True, 56.2, 5.1, 20.0, [], now - 10),
        RepResult(6, True, 57.8, 5.4, 19.5, [], now - 5),
    ]
    for r in sample_reps:
        save_repetition(s1, r, db_path=db_path)

    finish_session(s1, {
        "total_reps": 6,
        "valid_reps": 4,
        "mean_rom": 52.4,
        "max_rom": 57.8,
    }, db_path=db_path)

    return {"db_path": db_path, "cfg_path": cfg_path, "cfg": cfg, "session_id": s1, "tmp_path": tmp_path}


@pytest.fixture
def isolated_env(tmp_path):
    """Create an isolated SQLite DB and patient YAML config populated with synthetic sessions."""
    return _build_env(tmp_path)


def test_pdf_report_single_page_generation(isolated_env):
    """Verify PDF report builds cleanly and remains strictly 1 page even with many repetitions."""
    db_path = isolated_env["db_path"]
    cfg = isolated_env["cfg"]
    tmp_path = isolated_env["tmp_path"]

    # Create a large 18-rep session to verify single-page cap holds
    s2 = create_session("PT_TEST_01", db_path=db_path)
    for idx in range(1, 19):
        save_repetition(s2, RepResult(idx, True, 54.0 + (idx % 4), 4.0, 20.0, []), db_path=db_path)
    finish_session(s2, {"total_reps": 18, "valid_reps": 18, "mean_rom": 55.5, "max_rom": 57.0}, db_path=db_path)

    out_pdf = str(tmp_path / "therapist_one_page.pdf")
    generated = generate_session_pdf_report(session_id=s2, output_path=out_pdf, cfg=cfg, db_path=db_path)

    assert os.path.exists(generated)
    with open(generated, "rb") as f:
        raw = f.read()

    assert raw.startswith(b"%PDF-")
    assert len(raw) > 2000
    # Count PDF /Type /Page objects (excluding /Type /Pages catalog)
    page_matches = re.findall(rb"/Type\s*/Page\b", raw)
    assert len(page_matches) == 1


def _dashboard_routes_and_downloads(isolated_env):
    """Verify HTML portal, JSON overview/session endpoints, and PDF/CSV downloads."""
    app = create_app(config_path=isolated_env["cfg_path"], db_path=isolated_env["db_path"])
    client = app.test_client()
    sid = isolated_env["session_id"]

    # Main dashboard HTML (including Sensor Placement Guide, Exercise Instructions, Fusion badge, and 500 ms sync)
    res_html = client.get("/")
    assert res_html.status_code == 200
    assert b"KneeGuard Clinical Portal" in res_html.data
    assert b"Anatomical Sensor Placement Guide" in res_html.data
    assert b"Exercise Instructions &amp; Rep Conditions" in res_html.data
    assert b"fusion-check-badge" in res_html.data
    assert b"Auto-Sync: ON (500 ms)" in res_html.data
    assert b"instructions-dialog" in res_html.data

    # Health check
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.get_json()["status"] == "ok"

    # Overview JSON
    res_ov = client.get("/api/overview")
    assert res_ov.status_code == 200
    ov = res_ov.get_json()
    assert ov["patient"]["patient_id"] == "PT_TEST_01"
    assert ov["selected_session"]["session_id"] == sid
    assert ov["selected_session"]["overload_count"] == 1
    assert ov["selected_session"]["shallow_count"] == 1
    assert ov["progression"]["unacknowledged_alerts_count"] == 2

    # Session detail JSON
    res_sess = client.get(f"/api/session/{sid}")
    assert res_sess.status_code == 200
    assert len(res_sess.get_json()["repetitions"]) == 6

    # PDF & CSV endpoints (note: session s1 is partial 4/10 reps, proving <10/10 works!)
    res_pdf = client.get(f"/api/session/{sid}/pdf")
    assert res_pdf.status_code == 200
    assert res_pdf.mimetype == "application/pdf"
    assert res_pdf.data.startswith(b"%PDF-")

    # Full multi-session history PDF endpoint
    res_all_pdf = client.get("/api/report/all-sessions/pdf")
    assert res_all_pdf.status_code == 200
    assert res_all_pdf.mimetype == "application/pdf"
    assert res_all_pdf.data.startswith(b"%PDF-")

    res_csv = client.get(f"/api/session/{sid}/csv")
    assert res_csv.status_code == 200
    assert b"Rep_Number,Result,Peak_ROM_Deg" in res_csv.data


def _live_telemetry_heartbeat_and_staleness(isolated_env):
    """Verify live telemetry, /api/live 500 ms endpoint, fusion alignment badge logic, and staleness."""
    db_path = isolated_env["db_path"]
    sid = isolated_env["session_id"]
    app = create_app(config_path=isolated_env["cfg_path"], db_path=db_path)
    client = app.test_client()

    update_live_telemetry(
        session_id=sid,
        patient_id="PT_TEST_01",
        imu_angle_deg=54.3,
        vision_angle_deg=53.9,
        foot_load_pct=21.5,
        fsm_state="PEAK_HOLD",
        valid_reps=5,
        total_reps=5,
        prescribed_reps=10,
        coaching_cue="Great depth! Hold briefly.",
        is_hardware_active=True,
        is_mock=False,
        db_path=db_path,
    )

    # Verify /api/live endpoint returns aligned fusion check (< 15 deg diff)
    live_res = client.get("/api/live")
    assert live_res.status_code == 200
    live_json = live_res.get_json()
    assert live_json["live"]["is_monitor_running"] is True
    assert live_json["live"]["is_hardware_active"] is True
    assert live_json["live"]["fsm_state"] == "PEAK_HOLD"
    assert live_json["live"]["imu_angle_deg"] == 54.3
    assert live_json["live"]["vision_angle_deg"] == 53.9
    assert live_json["live"]["fusion_diff_deg"] == 0.4
    assert live_json["live"]["fusion_aligned"] is True

    # Verify drifted fusion check (>= 15 deg diff) flags unaligned
    update_live_telemetry(
        session_id=sid,
        patient_id="PT_TEST_01",
        imu_angle_deg=55.0,
        vision_angle_deg=33.0,
        foot_load_pct=10.0,
        fsm_state="FLEXING",
        valid_reps=5,
        total_reps=5,
        prescribed_reps=10,
        coaching_cue="Bending...",
        is_hardware_active=True,
        db_path=db_path,
    )
    drifted = client.get("/api/live").get_json()["live"]
    assert drifted["fusion_diff_deg"] == 22.0
    assert drifted["fusion_aligned"] is False

    stale = get_live_telemetry(stale_after_sec=-1.0, db_path=db_path)
    assert stale["is_monitor_running"] is False
    assert stale["fsm_state"] == "IDLE"
    assert stale["fusion_aligned"] is None


def _alert_acknowledgement_roundtrip(isolated_env):
    """Verify clinician alert acknowledgement persists and decrements unacknowledged counter."""
    app = create_app(config_path=isolated_env["cfg_path"], db_path=isolated_env["db_path"])
    client = app.test_client()

    ov_before = client.get("/api/overview").get_json()
    alerts = ov_before["progression"]["alerts"]
    assert len(alerts) == 2
    assert ov_before["progression"]["unacknowledged_alerts_count"] == 2

    target_rep_id = alerts[0]["rep_id"]
    ack_res = client.post(
        f"/api/alerts/{target_rep_id}/acknowledge",
        json={"reviewer": "Dr. Ayesha PT", "note": "Reviewed partial load form"},
    )
    assert ack_res.status_code == 200

    ov_after = client.get("/api/overview").get_json()
    assert ov_after["progression"]["unacknowledged_alerts_count"] == 1
    acked_item = [a for a in ov_after["progression"]["alerts"] if a["rep_id"] == target_rep_id][0]
    assert acked_item["is_acknowledged"] is True
    assert acked_item["acknowledged_by"] == "Dr. Ayesha PT"


def _api_key_protection_when_configured(isolated_env):
    """Verify Module 3.4 style API key gate blocks unauthorized requests and unlocks with key."""
    cfg_path = isolated_env["cfg_path"]
    cfg = dict(isolated_env["cfg"])
    cfg["dashboard_api_key"] = "secret-clinician-token-123"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    app = create_app(config_path=cfg_path, db_path=isolated_env["db_path"])
    client = app.test_client()

    # Blocked without key
    assert client.get("/").status_code == 401
    assert client.get("/api/overview").status_code == 401

    # Allowed via X-API-Key header
    assert client.get("/api/overview", headers={"X-API-Key": "secret-clinician-token-123"}).status_code == 200

    # Allowed via ?key= query string and persists session cookie
    res_unlock = client.get("/?key=secret-clinician-token-123")
    assert res_unlock.status_code == 200
    assert client.get("/api/overview").status_code == 200


def _prescription_update_validation_and_persistence(isolated_env):
    """Verify prescription tuning validates bounds and writes updated limits to YAML."""
    app = create_app(config_path=isolated_env["cfg_path"], db_path=isolated_env["db_path"])
    client = app.test_client()

    # Reject invalid ROM range (min >= max)
    bad = client.post("/api/prescription", json={
        "target_min_rom_deg": 80.0,
        "target_max_rom_deg": 60.0,
    })
    assert bad.status_code == 400

    # Accept valid prescription update
    good = client.post("/api/prescription", json={
        "patient_name": "Updated Patient",
        "target_min_rom_deg": 55.0,
        "target_max_rom_deg": 75.0,
        "max_weight_bearing_percent": 35.0,
        "prescribed_reps": 12,
        "rest_threshold_deg": 28.0,
    })
    assert good.status_code == 200

    ov = client.get("/api/overview").get_json()
    assert ov["patient"]["target_min_rom_deg"] == 55.0
    assert ov["patient"]["target_max_rom_deg"] == 75.0
    assert ov["patient"]["max_weight_bearing_percent"] == 35.0
    assert ov["patient"]["prescribed_reps"] == 12


def _cloudflare_tunnel_manager_and_api_endpoint(isolated_env):
    """Verify CloudflareTunnelManager parses trycloudflare URL, attaches API key, and exposes /api/tunnel."""
    from kneeguard.tunnel_manager import CloudflareTunnelManager

    tmp_path = isolated_env["tmp_path"]
    fake_cf = tmp_path / "fake_cloudflared.sh"
    fake_cf.write_text(
        "#!/usr/bin/env bash\n"
        "echo '2026-12-03T04:00:00Z INF |  https://demo-knee-clinic-rehab.trycloudflare.com  |'\n"
        "sleep 5\n",
        encoding="utf-8",
    )
    fake_cf.chmod(0o755)

    cfg_path = isolated_env["cfg_path"]
    cfg = dict(isolated_env["cfg"])
    cfg["dashboard_api_key"] = "doc-secret-99"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    captured = []
    tm = CloudflareTunnelManager(
        local_port=5055,
        api_key="doc-secret-99",
        cloudflared_bin=str(fake_cf),
        on_url_ready=lambda u: captured.append(u),
    )
    try:
        assert tm.start() is True
        share_url = tm.wait_for_url(timeout_sec=3.0)
        assert share_url == "https://demo-knee-clinic-rehab.trycloudflare.com/?key=doc-secret-99"
        assert captured == [share_url]

        app = create_app(
            config_path=cfg_path,
            db_path=isolated_env["db_path"],
            tunnel_manager=tm,
            lan_url="http://10.0.0.5:5055/?key=doc-secret-99",
        )
        client = app.test_client()

        # Verify Copy Remote Doctor Link button renders in HTML
        html_res = client.get("/?key=doc-secret-99")
        assert html_res.status_code == 200
        assert b"Copy Remote Doctor Link" in html_res.data
        assert b"remote-link-dialog" in html_res.data

        # Verify /api/tunnel returns live tunnel URL + key
        t_res = client.get("/api/tunnel")
        assert t_res.status_code == 200
        t_json = t_res.get_json()
        assert t_json["is_active"] is True
        assert t_json["public_url"] == "https://demo-knee-clinic-rehab.trycloudflare.com"
        assert t_json["share_url"] == "https://demo-knee-clinic-rehab.trycloudflare.com/?key=doc-secret-99"
        assert t_json["lan_share_url"] == "http://10.0.0.5:5055/?key=doc-secret-99"
    finally:
        tm.stop()
        assert tm.get_status()["is_active"] is False


def _cloudflare_tunnel_ignores_api_trycloudflare_url(isolated_env):
    """Verify api.trycloudflare.com error log lines are never treated as the public tunnel URL."""
    from kneeguard.tunnel_manager import CloudflareTunnelManager

    tmp_path = isolated_env["tmp_path"]

    # Case 1: API error line printed before real quick-tunnel URL
    fake_recover = tmp_path / "fake_cf_recover.sh"
    fake_recover.write_text(
        "#!/usr/bin/env bash\n"
        "echo '2026-12-03T12:20:00Z ERR failed to request quick Tunnel: Post \"https://api.trycloudflare.com/tunnel\": i/o timeout'\n"
        "echo '2026-12-03T12:20:01Z INF |  https://clean-rehab-tunnel-demo.trycloudflare.com  |'\n"
        "sleep 5\n",
        encoding="utf-8",
    )
    fake_recover.chmod(0o755)

    tm1 = CloudflareTunnelManager(
        local_port=5055,
        api_key="doc-secret-99",
        cloudflared_bin=str(fake_recover),
    )
    try:
        assert tm1.start() is True
        share_url = tm1.wait_for_url(timeout_sec=3.0)
        assert share_url == "https://clean-rehab-tunnel-demo.trycloudflare.com/?key=doc-secret-99"
    finally:
        tm1.stop()

    # Case 2: Only api.trycloudflare.com error printed, process exits 1 with max_retries=0
    fake_fail = tmp_path / "fake_cf_fail.sh"
    fake_fail.write_text(
        "#!/usr/bin/env bash\n"
        "echo '2026-12-03T12:20:00Z ERR failed to request quick Tunnel: Post \"https://api.trycloudflare.com/tunnel\": i/o timeout'\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_fail.chmod(0o755)

    captured_errors = []
    tm2 = CloudflareTunnelManager(
        local_port=5055,
        api_key="doc-secret-99",
        cloudflared_bin=str(fake_fail),
        on_error=lambda e: captured_errors.append(e),
        max_retries=0,
    )
    try:
        assert tm2.start() is True
        res_url = tm2.wait_for_url(timeout_sec=3.0)
        status = tm2.get_status()
        assert res_url is None
        assert status["public_url"] is None
        assert status["share_url"] is None
        assert status["is_active"] is False
        assert status["error"]
        assert len(captured_errors) == 1
    finally:
        tm2.stop()


def _cloudflare_tunnel_waits_for_doh_dns_propagation(isolated_env, monkeypatch):
    """Verify verify_dns=True waits until Cloudflare DoH confirms A-record propagation before publishing."""
    import kneeguard.tunnel_manager as tm_mod

    calls = {"count": 0}

    def fake_doh(hostname: str, timeout_sec: float = 2.0) -> bool:
        calls["count"] += 1
        return calls["count"] >= 2

    monkeypatch.setattr(tm_mod, "_doh_has_a_record", fake_doh)
    monkeypatch.setattr(tm_mod.socket, "getaddrinfo", lambda *_a, **_k: [])

    fake_cf = isolated_env["tmp_path"] / "fake_cf_dns.sh"
    fake_cf.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'INF | https://ready-after-dns-warmup.trycloudflare.com |'\n"
        "sleep 5\n",
        encoding="utf-8",
    )
    fake_cf.chmod(0o755)

    tm = tm_mod.CloudflareTunnelManager(
        local_port=5055,
        api_key="k123",
        cloudflared_bin=str(fake_cf),
        verify_dns=True,
    )
    try:
        assert tm.start() is True
        # Immediately after start, URL is not published yet while waiting for DoH propagation
        assert tm.get_status()["share_url"] is None
        share_url = tm.wait_for_url(timeout_sec=5.0)
        assert share_url == "https://ready-after-dns-warmup.trycloudflare.com/?key=k123"
        assert calls["count"] >= 2
    finally:
        tm.stop()



def _env(tmp_path, name):
    """A fresh, separate database + config for each combined check."""
    d = tmp_path / name
    d.mkdir()
    return _build_env(d)


def test_dashboard_routes_security_and_live_telemetry(tmp_path):
    _dashboard_routes_and_downloads(_env(tmp_path, "routes"))
    _api_key_protection_when_configured(_env(tmp_path, "apikey"))
    _alert_acknowledgement_roundtrip(_env(tmp_path, "alerts"))
    _live_telemetry_heartbeat_and_staleness(_env(tmp_path, "live"))


def test_cloudflare_tunnel(tmp_path, monkeypatch):
    _cloudflare_tunnel_manager_and_api_endpoint(_env(tmp_path, "t1"))
    _cloudflare_tunnel_ignores_api_trycloudflare_url(_env(tmp_path, "t2"))
    _cloudflare_tunnel_waits_for_doh_dns_propagation(_env(tmp_path, "t3"), monkeypatch)


def _session_stores_its_prescription_extra_rep_data_and_fatigue(env):
    db = env["db_path"]
    rx = {"rest_threshold_deg": 80.0, "target_min_rom_deg": 100.0, "target_max_rom_deg": 110.0,
          "max_weight_bearing_percent": 70.0, "prescribed_reps": 4}
    sid = create_session("PT_TEST_01", db_path=db, prescription=rx)
    for i, peak in enumerate([110.0, 108.0, 100.0, 98.0], 1):
        save_repetition(sid, RepResult(i, peak >= 100, peak, 4.0, 10.0, [], time.time(),
                                       start_angle_deg=78.0, rom_deg=peak - 78.0,
                                       vision_peak_deg=peak - 5.0, imu_vision_diff_deg=5.0), db_path=db)
    finish_session(sid, {"total_reps": 4, "valid_reps": 3, "mean_rom": 104.0, "max_rom": 110.0}, db_path=db)

    s = get_session_by_id(sid, db_path=db)
    assert s["rest_threshold_deg"] == 80.0 and s["target_min_rom_deg"] == 100.0
    assert s["target_max_rom_deg"] == 110.0 and s["prescribed_reps"] == 4
    assert s["rom_change_deg"] == pytest.approx(-10.0)        # (100+98)/2 - (110+108)/2

    rep1 = get_session_repetitions(sid, db_path=db)[0]
    assert rep1["start_angle_deg"] == 78.0 and rep1["rom_deg"] == 32.0
    assert rep1["vision_peak_deg"] == 105.0 and rep1["imu_vision_diff_deg"] == 5.0

    # Old sessions are judged by THEIR prescription, not by today's config (50-60 deg here)
    a = compute_session_clinical_analytics(sid, cfg=env["cfg"], db_path=db)
    assert a["target_min_rom"] == 100.0 and a["prescribed_reps"] == 4


def test_prescription_saved_and_used(tmp_path):
    _prescription_update_validation_and_persistence(_env(tmp_path, "rx_update"))
    _session_stores_its_prescription_extra_rep_data_and_fatigue(_env(tmp_path, "rx_session"))

