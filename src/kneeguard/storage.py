"""
storage.py — SQLite persistence for KneeGuard sessions, repetitions, and adherence history.

Privacy by Design: Stores only extracted quantitative numbers and clinical flags.
No video, biometric images, or raw frames are ever saved to disk.
"""

import sqlite3
import os
import time
import csv
import datetime
import shutil
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "../../data/kneeguard.db")
DATA_SESSIONS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/sessions"))
DATA_REPORTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/reports"))


def fatigue_rom_change_deg(peaks: List[float]) -> Optional[float]:
    """Mean peak of the 2nd half of reps minus the 1st half (negative = less bend = fatigue). None if < 4 reps."""
    if len(peaks) < 4:
        return None
    mid = len(peaks) // 2
    return round(sum(peaks[mid:]) / len(peaks[mid:]) - sum(peaks[:mid]) / mid, 1)


def _blank(v):
    """CSV cell: empty when no value."""
    return "" if v is None else v


def _fmt(row, key, signed=False):
    """Text report value, or 'n/a' for sessions recorded before the column existed."""
    v = row[key] if row is not None and key in row.keys() else None
    if v is None:
        return "n/a"
    return f"{v:+.1f}" if signed else f"{v:g}"


def get_db_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Return a WAL-enabled connection to the SQLite database for safe concurrent reads/writes."""
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: str = DB_PATH):
    """Create database tables if they do not exist."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    # Patients Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        patient_id TEXT PRIMARY KEY,
        patient_name TEXT,
        operated_leg TEXT,
        body_weight_kg REAL,
        created_at REAL
    );
    """)

    # Exercise Sessions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT,
        start_time REAL,
        end_time REAL,
        total_reps INTEGER DEFAULT 0,
        valid_reps INTEGER DEFAULT 0,
        mean_rom REAL DEFAULT 0.0,
        max_rom REAL DEFAULT 0.0,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
    );
    """)

    # Individual Repetitions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS repetitions (
        rep_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        rep_number INTEGER,
        is_valid INTEGER,
        peak_angle_deg REAL,
        duration_sec REAL,
        max_load_percent REAL,
        error_flags TEXT,
        timestamp REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
    );
    """)

    # Single-Row Live Telemetry Heartbeat Table (for read-only Flask Live View)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS live_telemetry (
        slot_id INTEGER PRIMARY KEY CHECK (slot_id = 1),
        session_id INTEGER,
        patient_id TEXT,
        imu_angle_deg REAL DEFAULT 0.0,
        vision_angle_deg REAL,
        foot_load_pct REAL DEFAULT 0.0,
        fsm_state TEXT DEFAULT 'IDLE',
        valid_reps INTEGER DEFAULT 0,
        total_reps INTEGER DEFAULT 0,
        prescribed_reps INTEGER DEFAULT 10,
        coaching_cue TEXT DEFAULT '',
        is_hardware_active INTEGER DEFAULT 0,
        is_mock INTEGER DEFAULT 0,
        updated_at REAL DEFAULT 0.0
    );
    """)
    # Added columns (prescription per session, extra rep data). ALTER keeps old databases working.
    for table, cols in (("sessions", ['rest_threshold_deg REAL', 'target_min_rom_deg REAL', 'target_max_rom_deg REAL', 'max_load_pct REAL', 'prescribed_reps INTEGER', 'rom_change_deg REAL']), ("repetitions", ['start_angle_deg REAL', 'rom_deg REAL', 'vision_peak_deg REAL', 'imu_vision_diff_deg REAL'])):
        cursor.execute(f"PRAGMA table_info({table});")
        have = {r["name"] for r in cursor.fetchall()}
        for col in cols:
            if col.split()[0] not in have:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col};")

    cursor.execute("PRAGMA table_info(live_telemetry);")
    existing_cols = {r["name"] for r in cursor.fetchall()}
    if "is_mock" not in existing_cols:
        cursor.execute("ALTER TABLE live_telemetry ADD COLUMN is_mock INTEGER DEFAULT 0;")

    # Physiotherapist Alert Acknowledgements Table (mirrors Module 3.4 VIGIL pattern)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS rep_acknowledgements (
        rep_id INTEGER PRIMARY KEY,
        acknowledged_by TEXT,
        note TEXT DEFAULT '',
        acknowledged_at REAL,
        FOREIGN KEY (rep_id) REFERENCES repetitions(rep_id)
    );
    """)

    conn.commit()
    conn.close()


def upsert_patient(cfg: Dict[str, Any], db_path: str = DB_PATH):
    """Ensure patient metadata from config YAML is recorded in the patients table."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO patients (patient_id, patient_name, operated_leg, body_weight_kg, created_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(patient_id) DO UPDATE SET
        patient_name = excluded.patient_name,
        operated_leg = excluded.operated_leg,
        body_weight_kg = excluded.body_weight_kg;
    """, (
        cfg.get("patient_id", "KNEEGUARD_DEMO_01"),
        cfg.get("patient_name", "Demo Patient"),
        cfg.get("operated_leg", "right"),
        float(cfg.get("body_weight_kg", 72.0)),
        time.time()
    ))
    conn.commit()
    conn.close()


def update_live_telemetry(
    session_id: int,
    patient_id: str,
    imu_angle_deg: float,
    vision_angle_deg: Optional[float],
    foot_load_pct: float,
    fsm_state: str,
    valid_reps: int,
    total_reps: int,
    prescribed_reps: int,
    coaching_cue: str,
    is_hardware_active: bool,
    is_mock: bool = False,
    db_path: str = DB_PATH
):
    """Publish a lightweight ~10 Hz live telemetry snapshot for the read-only Flask dashboard."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO live_telemetry (
        slot_id, session_id, patient_id, imu_angle_deg, vision_angle_deg,
        foot_load_pct, fsm_state, valid_reps, total_reps, prescribed_reps,
        coaching_cue, is_hardware_active, is_mock, updated_at
    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(slot_id) DO UPDATE SET
        session_id = excluded.session_id,
        patient_id = excluded.patient_id,
        imu_angle_deg = excluded.imu_angle_deg,
        vision_angle_deg = excluded.vision_angle_deg,
        foot_load_pct = excluded.foot_load_pct,
        fsm_state = excluded.fsm_state,
        valid_reps = excluded.valid_reps,
        total_reps = excluded.total_reps,
        prescribed_reps = excluded.prescribed_reps,
        coaching_cue = excluded.coaching_cue,
        is_hardware_active = excluded.is_hardware_active,
        is_mock = excluded.is_mock,
        updated_at = excluded.updated_at;
    """, (
        session_id,
        patient_id,
        round(float(imu_angle_deg), 1),
        round(float(vision_angle_deg), 1) if vision_angle_deg is not None else None,
        round(float(foot_load_pct), 1),
        fsm_state,
        int(valid_reps),
        int(total_reps),
        int(prescribed_reps),
        coaching_cue,
        1 if is_hardware_active else 0,
        1 if is_mock else 0,
        time.time()
    ))
    conn.commit()
    conn.close()


def get_live_telemetry(stale_after_sec: float = 5.0, db_path: str = DB_PATH) -> Dict[str, Any]:
    """Read latest live telemetry heartbeat; marks monitor OFFLINE/IDLE if heartbeat is stale."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM live_telemetry WHERE slot_id = 1;")
    row = cursor.fetchone()
    conn.close()

    now = time.time()
    if not row:
        return {
            "is_monitor_running": False,
            "is_hardware_active": False,
            "is_mock": False,
            "session_id": None,
            "patient_id": None,
            "imu_angle_deg": 0.0,
            "vision_angle_deg": None,
            "fusion_diff_deg": None,
            "fusion_aligned": None,
            "foot_load_pct": 0.0,
            "fsm_state": "IDLE",
            "valid_reps": 0,
            "total_reps": 0,
            "prescribed_reps": 10,
            "coaching_cue": "Live monitor is not running. Start run_live.py to stream real-time exercise data.",
            "age_sec": None,
            "updated_at": None
        }

    data = dict(row)
    age_sec = max(0.0, now - float(data.get("updated_at") or 0.0))
    is_running = age_sec <= stale_after_sec
    hw_active = bool(data.get("is_hardware_active")) and is_running
    is_mock = bool(data.get("is_mock")) and is_running

    imu_val = float(data.get("imu_angle_deg") or 0.0)
    vis_raw = data.get("vision_angle_deg")
    vis_val = float(vis_raw) if (vis_raw is not None and is_running) else None

    if hw_active and vis_val is not None:
        diff_deg = round(abs(imu_val - vis_val), 1)
        aligned = diff_deg < 15.0
    else:
        diff_deg = None
        aligned = None

    data["age_sec"] = round(age_sec, 1)
    data["is_monitor_running"] = is_running
    data["is_hardware_active"] = hw_active
    data["is_mock"] = is_mock
    data["vision_angle_deg"] = vis_val
    data["fusion_diff_deg"] = diff_deg
    data["fusion_aligned"] = aligned
    if not is_running:
        data["fsm_state"] = "IDLE"
    return data


def create_session(patient_id: str, db_path: str = DB_PATH, prescription: Optional[Dict[str, Any]] = None) -> int:
    """
    Start a new exercise session and return its ID.
    prescription: the config values used for THIS session (rest/target angles, load limit,
    reps). They are stored, so later reports judge the session by its own targets.
    """
    init_db(db_path)
    rx = prescription or {}
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    now = time.time()
    cursor.execute(
        """INSERT INTO sessions (patient_id, start_time, rest_threshold_deg, target_min_rom_deg,
                                 target_max_rom_deg, max_load_pct, prescribed_reps)
           VALUES (?, ?, ?, ?, ?, ?, ?);""",
        (patient_id, now, rx.get("rest_threshold_deg"), rx.get("target_min_rom_deg"),
         rx.get("target_max_rom_deg"), rx.get("max_weight_bearing_percent"), rx.get("prescribed_reps"))
    )
    conn.commit()
    session_id = cursor.lastrowid
    conn.close()
    return session_id


def reset_session_start_time(session_id: int, db_path: str = DB_PATH) -> None:
    """Reset session start_time when patient finishes sensor setup and clicks START EXERCISE."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE sessions SET start_time = ? WHERE session_id = ?;",
        (time.time(), session_id)
    )
    conn.commit()
    conn.close()


def save_repetition(session_id: int, rep_result, db_path: str = DB_PATH):
    """Log an individual completed repetition into SQLite."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    flags_str = "; ".join(rep_result.error_flags) if rep_result.error_flags else "OK"
    cursor.execute("""
    INSERT INTO repetitions (session_id, rep_number, is_valid, peak_angle_deg, duration_sec, max_load_percent,
                             error_flags, timestamp, start_angle_deg, rom_deg, vision_peak_deg, imu_vision_diff_deg)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        session_id,
        rep_result.rep_number,
        1 if rep_result.is_valid else 0,
        rep_result.peak_angle_deg,
        rep_result.duration_sec,
        rep_result.max_load_percent,
        flags_str,
        rep_result.timestamp,
        getattr(rep_result, "start_angle_deg", None),
        getattr(rep_result, "rom_deg", None),
        getattr(rep_result, "vision_peak_deg", None),
        getattr(rep_result, "imu_vision_diff_deg", None),
    ))
    conn.commit()
    conn.close()


def finish_session(session_id: int, stats: Dict[str, Any], db_path: str = DB_PATH) -> str:
    """Finalize a session with end time, aggregated clinical metrics, and auto-export to CSV."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    now = time.time()
    cursor.execute("""
    UPDATE sessions
    SET end_time = ?,
        total_reps = ?,
        valid_reps = ?,
        mean_rom = ?,
        max_rom = ?,
        rom_change_deg = ?
    WHERE session_id = ?;
    """, (
        now,
        stats.get("total_reps", 0),
        stats.get("valid_reps", 0),
        stats.get("mean_rom", 0.0),
        stats.get("max_rom", 0.0),
        fatigue_rom_change_deg([r["peak_angle_deg"] for r in get_session_repetitions(session_id, db_path)]),
        session_id
    ))
    conn.commit()
    conn.close()

    # Automatically export human-readable CSV, TXT, and One-Page Physiotherapist PDF report
    csv_path = export_session_to_csv(session_id, db_path=db_path)
    export_session_summary_text(session_id, stats, db_path=db_path)
    if int(stats.get("total_reps", 0) or 0) > 0:
        try:
            from kneeguard.pdf_report import generate_session_pdf_report
            generate_session_pdf_report(session_id=session_id, db_path=db_path)
        except Exception:
            pass
    return csv_path


def get_session_repetitions(session_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all repetitions for a specific session."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT rep_id, session_id, rep_number, is_valid, peak_angle_deg,
               duration_sec, max_load_percent, error_flags, timestamp,
               start_angle_deg, rom_deg, vision_peak_deg, imu_vision_diff_deg
        FROM repetitions
        WHERE session_id = ?
        ORDER BY rep_number ASC;
    """, (session_id,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def export_session_to_csv(session_id: int, csv_path: Optional[str] = None, db_path: str = DB_PATH) -> str:
    """Export repetitions of a session to a clean CSV file."""
    os.makedirs(DATA_SESSIONS_DIR, exist_ok=True)
    if csv_path is None:
        csv_path = os.path.join(DATA_SESSIONS_DIR, f"session_{session_id}.csv")

    reps = get_session_repetitions(session_id, db_path)

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Rep_Number", "Result", "Peak_ROM_Deg", "Start_Angle_Deg", "ROM_Deg", "Camera_Peak_Deg",
                         "IMU_Camera_Diff_Deg", "Duration_Sec", "Max_Foot_Load_Percent", "Clinical_Flags", "Timestamp"])
        for r in reps:
            dt_str = datetime.datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
            status = "PASS" if r["is_valid"] else "FAIL"
            writer.writerow([
                r["rep_number"],
                status,
                r["peak_angle_deg"],
                _blank(r.get("start_angle_deg")),
                _blank(r.get("rom_deg")),
                _blank(r.get("vision_peak_deg")),
                _blank(r.get("imu_vision_diff_deg")),
                r["duration_sec"],
                r["max_load_percent"],
                r["error_flags"],
                dt_str
            ])

    # Also update latest_session.csv pointer
    latest_csv_path = os.path.join(DATA_SESSIONS_DIR, "latest_session.csv")
    try:
        shutil.copyfile(csv_path, latest_csv_path)
    except Exception:
        pass

    return csv_path


def export_session_summary_text(session_id: int, stats: Optional[Dict[str, Any]] = None, txt_path: Optional[str] = None, db_path: str = DB_PATH) -> str:
    """Export a human-readable text summary report with an ASCII repetition table."""
    os.makedirs(DATA_SESSIONS_DIR, exist_ok=True)
    if txt_path is None:
        txt_path = os.path.join(DATA_SESSIONS_DIR, f"session_{session_id}_report.txt")

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM sessions WHERE session_id = ?;", (session_id,))
    s_row = cursor.fetchone()
    conn.close()

    reps = get_session_repetitions(session_id, db_path)

    patient_id = s_row["patient_id"] if s_row else "PATIENT"
    start_dt = datetime.datetime.fromtimestamp(s_row["start_time"]).strftime("%Y-%m-%d %H:%M:%S") if s_row and s_row["start_time"] else "N/A"
    end_dt = datetime.datetime.fromtimestamp(s_row["end_time"]).strftime("%Y-%m-%d %H:%M:%S") if s_row and s_row["end_time"] else "N/A"
    total_reps = len(reps)
    valid_reps = sum(1 for r in reps if r["is_valid"])
    mean_rom = round(sum(r["peak_angle_deg"] for r in reps) / max(1, total_reps), 1)
    max_rom = round(max((r["peak_angle_deg"] for r in reps), default=0.0), 1)

    lines = [
        "=" * 72,
        "             KNEEGUARD REHABILITATION SESSION REPORT",
        "=" * 72,
        f"Session ID : #{session_id}",
        f"Patient ID : {patient_id}",
        f"Start Time : {start_dt}",
        f"End Time   : {end_dt}",
        f"Total Reps : {total_reps}",
        f"Valid Reps : {valid_reps} / {total_reps} ({round(valid_reps / max(1, total_reps) * 100, 1)}% Adherence)",
        f"Mean ROM   : {mean_rom} deg | Max ROM: {max_rom} deg",
        f"Prescribed : rest <= {_fmt(s_row, 'rest_threshold_deg')} deg | target {_fmt(s_row, 'target_min_rom_deg')}-"
        f"{_fmt(s_row, 'target_max_rom_deg')} deg | load <= {_fmt(s_row, 'max_load_pct')}% | reps {_fmt(s_row, 'prescribed_reps')}",
        f"Fatigue    : peak ROM 2nd half vs 1st half = {_fmt(s_row, 'rom_change_deg', signed=True)} deg (needs >= 4 reps)",
        "-" * 72,
        f"{'Rep #':<7} | {'Result':<6} | {'Peak ROM':<10} | {'Duration':<10} | {'Foot Load':<10} | {'Clinical Flags'}",
        "-" * 72,
    ]

    for r in reps:
        st = "PASS" if r["is_valid"] else "FAIL"
        lines.append(
            f"{r['rep_number']:^7} | {st:^6} | {r['peak_angle_deg']:>7.1f}°  | {r['duration_sec']:>7.2f}s  | {r['max_load_percent']:>7.1f}%  | {r['error_flags']}"
        )

    lines.append("=" * 72)
    lines.append(f"Database File: {os.path.abspath(db_path)}")
    lines.append(f"CSV File     : {os.path.abspath(os.path.join(DATA_SESSIONS_DIR, f'session_{session_id}.csv'))}")
    lines.append("=" * 72)

    content = "\n".join(lines) + "\n"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(content)

    # Also update latest_session.txt pointer
    latest_txt_path = os.path.join(DATA_SESSIONS_DIR, "latest_session.txt")
    try:
        shutil.copyfile(txt_path, latest_txt_path)
    except Exception:
        pass

    return txt_path


def get_all_sessions(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all historical sessions with accurate live/finalized repetition metrics."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            s.session_id,
            s.patient_id,
            s.start_time,
            s.end_time,
            s.rest_threshold_deg, s.target_min_rom_deg, s.target_max_rom_deg,
            s.max_load_pct, s.prescribed_reps, s.rom_change_deg,
            COALESCE(NULLIF(s.total_reps, 0), COUNT(r.rep_id)) AS total_reps,
            COALESCE(NULLIF(s.valid_reps, 0), SUM(CASE WHEN r.is_valid = 1 THEN 1 ELSE 0 END), 0) AS valid_reps,
            CASE
                WHEN s.mean_rom > 0 THEN s.mean_rom
                WHEN COUNT(r.rep_id) > 0 THEN ROUND(AVG(r.peak_angle_deg), 1)
                ELSE 0.0
            END AS mean_rom,
            CASE
                WHEN s.max_rom > 0 THEN s.max_rom
                WHEN COUNT(r.rep_id) > 0 THEN ROUND(MAX(r.peak_angle_deg), 1)
                ELSE 0.0
            END AS max_rom,
            COALESCE(ROUND(MAX(r.max_load_percent), 1), 0.0) AS max_load_percent,
            COALESCE(SUM(CASE WHEN r.is_valid = 0 THEN 1 ELSE 0 END), 0) AS flagged_reps
        FROM sessions s
        LEFT JOIN repetitions r ON s.session_id = r.session_id
        GROUP BY s.session_id
        ORDER BY s.session_id DESC;
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_session_by_id(session_id: int, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Return a single session dictionary by session_id, or None if not found."""
    for s in get_all_sessions(db_path=db_path):
        if s["session_id"] == session_id:
            return s
    return None


def acknowledge_rep_alert(rep_id: int, reviewer: str = "Physiotherapist", note: str = "", db_path: str = DB_PATH) -> bool:
    """Record physiotherapist acknowledgement of a flagged repetition alert."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT rep_id FROM repetitions WHERE rep_id = ?;", (rep_id,))
    if cursor.fetchone() is None:
        conn.close()
        return False

    cursor.execute("""
        INSERT INTO rep_acknowledgements (rep_id, acknowledged_by, note, acknowledged_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(rep_id) DO UPDATE SET
            acknowledged_by = excluded.acknowledged_by,
            note = excluded.note,
            acknowledged_at = excluded.acknowledged_at;
    """, (rep_id, reviewer.strip() or "Physiotherapist", note.strip(), time.time()))
    conn.commit()
    conn.close()
    return True


def compute_session_clinical_analytics(
    session_id: int,
    cfg: Optional[Dict[str, Any]] = None,
    db_path: str = DB_PATH
) -> Optional[Dict[str, Any]]:
    """
    Compute comprehensive clinical metrics for a single rehabilitation session:
    ROM stats, weight-bearing safety, movement pacing, fatigue decline, adherence, and alerts.
    """
    init_db(db_path)
    cfg = cfg or {}
    session = get_session_by_id(session_id, db_path=db_path)
    if session is None:
        return None

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            r.rep_id, r.session_id, r.rep_number, r.is_valid,
            r.peak_angle_deg, r.duration_sec, r.max_load_percent,
            r.error_flags, r.timestamp,
            a.acknowledged_by, a.note AS ack_note, a.acknowledged_at
        FROM repetitions r
        LEFT JOIN rep_acknowledgements a ON r.rep_id = a.rep_id
        WHERE r.session_id = ?
        ORDER BY r.rep_number ASC;
    """, (session_id,))
    reps = [dict(r) for r in cursor.fetchall()]
    conn.close()

    # Use the prescription stored with THIS session; fall back to today's config for old sessions.
    def _rx(col, key, default):
        v = session.get(col)
        return v if v is not None else cfg.get(key, default)
    prescribed_reps = int(_rx("prescribed_reps", "prescribed_reps", 10))
    target_min_rom = float(_rx("target_min_rom_deg", "target_min_rom_deg", 50.0))
    target_max_rom = float(_rx("target_max_rom_deg", "target_max_rom_deg", 60.0))
    max_load_limit = float(_rx("max_load_pct", "max_weight_bearing_percent", 40.0))

    total_reps = len(reps)
    valid_reps = sum(1 for r in reps if r["is_valid"])
    invalid_reps = total_reps - valid_reps
    adherence_pct = round(min(100.0, (valid_reps / max(1, prescribed_reps)) * 100.0), 1)
    quality_pass_rate = round((valid_reps / max(1, total_reps)) * 100.0, 1) if total_reps > 0 else 0.0

    roms = [float(r["peak_angle_deg"]) for r in reps]
    loads = [float(r["max_load_percent"]) for r in reps]
    durations = [float(r["duration_sec"]) for r in reps]

    # Filter out extreme initial sensor calibration spikes (>150 deg) when computing clinical mean if >=2 normal reps exist
    physiological_roms = [x for x in roms if x <= 145.0]
    clean_roms = physiological_roms if physiological_roms else roms

    mean_rom = round(sum(clean_roms) / len(clean_roms), 1) if clean_roms else 0.0
    max_rom = round(max(clean_roms), 1) if clean_roms else 0.0
    min_rom = round(min(clean_roms), 1) if clean_roms else 0.0

    mean_load = round(sum(loads) / len(loads), 1) if loads else 0.0
    peak_load = round(max(loads), 1) if loads else 0.0
    mean_duration = round(sum(durations) / len(durations), 2) if durations else 0.0

    # Fatigue Analysis: Compare first half vs second half of repetitions (Slide 13)
    rom_change_deg = 0.0
    duration_change_sec = 0.0
    fatigue_status = "Insufficient reps (<4) for set fatigue trend"
    if len(clean_roms) >= 4:
        mid = len(clean_roms) // 2
        first_rom = sum(clean_roms[:mid]) / mid
        second_rom = sum(clean_roms[mid:]) / len(clean_roms[mid:])
        rom_change_deg = round(second_rom - first_rom, 1)

        d_mid = len(durations) // 2
        first_dur = sum(durations[:d_mid]) / d_mid
        second_dur = sum(durations[d_mid:]) / len(durations[d_mid:])
        duration_change_sec = round(second_dur - first_dur, 2)

        if rom_change_deg <= -5.0:
            fatigue_status = f"Mild ROM Fatigue ({rom_change_deg:+.1f} deg in 2nd half)"
        elif duration_change_sec >= 3.0:
            fatigue_status = f"Pacing Slowdown ({duration_change_sec:+.1f}s/rep in 2nd half)"
        else:
            fatigue_status = f"Stable Endurance (ROM {rom_change_deg:+.1f} deg across set)"

    overload_count = sum(1 for r in reps if "OVERLOAD" in (r["error_flags"] or ""))
    shallow_count = sum(1 for r in reps if "SHALLOW_REP" in (r["error_flags"] or ""))
    fast_count = sum(1 for r in reps if "TOO_FAST" in (r["error_flags"] or ""))

    start_ts = session.get("start_time")
    end_ts = session.get("end_time")
    session_duration_sec = round(end_ts - start_ts, 1) if (start_ts and end_ts and end_ts >= start_ts) else (
        round(sum(durations), 1) if durations else 0.0
    )

    formatted_reps = []
    for r in reps:
        ts_str = datetime.datetime.fromtimestamp(r["timestamp"]).strftime("%H:%M:%S") if r.get("timestamp") else "N/A"
        ack_str = (
            datetime.datetime.fromtimestamp(r["acknowledged_at"]).strftime("%Y-%m-%d %H:%M")
            if r.get("acknowledged_at") else None
        )
        formatted_reps.append({
            **r,
            "is_valid": bool(r["is_valid"]),
            "time_str": ts_str,
            "is_acknowledged": r.get("acknowledged_at") is not None,
            "acknowledged_at_str": ack_str,
        })

    start_str = datetime.datetime.fromtimestamp(start_ts).strftime("%Y-%m-%d %H:%M:%S") if start_ts else "N/A"
    end_str = datetime.datetime.fromtimestamp(end_ts).strftime("%Y-%m-%d %H:%M:%S") if end_ts else "Active / Unclosed"

    return {
        "session_id": session_id,
        "patient_id": session.get("patient_id") or cfg.get("patient_id", "KNEEGUARD_DEMO_01"),
        "patient_name": cfg.get("patient_name", "Demo Patient"),
        "operated_leg": cfg.get("operated_leg", "right"),
        "body_weight_kg": float(cfg.get("body_weight_kg", 72.0)),
        "start_time": start_ts,
        "end_time": end_ts,
        "start_time_str": start_str,
        "end_time_str": end_str,
        "session_duration_sec": session_duration_sec,
        "prescribed_reps": prescribed_reps,
        "target_min_rom": target_min_rom,
        "target_max_rom": target_max_rom,
        "max_load_limit": max_load_limit,
        "total_reps": total_reps,
        "valid_reps": valid_reps,
        "invalid_reps": invalid_reps,
        "adherence_pct": adherence_pct,
        "quality_pass_rate": quality_pass_rate,
        "mean_rom": mean_rom,
        "max_rom": max_rom,
        "min_rom": min_rom,
        "mean_load": mean_load,
        "peak_load": peak_load,
        "mean_duration": mean_duration,
        "rom_change_deg": rom_change_deg,
        "duration_change_sec": duration_change_sec,
        "fatigue_status": fatigue_status,
        "overload_count": overload_count,
        "shallow_count": shallow_count,
        "fast_count": fast_count,
        "repetitions": formatted_reps,
    }


def compute_patient_progression(
    cfg: Optional[Dict[str, Any]] = None,
    include_empty: bool = False,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """Aggregate multi-session progression trends and clinical alerts for the therapist dashboard."""
    init_db(db_path)
    cfg = cfg or {}
    all_sessions = get_all_sessions(db_path=db_path)
    prescribed_reps = int(cfg.get("prescribed_reps", 10))

    sessions_list = []
    for s in all_sessions:
        if not include_empty and int(s.get("total_reps") or 0) == 0:
            continue
        start_ts = s.get("start_time")
        date_str = datetime.datetime.fromtimestamp(start_ts).strftime("%Y-%m-%d %H:%M") if start_ts else "N/A"
        short_label = f"S#{s['session_id']}"
        adherence = round(min(100.0, (int(s.get("valid_reps") or 0) / max(1, prescribed_reps)) * 100.0), 1)
        sessions_list.append({
            **s,
            "date_str": date_str,
            "short_label": short_label,
            "adherence_pct": adherence,
        })

    # Chronological order (oldest -> newest) for trend charts
    chronological = list(reversed(sessions_list))

    # Recent clinical alerts across sessions
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            r.rep_id, r.session_id, r.rep_number, r.peak_angle_deg,
            r.duration_sec, r.max_load_percent, r.error_flags, r.timestamp,
            a.acknowledged_by, a.note AS ack_note, a.acknowledged_at
        FROM repetitions r
        LEFT JOIN rep_acknowledgements a ON r.rep_id = a.rep_id
        WHERE r.is_valid = 0
        ORDER BY r.timestamp DESC
        LIMIT 25;
    """)
    alerts = []
    for row in cursor.fetchall():
        d = dict(row)
        flags = d.get("error_flags") or ""
        severity = "CRITICAL" if "OVERLOAD" in flags else "WARNING"
        d["severity"] = severity
        d["time_str"] = datetime.datetime.fromtimestamp(d["timestamp"]).strftime("%Y-%m-%d %H:%M:%S") if d.get("timestamp") else "N/A"
        d["is_acknowledged"] = d.get("acknowledged_at") is not None
        d["acknowledged_at_str"] = (
            datetime.datetime.fromtimestamp(d["acknowledged_at"]).strftime("%Y-%m-%d %H:%M")
            if d.get("acknowledged_at") else None
        )
        alerts.append(d)
    conn.close()

    total_recorded_sessions = len(sessions_list)
    total_valid_reps_all = sum(int(s.get("valid_reps") or 0) for s in sessions_list)
    total_attempted_reps_all = sum(int(s.get("total_reps") or 0) for s in sessions_list)
    avg_adherence = (
        round(sum(s["adherence_pct"] for s in sessions_list) / total_recorded_sessions, 1)
        if total_recorded_sessions > 0 else 0.0
    )

    # Calculate consecutive session streak with >= 1 valid rep
    streak = 0
    for s in sessions_list:
        if int(s.get("valid_reps") or 0) > 0:
            streak += 1
        else:
            break

    return {
        "sessions": sessions_list,
        "chronological_sessions": chronological,
        "alerts": alerts,
        "unacknowledged_alerts_count": sum(1 for a in alerts if not a["is_acknowledged"]),
        "total_sessions": total_recorded_sessions,
        "total_valid_reps": total_valid_reps_all,
        "total_attempted_reps": total_attempted_reps_all,
        "avg_adherence_pct": avg_adherence,
        "active_streak": streak,
    }


