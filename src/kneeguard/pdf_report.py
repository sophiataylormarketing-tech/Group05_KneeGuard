"""
pdf_report.py — One-page clinical rehabilitation PDF report generator for physiotherapists.

Uses ReportLab (platypus + vector graphics) to render a concise, single-page A4 report
summarizing Range of Motion (ROM), Weight-Bearing compliance, Movement Pacing, Set Fatigue,
Longitudinal Session Progression, and Per-Repetition Clinical Flags.
Privacy by Design: Contains strictly quantitative metrics — no camera images or raw video.
"""

import os
import datetime
import shutil
from typing import Optional, Dict, Any, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.shapes import Drawing, Rect, Line, String, Circle, PolyLine

from kneeguard.calibration import load_patient_config
from kneeguard.storage import (
    DB_PATH,
    DATA_REPORTS_DIR,
    get_all_sessions,
    compute_session_clinical_analytics,
    compute_patient_progression,
)

# Brand & Clinical Palette
NAVY_DARK = colors.HexColor("#0F172A")
NAVY_CARD = colors.HexColor("#1E293B")
SLATE_MUTED = colors.HexColor("#64748B")
SLATE_LIGHT = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")
BLUE_ACCENT = colors.HexColor("#0284C7")
CYAN_ACCENT = colors.HexColor("#0EA5E9")
GREEN_SAFE = colors.HexColor("#16A34A")
GREEN_BG = colors.HexColor("#DCFCE7")
AMBER_WARN = colors.HexColor("#D97706")
RED_ALERT = colors.HexColor("#DC2626")
RED_BG = colors.HexColor("#FEE2E2")


def _build_rep_rom_and_load_chart(analytics: Dict[str, Any], width: float = 255, height: float = 132) -> Drawing:
    """Build a vector chart of Per-Repetition Peak ROM (line) & Foot Load % (bars) vs clinical limits."""
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=BORDER_GRAY, strokeWidth=0.7, rx=4, ry=4))
    d.add(String(10, height - 13, "Per-Rep ROM & Foot Load", fontName="Helvetica-Bold", fontSize=8, fillColor=NAVY_DARK))

    reps = analytics.get("repetitions", [])
    plot_x, plot_y = 28, 20
    plot_w, plot_h = width - 40, height - 42

    # Axes frame
    d.add(Rect(plot_x, plot_y, plot_w, plot_h, fillColor=colors.HexColor("#F8FAFC"), strokeColor=BORDER_GRAY, strokeWidth=0.5))

    if not reps:
        d.add(String(plot_x + plot_w / 2 - 48, plot_y + plot_h / 2, "No repetitions recorded", fontName="Helvetica", fontSize=8, fillColor=SLATE_MUTED))
        return d

    max_y = max(100.0, float(analytics.get("target_max_rom", 60.0)) + 20.0, min(140.0, max(float(r["peak_angle_deg"]) for r in reps) + 10.0))

    def y_pos(val: float) -> float:
        clamped = max(0.0, min(max_y, val))
        return plot_y + (clamped / max_y) * plot_h

    # Shaded Target ROM Safe Band
    t_min = float(analytics.get("target_min_rom", 50.0))
    t_max = float(analytics.get("target_max_rom", 60.0))
    band_y1 = y_pos(t_min)
    band_y2 = y_pos(t_max)
    d.add(Rect(plot_x, band_y1, plot_w, max(2.0, band_y2 - band_y1), fillColor=colors.HexColor("#DCFCE7"), strokeColor= None))

    # Max Weight-Bearing Limit dashed reference line
    load_lim = float(analytics.get("max_load_limit", 40.0))
    lim_y = y_pos(load_lim)
    d.add(Line(plot_x, lim_y, plot_x + plot_w, lim_y, strokeColor=RED_ALERT, strokeWidth=0.8, strokeDashArray=[3, 2]))

    # Y-axis ticks
    for tick in [0, int(load_lim), int(t_min), int(max_y)]:
        ty = y_pos(float(tick))
        d.add(String(4, ty - 2.5, f"{tick}", fontName="Helvetica", fontSize=6.5, fillColor=SLATE_MUTED))

    n = len(reps)
    step_x = plot_w / max(1, n)
    rom_points = []

    for idx, r in enumerate(reps):
        cx = plot_x + (idx + 0.5) * step_x
        # Foot load bar
        load_val = float(r.get("max_load_percent", 0.0))
        bh = max(0.5, (min(max_y, load_val) / max_y) * plot_h)
        bar_col = RED_ALERT if load_val > load_lim else colors.HexColor("#93C5FD")
        bw = min(10.0, step_x * 0.45)
        d.add(Rect(cx - bw / 2.0, plot_y, bw, bh, fillColor=bar_col, strokeColor=None))

        # Peak ROM point
        rom_val = min(max_y, float(r.get("peak_angle_deg", 0.0)))
        ry = y_pos(rom_val)
        rom_points.extend([cx, ry])

        # X-axis rep label (thin out if >14 reps)
        if n <= 12 or idx % 2 == 0 or idx == n - 1:
            d.add(String(cx - 3, 7, str(r["rep_number"]), fontName="Helvetica", fontSize=6.2, fillColor=SLATE_MUTED))

    if len(rom_points) >= 4:
        d.add(PolyLine(rom_points, strokeColor=BLUE_ACCENT, strokeWidth=1.5))

    for idx, r in enumerate(reps):
        cx = plot_x + (idx + 0.5) * step_x
        rom_val = min(max_y, float(r.get("peak_angle_deg", 0.0)))
        ry = y_pos(rom_val)
        pt_col = GREEN_SAFE if r.get("is_valid") else RED_ALERT
        d.add(Circle(cx, ry, 2.4, fillColor=pt_col, strokeColor=colors.white, strokeWidth=0.5))

    # Mini legend
    d.add(Rect(width - 115, height - 13, 6, 6, fillColor=GREEN_BG, strokeColor=GREEN_SAFE, strokeWidth=0.4))
    d.add(String(width - 106, height - 12.5, "ROM Band", fontName="Helvetica", fontSize=6, fillColor=SLATE_MUTED))
    d.add(Line(width - 65, height - 10, width - 55, height - 10, strokeColor=BLUE_ACCENT, strokeWidth=1.5))
    d.add(String(width - 52, height - 12.5, "Peak ROM", fontName="Helvetica", fontSize=6, fillColor=SLATE_MUTED))
    return d


def _build_progression_chart(chronological_sessions: List[Dict[str, Any]], target_min_rom: float, width: float = 255, height: float = 132) -> Drawing:
    """Build a vector chart showing Mean & Peak ROM progression across recent sessions."""
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=BORDER_GRAY, strokeWidth=0.7, rx=4, ry=4))
    d.add(String(10, height - 13, "Session ROM Progression", fontName="Helvetica-Bold", fontSize=8, fillColor=NAVY_DARK))

    recent = chronological_sessions[-8:]  # Show up to 8 recent active sessions
    plot_x, plot_y = 28, 20
    plot_w, plot_h = width - 40, height - 42
    d.add(Rect(plot_x, plot_y, plot_w, plot_h, fillColor=colors.HexColor("#F8FAFC"), strokeColor=BORDER_GRAY, strokeWidth=0.5))

    if not recent:
        d.add(String(plot_x + plot_w / 2 - 45, plot_y + plot_h / 2, "Single session recorded", fontName="Helvetica", fontSize=8, fillColor=SLATE_MUTED))
        return d

    max_y = max(100.0, target_min_rom + 30.0, min(145.0, max(float(s.get("mean_rom") or 0.0) for s in recent) + 20.0))

    def y_pos(val: float) -> float:
        clamped = max(0.0, min(max_y, val))
        return plot_y + (clamped / max_y) * plot_h

    # Target min ROM dashed line
    ty_target = y_pos(target_min_rom)
    d.add(Line(plot_x, ty_target, plot_x + plot_w, ty_target, strokeColor=GREEN_SAFE, strokeWidth=0.8, strokeDashArray=[3, 2]))

    for tick in [0, int(target_min_rom), int(max_y)]:
        ty = y_pos(float(tick))
        d.add(String(4, ty - 2.5, f"{tick}", fontName="Helvetica", fontSize=6.5, fillColor=SLATE_MUTED))

    n = len(recent)
    step_x = plot_w / max(1, n)
    mean_pts = []

    for idx, s in enumerate(recent):
        cx = plot_x + (idx + 0.5) * step_x
        adh = float(s.get("adherence_pct", 0.0))
        bh = max(1.0, (min(100.0, adh) / 100.0) * plot_h)
        bw = min(14.0, step_x * 0.45)
        d.add(Rect(cx - bw / 2.0, plot_y, bw, bh, fillColor=colors.HexColor("#E2E8F0"), strokeColor=None))

        m_rom = min(max_y, float(s.get("mean_rom") or 0.0))
        my = y_pos(m_rom)
        mean_pts.extend([cx, my])
        d.add(String(cx - 7, 7, f"S#{s['session_id']}", fontName="Helvetica", fontSize=6.2, fillColor=SLATE_MUTED))

    if len(mean_pts) >= 4:
        d.add(PolyLine(mean_pts, strokeColor=NAVY_DARK, strokeWidth=1.5))

    for idx, s in enumerate(recent):
        cx = plot_x + (idx + 0.5) * step_x
        m_rom = min(max_y, float(s.get("mean_rom") or 0.0))
        my = y_pos(m_rom)
        d.add(Circle(cx, my, 2.6, fillColor=CYAN_ACCENT, strokeColor=NAVY_DARK, strokeWidth=0.6))

    d.add(Rect(width - 118, height - 13, 6, 6, fillColor=colors.HexColor("#E2E8F0"), strokeColor=BORDER_GRAY, strokeWidth=0.4))
    d.add(String(width - 109, height - 12.5, "Adherence %", fontName="Helvetica", fontSize=6, fillColor=SLATE_MUTED))
    d.add(Line(width - 62, height - 10, width - 52, height - 10, strokeColor=NAVY_DARK, strokeWidth=1.5))
    d.add(String(width - 49, height - 12.5, "Mean ROM", fontName="Helvetica", fontSize=6, fillColor=SLATE_MUTED))
    return d


def generate_session_pdf_report(
    session_id: Optional[int] = None,
    output_path: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
    db_path: str = DB_PATH,
) -> str:
    """
    Generate a clean, single-page A4 clinical PDF report for the physiotherapist.
    If session_id is None, selects the latest session with recorded repetitions (or latest session).
    Returns the absolute path to the generated PDF file.
    """
    cfg = cfg or load_patient_config()
    os.makedirs(DATA_REPORTS_DIR, exist_ok=True)

    sessions = get_all_sessions(db_path=db_path)
    if session_id is None:
        non_empty = [s for s in sessions if int(s.get("total_reps") or 0) > 0]
        if non_empty:
            session_id = non_empty[0]["session_id"]
        elif sessions:
            session_id = sessions[0]["session_id"]
        else:
            raise ValueError("No sessions available in database to generate a PDF report.")

    analytics = compute_session_clinical_analytics(session_id, cfg=cfg, db_path=db_path)
    if analytics is None:
        raise ValueError(f"Session #{session_id} was not found in {db_path}.")

    progression = compute_patient_progression(cfg=cfg, include_empty=False, db_path=db_path)

    if output_path is None:
        output_path = os.path.join(DATA_REPORTS_DIR, f"session_{session_id}_physiotherapist_report.pdf")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
        title=f"KneeGuard Physiotherapist Report - Session #{session_id}",
        author="KneeGuard Smart Recovery Monitoring",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "KGTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, textColor=colors.white, leading=16
    )
    subtitle_style = ParagraphStyle(
        "KGSub", parent=styles["Normal"], fontName="Helvetica", fontSize=8, textColor=colors.HexColor("#BAE6FD"), leading=11
    )
    meta_right_style = ParagraphStyle(
        "KGMetaRight", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white, alignment=2, leading=12
    )
    section_hdr_style = ParagraphStyle(
        "KGSecHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9, textColor=NAVY_DARK, spaceBefore=2, spaceAfter=3
    )
    cell_style = ParagraphStyle(
        "KGCell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, textColor=NAVY_DARK, leading=9.5
    )
    kpi_label_style = ParagraphStyle(
        "KGKpiLbl", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=6.8, textColor=SLATE_MUTED, leading=8.5
    )
    kpi_val_style = ParagraphStyle(
        "KGKpiVal", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, textColor=NAVY_DARK, leading=13
    )
    kpi_sub_style = ParagraphStyle(
        "KGKpiSub", parent=styles["Normal"], fontName="Helvetica", fontSize=6.8, textColor=SLATE_MUTED, leading=8.5
    )
    footer_style = ParagraphStyle(
        "KGFooter", parent=styles["Normal"], fontName="Helvetica", fontSize=6.6, textColor=SLATE_MUTED, leading=8.5
    )

    story = []
    usable_w = A4[0] - 24 * mm  # ~527 pt

    # 1. Top Clinical Banner
    generated_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    header_data = [[
        Paragraph(
            "KNEEGUARD &middot; PHYSIOTHERAPIST CLINICAL REPORT<br/>"
            "<font size='8' color='#BAE6FD'>Post-Operative Knee Rehabilitation &mdash; Quantitative ROM, Load &amp; Adherence Summary</font>",
            title_style,
        ),
        Paragraph(
            f"SESSION #{analytics['session_id']}<br/>"
            f"<font size='7.5' color='#E2E8F0'>Generated: {generated_str}</font>",
            meta_right_style,
        ),
    ]]
    header_tbl = Table(header_data, colWidths=[usable_w * 0.72, usable_w * 0.28])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY_DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 5))

    # 2. Patient Profile & Prescribed Thresholds Strip
    leg_label = str(analytics["operated_leg"]).capitalize()
    info_data = [[
        Paragraph(
            f"<b>Patient:</b> {analytics['patient_name']} ({analytics['patient_id']}) &nbsp;|&nbsp; "
            f"<b>Operated Limb:</b> {leg_label} Knee &nbsp;|&nbsp; <b>Body Wt:</b> {analytics['body_weight_kg']:.1f} kg<br/>"
            f"<b>Session Start:</b> {analytics['start_time_str']} &nbsp;|&nbsp; "
            f"<b>End:</b> {analytics['end_time_str']} &nbsp;|&nbsp; <b>Active Duration:</b> {analytics['session_duration_sec']:.0f}s",
            cell_style,
        ),
        Paragraph(
            f"<b>Prescribed Protocol [Physician Configured]:</b><br/>"
            f"Target ROM: <b>{analytics['target_min_rom']:.0f}&deg;&ndash;{analytics['target_max_rom']:.0f}&deg;</b> &nbsp;|&nbsp; "
            f"Max Load: <b>&le;{analytics['max_load_limit']:.0f}% BW</b> &nbsp;|&nbsp; "
            f"Target Set: <b>{analytics['prescribed_reps']} Reps</b>",
            cell_style,
        ),
    ]]
    info_tbl = Table(info_data, colWidths=[usable_w * 0.56, usable_w * 0.44])
    info_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(info_tbl)
    story.append(Spacer(1, 6))

    # 3. Six-Domain Clinical KPI Cards (Matching KneeGuard Slide 13: "What the Therapist Gets")
    def kpi_box(label: str, val: str, sub: str) -> List[Paragraph]:
        return [Paragraph(label, kpi_label_style), Paragraph(val, kpi_val_style), Paragraph(sub, kpi_sub_style)]

    load_safety_txt = "SAFE WITHIN LIMIT" if analytics["overload_count"] == 0 else f"{analytics['overload_count']} OVERLOAD ALERT(S)"
    kpi_row = [[
        kpi_box(
            "1. ADHERENCE",
            f"{analytics['adherence_pct']:.0f}% ({analytics['valid_reps']}/{analytics['prescribed_reps']})",
            f"Streak: {progression['active_streak']} session(s)",
        ),
        kpi_box(
            "2. RANGE OF MOTION",
            f"{analytics['mean_rom']:.1f}&deg; Mean",
            f"Peak: {analytics['max_rom']:.1f}&deg; | Min: {analytics['min_rom']:.1f}&deg;",
        ),
        kpi_box(
            "3. WEIGHT-BEARING",
            f"{analytics['peak_load']:.1f}% Peak",
            f"Mean: {analytics['mean_load']:.1f}% ({load_safety_txt})",
        ),
        kpi_box(
            "4. MOVEMENT QUALITY",
            f"{analytics['mean_duration']:.1f}s / rep",
            f"Pass Rate: {analytics['quality_pass_rate']:.0f}% ({analytics['fast_count']} rushed)",
        ),
        kpi_box(
            "5. SET FATIGUE",
            f"{analytics['rom_change_deg']:+.1f}&deg; ROM",
            f"Pace delta: {analytics['duration_change_sec']:+.1f}s (2nd half)",
        ),
    ]]
    col_w = usable_w / 5.0
    kpi_tbl = Table(kpi_row, colWidths=[col_w] * 5)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
        ("LINEABOVE", (0, 0), (-1, 0), 2.0, BLUE_ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 6))

    # 4. Side-by-Side Embedded Vector Charts
    chart_w = (usable_w - 8) / 2.0
    left_chart = _build_rep_rom_and_load_chart(analytics, width=chart_w, height=125)
    right_chart = _build_progression_chart(
        progression["chronological_sessions"],
        target_min_rom=analytics["target_min_rom"],
        width=chart_w,
        height=125,
    )
    charts_tbl = Table([[left_chart, right_chart]], colWidths=[chart_w + 4, chart_w + 4])
    charts_tbl.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(charts_tbl)
    story.append(Spacer(1, 6))

    # 5. Per-Repetition Clinical Log Table (Capped cleanly at 14 rows so report stays strictly 1 page)
    story.append(Paragraph(
        f"Repetition-by-Repetition Clinical Log &nbsp;&mdash;&nbsp; <font size='7.5' color='#64748B'>{analytics['fatigue_status']}</font>",
        section_hdr_style,
    ))

    reps_all = analytics.get("repetitions", [])
    max_rows = 14
    displayed_reps = reps_all[:max_rows]

    rep_rows = [["Rep #", "Compliance", "Peak ROM", "Duration", "Max Foot Load", "Clinical Flags & Review Status"]]
    row_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY_CARD),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ALIGN", (0, 0), (4, -1), "CENTER"),
        ("ALIGN", (5, 0), (5, -1), "LEFT"),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]

    if not displayed_reps:
        rep_rows.append(["-", "NO DATA", "-", "-", "-", "No completed repetitions recorded in this session."])
    else:
        for idx, r in enumerate(displayed_reps, start=1):
            is_ok = bool(r["is_valid"])
            badge = "PASS" if is_ok else "FLAGGED"
            flags_txt = r.get("error_flags") or "OK"
            if not is_ok and r.get("is_acknowledged"):
                flags_txt = f"{flags_txt} [Ack: {r.get('acknowledged_by')}]"
            elif is_ok and flags_txt == "OK":
                flags_txt = "Within prescribed ROM & weight-bearing limits"

            rep_rows.append([
                f"#{r['rep_number']}",
                badge,
                f"{float(r['peak_angle_deg']):.1f} deg",
                f"{float(r['duration_sec']):.2f} s",
                f"{float(r['max_load_percent']):.1f} %",
                flags_txt[:68],
            ])
            bg = colors.white if idx % 2 == 1 else SLATE_LIGHT
            row_styles.append(("BACKGROUND", (0, idx), (-1, idx), bg))
            row_styles.append(("BACKGROUND", (1, idx), (1, idx), GREEN_BG if is_ok else RED_BG))
            row_styles.append(("TEXTCOLOR", (1, idx), (1, idx), GREEN_SAFE if is_ok else RED_ALERT))
            row_styles.append(("FONTNAME", (1, idx), (1, idx), "Helvetica-Bold"))

    if len(reps_all) > max_rows:
        omitted = len(reps_all) - max_rows
        rep_rows.append([
            "...",
            f"+{omitted} more",
            "-",
            "-",
            "-",
            f"Showing first {max_rows} of {len(reps_all)} repetitions to preserve single-page clinical summary.",
        ])

    rep_tbl = Table(
        rep_rows,
        colWidths=[usable_w * 0.08, usable_w * 0.13, usable_w * 0.13, usable_w * 0.12, usable_w * 0.14, usable_w * 0.40],
    )
    rep_tbl.setStyle(TableStyle(row_styles))
    story.append(rep_tbl)
    story.append(Spacer(1, 6))

    # 6. Clinical Disclaimer & Privacy-by-Design Footer
    footer_tbl = Table([[
        Paragraph(
            "<b>CLINICAL PROTOTYPE NOTICE:</b> KneeGuard is an educational edge-AI engineering prototype, not a certified medical device. "
            "All movement and weight-bearing thresholds must be prescribed by the treating orthopedic surgeon or physiotherapist.<br/>"
            "<b>PRIVACY BY DESIGN:</b> Raw camera frames exist only in volatile RAM during live pose tracking; only anonymous quantitative joint angles and load metrics are stored.",
            footer_style,
        )
    ]], colWidths=[usable_w])
    footer_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(footer_tbl)

    doc.build(story)

    # Also copy to latest_physiotherapist_report.pdf for instant access
    latest_pdf = os.path.join(DATA_REPORTS_DIR, "latest_physiotherapist_report.pdf")
    if os.path.abspath(output_path) != os.path.abspath(latest_pdf):
        try:
            shutil.copyfile(output_path, latest_pdf)
        except Exception:
            pass

    return os.path.abspath(output_path)


def generate_all_sessions_pdf_report(
    output_path: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
    db_path: str = DB_PATH,
) -> str:
    """
    Generate a complete multi-session rehabilitation history PDF report covering ALL recorded
    exercise sessions (including partial/incomplete <10/10 sessions and completed sets).
    """
    cfg = cfg or load_patient_config()
    os.makedirs(DATA_REPORTS_DIR, exist_ok=True)
    progression = compute_patient_progression(cfg=cfg, include_empty=False, db_path=db_path)

    if output_path is None:
        output_path = os.path.join(DATA_REPORTS_DIR, "all_sessions_recovery_history.pdf")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
        title="KneeGuard Complete Exercise History Report",
        author="KneeGuard Smart Recovery Monitoring",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("KGAllTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, textColor=colors.white, leading=16)
    meta_right = ParagraphStyle("KGAllMeta", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white, alignment=2, leading=12)
    cell_style = ParagraphStyle("KGAllCell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, textColor=NAVY_DARK, leading=10)
    sec_style = ParagraphStyle("KGAllSec", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.2, textColor=NAVY_DARK, spaceBefore=3, spaceAfter=4)
    footer_style = ParagraphStyle("KGAllFoot", parent=styles["Normal"], fontName="Helvetica", fontSize=6.8, textColor=SLATE_MUTED, leading=9)

    usable_w = A4[0] - 24 * mm
    story = []

    gen_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    hdr = Table([[
        Paragraph(
            "KNEEGUARD &middot; COMPLETE MULTI-SESSION RECOVERY REPORT<br/>"
            "<font size='8' color='#BAE6FD'>Longitudinal Summary Across All Completed &amp; Partial Exercise Sessions</font>",
            title_style,
        ),
        Paragraph(
            f"ALL SESSIONS ({progression['total_sessions']})<br/>"
            f"<font size='7.5' color='#E2E8F0'>Generated: {gen_str}</font>",
            meta_right,
        ),
    ]], colWidths=[usable_w * 0.72, usable_w * 0.28])
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY_DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 6))

    prescribed = int(cfg.get("prescribed_reps", 10))
    t_min = float(cfg.get("target_min_rom_deg", 50.0))
    t_max = float(cfg.get("target_max_rom_deg", 60.0))
    max_load = float(cfg.get("max_weight_bearing_percent", 40.0))

    info_tbl = Table([[
        Paragraph(
            f"<b>Patient:</b> {cfg.get('patient_name', 'Demo Patient')} ({cfg.get('patient_id', 'KNEEGUARD_DEMO_01')}) &nbsp;|&nbsp; "
            f"<b>Operated Limb:</b> {str(cfg.get('operated_leg', 'right')).capitalize()} Knee<br/>"
            f"<b>Total Active Sessions:</b> {progression['total_sessions']} &nbsp;|&nbsp; "
            f"<b>Total Valid / Attempted Reps:</b> {progression['total_valid_reps']} / {progression['total_attempted_reps']} &nbsp;|&nbsp; "
            f"<b>Mean Adherence:</b> {progression['avg_adherence_pct']:.1f}%",
            cell_style,
        ),
        Paragraph(
            f"<b>Prescribed Targets:</b><br/>"
            f"ROM: <b>{t_min:.0f}&deg;&ndash;{t_max:.0f}&deg;</b> &nbsp;|&nbsp; "
            f"Load Ceiling: <b>&le;{max_load:.0f}% BW</b> &nbsp;|&nbsp; Set: <b>{prescribed} Reps</b>",
            cell_style,
        ),
    ]], colWidths=[usable_w * 0.62, usable_w * 0.38])
    info_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(info_tbl)
    story.append(Spacer(1, 6))

    # Full-width progression chart
    chart = _build_progression_chart(progression["chronological_sessions"], target_min_rom=t_min, width=usable_w, height=138)
    story.append(chart)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Complete Exercise Sessions Log (Includes Completed &amp; Partial Sets)", sec_style))

    rows = [["Session", "Date & Time", "Valid / Prescribed", "Set Status", "Mean ROM", "Max ROM", "Peak Load", "Flagged Reps"]]
    styles_list = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY_CARD),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
    ]

    sessions = progression["sessions"]
    if not sessions:
        rows.append(["-", "No recorded sessions", "-", "-", "-", "-", "-", "-"])
    else:
        for idx, s in enumerate(sessions, start=1):
            v_reps = int(s.get("valid_reps") or 0)
            t_reps = int(s.get("total_reps") or 0)
            complete = v_reps >= prescribed
            status_str = "FULL TARGET" if complete else f"PARTIAL ({s['adherence_pct']:.0f}%)"
            rows.append([
                f"#{s['session_id']}",
                s["date_str"],
                f"{v_reps} / {prescribed} ({t_reps} att.)",
                status_str,
                f"{float(s.get('mean_rom') or 0.0):.1f} deg",
                f"{float(s.get('max_rom') or 0.0):.1f} deg",
                f"{float(s.get('max_load_percent') or 0.0):.1f} %",
                str(int(s.get("flagged_reps") or 0)),
            ])
            bg = colors.white if idx % 2 == 1 else SLATE_LIGHT
            styles_list.append(("BACKGROUND", (0, idx), (-1, idx), bg))
            styles_list.append(("BACKGROUND", (3, idx), (3, idx), GREEN_BG if complete else colors.HexColor("#FEF3C7")))
            styles_list.append(("TEXTCOLOR", (3, idx), (3, idx), GREEN_SAFE if complete else AMBER_WARN))
            styles_list.append(("FONTNAME", (3, idx), (3, idx), "Helvetica-Bold"))

    tbl = Table(
        rows,
        colWidths=[
            usable_w * 0.09, usable_w * 0.19, usable_w * 0.17, usable_w * 0.15,
            usable_w * 0.10, usable_w * 0.10, usable_w * 0.10, usable_w * 0.10,
        ],
    )
    tbl.setStyle(TableStyle(styles_list))
    story.append(tbl)
    story.append(Spacer(1, 6))

    foot = Table([[
        Paragraph(
            "<b>CLINICAL PROTOTYPE NOTICE:</b> Educational prototype, not a certified medical device. "
            "Partial sessions (&lt;10/10 reps) are preserved in full so clinicians can assess early fatigue, pain-limited stops, or overload events.",
            footer_style,
        )
    ]], colWidths=[usable_w])
    foot.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(foot)

    doc.build(story)
    return os.path.abspath(output_path)
