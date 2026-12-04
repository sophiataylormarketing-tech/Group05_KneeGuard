/**
 * dashboard.js — Client-side controller for the KneeGuard Physiotherapist Dashboard.
 *
 * Renders interactive SVG clinical charts, live knee flexion arc gauge,
 * session selection, alert acknowledgements, and prescription updates.
 */

(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  let selectedSessionId = null;
  let userPinnedHistoricalSession = false;
  let autoSyncEnabled = true;
  let includeEmptySessions = false;
  let latestPatientCfg = null;
  let livePollInFlight = false;
  let overviewPollCounter = 0;
  let lastLiveRepSignature = "";
  let latestTunnelState = null;

  // Helpers for semicircle SVG arc geometry (0..GAUGE_MAX_DEG mapped to 180..0 deg)
  // 150 deg so that real seated angles (rest ~90, target 110-130) fit on the gauge.
  const GAUGE_MAX_DEG = 150.0;
  function polarToCartesian(cx, cy, r, angleDegFromLeft) {
    const rad = Math.PI - (angleDegFromLeft / GAUGE_MAX_DEG) * Math.PI;
    return {
      x: cx + r * Math.cos(rad),
      y: cy - r * Math.sin(rad),
    };
  }

  function describeArc(cx, cy, r, startValDeg, endValDeg) {
    const s = Math.max(0, Math.min(GAUGE_MAX_DEG, startValDeg));
    const e = Math.max(0, Math.min(GAUGE_MAX_DEG, endValDeg));
    if (e - s <= 0.2) return "";
    const pStart = polarToCartesian(cx, cy, r, s);
    const pEnd = polarToCartesian(cx, cy, r, e);
    return `M ${pStart.x.toFixed(1)} ${pStart.y.toFixed(1)} A ${r} ${r} 0 0 1 ${pEnd.x.toFixed(1)} ${pEnd.y.toFixed(1)}`;
  }

  function createSvgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) {
      el.textContent = text;
    }
    return el;
  }

  function updatePatientBanner(patient) {
    latestPatientCfg = patient;
    document.getElementById("pt-name").textContent = patient.patient_name;
    document.getElementById("pt-id").textContent = patient.patient_id;
    const legCap = patient.operated_leg.charAt(0).toUpperCase() + patient.operated_leg.slice(1);
    document.getElementById("pt-leg").textContent = `${legCap} Knee`;
    document.getElementById("pt-weight").textContent = `${patient.body_weight_kg.toFixed(1)} kg`;
    document.getElementById("pt-rom").textContent =
      `${patient.target_min_rom_deg.toFixed(0)}° – ${patient.target_max_rom_deg.toFixed(0)}°`;
    document.getElementById("pt-load-limit").textContent =
      `≤ ${patient.max_weight_bearing_percent.toFixed(0)}% BW`;
    document.getElementById("pt-reps").textContent = `${patient.prescribed_reps} Reps`;
    document.getElementById("pt-rest").textContent = patient.rest_threshold_deg.toFixed(0);

    // Keep Exercise Instructions & Modal rule numbers dynamically synchronized with YAML config
    const minDur = Number(patient.min_rep_duration_sec || 1.2).toFixed(1);
    document.querySelectorAll(".js-rest-deg").forEach((el) => {
      el.textContent = patient.rest_threshold_deg.toFixed(0);
    });
    document.querySelectorAll(".js-min-rom").forEach((el) => {
      el.textContent = patient.target_min_rom_deg.toFixed(0);
    });
    document.querySelectorAll(".js-max-rom").forEach((el) => {
      el.textContent = patient.target_max_rom_deg.toFixed(0);
    });
    document.querySelectorAll(".js-max-load").forEach((el) => {
      el.textContent = patient.max_weight_bearing_percent.toFixed(0);
    });
    document.querySelectorAll(".js-min-dur").forEach((el) => {
      el.textContent = minDur;
    });
  }

  function updateLivePanel(live, patient) {
    const pill = document.getElementById("monitor-pill");
    const pillTxt = document.getElementById("monitor-pill-text");
    const fsmBadge = document.getElementById("live-fsm-badge");
    const sensorStatus = document.getElementById("sensor-guide-status");
    const fusionBadge = document.getElementById("fusion-check-badge");

    if (live.is_monitor_running) {
      pill.className = "status-pill status-live";
      if (live.is_mock) {
        pillTxt.textContent = `SIMULATION STREAM (Session #${live.session_id})`;
      } else if (live.is_hardware_active) {
        pillTxt.textContent = `LIVE STREAM (Session #${live.session_id})`;
      } else {
        pillTxt.textContent = `CAMERA ONLY · CONNECT ESP32 USB`;
      }
    } else {
      pill.className = "status-pill status-idle";
      pillTxt.textContent = "MONITOR IDLE";
    }

    // Sensor Placement Guide Live Hardware Badge
    if (sensorStatus) {
      if (live.is_mock) {
        sensorStatus.className = "status-pill status-warn";
        sensorStatus.textContent = "Sensors: SIMULATION";
      } else if (live.is_hardware_active) {
        sensorStatus.className = "status-pill status-live";
        sensorStatus.textContent = "Sensors: ONLINE";
      } else if (live.is_monitor_running) {
        sensorStatus.className = "status-pill status-warn";
        sensorStatus.textContent = "Sensors: OFFLINE (Connect USB)";
      } else {
        sensorStatus.className = "status-pill status-idle";
        sensorStatus.textContent = "Sensors: Standby";
      }
    }

    const state = live.fsm_state || "IDLE";
    fsmBadge.textContent = state === "SETUP" ? "SETUP · LOCKED" : state;
    if (state === "COMPLETED") {
      fsmBadge.className = "fsm-badge fsm-done";
    } else if (state === "SETUP" || state === "PAUSED") {
      fsmBadge.className = "fsm-badge fsm-setup";
    } else if (state !== "IDLE" && state !== "OFFLINE") {
      fsmBadge.className = "fsm-badge fsm-active";
    } else {
      fsmBadge.className = "fsm-badge fsm-idle";
    }

    const angle = Number(live.imu_angle_deg || 0);
    const hasVision = live.vision_angle_deg !== null && live.vision_angle_deg !== undefined;
    const visAngle = hasVision ? Number(live.vision_angle_deg) : null;

    document.getElementById("live-imu-angle").textContent = `${angle.toFixed(1)}°`;
    document.getElementById("live-vision-angle").textContent =
      hasVision ? `Vision: ${visAngle.toFixed(1)}°` : "Vision: --";

    // Dual-Modality Sensor Fusion Cross-Check Badge (<15.0 deg threshold matching OpenCV HUD)
    if (fusionBadge) {
      if (live.is_hardware_active && hasVision) {
        const diff = live.fusion_diff_deg !== null && live.fusion_diff_deg !== undefined
          ? Number(live.fusion_diff_deg)
          : Math.abs(angle - visAngle);
        const aligned = diff < 15.0;
        fusionBadge.className = aligned ? "badge badge-pass" : "badge badge-warn";
        fusionBadge.textContent = aligned
          ? `PASS · Aligned (Diff ${diff.toFixed(1)}°)`
          : `DIFF (${diff.toFixed(1)}°) · Press [V] to Sync`;
      } else if (live.is_mock) {
        fusionBadge.className = "badge badge-warn";
        fusionBadge.textContent = "Synthetic Simulation Active";
      } else if (live.is_hardware_active) {
        fusionBadge.className = "badge badge-neutral";
        fusionBadge.textContent = "IMU Active · Position Leg in Camera";
      } else if (live.is_monitor_running) {
        fusionBadge.className = "badge badge-fail";
        fusionBadge.textContent = "IMU Offline · Connect ESP32 USB";
      } else {
        fusionBadge.className = "badge badge-neutral";
        fusionBadge.textContent = "Standby · Start Live Monitor";
      }
    }

    // Arc paths
    document.getElementById("arc-target-band").setAttribute(
      "d",
      describeArc(120, 125, 95, patient.target_min_rom_deg, patient.target_max_rom_deg)
    );
    document.getElementById("arc-active").setAttribute(
      "d",
      describeArc(120, 125, 95, 0, angle)
    );

    const prescribed = Number(live.prescribed_reps || patient.prescribed_reps || 10);
    const validReps = Number(live.valid_reps || 0);
    document.getElementById("live-rep-counter").textContent =
      validReps >= prescribed ? `${prescribed} / ${prescribed} (DONE)` : `${validReps} / ${prescribed}`;

    const loadPct = Math.max(0, Math.min(100, Number(live.foot_load_pct || 0)));
    const maxLimit = Math.max(5, Math.min(100, Number(patient.max_weight_bearing_percent || 40)));
    document.getElementById("live-load-value").textContent = `${loadPct.toFixed(1)}% BW`;
    document.getElementById("live-limit-caption").textContent = `Safe Limit: ${maxLimit.toFixed(0)}% BW`;

    const track = document.getElementById("live-load-track");
    track.style.setProperty("--load-pct", `${loadPct}%`);
    track.style.setProperty("--limit-pct", `${maxLimit}%`);
    const hue = loadPct > maxLimit ? 4 : loadPct > maxLimit * 0.8 ? 38 : 145;
    track.style.setProperty("--load-hue", String(hue));

    const cueEl = document.getElementById("live-coaching-cue");
    const cueText = live.coaching_cue || "Ready for exercise session.";
    cueEl.textContent = cueText;
    const isWarn = cueText.includes("CAUTION") || cueText.includes("OVERLOAD") || cueText.includes("OFFLINE");
    cueEl.className = isWarn ? "coaching-banner alert-cue" : "coaching-banner";
  }

  function updateSelectedSessionKpis(session, progression) {
    const headerPdfLink = document.getElementById("header-pdf-link");
    const dlLink = document.getElementById("sel-pdf-download-link");
    const prevLink = document.getElementById("sel-pdf-preview-link");
    const csvLink = document.getElementById("sel-csv-link");

    if (!session) {
      document.getElementById("sel-session-id").textContent = "--";
      document.getElementById("sel-session-meta").textContent = "No sessions recorded in database yet.";
      return;
    }

    const sid = session.session_id;
    document.getElementById("sel-session-id").textContent = String(sid);
    document.getElementById("sel-session-meta").textContent =
      `Started: ${session.start_time_str}  •  Ended: ${session.end_time_str}  •  Active Time: ${session.session_duration_sec.toFixed(0)}s`;

    const pdfUrl = `/api/session/${sid}/pdf`;
    headerPdfLink.setAttribute("href", pdfUrl);
    dlLink.setAttribute("href", pdfUrl);
    prevLink.setAttribute("href", `${pdfUrl}?inline=1`);
    csvLink.setAttribute("href", `/api/session/${sid}/csv`);

    document.getElementById("kpi-rom-mean").textContent = `${session.mean_rom.toFixed(1)}° Mean`;
    document.getElementById("kpi-rom-range").textContent =
      `Peak: ${session.max_rom.toFixed(1)}° | Min: ${session.min_rom.toFixed(1)}°`;

    document.getElementById("kpi-load-peak").textContent = `${session.peak_load.toFixed(1)}% Peak`;
    const loadState = session.overload_count === 0 ? "Safe within limit" : `${session.overload_count} Overload(s)`;
    document.getElementById("kpi-load-sub").textContent = `Mean: ${session.mean_load.toFixed(1)}% • ${loadState}`;

    document.getElementById("kpi-pace-mean").textContent = `${session.mean_duration.toFixed(1)}s / rep`;
    document.getElementById("kpi-quality-rate").textContent =
      `Pass Rate: ${session.quality_pass_rate.toFixed(0)}% (${session.fast_count} rushed)`;

    const sign = session.rom_change_deg >= 0 ? "+" : "";
    document.getElementById("kpi-fatigue-rom").textContent = `${sign}${session.rom_change_deg.toFixed(1)}° ROM`;
    document.getElementById("kpi-fatigue-desc").textContent = session.fatigue_status;
    document.getElementById("fatigue-caption").textContent = session.fatigue_status;

    document.getElementById("kpi-adherence").textContent =
      `${session.adherence_pct.toFixed(0)}% (${session.valid_reps}/${session.prescribed_reps})`;
    document.getElementById("kpi-streak").textContent =
      `Active Streak: ${progression.active_streak} session(s)`;

    document.getElementById("kpi-flags-total").textContent =
      session.invalid_reps === 0 ? "0 Flags (Clean)" : `${session.invalid_reps} Flagged`;
    document.getElementById("kpi-flags-breakdown").textContent =
      `Overload: ${session.overload_count} | Shallow: ${session.shallow_count}`;
  }

  function renderProgressionChart(chronological, patient, activeSid) {
    const svg = document.getElementById("progression-svg");
    svg.replaceChildren();

    const W = 620, H = 230;
    const padL = 44, padR = 20, padT = 18, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    svg.appendChild(createSvgEl("rect", {
      x: padL, y: padT, width: plotW, height: plotH,
      fill: "#0a1120", stroke: "#24324d", rx: 6,
    }));

    const items = chronological.slice(-12);
    if (!items.length) {
      svg.appendChild(createSvgEl("text", {
        x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#94a3b8", "font-size": 13,
      }, "No active sessions recorded yet."));
      return;
    }

    const maxRomVal = Math.max(
      100,
      patient.target_max_rom_deg + 20,
      ...items.map((s) => Math.min(150, Number(s.max_rom || 0)))
    );

    const yPos = (v) => padT + plotH - (Math.max(0, Math.min(maxRomVal, v)) / maxRomVal) * plotH;

    // Target min ROM line
    const tyTarget = yPos(patient.target_min_rom_deg);
    svg.appendChild(createSvgEl("line", {
      x1: padL, y1: tyTarget, x2: padL + plotW, y2: tyTarget,
      stroke: "#22c55e", "stroke-dasharray": "5,4", "stroke-width": 1.2,
    }));

    [0, Math.round(patient.target_min_rom_deg), Math.round(maxRomVal)].forEach((t) => {
      const y = yPos(t);
      svg.appendChild(createSvgEl("text", {
        x: padL - 8, y: y + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 10.5,
      }, `${t}°`));
    });

    const stepX = plotW / items.length;
    const meanPts = [];

    items.forEach((s, idx) => {
      const cx = padL + (idx + 0.5) * stepX;
      const adh = Math.max(0, Math.min(100, Number(s.adherence_pct || 0)));
      const bh = (adh / 100.0) * plotH;
      const bw = Math.min(26, stepX * 0.5);
      const isSelected = s.session_id === activeSid;

      const bar = createSvgEl("rect", {
        x: (cx - bw / 2).toFixed(1),
        y: (padT + plotH - bh).toFixed(1),
        width: bw.toFixed(1),
        height: Math.max(2, bh).toFixed(1),
        fill: isSelected ? "rgba(56, 189, 248, 0.28)" : "rgba(51, 65, 85, 0.55)",
        stroke: isSelected ? "#38bdf8" : "none",
        rx: 3,
        class: "chart-point-btn",
      });
      bar.addEventListener("click", () => selectSession(s.session_id));
      svg.appendChild(bar);

      const mRom = Math.min(maxRomVal, Number(s.mean_rom || 0));
      meanPts.push(`${cx.toFixed(1)},${yPos(mRom).toFixed(1)}`);

      svg.appendChild(createSvgEl("text", {
        x: cx.toFixed(1),
        y: H - 11,
        "text-anchor": "middle",
        fill: isSelected ? "#38bdf8" : "#94a3b8",
        "font-size": 10.5,
        "font-weight": isSelected ? "700" : "400",
      }, s.short_label));
    });

    if (meanPts.length >= 2) {
      svg.appendChild(createSvgEl("polyline", {
        points: meanPts.join(" "),
        fill: "none",
        stroke: "#38bdf8",
        "stroke-width": 2.4,
      }));
    }

    items.forEach((s, idx) => {
      const cx = padL + (idx + 0.5) * stepX;
      const pRom = Math.min(maxRomVal, Number(s.max_rom || 0));
      const mRom = Math.min(maxRomVal, Number(s.mean_rom || 0));

      // Peak marker
      svg.appendChild(createSvgEl("circle", {
        cx: cx.toFixed(1), cy: yPos(pRom).toFixed(1), r: 3.5,
        fill: "#22c55e",
      }));

      // Mean clickable marker
      const dot = createSvgEl("circle", {
        cx: cx.toFixed(1),
        cy: yPos(mRom).toFixed(1),
        r: s.session_id === activeSid ? 6 : 4.5,
        fill: "#38bdf8",
        stroke: "#080e1a",
        "stroke-width": 1.8,
        class: "chart-point-btn",
      });
      dot.addEventListener("click", () => selectSession(s.session_id));
      svg.appendChild(dot);
    });
  }

  function renderSessionRepCurve(session) {
    const svg = document.getElementById("rep-curve-svg");
    svg.replaceChildren();

    const W = 620, H = 230;
    const padL = 44, padR = 20, padT = 18, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    svg.appendChild(createSvgEl("rect", {
      x: padL, y: padT, width: plotW, height: plotH,
      fill: "#0a1120", stroke: "#24324d", rx: 6,
    }));

    if (!session || !session.repetitions || !session.repetitions.length) {
      svg.appendChild(createSvgEl("text", {
        x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#94a3b8", "font-size": 13,
      }, "No repetitions recorded in selected session."));
      return;
    }

    const reps = session.repetitions;
    const maxVal = Math.max(
      100,
      session.target_max_rom + 20,
      ...reps.map((r) => Math.min(145, Number(r.peak_angle_deg || 0)))
    );

    const yPos = (v) => padT + plotH - (Math.max(0, Math.min(maxVal, v)) / maxVal) * plotH;

    // Safe Target ROM Band
    const yTop = yPos(session.target_max_rom);
    const yBot = yPos(session.target_min_rom);
    svg.appendChild(createSvgEl("rect", {
      x: padL,
      y: yTop,
      width: plotW,
      height: Math.max(3, yBot - yTop),
      fill: "rgba(34, 197, 94, 0.18)",
    }));

    // Max Foot Load Limit Line
    const yLim = yPos(session.max_load_limit);
    svg.appendChild(createSvgEl("line", {
      x1: padL, y1: yLim, x2: padL + plotW, y2: yLim,
      stroke: "#ef4444", "stroke-dasharray": "5,4", "stroke-width": 1.3,
    }));

    [0, Math.round(session.max_load_limit), Math.round(session.target_min_rom), Math.round(maxVal)].forEach((t) => {
      svg.appendChild(createSvgEl("text", {
        x: padL - 8, y: yPos(t) + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 10.5,
      }, String(t)));
    });

    const stepX = plotW / reps.length;
    const pts = [];

    reps.forEach((r, idx) => {
      const cx = padL + (idx + 0.5) * stepX;
      const load = Number(r.max_load_percent || 0);
      const bh = (Math.min(maxVal, load) / maxVal) * plotH;
      const bw = Math.min(18, stepX * 0.45);
      const overloaded = load > session.max_load_limit;

      svg.appendChild(createSvgEl("rect", {
        x: (cx - bw / 2).toFixed(1),
        y: (padT + plotH - bh).toFixed(1),
        width: bw.toFixed(1),
        height: Math.max(1.5, bh).toFixed(1),
        fill: overloaded ? "rgba(239, 68, 68, 0.65)" : "rgba(56, 189, 248, 0.25)",
        rx: 2,
      }));

      const rom = Math.min(maxVal, Number(r.peak_angle_deg || 0));
      pts.push(`${cx.toFixed(1)},${yPos(rom).toFixed(1)}`);

      if (reps.length <= 16 || idx % 2 === 0 || idx === reps.length - 1) {
        svg.appendChild(createSvgEl("text", {
          x: cx.toFixed(1), y: H - 11, "text-anchor": "middle", fill: "#94a3b8", "font-size": 10,
        }, `#${r.rep_number}`));
      }
    });

    if (pts.length >= 2) {
      svg.appendChild(createSvgEl("polyline", {
        points: pts.join(" "),
        fill: "none",
        stroke: "#38bdf8",
        "stroke-width": 2.2,
      }));
    }

    reps.forEach((r, idx) => {
      const cx = padL + (idx + 0.5) * stepX;
      const rom = Math.min(maxVal, Number(r.peak_angle_deg || 0));
      svg.appendChild(createSvgEl("circle", {
        cx: cx.toFixed(1),
        cy: yPos(rom).toFixed(1),
        r: 4.2,
        fill: r.is_valid ? "#22c55e" : "#ef4444",
        stroke: "#080e1a",
        "stroke-width": 1.4,
      }));
    });
  }

  function renderSessionsTable(sessions, activeSid) {
    const tbody = document.getElementById("sessions-tbody");
    tbody.replaceChildren();

    if (!sessions.length) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = "--";
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = "No sessions match the current filter.";
      tr.append(th, td);
      tbody.appendChild(tr);
      return;
    }

    sessions.forEach((s) => {
      const tr = document.createElement("tr");
      tr.className = s.session_id === activeSid ? "selectable-row selected-row" : "selectable-row";
      tr.addEventListener("click", (ev) => {
        if (ev.target.closest("a")) return;
        selectSession(s.session_id);
      });

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = `#${s.session_id}`;

      const tdDate = document.createElement("td");
      tdDate.textContent = s.date_str;

      const tdReps = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = s.valid_reps > 0 ? "badge badge-pass" : "badge badge-warn";
      badge.textContent = `${s.valid_reps} / ${s.total_reps}`;
      tdReps.appendChild(badge);

      const tdRom = document.createElement("td");
      tdRom.textContent = `${Number(s.mean_rom || 0).toFixed(1)}° / ${Number(s.max_rom || 0).toFixed(1)}°`;

      const tdLoad = document.createElement("td");
      tdLoad.textContent = `${Number(s.max_load_percent || 0).toFixed(1)}%`;

      const tdPdf = document.createElement("td");
      const pdfLink = document.createElement("a");
      pdfLink.href = `/api/session/${s.session_id}/pdf`;
      pdfLink.className = "btn btn-secondary btn-xs";
      pdfLink.textContent = "PDF";
      pdfLink.setAttribute("aria-label", `Download PDF report for session ${s.session_id}`);
      tdPdf.appendChild(pdfLink);

      tr.append(th, tdDate, tdReps, tdRom, tdLoad, tdPdf);
      tbody.appendChild(tr);
    });
  }

  function renderRepsTable(session) {
    const tbody = document.getElementById("reps-tbody");
    const countBadge = document.getElementById("reps-count-badge");
    tbody.replaceChildren();

    if (!session || !session.repetitions || !session.repetitions.length) {
      countBadge.textContent = "0 reps";
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = "--";
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = "No repetitions recorded in this session.";
      tr.append(th, td);
      tbody.appendChild(tr);
      return;
    }

    countBadge.textContent = `${session.repetitions.length} reps`;
    session.repetitions.forEach((r) => {
      const tr = document.createElement("tr");

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = `#${r.rep_number}`;

      const tdStatus = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = r.is_valid ? "badge badge-pass" : "badge badge-fail";
      badge.textContent = r.is_valid ? "PASS" : "FLAGGED";
      tdStatus.appendChild(badge);

      const tdRom = document.createElement("td");
      tdRom.textContent = `${Number(r.peak_angle_deg).toFixed(1)}°`;

      const tdDur = document.createElement("td");
      tdDur.textContent = `${Number(r.duration_sec).toFixed(2)}s`;

      const tdLoad = document.createElement("td");
      tdLoad.textContent = `${Number(r.max_load_percent).toFixed(1)}%`;

      const tdFlags = document.createElement("td");
      tdFlags.textContent = r.error_flags === "OK" ? "Within safe limits" : r.error_flags;

      tr.append(th, tdStatus, tdRom, tdDur, tdLoad, tdFlags);
      tbody.appendChild(tr);
    });
  }

  function renderAlertsTable(alerts, unackCount) {
    const unackBadge = document.getElementById("unack-badge");
    unackBadge.textContent = `${unackCount} Unacknowledged`;
    unackBadge.className = unackCount > 0 ? "status-pill status-warn" : "status-pill status-ok";

    const tbody = document.getElementById("alerts-tbody");
    tbody.replaceChildren();

    if (!alerts.length) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = "--";
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = "All recorded repetitions complied with clinical limits.";
      tr.append(th, td);
      tbody.appendChild(tr);
      return;
    }

    alerts.forEach((a) => {
      const tr = document.createElement("tr");

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = `S#${a.session_id} · Rep #${a.rep_number}`;

      const tdTime = document.createElement("td");
      tdTime.textContent = a.time_str;

      const tdSev = document.createElement("td");
      const sevBadge = document.createElement("span");
      sevBadge.className = a.severity === "CRITICAL" ? "badge badge-fail" : "badge badge-warn";
      sevBadge.textContent = a.severity;
      tdSev.appendChild(sevBadge);

      const tdMetrics = document.createElement("td");
      tdMetrics.textContent = `ROM ${Number(a.peak_angle_deg).toFixed(1)}° | Load ${Number(a.max_load_percent).toFixed(1)}%`;

      const tdReason = document.createElement("td");
      tdReason.textContent = a.error_flags;

      const tdAction = document.createElement("td");
      if (a.is_acknowledged) {
        const ackSpan = document.createElement("span");
        ackSpan.className = "sub-inline";
        ackSpan.textContent = `Ack. by ${a.acknowledged_by}`;
        tdAction.appendChild(ackSpan);
      } else {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-secondary btn-xs";
        btn.textContent = "Acknowledge";
        btn.addEventListener("click", () => acknowledgeAlert(a.rep_id));
        tdAction.appendChild(btn);
      }

      tr.append(th, tdTime, tdSev, tdMetrics, tdReason, tdAction);
      tbody.appendChild(tr);
    });
  }

  async function acknowledgeAlert(repId) {
    try {
      const res = await fetch(`/api/alerts/${repId}/acknowledge`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviewer: "Physiotherapist" }),
      });
      if (res.ok) {
        await refreshDashboard();
      }
    } catch (err) {
      console.error("Failed to acknowledge alert:", err);
    }
  }

  function updateTunnelState(tunnel) {
    if (!tunnel) return;
    latestTunnelState = tunnel;

    const headerBtn = document.getElementById("copy-doctor-link-btn");
    const summaryEl = document.getElementById("tunnel-status-summary");
    const remoteInput = document.getElementById("remote-share-input");
    const lanInput = document.getElementById("lan-share-input");

    if (lanInput) {
      lanInput.value = tunnel.lan_share_url || window.location.origin;
    }

    if (tunnel.is_active && tunnel.share_url) {
      if (headerBtn) {
        headerBtn.className = "btn btn-secondary btn-tunnel-ready";
        headerBtn.textContent = "Copy Remote Doctor Link";
      }
      if (remoteInput) remoteInput.value = tunnel.share_url;
      if (summaryEl) {
        summaryEl.textContent =
          "Cloudflare HTTPS Tunnel is LIVE. Share the Worldwide Link below with the physiotherapist — it opens on any Wi-Fi or 4G/5G mobile network with API-key protection included.";
      }
    } else if (tunnel.is_starting) {
      if (headerBtn) {
        headerBtn.className = "btn btn-secondary";
        headerBtn.textContent = "Starting Tunnel...";
      }
      if (remoteInput) remoteInput.value = "Connecting to Cloudflare Edge...";
      if (summaryEl) {
        summaryEl.textContent = "Negotiating outbound HTTPS tunnel with Cloudflare (~4 seconds)...";
      }
    } else {
      if (headerBtn) {
        headerBtn.className = "btn btn-secondary";
        headerBtn.textContent = "Share Doctor Link";
      }
      if (remoteInput) {
        remoteInput.value = tunnel.error || "Tunnel disabled (run without --no-tunnel to enable)";
      }
      if (summaryEl) {
        summaryEl.textContent =
          "Running in local Wi-Fi mode. Start `python3 scripts/run_dashboard.py` with internet connected to generate a worldwide Cloudflare HTTPS link.";
      }
    }
  }

  async function copyTextToClipboard(text, feedbackMsg) {
    const fb = document.getElementById("copy-link-feedback");
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const tmp = document.createElement("textarea");
        tmp.value = text;
        document.body.appendChild(tmp);
        tmp.select();
        document.execCommand("copy");
        document.body.removeChild(tmp);
      }
      if (fb) fb.textContent = feedbackMsg;
      return true;
    } catch (err) {
      if (fb) fb.textContent = "Select the URL box above and press Ctrl+C to copy.";
      return false;
    }
  }

  async function selectSession(sessionId) {
    selectedSessionId = sessionId;
    userPinnedHistoricalSession = true;
    await refreshDashboard();
  }

  async function pollLiveTelemetry() {
    if (livePollInFlight) return;
    livePollInFlight = true;
    try {
      const res = await fetch("/api/live", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();

      updatePatientBanner(data.patient);
      updateLivePanel(data.live, data.patient);
      updateTunnelState(data.tunnel);

      // Auto-follow newly launched live session unless clinician explicitly clicked an older session
      if (data.live.is_monitor_running && data.live.session_id && !userPinnedHistoricalSession) {
        selectedSessionId = data.live.session_id;
      }

      const sig = `${data.live.session_id}:${data.live.total_reps}:${data.live.valid_reps}:${data.live.fsm_state === "IDLE"}`;
      overviewPollCounter += 1;

      // Refresh full charts & tables immediately when a rep finishes, or every 8 ticks (4s)
      if (sig !== lastLiveRepSignature || overviewPollCounter >= 8) {
        lastLiveRepSignature = sig;
        overviewPollCounter = 0;
        await refreshDashboard();
      }
    } catch (err) {
      console.error("Live telemetry sync error:", err);
    } finally {
      livePollInFlight = false;
    }
  }

  async function refreshDashboard() {
    const params = new URLSearchParams();
    if (includeEmptySessions) params.set("include_empty", "1");
    if (selectedSessionId !== null) params.set("session_id", String(selectedSessionId));

    try {
      const res = await fetch(`/api/overview?${params.toString()}`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();

      updatePatientBanner(data.patient);
      updateLivePanel(data.live, data.patient);
      updateTunnelState(data.tunnel);

      const activeSid = data.selected_session ? data.selected_session.session_id : null;
      if (selectedSessionId === null && activeSid !== null) {
        selectedSessionId = activeSid;
      }

      updateSelectedSessionKpis(data.selected_session, data.progression);
      renderProgressionChart(data.progression.chronological_sessions, data.patient, activeSid);
      renderSessionRepCurve(data.selected_session);
      renderSessionsTable(data.progression.sessions, activeSid);
      renderRepsTable(data.selected_session);
      renderAlertsTable(data.progression.alerts, data.progression.unacknowledged_alerts_count);
    } catch (err) {
      console.error("Dashboard sync error:", err);
    }
  }

  function setupInteractions() {
    const syncBtn = document.getElementById("toggle-sync-btn");
    syncBtn.addEventListener("click", () => {
      autoSyncEnabled = !autoSyncEnabled;
      syncBtn.setAttribute("aria-pressed", String(autoSyncEnabled));
      syncBtn.textContent = autoSyncEnabled ? "Auto-Sync: ON (500 ms)" : "Auto-Sync: PAUSED";
    });

    const instructionsDialog = document.getElementById("instructions-dialog");
    const openInstrHeaderBtn = document.getElementById("open-instructions-btn");
    const openInstrCardBtn = document.getElementById("open-instructions-card-btn");
    if (openInstrHeaderBtn && instructionsDialog) {
      openInstrHeaderBtn.addEventListener("click", () => instructionsDialog.showModal());
    }
    if (openInstrCardBtn && instructionsDialog) {
      openInstrCardBtn.addEventListener("click", () => instructionsDialog.showModal());
    }

    const remoteDialog = document.getElementById("remote-link-dialog");
    const copyHeaderBtn = document.getElementById("copy-doctor-link-btn");
    const modalCopyRemoteBtn = document.getElementById("modal-copy-remote-btn");
    const modalCopyLanBtn = document.getElementById("modal-copy-lan-btn");

    if (copyHeaderBtn && remoteDialog) {
      copyHeaderBtn.addEventListener("click", async () => {
        const fb = document.getElementById("copy-link-feedback");
        if (fb) fb.textContent = "";
        if (latestTunnelState && latestTunnelState.is_active && latestTunnelState.share_url) {
          await copyTextToClipboard(
            latestTunnelState.share_url,
            "Copied Worldwide HTTPS Doctor Link to clipboard!"
          );
        }
        remoteDialog.showModal();
      });
    }

    if (modalCopyRemoteBtn) {
      modalCopyRemoteBtn.addEventListener("click", async () => {
        if (latestTunnelState && latestTunnelState.share_url) {
          await copyTextToClipboard(
            latestTunnelState.share_url,
            "Copied Worldwide HTTPS Doctor Link to clipboard!"
          );
        }
      });
    }

    if (modalCopyLanBtn) {
      modalCopyLanBtn.addEventListener("click", async () => {
        const lanInput = document.getElementById("lan-share-input");
        if (lanInput && lanInput.value) {
          await copyTextToClipboard(lanInput.value, "Copied Same-Wi-Fi Link to clipboard!");
        }
      });
    }

    const emptyToggle = document.getElementById("show-empty-toggle");
    emptyToggle.addEventListener("change", () => {
      includeEmptySessions = emptyToggle.checked;
      refreshDashboard();
    });

    const dialog = document.getElementById("prescription-dialog");
    const openBtn = document.getElementById("open-prescription-btn");
    const cancelBtn = document.getElementById("cancel-prescription-btn");
    const form = document.getElementById("prescription-form");
    const feedback = document.getElementById("prescription-feedback");

    openBtn.addEventListener("click", () => {
      if (latestPatientCfg) {
        document.getElementById("inp-patient-name").value = latestPatientCfg.patient_name;
        document.getElementById("inp-min-rom").value = latestPatientCfg.target_min_rom_deg;
        document.getElementById("inp-max-rom").value = latestPatientCfg.target_max_rom_deg;
        document.getElementById("inp-max-load").value = latestPatientCfg.max_weight_bearing_percent;
        document.getElementById("inp-reps").value = latestPatientCfg.prescribed_reps;
        document.getElementById("inp-rest-deg").value = latestPatientCfg.rest_threshold_deg;
      }
      feedback.textContent = "";
      dialog.showModal();
    });

    cancelBtn.addEventListener("click", () => dialog.close());

    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const payload = {
        patient_name: document.getElementById("inp-patient-name").value,
        target_min_rom_deg: Number(document.getElementById("inp-min-rom").value),
        target_max_rom_deg: Number(document.getElementById("inp-max-rom").value),
        max_weight_bearing_percent: Number(document.getElementById("inp-max-load").value),
        prescribed_reps: Number(document.getElementById("inp-reps").value),
        rest_threshold_deg: Number(document.getElementById("inp-rest-deg").value),
      };

      const res = await fetch("/api/prescription", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (!res.ok) {
        feedback.textContent = out.error || "Unable to update prescription.";
        return;
      }
      dialog.close();
      await refreshDashboard();
    });

    window.setInterval(() => {
      if (autoSyncEnabled && !document.hidden) {
        pollLiveTelemetry();
      }
    }, 500);
  }

  document.addEventListener("DOMContentLoaded", () => {
    setupInteractions();
    refreshDashboard();
  });
})();
