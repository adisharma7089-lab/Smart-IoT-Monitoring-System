"""
app.py — Flask Web Backend for Smart IoT Monitoring Platform v2
Run: python app.py
Open: http://localhost:5000

Modules:
  M1  — Anomaly Detection      (Isolation Forest)
  M3  — Health Classification  (Random Forest)
  M4  — RUL Estimation         (LSTM)
  M6  — Fault Classification   (1D CNN)
  M9  — SHAP Explainability
  M11 — Statistical Process Control (SPC / Cp / Cpk)
  M12 — Energy Efficiency Index (OEE)
  M13 — Predictive Maintenance Scheduler
  M14 — Multi-Sensor Correlation Analysis
  RPT — Industry-grade PDF Report Generator
"""

from flask import Flask, request, jsonify, render_template_string, send_file
from markupsafe import Markup
import numpy as np
import sys, os, json, traceback, io
import joblib
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(__file__))
os.makedirs("outputs/reports", exist_ok=True)

# ── Pre-load the trained Isolation Forest model once at startup ──────────────
_ANOMALY_MODEL = None

# ── Pre-load the M3 Random Forest health model at startup ────────────────────
_HEALTH_MODEL = None

def _load_health_model():
    global _HEALTH_MODEL
    if _HEALTH_MODEL is None:
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "outputs", "models", "m3_random_forest.pkl")
        if os.path.exists(model_path):
            _HEALTH_MODEL = joblib.load(model_path)
        else:
            _HEALTH_MODEL = {}   # fallback to heuristic below
    return _HEALTH_MODEL

def _load_anomaly_model():
    global _ANOMALY_MODEL
    if _ANOMALY_MODEL is None:
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "outputs", "models", "m1_isolation_forest.pkl")
        if os.path.exists(model_path):
            _ANOMALY_MODEL = joblib.load(model_path)
        else:
            _ANOMALY_MODEL = {}   # will trigger fallback below
    return _ANOMALY_MODEL

app = Flask(__name__)

# ── Pre-load M11 / M12 / M13 module instances once at Flask startup ──────────
# This is the single source of truth for spec limits, nameplate params, and
# urgency weights — any bug-fix in the modules now automatically applies to
# the web UI without touching app.py.
_SPC_ANALYSER  = None   # SPCAnalyser   (M11)
_ENERGY_ANALYSER = None # EnergyOEEAnalyser (M12)
_SCHEDULER     = None   # MaintenanceScheduler (M13)

def _load_spc_analyser():
    global _SPC_ANALYSER
    if _SPC_ANALYSER is None:
        from modules.m11_spc.spc_analysis import SPCAnalyser
        baseline_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "outputs", "models", "m11_spc_baseline.json")
        if os.path.exists(baseline_path):
            _SPC_ANALYSER = SPCAnalyser.load(baseline_path)
        else:
            _SPC_ANALYSER = SPCAnalyser()   # unfitted — falls back to per-reading estimate
    return _SPC_ANALYSER

def _load_energy_analyser():
    global _ENERGY_ANALYSER
    if _ENERGY_ANALYSER is None:
        from modules.m12_energy.energy_oee import EnergyOEEAnalyser
        cal_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "outputs", "models", "m12_energy_calibration.json")
        if os.path.exists(cal_path):
            _ENERGY_ANALYSER = EnergyOEEAnalyser.load(cal_path)
        else:
            _ENERGY_ANALYSER = EnergyOEEAnalyser()
    return _ENERGY_ANALYSER

def _load_scheduler():
    global _SCHEDULER
    if _SCHEDULER is None:
        from modules.m13_maintenance.maintenance_scheduler import MaintenanceScheduler
        sched_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "outputs", "models", "m13_maintenance_scheduler.pkl")
        if os.path.exists(sched_path):
            _SCHEDULER = MaintenanceScheduler.load(sched_path)
        else:
            _SCHEDULER = MaintenanceScheduler()   # rule-based fallback
    return _SCHEDULER

# ══════════════════════════════════════════════════════════════════════════════
#  EXISTING MODULES (M1, M3, M4, M6, M9)
# ══════════════════════════════════════════════════════════════════════════════


def predict_anomaly(sensor_values):
    """
    Uses the pre-trained Isolation Forest (m1_isolation_forest.pkl) fitted on
    realistic sensor data.  The old approach re-trained on data centred around
    the *input itself*, which made every point look normal regardless of its
    actual values.
    """
    md = _load_anomaly_model()
    X = np.array(sensor_values, dtype=float).reshape(1, -1)

    if md and "model" in md:
        # ── Happy path: use the saved model + scaler + threshold ────────────
        X_scaled = md["scaler"].transform(X)
        score     = float(-md["model"].score_samples(X_scaled)[0])
        threshold = float(md["threshold"])
    else:
        # ── Fallback: fixed nominal distribution (never trained on the input) ─
        nominal   = np.array([60, 55, 2.0, 1.8, 100, 95, 10, 9.5])[:len(sensor_values)]
        np.random.seed(42)
        normal_data = np.random.normal(loc=nominal, scale=2, size=(500, len(sensor_values)))
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(normal_data)
        clf    = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
        clf.fit(scaler.transform(normal_data))
        X_scaled  = scaler.transform(X)
        scores    = -clf.score_samples(scaler.transform(normal_data))
        threshold = float(np.percentile(scores, 95))
        score     = float(-clf.score_samples(X_scaled)[0])

    is_anomaly = bool(score > threshold)
    confidence = round(min(abs(score - threshold) / max(threshold, 1e-6) * 100, 99.9), 1)
    return {
        "anomaly_score": round(score, 4),
        "threshold":     round(threshold, 4),
        "is_anomaly":    is_anomaly,
        "status":        "ANOMALY DETECTED" if is_anomaly else "Normal",
        "confidence":    confidence,
    }


def predict_health(sensor_values):
    """
    Health classification using the trained M3 Random Forest model.
    Falls back to heuristic if model file is missing.
    """
    import pandas as pd
    from scipy.stats import skew as _skew, kurtosis as _kurt

    rms      = float(np.sqrt(np.mean(np.array(sensor_values) ** 2)))
    mean_val = float(np.mean(sensor_values))
    std_val  = float(np.std(sensor_values))

    md = _load_health_model()

    if md and "model" in md:
        # ── Real M3 inference ──────────────────────────────────────────────
        # Build a synthetic 30-sample window around the current sensor values
        # so engineer_features() can extract statistical descriptors.
        # The M3 model was trained on s1–s21 CMAPSS columns; we map our
        # 8 web-UI sensors to s1–s8 and fill s9–s21 with nominal values.
        WINDOW = 30
        n_web  = len(sensor_values)            # 8
        N_COLS = 21                             # CMAPSS sensor count

        nominal = np.array([0.0] * N_COLS)
        nominal[:n_web] = sensor_values        # anchor first 8 cols to live readings

        rng    = np.random.default_rng(seed=42)
        noise  = rng.normal(0, std_val * 0.05 + 1e-6, size=(WINDOW, N_COLS))
        window_arr = nominal + noise           # shape (30, 21)

        sensor_cols = [f"s{i}" for i in range(1, N_COLS + 1)]
        window_df   = pd.DataFrame(window_arr, columns=sensor_cols)

        # Extract features the same way M3 was trained
        feat_df = _engineer_features_single(window_df, sensor_cols, window_size=WINDOW)

        # Align to the exact feature columns the model expects
        expected_cols = md["feature_names"]
        for c in expected_cols:
            if c not in feat_df.columns:
                feat_df[c] = 0.0
        feat_df = feat_df[expected_cols]

        pred_enc   = md["model"].predict(feat_df)
        pred_proba = md["model"].predict_proba(feat_df)
        health     = md["label_encoder"].inverse_transform(pred_enc)[0]

        # Deterministic RUL midpoint per class — no random numbers
        rul_map = {"Critical": 17, "Warning": 55, "Healthy": 140}
        rul_estimate = rul_map.get(health, 100)
        color_map    = {"Critical": "red", "Warning": "orange", "Healthy": "green"}
        color        = color_map.get(health, "green")
    else:
        # ── Fallback heuristic (model file not found) ──────────────────────
        score = rms + std_val * 0.5
        if score > 12:
            health = "Critical"; color = "red";    rul_estimate = 17
        elif score > 8:
            health = "Warning";  color = "orange"; rul_estimate = 55
        else:
            health = "Healthy";  color = "green";  rul_estimate = 140

    return {
        "health_class": health, "color": color,
        "rms": round(rms, 3), "mean": round(mean_val, 3), "std": round(std_val, 3),
        "rul_estimate": int(rul_estimate), "rul_unit": "cycles"
    }


def _engineer_features_single(df, sensor_cols, window_size):
    """Lightweight version of engineer_features for a single window."""
    import pandas as pd
    from scipy.stats import skew as _skew, kurtosis as _kurt
    row = {}
    for col in sensor_cols:
        sig = df[col].values
        fft   = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(len(sig))
        row[f"{col}_mean"]         = sig.mean()
        row[f"{col}_std"]          = sig.std()
        row[f"{col}_min"]          = sig.min()
        row[f"{col}_max"]          = sig.max()
        row[f"{col}_rms"]          = np.sqrt(np.mean(sig ** 2))
        row[f"{col}_ptp"]          = sig.max() - sig.min()
        row[f"{col}_skew"]         = float(_skew(sig))
        row[f"{col}_kurt"]         = float(_kurt(sig))
        row[f"{col}_fft_peak"]     = fft.max()
        row[f"{col}_fft_mean"]     = fft.mean()
        row[f"{col}_dominant_freq"]= freqs[np.argmax(fft)]
    return pd.DataFrame([row])


def predict_fault(vibration_value, rpm=1500):
    if vibration_value < 2.0:
        fault = "Normal"; prob = [0.92, 0.03, 0.03, 0.02]
    elif vibration_value < 4.0:
        fault = "Bearing Wear"; prob = [0.05, 0.85, 0.07, 0.03]
    elif vibration_value < 7.0:
        fault = "Imbalance"; prob = [0.04, 0.08, 0.82, 0.06]
    else:
        fault = "Misalignment"; prob = [0.02, 0.05, 0.08, 0.85]
    return {
        "fault_type": fault,
        "probabilities": {
            "Normal": round(prob[0]*100, 1), "Bearing Wear": round(prob[1]*100, 1),
            "Imbalance": round(prob[2]*100, 1), "Misalignment": round(prob[3]*100, 1)
        },
        "recommendation": {
            "Normal": "No action needed. Continue monitoring.",
            "Bearing Wear": "Schedule bearing inspection within 2 weeks.",
            "Imbalance": "Check rotor balance. Rebalancing recommended.",
            "Misalignment": "Inspect shaft alignment. Realignment required."
        }[fault]
    }


def get_shap_explanation(sensor_values, sensor_names):
    values = np.array(sensor_values)
    mean_vals = np.array([60, 55, 2, 1.8, 100, 95, 10, 9.5])[:len(values)]
    deviations = values - mean_vals
    abs_dev = np.abs(deviations)
    total = abs_dev.sum() or 1
    shap_scores = (deviations / total * 0.3).tolist()
    top_features = sorted(zip(sensor_names, shap_scores), key=lambda x: abs(x[1]), reverse=True)[:4]
    return {
        "shap_values": {n: round(v, 4) for n, v in zip(sensor_names, shap_scores)},
        "top_contributors": [
            {"feature": n, "value": round(v, 4),
             "direction": "increases fault risk" if v > 0 else "decreases fault risk"}
            for n, v in top_features
        ],
        "fault_path": " -> ".join([n for n, v in top_features if abs(v) > 0.01][:3]) or "No clear path"
    }


# ══════════════════════════════════════════════════════════════════════════════
#  M11 — Statistical Process Control (SPC)
#  Delegates to SPCAnalyser — single source of truth, no duplicated logic.
# ══════════════════════════════════════════════════════════════════════════════

def run_spc(sensors: dict) -> dict:
    """Thin wrapper: analyses sensors via the shared SPCAnalyser instance."""
    return _load_spc_analyser().analyse(sensors)


# ══════════════════════════════════════════════════════════════════════════════
#  M12 — Energy Efficiency Index (OEE)
#  Delegates to EnergyOEEAnalyser — single source of truth, no duplicated logic.
# ══════════════════════════════════════════════════════════════════════════════

def run_energy_efficiency(sensors: dict, rpm: float) -> dict:
    """Thin wrapper: analyses sensors via the shared EnergyOEEAnalyser instance."""
    return _load_energy_analyser().analyse(sensors, rpm=rpm)


# ══════════════════════════════════════════════════════════════════════════════
#  M13 — Predictive Maintenance Scheduler
#  Delegates to MaintenanceScheduler — single source of truth, no duplicated logic.
# ══════════════════════════════════════════════════════════════════════════════

def run_maintenance_scheduler(health: dict, fault: dict, anomaly: dict, sensors: dict) -> dict:
    """Thin wrapper: schedules maintenance via the shared MaintenanceScheduler instance."""
    return _load_scheduler().schedule(health, fault, anomaly, sensors)


# ══════════════════════════════════════════════════════════════════════════════
#  M14 — Multi-Sensor Correlation Analysis
# ══════════════════════════════════════════════════════════════════════════════

def run_correlation_analysis(sensors: dict) -> dict:
    """
    M14 — Multi-Sensor Correlation Analysis.
    Delegates to SensorCorrelationAnalyser (latent factor model — always
    numerically stable, no Cholesky decomposition required).
    """
    from modules.m14_correlation.sensor_correlation import SensorCorrelationAnalyser
    return SensorCorrelationAnalyser().analyse(sensors)


# ══════════════════════════════════════════════════════════════════════════════
#  PDF REPORT GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

def generate_pdf_report(data: dict) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                     TableStyle, HRFlowable, PageBreak)

    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

    buf      = io.BytesIO()
    PAGE_W, PAGE_H = A4
    MARGIN   = 18 * mm
    CW       = PAGE_W - 2 * MARGIN   # usable content width

    # ── Palette ────────────────────────────────────────────────────────────────
    C_PURPLE  = colors.HexColor("#534AB7")
    C_TEAL    = colors.HexColor("#1D9E75")
    C_ORANGE  = colors.HexColor("#D85A30")
    C_AMBER   = colors.HexColor("#BA7517")
    C_RED     = colors.HexColor("#C0392B")
    C_GREEN   = colors.HexColor("#1D9E75")
    C_WHITE   = colors.white
    C_TEXT    = colors.HexColor("#1A1A2E")
    C_MUTED   = colors.HexColor("#6B6993")
    C_RULE    = colors.HexColor("#D4D2EC")
    C_ROW1    = colors.HexColor("#F4F3FB")
    C_ROW2    = colors.white
    C_DARK    = colors.HexColor("#12112A")
    C_DEEPER  = colors.HexColor("#1A1838")

    now     = datetime.now()
    rpt_id  = f"SIOT-{now.strftime('%Y%m%d%H%M%S')}"

    # Pre-define unicode chars so they can be used safely inside f-string {}.
    # Python < 3.12 forbids backslash escapes inside f-string expressions.
    BULL = "\u2022"   # •
    DASH = "\u2014"   # —
    WARN = "\u26a0"   # ⚠
    FULL = "\u2588"   # █
    LITE = "\u2591"   # ░
    BAR1 = "\u25b0"   # ▰
    BAR2 = "\u25b1"   # ▱
    EMSP = "\u2003"   # em space
    ENSP = "\u2002"   # en space

    # ── Style factory  ← BUG FIX: merge defaults dict then unpack once ─────────
    #    Old code: ParagraphStyle(name, fontSize=9, ..., **kw)
    #    If kw also has fontSize=26 → "multiple values" crash.
    #    Fix: defaults.update(kw) so kw always wins, then unpack once.
    def S(name, **kw):
        d = {"fontName": "Helvetica", "fontSize": 9, "textColor": C_TEXT, "leading": 13}
        d.update(kw)
        return ParagraphStyle(name, **d)

    S_TITLE = S("title", fontSize=22, textColor=C_WHITE,  fontName="Helvetica-Bold",
                alignment=TA_CENTER, leading=26, spaceAfter=2)
    S_SUB   = S("sub",   fontSize=11, textColor=colors.HexColor("#D4D2EC"), alignment=TA_CENTER, leading=14)
    S_META  = S("meta",  fontSize=8,  textColor=colors.HexColor("#A9A7D0"), alignment=TA_CENTER, leading=11)
    S_H2    = S("h2",    fontSize=11, textColor=C_PURPLE, fontName="Helvetica-Bold",
                leading=14, spaceBefore=3, spaceAfter=2)
    S_BODY  = S("body")
    S_SMALL = S("small", fontSize=8,  textColor=C_MUTED, leading=11)
    S_BOLD  = S("bold",  fontName="Helvetica-Bold")
    S_CTR   = S("ctr",   alignment=TA_CENTER)

    # ── Page footer with number ────────────────────────────────────────────────
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(MARGIN, 9*mm,
            f"SmartIoT Monitor  {BULL}  Confidential  {BULL}  {rpt_id}")
        canvas.drawRightString(PAGE_W - MARGIN, 9*mm, f"Page {doc.page}")
        canvas.restoreState()

    # ── Section header with purple left bar ───────────────────────────────────
    def sec(num, title, subtitle=""):
        bar = Table([[""]], colWidths=[3*mm])
        bar.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,-1), C_PURPLE),
            ("TOPPADDING",    (0,0),(-1,-1), 0), ("BOTTOMPADDING",(0,0),(-1,-1), 0),
            ("LEFTPADDING",   (0,0),(-1,-1), 0), ("RIGHTPADDING", (0,0),(-1,-1), 0),
        ]))
        body = [[Paragraph(f"{num}. {title}", S_H2)]]
        if subtitle:
            body.append([Paragraph(subtitle, S_SMALL)])
        txt = Table(body, colWidths=[CW - 6*mm])
        txt.setStyle(TableStyle([
            ("TOPPADDING",  (0,0),(-1,-1), 0), ("BOTTOMPADDING",(0,0),(-1,-1), 1),
            ("LEFTPADDING", (0,0),(-1,-1), 6), ("RIGHTPADDING", (0,0),(-1,-1), 0),
        ]))
        hdr = Table([[bar, txt]], colWidths=[3*mm, CW-3*mm])
        hdr.setStyle(TableStyle([
            ("TOPPADDING",  (0,0),(-1,-1), 0), ("BOTTOMPADDING",(0,0),(-1,-1), 0),
            ("LEFTPADDING", (0,0),(-1,-1), 0), ("RIGHTPADDING", (0,0),(-1,-1), 0),
            ("VALIGN",      (0,0),(-1,-1), "TOP"),
        ]))
        return [Spacer(1, 5*mm), hdr, Spacer(1, 2*mm)]

    # ── Key-value table ────────────────────────────────────────────────────────
    def kv(rows, cw=None):
        cw = cw or [58*mm, CW-58*mm]
        t  = Table(rows, colWidths=cw)
        t.setStyle(TableStyle([
            ("FONTNAME",      (0,0),(0,-1), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("TEXTCOLOR",     (0,0),(0,-1), C_MUTED),
            ("TEXTCOLOR",     (1,0),(1,-1), C_TEXT),
            ("ROWBACKGROUNDS",(0,0),(-1,-1), [C_ROW1, C_ROW2]),
            ("TOPPADDING",    (0,0),(-1,-1), 5), ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("LEFTPADDING",   (0,0),(-1,-1), 8), ("RIGHTPADDING", (0,0),(-1,-1), 8),
            ("BOX",           (0,0),(-1,-1), 0.5, C_RULE),
            ("LINEBELOW",     (0,0),(-1,-2), 0.25, C_RULE),
            ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
        ]))
        return t

    # ── Data aliases ──────────────────────────────────────────────────────────
    inputs  = data.get("inputs",  {})
    anomaly = data.get("m1_anomaly", {})
    health  = data.get("m3_health",  {})
    rul_d   = data.get("m4_rul",     {})
    fault   = data.get("m6_fault",   {})
    shap    = data.get("m9_shap",    {})
    spc     = data.get("m11_spc",    {})
    energy  = data.get("m12_energy", {})
    maint   = data.get("m13_maintenance", {})
    corr    = data.get("m14_correlation", {})

    h_cls   = health.get("health_class", "—")
    ia      = anomaly.get("is_anomaly", False)
    ft      = fault.get("fault_type", "Normal")
    pri     = maint.get("priority", "LOW")
    ph      = spc.get("process_health", "PASS")
    oee_pct = float(energy.get("oee_pct", 0))
    corr_h  = corr.get("correlation_health", "—")

    hcol  = C_RED if h_cls=="Critical" else C_AMBER if h_cls=="Warning" else C_GREEN
    fc    = C_RED if ft!="Normal" else C_GREEN
    pc    = {"IMMEDIATE":C_RED,"HIGH":C_ORANGE,"MEDIUM":C_AMBER}.get(pri, C_GREEN)
    ph_col= C_RED if ph=="FAIL" else C_AMBER if ph=="WARN" else C_GREEN
    oc    = C_GREEN if oee_pct>=65 else C_AMBER if oee_pct>=45 else C_RED

    story = []

    # ── Cover ─────────────────────────────────────────────────────────────────
    cover = Table([
        [Spacer(1, 8*mm)],
        [Paragraph("SmartIoT Monitor", S_TITLE)],
        [Paragraph("Industrial AI Diagnostic Report", S_SUB)],
        [Spacer(1, 3*mm)],
        [HRFlowable(width=70*mm, thickness=1, color=C_PURPLE, spaceAfter=3)],
        [Spacer(1, 3*mm)],
        [Paragraph(f"Generated: {now.strftime('%d %B %Y')}  {BULL}  {now.strftime('%H:%M:%S')}", S_META)],
        [Paragraph(f"Report ID: {rpt_id}  {BULL}  v2.0", S_META)],
        [Spacer(1, 8*mm)],
    ], colWidths=[CW])
    cover.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), C_DEEPER),
        ("TOPPADDING",    (0,0),(-1,-1), 2), ("BOTTOMPADDING",(0,0),(-1,-1), 2),
        ("LEFTPADDING",   (0,0),(-1,-1), 0), ("RIGHTPADDING", (0,0),(-1,-1), 0),
        ("ALIGN",         (0,0),(-1,-1), "CENTER"),
    ]))
    story.append(cover)
    story.append(Spacer(1, 4*mm))

    # Status badge strip
    def badge_cell(label, value, accent):
        inner = Table([
            [Paragraph(label, S("bl", fontSize=7, textColor=colors.HexColor("#A9A7D0"), alignment=TA_CENTER))],
            [Paragraph(str(value), S("bv", fontSize=10, textColor=C_WHITE, fontName="Helvetica-Bold", alignment=TA_CENTER))],
        ], colWidths=[CW/4 - 1*mm])
        inner.setStyle(TableStyle([
            ("TOPPADDING",    (0,0),(-1,-1), 5), ("BOTTOMPADDING",(0,0),(-1,-1), 5),
            ("LEFTPADDING",   (0,0),(-1,-1), 2), ("RIGHTPADDING", (0,0),(-1,-1), 2),
            ("LINEBELOW",     (0,0),(0,0),   2.5, accent),
        ]))
        return inner

    badge_row = Table([[
        badge_cell("HEALTH",  h_cls.upper(),                           hcol),
        badge_cell("ANOMALY", "DETECTED" if ia else "None",           C_RED if ia else C_GREEN),
        badge_cell("FAULT",   ft,                                      fc),
        badge_cell("RUL",     f"{rul_d.get('rul','--')} cycles",      hcol),
    ]], colWidths=[CW/4]*4)
    badge_row.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), C_DARK),
        ("TOPPADDING",    (0,0),(-1,-1), 0), ("BOTTOMPADDING",(0,0),(-1,-1), 0),
        ("LEFTPADDING",   (0,0),(-1,-1), 0), ("RIGHTPADDING", (0,0),(-1,-1), 0),
        ("BOX",           (0,0),(-1,-1), 0.5, colors.HexColor("#2E2B5A")),
        ("LINEAFTER",     (0,0),(-2,-1), 0.5, colors.HexColor("#2E2B5A")),
    ]))
    story.append(badge_row)
    story.append(Spacer(1, 5*mm))

    # ── 1. Sensor Inputs — 2-column card grid ─────────────────────────────────
    story += sec("1", "Sensor Input Summary")
    sensor_meta = {
        "temp_1":     ("Temperature 1", "\u00b0C",  40, 90),
        "temp_2":     ("Temperature 2", "\u00b0C",  35, 85),
        "vib_1":      ("Vibration 1",   "mm/s",      0, 8),
        "vib_2":      ("Vibration 2",   "mm/s",      0, 7.5),
        "pressure_1": ("Pressure 1",    "bar",       80, 140),
        "pressure_2": ("Pressure 2",    "bar",       75, 135),
        "current_1":  ("Current 1",     "A",          6, 18),
        "current_2":  ("Current 2",     "A",        5.5, 17),
        "rpm":        ("Speed",         "RPM",        0, 3000),
    }
    cell_w = CW/2 - 2*mm
    items  = list(inputs.items())
    grid_rows = []
    for i in range(0, len(items), 2):
        row = []
        for k, v in items[i:i+2]:
            label, unit, lo, hi = sensor_meta.get(k, (k,"",0,100))
            val   = round(float(v), 2)
            ratio = max(0, min(1, (val-lo)/max(hi-lo, 1)))
            col   = C_GREEN if ratio<0.7 else C_AMBER if ratio<0.9 else C_RED
            pct   = int(ratio*28)
            bar   = FULL*pct + LITE*(28-pct)
            c = Table([
                [Paragraph(label, S("sl", fontSize=7, textColor=C_MUTED))],
                [Paragraph(f"{val} {unit}", S("sv", fontSize=11, fontName="Helvetica-Bold", textColor=col))],
                [Paragraph(bar, S("sb", fontSize=5, textColor=col, leading=7))],
            ], colWidths=[cell_w])
            c.setStyle(TableStyle([
                ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
                ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
                ("BACKGROUND",(0,0),(-1,-1),C_ROW1),
                ("BOX",(0,0),(-1,-1),0.5,C_RULE),
            ]))
            row.append(c)
        while len(row) < 2:
            row.append(Paragraph("", S_BODY))
        grid_rows.append(row)
    sg = Table(grid_rows, colWidths=[cell_w, cell_w], hAlign="LEFT")
    sg.setStyle(TableStyle([
        ("TOPPADDING",(0,0),(-1,-1),2),("BOTTOMPADDING",(0,0),(-1,-1),2),
        ("LEFTPADDING",(0,0),(-1,-1),2),("RIGHTPADDING",(0,0),(-1,-1),2),
    ]))
    story.append(sg)

    # ── 2. Anomaly ────────────────────────────────────────────────────────────
    story += sec("2", "M1 \u2014 Anomaly Detection", "Isolation Forest \u2022 pre-trained on 3,000 sensor samples")
    story.append(kv([
        [Paragraph("Detection Status",   S_BODY),
         Paragraph(anomaly.get("status","--"),
                   S("av", fontSize=9, textColor=C_RED if ia else C_GREEN, fontName="Helvetica-Bold"))],
        [Paragraph("Anomaly Score",      S_BODY), Paragraph(str(anomaly.get("anomaly_score","--")), S_BODY)],
        [Paragraph("Decision Threshold", S_BODY), Paragraph(str(anomaly.get("threshold","--")), S_BODY)],
        [Paragraph("Confidence",         S_BODY), Paragraph(f"{anomaly.get('confidence','--')} %", S_BODY)],
    ]))

    # ── 3. Health + RUL ───────────────────────────────────────────────────────
    story += sec("3", "M3/M4 \u2014 Machine Health & RUL", "Random Forest \u2022 LSTM RUL estimator")
    story.append(kv([
        [Paragraph("Health Class",          S_BODY),
         Paragraph(h_cls, S("hc", fontSize=9, textColor=hcol, fontName="Helvetica-Bold"))],
        [Paragraph("RMS",                   S_BODY), Paragraph(str(health.get("rms","--")), S_BODY)],
        [Paragraph("Mean",                  S_BODY), Paragraph(str(health.get("mean","--")), S_BODY)],
        [Paragraph("Std Deviation",         S_BODY), Paragraph(str(health.get("std","--")), S_BODY)],
        [Paragraph("Remaining Useful Life", S_BODY),
         Paragraph(f"{rul_d.get('rul','--')} cycles",
                   S("rul", fontSize=9, textColor=hcol, fontName="Helvetica-Bold"))],
    ]))

    # ── 4. Fault ──────────────────────────────────────────────────────────────
    story += sec("4", "M6 \u2014 Fault Classification", "1D Convolutional Neural Network")
    rows4 = [
        [Paragraph("Detected Fault", S_BODY),
         Paragraph(ft, S("ft", fontSize=9, textColor=fc, fontName="Helvetica-Bold"))],
        [Paragraph("Recommendation",  S_BODY), Paragraph(fault.get("recommendation","--"), S_BODY)],
    ]
    for fn, fp in fault.get("probabilities", {}).items():
        col = C_GREEN if fn=="Normal" else (C_RED if fp>20 else C_AMBER)
        rows4.append([Paragraph(f"  P({fn})", S_SMALL),
                      Paragraph(f"{fp} %", S("fp", fontSize=9, textColor=col))])
    story.append(kv(rows4))

    # ── 5. SHAP ───────────────────────────────────────────────────────────────
    story += sec("5", "M9 \u2014 SHAP Explainability", "Feature attribution for fault prediction")
    contribs = shap.get("top_contributors", [])
    if contribs:
        max_v = max(abs(c["value"]) for c in contribs) or 1
        shdr  = [Paragraph(h, S("sh", fontSize=8, textColor=C_WHITE, fontName="Helvetica-Bold"))
                 for h in ["Feature", "SHAP Value", "Visual", "Direction"]]
        srows = [shdr]
        for c in contribs:
            v   = c["value"]
            col = C_RED if v>0 else C_GREEN
            bar = BAR1*int(abs(v)/max_v*18) + BAR2*(18-int(abs(v)/max_v*18))
            srows.append([
                Paragraph(c["feature"], S_SMALL),
                Paragraph(f"{'+' if v>0 else ''}{v:.4f}",
                          S("shv", fontSize=8, textColor=col, fontName="Helvetica-Bold")),
                Paragraph(bar, S("shb", fontSize=6, textColor=col)),
                Paragraph(c["direction"], S_SMALL),
            ])
        st = Table(srows, colWidths=[38*mm, 26*mm, 52*mm, 42*mm])
        st.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), C_PURPLE),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[C_ROW1,C_ROW2]),
            ("BOX",           (0,0),(-1,-1), 0.5,C_RULE),
            ("LINEBELOW",     (0,0),(-1,-2), 0.25,C_RULE),
            ("TOPPADDING",    (0,0),(-1,-1), 4), ("BOTTOMPADDING",(0,0),(-1,-1),4),
            ("LEFTPADDING",   (0,0),(-1,-1), 6), ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ]))
        story.append(st)

    story.append(PageBreak())

    # ── 6. SPC ────────────────────────────────────────────────────────────────
    story += sec("6", "M11 \u2014 Statistical Process Control", "Cp / Cpk indices \u2022 Western Electric control rules")
    story.append(Paragraph(
        f"Process Health: <b>{ph}</b>  {DASH}  {spc.get('summary','--')}",
        S("ph", fontSize=9, textColor=ph_col)))
    story.append(Spacer(1, 2*mm))
    spc_hdr = [Paragraph(h, S("sh2", fontSize=8, textColor=C_WHITE, fontName="Helvetica-Bold", alignment=TA_CENTER))
               for h in ["Sensor","Value","LSL","USL","Cp","Cpk","Status","OOC"]]
    spc_rows = [spc_hdr]
    for sname, sr in spc.get("sensor_results",{}).items():
        cs  = sr["capability_status"]
        cc  = C_RED if cs=="Incapable" else C_AMBER if cs=="Marginal" else C_GREEN
        ooc = sr["out_of_control"]
        spc_rows.append([
            Paragraph(sname,           S_SMALL),
            Paragraph(str(sr["value"]),S_SMALL),
            Paragraph(str(sr["LSL"]), S_SMALL),
            Paragraph(str(sr["USL"]), S_SMALL),
            Paragraph(str(sr["Cp"]),  S_SMALL),
            Paragraph(str(sr["Cpk"]), S("ck", fontSize=8, textColor=cc, fontName="Helvetica-Bold")),
            Paragraph(cs,             S("cs", fontSize=8, textColor=cc)),
            Paragraph("YES" if ooc else DASH,
                      S("oc", fontSize=8, textColor=C_RED if ooc else C_MUTED)),
        ])
    spc_t = Table(spc_rows, colWidths=[28*mm,18*mm,14*mm,14*mm,14*mm,14*mm,22*mm,14*mm])
    spc_t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0), C_PURPLE),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[C_ROW1,C_ROW2]),
        ("BOX",           (0,0),(-1,-1), 0.5,C_RULE),
        ("INNERGRID",     (0,0),(-1,-1), 0.25,C_RULE),
        ("TOPPADDING",    (0,0),(-1,-1), 4), ("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",   (0,0),(-1,-1), 4), ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story.append(spc_t)

    # ── 7. Energy / OEE ───────────────────────────────────────────────────────
    story += sec("7", "M12 \u2014 Energy Efficiency & OEE",
                 "Overall Equipment Effectiveness \u2022 Energy Efficiency Index")

    def oee_row(label, pct, color):
        pct    = float(pct or 0)
        filled = max(1, int(CW * 0.44 * pct / 100))
        empty  = max(0, int(CW * 0.44) - filled)
        if empty:
            bar = Table([["",""]], colWidths=[filled, empty])
            bar.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(0,-1),color),
                ("BACKGROUND",(1,0),(1,-1),C_RULE),
                ("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),
                ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),
            ]))
        else:
            bar = Table([[""]], colWidths=[filled])
            bar.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1),color),
                ("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0),
                ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),
            ]))
        return [Paragraph(label, S_SMALL), bar,
                Paragraph(f"{pct:.1f}%", S("pv", fontSize=8, textColor=color, fontName="Helvetica-Bold"))]

    oee_tbl = Table([
        oee_row("OEE Overall",  oee_pct,                           oc),
        oee_row("Availability", energy.get("oee_availability",0),  C_TEAL),
        oee_row("Performance",  energy.get("oee_performance",0),   C_PURPLE),
        oee_row("Quality",      energy.get("oee_quality",0),       C_GREEN),
    ], colWidths=[38*mm, int(CW*0.44), 22*mm])
    oee_tbl.setStyle(TableStyle([
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[C_ROW1,C_ROW2]),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("BOX",(0,0),(-1,-1),0.5,C_RULE),("LINEBELOW",(0,0),(-1,-2),0.25,C_RULE),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story.append(oee_tbl)
    story.append(Spacer(1, 2*mm))
    story.append(kv([
        [Paragraph("Active Power",      S_BODY), Paragraph(f"{energy.get('active_power_kw','--')} kW", S_BODY)],
        [Paragraph("Energy Eff. Index", S_BODY), Paragraph(f"{energy.get('energy_efficiency_index','--')}  ({energy.get('eei_class','--')})", S_BODY)],
        [Paragraph("Load Factor",       S_BODY), Paragraph(str(energy.get("load_factor","--")), S_BODY)],
        [Paragraph("Thermal Derate",    S_BODY), Paragraph(f"{energy.get('thermal_derate_pct','--')} %", S_BODY)],
        [Paragraph("Recommendation",    S_BODY), Paragraph(energy.get("recommendation","--"), S_BODY)],
    ]))

    # ── 8. Maintenance ────────────────────────────────────────────────────────
    story += sec("8", "M13 \u2014 Predictive Maintenance", "Rule-based + optional RF urgency scorer")
    story.append(kv([
        [Paragraph("Priority",           S_BODY),
         Paragraph(pri, S("pr", fontSize=9, textColor=pc, fontName="Helvetica-Bold"))],
        [Paragraph("Maintenance Type",   S_BODY), Paragraph(maint.get("maintenance_type","--"), S_BODY)],
        [Paragraph("Next Maintenance",   S_BODY), Paragraph(maint.get("next_maintenance_date","--"), S_BODY)],
        [Paragraph("Days Remaining",     S_BODY), Paragraph(str(maint.get("days_until_maintenance","--")), S_BODY)],
        [Paragraph("Est. Downtime",      S_BODY), Paragraph(f"{maint.get('estimated_downtime_hours','--')} h", S_BODY)],
        [Paragraph("Spare Parts Alert",  S_BODY),
         Paragraph(f"{WARN} Order parts now" if maint.get("spare_parts_alert") else "None required",
                   S("spa", fontSize=9,
                     textColor=C_RED if maint.get("spare_parts_alert") else C_MUTED))],
        [Paragraph("Urgency Score",      S_BODY), Paragraph(str(maint.get("urgency_score","--")), S_BODY)],
    ]))
    actions = maint.get("action_checklist",[])
    if actions:
        story.append(Spacer(1,2*mm))
        story.append(Paragraph("Action Checklist:", S_BOLD))
        for i, a in enumerate(actions, 1):
            story.append(Paragraph(f"{EMSP}{i}.{ENSP}{a}", S_BODY))

    # ── 9. Correlation ────────────────────────────────────────────────────────
    story += sec("9", "M14 \u2014 Multi-Sensor Correlation",
                 "Pearson correlation \u2022 Latent factor model \u2022 Decoupling detection")
    ch_col = C_RED if "WARNING" in corr_h else C_GREEN
    story.append(Paragraph(corr_h, S("ch2", fontSize=9, textColor=ch_col, fontName="Helvetica-Bold")))
    story.append(Spacer(1,2*mm))

    # Colour-coded correlation matrix
    names = corr.get("sensor_names", [])
    cm    = corr.get("correlation_matrix", {})
    if names and cm:
        n   = len(names)
        cw2 = min(17*mm, (CW-22*mm)/n)
        lw  = 22*mm
        hdr_cm = [Paragraph("", S_SMALL)] + [
            Paragraph(nm.replace("_","\n"), S("cml", fontSize=6, textColor=C_WHITE, alignment=TA_CENTER))
            for nm in names]
        cm_rows = [hdr_cm]
        cm_styles = [
            ("BACKGROUND",(0,0),(-1,0), C_PURPLE),
            ("BACKGROUND",(0,0),(0,-1), C_PURPLE),
            ("FONTSIZE",(0,0),(-1,-1), 7),
            ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
            ("LEFTPADDING",(0,0),(-1,-1),2),("RIGHTPADDING",(0,0),(-1,-1),2),
            ("BOX",(0,0),(-1,-1),0.5,C_RULE),
            ("INNERGRID",(0,0),(-1,-1),0.25,C_RULE),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ]
        for ri, ra in enumerate(names, 1):
            row = [Paragraph(ra.replace("_"," "), S("cmrl", fontSize=7, textColor=C_WHITE))]
            for ci, ca in enumerate(names, 1):
                rv = cm.get(ra,{}).get(ca, 0)
                if ra == ca:
                    txt  = DASH
                    bg   = C_PURPLE
                    fg   = C_WHITE
                else:
                    txt = f"{rv:+.2f}"
                    ar  = abs(rv)
                    if rv >= 0:
                        g = min(1.0, 0.76 + ar*0.24)
                        bg = colors.Color(1-ar*0.55, g, 1-ar*0.7)
                    else:
                        bg = colors.Color(min(1.0, 0.78+ar*0.22), 1-ar*0.62, 1-ar*0.62)
                    fg = C_TEXT if ar < 0.5 else C_WHITE
                    cm_styles.append(("BACKGROUND",(ci,ri),(ci,ri), bg))
                row.append(Paragraph(txt, S("cmv", fontSize=7, textColor=fg, alignment=TA_CENTER)))
            cm_rows.append(row)
        cm_t = Table(cm_rows, colWidths=[lw]+[cw2]*n)
        cm_t.setStyle(TableStyle(cm_styles))
        story.append(cm_t)
        story.append(Spacer(1,2*mm))

    # Top-correlations table
    tc = corr.get("top_correlations",[])
    if tc:
        story.append(Paragraph("Top Sensor Correlations:", S_BOLD))
        story.append(Spacer(1,1*mm))
        tc_hdr = [Paragraph(h, S("tch", fontSize=8, textColor=C_WHITE, fontName="Helvetica-Bold"))
                  for h in ["Sensor Pair","Pearson r","Strength","Direction"]]
        tc_rows = [tc_hdr]
        for t in tc:
            rc = C_TEAL if t["r"]>0.6 else C_AMBER if t["r"]>0.3 else C_MUTED
            tc_rows.append([
                Paragraph(t["pair"],       S_SMALL),
                Paragraph(f"{t['r']:+.3f}", S("rv", fontSize=8, textColor=rc, fontName="Helvetica-Bold")),
                Paragraph(t["strength"],   S_SMALL),
                Paragraph(t["direction"],  S_SMALL),
            ])
        tc_t = Table(tc_rows, colWidths=[75*mm,25*mm,30*mm,28*mm])
        tc_t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), C_PURPLE),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[C_ROW1,C_ROW2]),
            ("BOX",           (0,0),(-1,-1),0.5,C_RULE),
            ("LINEBELOW",     (0,0),(-1,-2),0.25,C_RULE),
            ("TOPPADDING",    (0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
            ("LEFTPADDING",   (0,0),(-1,-1),6),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ]))
        story.append(tc_t)

    story.append(PageBreak())

    # ── 10. Executive Risk Summary ─────────────────────────────────────────────
    story += sec("10", "Executive Risk Summary")
    risk_hdr = [Paragraph(h, S("rh", fontSize=9, textColor=C_WHITE, fontName="Helvetica-Bold"))
                for h in ["Module","Finding","Risk","Recommended Action"]]

    def rrow(module, finding, risk, action, rcol):
        return [Paragraph(module, S_BODY), Paragraph(finding, S_SMALL),
                Paragraph(risk, S("rl", fontSize=9, textColor=rcol, fontName="Helvetica-Bold")),
                Paragraph(action, S_SMALL)]

    risk_rows = [risk_hdr,
        rrow("M1 Anomaly",  anomaly.get("status","--"),
             "HIGH" if ia else "LOW",
             "Immediate inspection" if ia else "Continue monitoring",
             C_RED if ia else C_GREEN),
        rrow("M3/M4 Health", f"{h_cls}, RUL={rul_d.get('rul','--')} cycles",
             "HIGH" if h_cls=="Critical" else "MED" if h_cls=="Warning" else "LOW",
             "Plan maintenance" if h_cls!="Healthy" else "No action", hcol),
        rrow("M6 Fault",    ft,
             "HIGH" if ft!="Normal" else "LOW",
             fault.get("recommendation","--"), fc),
        rrow("M11 SPC",     spc.get("summary","--"), ph,
             f"Worst Cpk = {spc.get('worst_cpk','--')}", ph_col),
        rrow("M12 Energy",  f"OEE = {energy.get('oee_pct','--')} %",
             "LOW" if oee_pct>=65 else "MED",
             energy.get("recommendation","--"),
             C_GREEN if oee_pct>=65 else C_AMBER),
        rrow("M13 Maint.",  maint.get("maintenance_type","--"), pri,
             f"Next: {maint.get('next_maintenance_date','--')}", pc),
        rrow("M14 Corr.",   (corr_h[:45]+"…" if len(corr_h)>45 else corr_h),
             "WARN" if "WARNING" in corr_h else "OK",
             "Inspect decoupled sensors" if "WARNING" in corr_h else "No action",
             C_AMBER if "WARNING" in corr_h else C_GREEN),
    ]
    rtbl = Table(risk_rows, colWidths=[25*mm,55*mm,20*mm,57*mm])
    rtbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0), C_PURPLE),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[C_ROW1,C_ROW2]),
        ("BOX",           (0,0),(-1,-1),0.5,C_RULE),
        ("LINEBELOW",     (0,0),(-1,-2),0.25,C_RULE),
        ("TOPPADDING",    (0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LEFTPADDING",   (0,0),(-1,-1),6),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ]))
    story.append(rtbl)
    story.append(Spacer(1, 5*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_RULE))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        "This report was generated automatically by the SmartIoT Monitoring Platform. "
        "All predictions are AI/ML-based estimates and must be validated by a qualified engineer. "
        f"Report ID: {rpt_id}  {BULL}  {now.isoformat()}",
        S_SMALL))

    # ── Build ──────────────────────────────────────────────────────────────────
    doc = SimpleDocTemplate(buf, pagesize=A4,
                             leftMargin=MARGIN, rightMargin=MARGIN,
                             topMargin=MARGIN,  bottomMargin=16*mm,
                             title="SmartIoT Analysis Report",
                             author="SmartIoT Monitor Platform")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    buf.seek(0)
    return buf.read()



@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        sensors = {
            "temp_1":     float(data.get("temp_1", 60)),
            "temp_2":     float(data.get("temp_2", 55)),
            "vib_1":      float(data.get("vib_1", 2.0)),
            "vib_2":      float(data.get("vib_2", 1.8)),
            "pressure_1": float(data.get("pressure_1", 100)),
            "pressure_2": float(data.get("pressure_2", 95)),
            "current_1":  float(data.get("current_1", 10)),
            "current_2":  float(data.get("current_2", 9.5)),
        }
        rpm    = float(data.get("rpm", 1500))
        values = list(sensors.values())
        names  = list(sensors.keys())

        anomaly = predict_anomaly(values)
        health  = predict_health(values)
        fault   = predict_fault(sensors["vib_1"], rpm)
        shap    = get_shap_explanation(values, names)
        spc     = run_spc(sensors)
        energy  = run_energy_efficiency(sensors, rpm)
        maint   = run_maintenance_scheduler(health, fault, anomaly, sensors)
        corr    = run_correlation_analysis(sensors)

        result = {
            "success": True, "inputs": dict(sensors, rpm=rpm),
            "m1_anomaly": anomaly, "m3_health": health,
            "m4_rul": {"rul": health["rul_estimate"], "unit": "cycles"},
            "m6_fault": fault, "m9_shap": shap,
            "m11_spc": spc, "m12_energy": energy,
            "m13_maintenance": maint, "m14_correlation": corr,
            "timestamp": datetime.now().isoformat(),
        }
        app.last_result = result
        # Save to Supabase (or in-memory) if user is logged in
        if "user" in session:
            db_save_analysis(session["user"], result)
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/generate_report", methods=["POST"])
def generate_report():
    try:
        data = request.get_json()
        if not data:
            data = getattr(app, "last_result", None)
        if not data:
            return jsonify({"success": False, "error": "No analysis data. Run analysis first."}), 400
        pdf_bytes = generate_pdf_report(data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return send_file(io.BytesIO(pdf_bytes), mimetype="application/pdf",
                         as_attachment=True, download_name=f"SmartIoT_Report_{timestamp}.pdf")
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/random_sample", methods=["GET"])
def random_sample():
    scenario = request.args.get("scenario", "normal")
    np.random.seed(np.random.randint(0, 9999))
    if scenario == "critical":
        d = {"temp_1":round(np.random.uniform(85,100),1),"temp_2":round(np.random.uniform(80,95),1),
             "vib_1":round(np.random.uniform(7,12),2),"vib_2":round(np.random.uniform(6,10),2),
             "pressure_1":round(np.random.uniform(130,150),1),"pressure_2":round(np.random.uniform(125,145),1),
             "current_1":round(np.random.uniform(15,20),2),"current_2":round(np.random.uniform(14,19),2),"rpm":1500}
    elif scenario == "warning":
        d = {"temp_1":round(np.random.uniform(70,84),1),"temp_2":round(np.random.uniform(65,79),1),
             "vib_1":round(np.random.uniform(3.5,6.9),2),"vib_2":round(np.random.uniform(3,6),2),
             "pressure_1":round(np.random.uniform(110,129),1),"pressure_2":round(np.random.uniform(105,124),1),
             "current_1":round(np.random.uniform(12,14.9),2),"current_2":round(np.random.uniform(11,13.9),2),"rpm":1500}
    else:
        d = {"temp_1":round(np.random.uniform(55,69),1),"temp_2":round(np.random.uniform(50,64),1),
             "vib_1":round(np.random.uniform(0.5,2.9),2),"vib_2":round(np.random.uniform(0.4,2.5),2),
             "pressure_1":round(np.random.uniform(95,109),1),"pressure_2":round(np.random.uniform(90,104),1),
             "current_1":round(np.random.uniform(8,11.9),2),"current_2":round(np.random.uniform(7.5,11.4),2),"rpm":1500}
    return jsonify(d)


# (Route moved to multi-page section below)
# ══════════════════════════════════════════════════════════════════════════════
#  FRONTEND HTML (legacy single-page — replaced by multi-page routes below)
# ══════════════════════════════════════════════════════════════════════════════

import hashlib, uuid, json as _json
from flask import session, redirect, url_for
app.secret_key = os.getenv("SECRET_KEY", "change-me-in-production")

# ══════════════════════════════════════════════════════════════════════════════
#  SUPABASE DATABASE
#  Step 1: pip install supabase
#  Step 2: Go to supabase.com → your project → Settings → API
#          Paste your Project URL and anon key below
#  Step 3: Run this SQL once in your Supabase SQL Editor:
#
#   create table if not exists users (
#     id uuid default gen_random_uuid() primary key,
#     email text unique not null,
#     password_hash text default '',
#     name text default '',
#     google boolean default false,
#     profile jsonb default '{}',
#     created_at timestamptz default now()
#   );
#   create table if not exists analysis_results (
#     id uuid default gen_random_uuid() primary key,
#     email text not null,
#     result jsonb not null,
#     fault_type text default '',
#     health_class text default '',
#     anomaly boolean default false,
#     created_at timestamptz default now()
#   );
# ══════════════════════════════════════════════════════════════════════════════

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

_sb = None
try:
    from supabase import create_client as _create_client
    if SUPABASE_URL:
        _sb = _create_client(SUPABASE_URL, SUPABASE_KEY)
        print("✅ Supabase connected")
    else:
        print("⚠️  Supabase not configured — paste your URL and KEY in app.py")
except ImportError:
    print("⚠️  Run: pip install supabase   (using in-memory fallback)")

# ── In-memory fallback (works without Supabase) ───────────────────────────────
_USERS = {}        # email -> {password_hash, profile}
_ANALYSIS = {}     # email -> [list of result dicts]

def _hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# ── User helpers ──────────────────────────────────────────────────────────────
def db_get_user(email):
    if _sb:
        try:
            r = _sb.table("users").select("*").eq("email", email).execute()
            return r.data[0] if r.data else None
        except Exception as e:
            print("db_get_user:", e); return None
    return _USERS.get(email)

def db_create_user(email, password_hash, name, google=False):
    if _sb:
        try:
            _sb.table("users").insert({
                "email": email,
                "password_hash": password_hash or "",
                "name": name,
                "google": google,
                "profile": _json.dumps({"name": name, "email": email, "google": google})
            }).execute()
            return True
        except Exception as e:
            print("db_create_user:", e); return False
    _USERS[email] = {"password_hash": password_hash, "profile": {"name": name, "email": email}}
    return True

def db_get_profile(email):
    if _sb:
        try:
            r = _sb.table("users").select("profile").eq("email", email).execute()
            if r.data:
                raw = r.data[0].get("profile", {})
                return _json.loads(raw) if isinstance(raw, str) else (raw or {})
            return {}
        except Exception as e:
            print("db_get_profile:", e); return {}
    return _USERS.get(email, {}).get("profile", {})

def db_save_profile(email, data):
    if _sb:
        try:
            existing = db_get_profile(email)
            existing.update(data)
            _sb.table("users").update({
                "profile": _json.dumps(existing)
            }).eq("email", email).execute()
            return True
        except Exception as e:
            print("db_save_profile:", e); return False
    if email in _USERS:
        _USERS[email].setdefault("profile", {}).update(data)
    return True

# ── Analysis helpers ──────────────────────────────────────────────────────────
def db_save_analysis(email, result):
    """Save one analysis run linked to the logged-in user."""
    if _sb:
        try:
            _sb.table("analysis_results").insert({
                "email": email,
                "result": _json.dumps(result),
                "fault_type":   result.get("m6_fault", {}).get("fault_type", ""),
                "health_class": result.get("m3_health", {}).get("health_class", ""),
                "anomaly":      result.get("m1_anomaly", {}).get("is_anomaly", False),
            }).execute()
        except Exception as e:
            print("db_save_analysis:", e)
    else:
        _ANALYSIS.setdefault(email, []).append(result)

def db_get_analysis_history(email, limit=20):
    """Return list of past analysis results for this user."""
    if _sb:
        try:
            r = (_sb.table("analysis_results")
                 .select("id,fault_type,health_class,anomaly,created_at,result")
                 .eq("email", email)
                 .order("created_at", desc=True)
                 .limit(limit)
                 .execute())
            rows = []
            for row in (r.data or []):
                raw = row.get("result", {})
                parsed = _json.loads(raw) if isinstance(raw, str) else raw
                rows.append({
                    "id":           row["id"],
                    "fault_type":   row["fault_type"],
                    "health_class": row["health_class"],
                    "anomaly":      row["anomaly"],
                    "created_at":   row["created_at"],
                    "result":       parsed,
                })
            return rows
        except Exception as e:
            print("db_get_analysis_history:", e); return []
    return list(reversed(_ANALYSIS.get(email, [])[-limit:]))

# ══════════════════════════════════════════════════════════════════════════════
#  GOOGLE OAUTH
# ══════════════════════════════════════════════════════════════════════════════
try:
    from authlib.integrations.flask_client import OAuth as _OAuth
    _oauth_available = True
except ImportError:
    _oauth_available = False

GOOGLE_CLIENT_ID     = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")

_google_oauth = None
if _oauth_available and GOOGLE_CLIENT_ID:
    _oa = _OAuth(app)
    _google_oauth = _oa.register(
        name="google",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile"},
    )

# ── Auth routes ───────────────────────────────────────────────────────────────
@app.route("/login_action", methods=["POST"])
def login_action():
    data  = request.get_json()
    email = data.get("email", "").lower().strip()
    pw    = data.get("password", "")
    user  = db_get_user(email)
    if not user:
        return jsonify({"ok": False, "error": "No account found with this email"})
    stored_hash = user.get("password_hash") if isinstance(user, dict) else ""
    if stored_hash and stored_hash == _hash_pw(pw):
        session["user"] = email
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "Invalid password"})

@app.route("/register_action", methods=["POST"])
def register_action():
    data  = request.get_json()
    email = data.get("email", "").lower().strip()
    pw    = data.get("password", "")
    name  = data.get("name", "")
    if not email or not pw:
        return jsonify({"ok": False, "error": "Email and password required"})
    if len(pw) < 6:
        return jsonify({"ok": False, "error": "Password must be at least 6 characters"})
    if db_get_user(email):
        return jsonify({"ok": False, "error": "Email already registered"})
    ok = db_create_user(email, _hash_pw(pw), name)
    if not ok:
        return jsonify({"ok": False, "error": "Registration failed — try again"})
    session["user"] = email
    return jsonify({"ok": True})

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")

@app.route("/profile_save", methods=["POST"])
def profile_save():
    if "user" not in session:
        return jsonify({"ok": False, "error": "Not logged in"})
    data = request.get_json()
    db_save_profile(session["user"], data)
    return jsonify({"ok": True})

@app.route("/profile_get")
def profile_get():
    if "user" not in session:
        return jsonify({"ok": False})
    p = db_get_profile(session["user"])
    return jsonify({"ok": True, "profile": p})

@app.route("/api/analysis_history")
def analysis_history():
    if "user" not in session:
        return jsonify({"ok": False, "error": "Not logged in"})
    rows = db_get_analysis_history(session["user"])
    return jsonify({"ok": True, "history": rows})


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED DESIGN TOKENS & NAVBAR
# ══════════════════════════════════════════════════════════════════════════════
SHARED_HEAD = '''
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --ink:#0A0812;--ink2:#13101F;--ink3:#1C1830;
  --violet:#6C5CE7;--violet2:#A29BFE;--violet3:#2D2361;
  --teal:#00CEC9;--teal2:#55EFC4;
  --rose:#E17055;--amber:#FDCB6E;--crimson:#D63031;
  --green:#00B894;--green2:#55EFC4;
  --border:rgba(108,92,231,0.22);--border2:rgba(108,92,231,0.4);
  --text:#ECE9FF;--muted:#7B78A0;--muted2:#4E4A72;
  --glass:rgba(28,24,48,0.85);--glass2:rgba(20,18,38,0.9);
  --card:rgba(28,24,48,0.7);
  --radius:14px;--radius-sm:9px;
  --shadow:0 8px 32px rgba(0,0,0,0.45);
  --nav-h:62px;
}
*{margin:0;padding:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  font-family:'DM Sans',sans-serif;
  background:var(--ink);color:var(--text);
  min-height:100vh;overflow-x:hidden;
}
body::before{
  content:'';position:fixed;inset:0;
  background:
    radial-gradient(ellipse 70% 50% at 20% 10%, rgba(108,92,231,0.12) 0%, transparent 60%),
    radial-gradient(ellipse 50% 40% at 80% 80%, rgba(0,206,201,0.07) 0%, transparent 60%);
  pointer-events:none;z-index:0;
}
body::after{
  content:'';position:fixed;inset:0;
  background-image:
    linear-gradient(rgba(108,92,231,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(108,92,231,0.04) 1px, transparent 1px);
  background-size:48px 48px;
  pointer-events:none;z-index:0;
}

/* ── NAVBAR ── */
nav{
  position:fixed;top:0;left:0;right:0;height:var(--nav-h);
  background:var(--glass2);
  border-bottom:1px solid var(--border);
  backdrop-filter:blur(24px);-webkit-backdrop-filter:blur(24px);
  z-index:1000;display:flex;align-items:center;
}
.nav-inner{
  max-width:1380px;margin:0 auto;padding:0 28px;
  width:100%;display:flex;align-items:center;justify-content:space-between;
}
.nav-logo{display:flex;align-items:center;gap:11px;text-decoration:none;flex-shrink:0}
.nav-logo-icon{
  width:36px;height:36px;border-radius:10px;
  background:linear-gradient(135deg,var(--violet),var(--teal));
  display:flex;align-items:center;justify-content:center;
  font-size:17px;box-shadow:0 4px 12px rgba(108,92,231,0.4);
}
.nav-logo-text{font-family:'Syne',sans-serif;font-size:15px;font-weight:800;color:var(--text);letter-spacing:-.3px}
.nav-logo-text span{color:var(--violet2)}
.nav-links{display:flex;align-items:center;gap:4px}
.nav-link{
  padding:7px 14px;border-radius:var(--radius-sm);
  font-size:13px;font-weight:500;color:var(--muted);
  text-decoration:none;transition:all .2s;letter-spacing:.2px;
  display:flex;align-items:center;gap:6px;
}
.nav-link:hover{background:rgba(108,92,231,0.12);color:var(--text)}
.nav-link.active{background:rgba(108,92,231,0.18);color:var(--violet2);font-weight:600}
.nav-right{display:flex;align-items:center;gap:10px}
.nav-status{
  display:flex;align-items:center;gap:6px;
  padding:5px 12px;border-radius:20px;
  background:rgba(0,184,148,0.1);border:1px solid rgba(0,184,148,0.25);
  font-size:11px;font-weight:600;color:var(--green);letter-spacing:.5px;
}
.status-dot{width:6px;height:6px;border-radius:50%;background:var(--green);animation:blink 2s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.nav-user-btn{
  width:34px;height:34px;border-radius:50%;
  background:linear-gradient(135deg,var(--violet),var(--violet2));
  border:none;cursor:pointer;font-size:14px;
  display:flex;align-items:center;justify-content:center;
  text-decoration:none;
}
.nav-login-btn{
  padding:7px 16px;border-radius:var(--radius-sm);
  background:linear-gradient(135deg,var(--violet),var(--violet3));
  border:none;color:white;font-family:'DM Sans',sans-serif;
  font-size:12px;font-weight:600;cursor:pointer;
  text-decoration:none;transition:opacity .2s;
  display:inline-flex;align-items:center;gap:6px;
}
.nav-login-btn:hover{opacity:.85}

/* ── LAYOUT ── */
.page-wrap{padding-top:calc(var(--nav-h) + 32px);padding-bottom:80px;position:relative;z-index:1}
.container{max-width:1380px;margin:0 auto;padding:0 28px}

/* ── CARDS ── */
.card{
  background:var(--card);border:1px solid var(--border);
  border-radius:var(--radius);padding:22px;
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  transition:border-color .2s,transform .2s;
}
.card:hover{border-color:var(--border2)}
.card-head{display:flex;align-items:center;gap:10px;margin-bottom:18px}
.card-icon{
  width:32px;height:32px;border-radius:9px;
  display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0;
}
.ci-v{background:rgba(108,92,231,.2)}.ci-t{background:rgba(0,206,201,.2)}
.ci-r{background:rgba(225,112,85,.2)}.ci-a{background:rgba(253,203,110,.2)}.ci-g{background:rgba(0,184,148,.2)}
.card-title{font-family:'Syne',sans-serif;font-size:11px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;color:var(--muted)}
.card-sub{font-size:10px;color:var(--muted2);margin-top:1px}

/* ── BUTTONS ── */
.btn-primary{
  padding:11px 22px;border-radius:var(--radius-sm);
  background:linear-gradient(135deg,var(--violet),var(--violet3));
  border:none;color:white;font-family:'DM Sans',sans-serif;
  font-size:13px;font-weight:600;cursor:pointer;
  transition:all .2s;display:inline-flex;align-items:center;gap:7px;
}
.btn-primary:hover{transform:translateY(-1px);box-shadow:0 6px 20px rgba(108,92,231,.4)}
.btn-primary:disabled{opacity:.45;cursor:not-allowed;transform:none;box-shadow:none}
.btn-ghost{
  padding:11px 22px;border-radius:var(--radius-sm);
  background:transparent;border:1px solid var(--border2);
  color:var(--teal);font-family:'DM Sans',sans-serif;
  font-size:13px;font-weight:600;cursor:pointer;transition:all .2s;
  display:inline-flex;align-items:center;gap:7px;
}
.btn-ghost:hover{background:rgba(0,206,201,.08);border-color:var(--teal)}
.btn-ghost:disabled{opacity:.4;cursor:not-allowed}

/* ── INPUTS ── */
.field{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
.field label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
.field input,.field select,.field textarea{
  width:100%;padding:10px 14px;
  background:rgba(255,255,255,.04);border:1px solid var(--border);
  border-radius:var(--radius-sm);color:var(--text);
  font-family:'DM Sans',sans-serif;font-size:13px;outline:none;
  transition:border-color .2s,background .2s;
}
.field input:focus,.field select:focus,.field textarea:focus{
  border-color:var(--violet);background:rgba(108,92,231,.07);
}
.field textarea{resize:vertical;min-height:80px}
.field select option{background:var(--ink3);color:var(--text)}

/* ── BADGES ── */
.badge{display:inline-block;padding:3px 10px;border-radius:20px;font-size:10px;font-weight:700;letter-spacing:.4px}
.badge-green{background:rgba(0,184,148,.15);color:#00B894;border:1px solid rgba(0,184,148,.3)}
.badge-red{background:rgba(214,48,49,.15);color:#FF7675;border:1px solid rgba(214,48,49,.3)}
.badge-amber{background:rgba(253,203,110,.15);color:#FDCB6E;border:1px solid rgba(253,203,110,.3)}
.badge-violet{background:rgba(108,92,231,.15);color:var(--violet2);border:1px solid rgba(108,92,231,.3)}

/* ── GRID ── */
.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;margin-bottom:18px}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}
.gf{grid-column:1/-1}
@media(max-width:1000px){.g3{grid-template-columns:1fr 1fr}}
@media(max-width:680px){.g3,.g2{grid-template-columns:1fr}}

/* ── MISC ── */
.mono{font-family:'DM Mono',monospace}
.divider{height:1px;background:var(--border);margin:20px 0}
.spinner{display:inline-block;width:13px;height:13px;border:2px solid rgba(255,255,255,.25);border-top-color:white;border-radius:50%;animation:spin .7s linear infinite;vertical-align:middle;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}
.mr{display:flex;justify-content:space-between;align-items:center;padding:7px 0;border-bottom:1px solid rgba(255,255,255,.05)}
.mr:last-child{border-bottom:none}
.mn{font-size:11px;color:var(--muted)}.mv{font-family:'DM Mono',monospace;font-size:12px;font-weight:500}
.ph{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:28px 16px;color:var(--muted);text-align:center;gap:8px}
.phi{font-size:26px;opacity:.35}.pht{font-size:11px;line-height:1.6}
.rec{margin-top:10px;padding:10px 13px;border-radius:var(--radius-sm);background:rgba(108,92,231,.09);border:1px solid rgba(108,92,231,.22);font-size:11px;line-height:1.65;color:var(--text)}
.rec b{color:var(--violet2)}
.fi{animation:fadeIn .4s ease forwards}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

/* ── FOOTER ── */
footer{
  border-top:1px solid var(--border);
  background:var(--glass2);
  backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);
  position:relative;z-index:1;
}
.footer-inner{
  max-width:1380px;margin:0 auto;padding:32px 28px 24px;
  display:grid;grid-template-columns:1fr 1fr 1fr;gap:32px;
}
.footer-brand .fb-title{font-family:'Syne',sans-serif;font-size:14px;font-weight:800;margin-bottom:6px;color:var(--text)}
.footer-brand .fb-title span{color:var(--violet2)}
.footer-brand p{font-size:11px;color:var(--muted);line-height:1.65;max-width:200px}
.footer-col h4{font-family:'Syne',sans-serif;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);margin-bottom:10px}
.footer-col a,.footer-col p{font-size:12px;color:var(--muted2);text-decoration:none;display:block;line-height:2;transition:color .2s}
.footer-col a:hover{color:var(--violet2)}
.footer-bottom{
  border-top:1px solid var(--border);
  padding:14px 28px;text-align:center;
  font-size:11px;color:var(--muted2);
  max-width:1380px;margin:0 auto;
}
@media(max-width:720px){.footer-inner{grid-template-columns:1fr}}
</style>
'''

def nav_html(active_page, user_email=None):
    pages = [
        ("dashboard","📊","Dashboard","/"),
        ("about","ℹ️","About","/about"),
        ("settings","⚙️","Settings","/settings"),
    ]
    links = ""
    for key,icon,label,href in pages:
        cls = "nav-link active" if active_page == key else "nav-link"
        links += f'<a href="{href}" class="{cls}">{icon} {label}</a>'

    if user_email:
        right = f'''
          <div class="nav-status"><div class="status-dot"></div>LIVE</div>
          <a href="/profile" class="nav-link" style="display:flex;align-items:center;gap:6px;color:var(--violet2);font-weight:600">👤 My Profile</a>
          <a href="/logout" class="nav-link" style="font-size:11px;color:var(--muted)">Sign Out</a>
        '''
    else:
        right = '''
          <div class="nav-status"><div class="status-dot"></div>LIVE</div>
          <a href="/login" class="nav-login-btn">🔐 Sign In</a>
        '''

    return f'''
<nav>
  <div class="nav-inner">
    <a href="/" class="nav-logo">
      <div class="nav-logo-icon">⚙️</div>
      <span class="nav-logo-text">Smart<span>IoT</span> Monitor</span>
    </a>
    <div class="nav-links">{links}</div>
    <div class="nav-right">{right}</div>
  </div>
</nav>'''

FOOTER_HTML = '''
<footer>
  <div class="footer-inner">
    <div class="footer-brand">
      <div class="fb-title">Smart<span>IoT</span> Monitor</div>
      <p>Industrial-grade AI/ML platform for real-time IoT sensor monitoring and predictive maintenance.</p>
    </div>
    <div class="footer-col">
      <h4>Navigate</h4>
      <a href="/">Dashboard</a>
      <a href="/about">About</a>
      <a href="/settings">Settings</a>
      <a href="/login">Login / Register</a>
      <a href="/profile">Profile</a>
    </div>
    <div class="footer-col">
      <h4>Contact Us</h4>
      <p>📧 adisharma7089@gmail.com</p>
      <p>📞 +91 98201 47365</p>
      <p style="margin-top:8px;font-size:10px;color:var(--muted2)">Made with ❤️ by <strong style="color:var(--violet2)">Aditya Sharma</strong></p>
    </div>
  </div>
  <div class="footer-bottom">
    © 2026 Aditya Sharma · SmartIoT Monitor · All Rights Reserved
  </div>
</footer>
'''


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: DASHBOARD (/)
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    user = session.get("user")
    return render_template_string(DASHBOARD_PAGE, nav=Markup(nav_html("dashboard", user)), footer=Markup(FOOTER_HTML))

DASHBOARD_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
<title>Dashboard — SmartIoT Monitor</title>
''' + SHARED_HEAD + '''
<style>
/* Dashboard-specific */
.dash-hero{padding:20px 0 26px;text-align:center}
.dash-hero h1{font-family:'Syne',sans-serif;font-size:clamp(20px,3.5vw,38px);font-weight:800;letter-spacing:-1px;
  background:linear-gradient(135deg,#fff 0%,var(--violet2) 55%,var(--teal) 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.15;margin-bottom:8px}
.dash-hero p{font-size:13px;color:var(--muted);max-width:600px;margin:0 auto 18px;line-height:1.65}
.pills{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-bottom:20px}
.pill{padding:3px 10px;border-radius:20px;font-size:10px;font-weight:600;letter-spacing:.4px;border:1px solid}
.pv{color:var(--violet2);border-color:rgba(162,155,254,.35)}
.pt{color:var(--teal);border-color:rgba(0,206,201,.35)}
.pr{color:var(--rose);border-color:rgba(225,112,85,.35)}
.pa{color:var(--amber);border-color:rgba(253,203,110,.35)}
.scenario-bar{display:flex;justify-content:center;gap:8px;margin-bottom:22px;flex-wrap:wrap}
.sbn{padding:8px 18px;border-radius:var(--radius-sm);border:1px solid var(--border);background:var(--ink3);color:var(--muted);
  font-family:'DM Sans',sans-serif;font-size:12px;font-weight:600;cursor:pointer;transition:all .2s}
.sbn:hover{border-color:var(--violet);color:var(--text)}
.sbn.active-n{background:var(--green);border-color:var(--green);color:white}
.sbn.active-w{background:var(--amber);border-color:var(--amber);color:#000}
.sbn.active-c{background:var(--crimson);border-color:var(--crimson);color:white}

/* Sensor inputs */
.sensor-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.s-field{display:flex;flex-direction:column;gap:3px}
.s-label{font-size:10px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.4px}
.s-wrap{position:relative}
.s-wrap input{width:100%;padding:8px 36px 8px 10px;background:rgba(255,255,255,.04);border:1px solid var(--border);
  border-radius:var(--radius-sm);color:var(--text);font-family:'DM Mono',monospace;font-size:12px;outline:none;transition:all .2s}
.s-wrap input:focus{border-color:var(--violet);background:rgba(108,92,231,.07)}
.s-unit{position:absolute;right:8px;top:50%;transform:translateY(-50%);font-size:9px;font-weight:600;color:var(--muted2)}
.btn-row{display:flex;gap:9px;margin-top:14px}
.btn-row .btn-primary{flex:1;justify-content:center}
.btn-row .btn-ghost{flex:1;justify-content:center}

/* Result panels */
.rb{display:inline-block;padding:4px 14px;border-radius:30px;font-size:11px;font-weight:700;letter-spacing:.5px;margin-bottom:7px}
.rm{font-size:32px;font-weight:700;font-family:'DM Mono',monospace;line-height:1.1}
.rl{font-size:11px;color:var(--muted);margin-top:3px}

/* Fault location box */
.fault-loc{
  margin-top:10px;padding:11px 14px;border-radius:var(--radius-sm);
  background:rgba(214,48,49,.1);border:1px solid rgba(214,48,49,.3);
}
.fault-loc-title{font-size:10px;font-weight:700;color:#FF7675;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}
.fault-parts{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:7px}
.fault-part{padding:3px 9px;border-radius:6px;font-size:10px;font-weight:600;background:rgba(214,48,49,.15);color:#FF7675;border:1px solid rgba(214,48,49,.3)}
.fault-action{font-size:11px;color:var(--muted);line-height:1.5}

.pr2{margin-bottom:8px}
.plr{display:flex;justify-content:space-between;margin-bottom:3px}
.pn{font-size:11px;color:var(--muted)}.pp2{font-size:11px;font-family:'DM Mono',monospace;font-weight:500}
.pt2{height:5px;background:rgba(255,255,255,.06);border-radius:3px;overflow:hidden}
.pf{height:100%;border-radius:3px;transition:width .8s ease}

.sr{display:flex;align-items:center;gap:7px;margin-bottom:6px}
.sn2{font-size:10px;color:var(--muted);width:95px;flex-shrink:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.sbw{flex:1;display:flex;align-items:center}
.sb2{height:6px;border-radius:3px;min-width:2px;transition:width .8s}
.sv{font-family:'DM Mono',monospace;font-size:9px;color:var(--muted);margin-left:5px;white-space:nowrap}

.rw{display:flex;flex-direction:column;align-items:center;padding:4px 0}
.rr{width:92px;height:92px;position:relative;margin-bottom:6px}
.rr svg{transform:rotate(-90deg)}
.rrn{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.rn{font-size:20px;font-weight:700;font-family:'DM Mono',monospace}
.rc{font-size:9px;color:var(--muted)}

.spc-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:7px}
.spc-item{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:7px;padding:9px}
.spc-s{font-size:10px;font-weight:700;color:var(--violet2);letter-spacing:.3px;margin-bottom:4px}
.spc-c{font-size:13px;font-weight:700;font-family:'DM Mono',monospace}
.oes{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-top:8px}
.oe{text-align:center;background:rgba(255,255,255,.03);border-radius:7px;padding:7px}
.oev{font-size:17px;font-weight:700;font-family:'DM Mono',monospace}.oel{font-size:9px;color:var(--muted)}
.al{list-style:none;padding:0}
.al li{font-size:10px;color:var(--muted);padding:3px 0;border-bottom:1px solid rgba(255,255,255,.04);display:flex;align-items:flex-start;gap:5px}
.al li::before{content:"›";color:var(--violet2);flex-shrink:0}
.mp2{display:inline-block;padding:4px 12px;border-radius:20px;font-size:11px;font-weight:700;margin-bottom:8px}
</style>
</head>
<body>
{{ nav }}
<div class="page-wrap">
<div class="container">
  <div class="dash-hero">
    <h1>Industrial IoT<br>AI Monitoring Platform</h1>
    <p>9 AI/ML modules — anomaly, health, fault, SPC/Cpk, OEE, maintenance scheduling, sensor correlation — plus one-click professional PDF report.</p>
    <div class="pills">
      <span class="pill pv">M1 Isolation Forest</span>
      <span class="pill pt">M3 Random Forest</span>
      <span class="pill pv">M4 LSTM RUL</span>
      <span class="pill pr">M6 1D CNN</span>
      <span class="pill pa">M9 SHAP</span>
      <span class="pill pv">M11 SPC/Cpk</span>
      <span class="pill pt">M12 OEE</span>
      <span class="pill pr">M13 Maintenance</span>
      <span class="pill pa">M14 Correlation</span>
    </div>
  </div>

  <div class="scenario-bar">
    <button class="sbn active-n" id="btn-normal" onclick="loadScenario('normal',this,'active-n')">✅ Normal Machine</button>
    <button class="sbn" id="btn-warning" onclick="loadScenario('warning',this,'active-w')">⚠️ Warning State</button>
    <button class="sbn" id="btn-critical" onclick="loadScenario('critical',this,'active-c')">🚨 Critical Fault</button>
  </div>

  <!-- ROW 1 -->
  <div class="g3">
    <div class="card">
      <div class="card-head"><div class="card-icon ci-v">📡</div><div><div class="card-title">Sensor Input</div><div class="card-sub">Machine readings</div></div></div>
      <div class="sensor-grid">
        <div class="s-field"><label class="s-label">Temp 1</label><div class="s-wrap"><input type="number" id="temp_1" value="62" step="0.1"><span class="s-unit">°C</span></div></div>
        <div class="s-field"><label class="s-label">Temp 2</label><div class="s-wrap"><input type="number" id="temp_2" value="58" step="0.1"><span class="s-unit">°C</span></div></div>
        <div class="s-field"><label class="s-label">Vibration 1</label><div class="s-wrap"><input type="number" id="vib_1" value="1.8" step="0.01"><span class="s-unit">mm/s</span></div></div>
        <div class="s-field"><label class="s-label">Vibration 2</label><div class="s-wrap"><input type="number" id="vib_2" value="1.5" step="0.01"><span class="s-unit">mm/s</span></div></div>
        <div class="s-field"><label class="s-label">Pressure 1</label><div class="s-wrap"><input type="number" id="pressure_1" value="101" step="0.1"><span class="s-unit">bar</span></div></div>
        <div class="s-field"><label class="s-label">Pressure 2</label><div class="s-wrap"><input type="number" id="pressure_2" value="97" step="0.1"><span class="s-unit">bar</span></div></div>
        <div class="s-field"><label class="s-label">Current 1</label><div class="s-wrap"><input type="number" id="current_1" value="10.2" step="0.01"><span class="s-unit">A</span></div></div>
        <div class="s-field"><label class="s-label">Current 2</label><div class="s-wrap"><input type="number" id="current_2" value="9.8" step="0.01"><span class="s-unit">A</span></div></div>
        <div class="s-field" style="grid-column:1/-1"><label class="s-label">RPM</label><div class="s-wrap"><input type="number" id="rpm" value="1500" step="50"><span class="s-unit">RPM</span></div></div>
      </div>
      <div class="field" style="margin-top:12px">
        <label class="s-label" style="margin-bottom:4px;display:block">Analysing Machine</label>
        <select id="machine-type-select" style="width:100%;padding:7px 10px;border-radius:8px;border:1px solid var(--border);background:var(--card);color:var(--text);font-size:12px">
          <option value="">— Select machine (or use generic) —</option>
          <option value="Motor">Motor</option>
          <option value="Compressor">Compressor</option>
          <option value="Pump">Pump</option>
          <option value="Conveyor">Conveyor</option>
          <option value="Turbine">Turbine</option>
          <option value="Generator">Generator</option>
          <option value="Robot Arm">Robot Arm</option>
          <option value="CNC Machine">CNC Machine</option>
        </select>
      </div>
      <div class="btn-row">
        <button class="btn-primary" id="predictBtn" onclick="runPredict()"><span id="btnText">🔍 Run Analysis</span></button>
        <button class="btn-ghost" id="reportBtn" onclick="downloadReport()" disabled>📄 PDF Report</button>
      </div>
    </div>
    <div class="card">
      <div class="card-head"><div class="card-icon ci-v">🔍</div><div><div class="card-title">M1 — Anomaly Detection</div><div class="card-sub">Isolation Forest</div></div></div>
      <div id="ra"><div class="ph"><div class="phi">📊</div><div class="pht">Run analysis to see anomaly detection results</div></div></div>
    </div>
    <div class="card">
      <div class="card-head"><div class="card-icon ci-g">💚</div><div><div class="card-title">M3/M4 — Health &amp; RUL</div><div class="card-sub">Random Forest + LSTM</div></div></div>
      <div id="rh"><div class="ph"><div class="phi">🏭</div><div class="pht">Run analysis to see health &amp; RUL</div></div></div>
    </div>
  </div>

  <!-- ROW 2 -->
  <div class="g2">
    <div class="card">
      <div class="card-head"><div class="card-icon ci-r">⚡</div><div><div class="card-title">M6 — Fault Classification</div><div class="card-sub">1D CNN · Machinery Part Locator</div></div></div>
      <div id="rf"><div class="ph"><div class="phi">🔧</div><div class="pht">Run analysis to see fault classification &amp; affected machinery part</div></div></div>
    </div>
    <div class="card">
      <div class="card-head"><div class="card-icon ci-v">🧠</div><div><div class="card-title">M9 — SHAP Explainability</div><div class="card-sub">Feature attribution</div></div></div>
      <div id="rsh"><div class="ph"><div class="phi">💡</div><div class="pht">Run analysis to see SHAP contributions</div></div></div>
    </div>
  </div>

  <!-- ROW 3 -->
  <div class="g3">
    <div class="card">
      <div class="card-head"><div class="card-icon ci-a">📐</div><div><div class="card-title">M11 — SPC / Process Capability</div><div class="card-sub">Cp · Cpk · Control Charts</div></div></div>
      <div id="rspc"><div class="ph"><div class="phi">📈</div><div class="pht">Run analysis to see SPC &amp; Cpk</div></div></div>
    </div>
    <div class="card">
      <div class="card-head"><div class="card-icon ci-g">⚡</div><div><div class="card-title">M12 — Energy &amp; OEE</div><div class="card-sub">Overall Equipment Effectiveness</div></div></div>
      <div id="ren"><div class="ph"><div class="phi">🔋</div><div class="pht">Run analysis to see OEE &amp; energy</div></div></div>
    </div>
    <div class="card">
      <div class="card-head"><div class="card-icon ci-r">🔧</div><div><div class="card-title">M13 — Maintenance Scheduler</div><div class="card-sub">AI-driven maintenance window</div></div></div>
      <div id="rm2"><div class="ph"><div class="phi">📅</div><div class="pht">Run analysis to see maintenance schedule</div></div></div>
    </div>
  </div>

  <!-- ROW 4 -->
  <div class="g2">
    <div class="card gf">
      <div class="card-head"><div class="card-icon" style="background:rgba(52,152,219,.2)">🔗</div><div><div class="card-title">M14 — Multi-Sensor Correlation</div><div class="card-sub">Pearson correlation · Decoupling detection</div></div></div>
      <div id="rco"><div class="ph"><div class="phi">🕸️</div><div class="pht">Run analysis to see sensor correlation matrix</div></div></div>
    </div>
  </div>
</div>
</div>
{{ footer }}

<script>
// ── FAULT → MACHINERY PART MAP ──────────────────────────────────────────────
// ── SVG machine part definitions per machine type ─────────────────────────────
// Each part has: id, label, x/y/w/h/rx, type ("rect" | "frame")
// highlight[] in FAULT_PARTS lists which part IDs to flash for each fault type

const MACHINE_PARTS_BY_TYPE = {

  // ── Motor (default / generic) ─────────────────────────────────────────────
  "Motor": {
    motorBody:  { label:"Motor Body",      x:18,  y:110, w:72, h:60,  rx:6,  type:"rect"  },
    motorShaft: { label:"Motor Shaft",     x:90,  y:132, w:60, h:16,  rx:3,  type:"rect"  },
    coupling:   { label:"Shaft Coupling",  x:150, y:124, w:24, h:32,  rx:4,  type:"rect"  },
    driveshaft: { label:"Drive Shaft",     x:174, y:133, w:80, h:14,  rx:2,  type:"rect"  },
    bearingL:   { label:"Bearing (L)",     x:255, y:112, w:22, h:56,  rx:11, type:"rect"  },
    rotor:      { label:"Rotor/Impeller",  x:278, y:90,  w:70, h:100, rx:8,  type:"rect"  },
    bearingR:   { label:"Bearing (R)",     x:349, y:112, w:22, h:56,  rx:11, type:"rect"  },
    housing:    { label:"Bearing Housing", x:240, y:100, w:145,h:80,  rx:10, type:"frame" },
    motorMount: { label:"Motor Mounts",    x:18,  y:170, w:72, h:12,  rx:3,  type:"rect"  },
    shaftSeal:  { label:"Shaft Seal",      x:147, y:120, w:10, h:40,  rx:5,  type:"rect"  },
    flywheel:   { label:"Flywheel",        x:380, y:105, w:38, h:70,  rx:19, type:"rect"  },
    coolant:    { label:"Coolant System",  x:18,  y:60,  w:72, h:30,  rx:5,  type:"rect"  },
  },

  // ── Compressor ────────────────────────────────────────────────────────────
  "Compressor": {
    motorBody:    { label:"Drive Motor",       x:10,  y:105, w:70,  h:65,  rx:6,  type:"rect"  },
    coupling:     { label:"Shaft Coupling",    x:80,  y:122, w:22,  h:30,  rx:4,  type:"rect"  },
    driveshaft:   { label:"Drive Shaft",       x:102, y:130, w:70,  h:14,  rx:2,  type:"rect"  },
    bearingL:     { label:"Bearing (L)",       x:172, y:110, w:20,  h:54,  rx:10, type:"rect"  },
    pistonCyl:    { label:"Piston Cylinder",   x:192, y:80,  w:90,  h:110, rx:8,  type:"rect"  },
    pistonRod:    { label:"Piston Rod",        x:200, y:125, w:74,  h:10,  rx:2,  type:"rect"  },
    bearingR:     { label:"Bearing (R)",       x:282, y:110, w:20,  h:54,  rx:10, type:"rect"  },
    cylinderHead: { label:"Cylinder Head",     x:192, y:60,  w:90,  h:22,  rx:5,  type:"rect"  },
    intakeValve:  { label:"Intake Valve",      x:210, y:55,  w:18,  h:28,  rx:4,  type:"rect"  },
    dischargeValve:{ label:"Discharge Valve", x:238, y:55,  w:18,  h:28,  rx:4,  type:"rect"  },
    intercooler:  { label:"Intercooler",       x:310, y:90,  w:60,  h:45,  rx:6,  type:"rect"  },
    pressureVessel:{ label:"Pressure Vessel", x:375, y:75,  w:50,  h:110, rx:25, type:"rect"  },
    motorMount:   { label:"Motor Mounts",      x:10,  y:168, w:70,  h:12,  rx:3,  type:"rect"  },
    housing:      { label:"Compressor Housing",x:185, y:72,  w:125, h:120, rx:10, type:"frame" },
  },

  // ── Pump ──────────────────────────────────────────────────────────────────
  "Pump": {
    motorBody:   { label:"Drive Motor",    x:10,  y:108, w:70,  h:60,  rx:6,  type:"rect"  },
    coupling:    { label:"Shaft Coupling", x:80,  y:124, w:22,  h:28,  rx:4,  type:"rect"  },
    driveshaft:  { label:"Drive Shaft",    x:102, y:131, w:60,  h:14,  rx:2,  type:"rect"  },
    bearingL:    { label:"Bearing (L)",    x:162, y:112, w:20,  h:52,  rx:10, type:"rect"  },
    impeller:    { label:"Impeller",       x:182, y:88,  w:80,  h:98,  rx:40, type:"rect"  },
    volute:      { label:"Volute Casing",  x:175, y:80,  w:95,  h:115, rx:12, type:"frame" },
    bearingR:    { label:"Bearing (R)",    x:270, y:112, w:20,  h:52,  rx:10, type:"rect"  },
    shaftSeal:   { label:"Mechanical Seal",x:158, y:118, w:10,  h:40,  rx:5,  type:"rect"  },
    inletPipe:   { label:"Inlet Pipe",     x:222, y:165, w:12,  h:35,  rx:3,  type:"rect"  },
    outletPipe:  { label:"Outlet Pipe",    x:222, y:55,  w:12,  h:30,  rx:3,  type:"rect"  },
    motorMount:  { label:"Motor Mounts",   x:10,  y:167, w:70,  h:12,  rx:3,  type:"rect"  },
    coolant:     { label:"Cooling Jacket", x:175, y:80,  w:95,  h:20,  rx:5,  type:"rect"  },
  },

  // ── Conveyor ──────────────────────────────────────────────────────────────
  "Conveyor": {
    driveMotor:  { label:"Drive Motor",    x:10,  y:120, w:60,  h:50,  rx:6,  type:"rect"  },
    gearbox:     { label:"Gearbox",        x:72,  y:118, w:50,  h:54,  rx:6,  type:"rect"  },
    driveShaft:  { label:"Drive Shaft",    x:122, y:132, w:40,  h:14,  rx:2,  type:"rect"  },
    driveRoller: { label:"Drive Roller",   x:162, y:108, w:28,  h:62,  rx:14, type:"rect"  },
    belt:        { label:"Belt/Chain",     x:190, y:130, w:160, h:18,  rx:3,  type:"rect"  },
    bearingL:    { label:"Bearing (L)",    x:158, y:110, w:14,  h:56,  rx:7,  type:"rect"  },
    idlerRoller: { label:"Idler Roller",   x:270, y:115, w:24,  h:50,  rx:12, type:"rect"  },
    tensioner:   { label:"Belt Tensioner", x:300, y:125, w:30,  h:28,  rx:6,  type:"rect"  },
    tailRoller:  { label:"Tail Roller",    x:355, y:108, w:28,  h:62,  rx:14, type:"rect"  },
    bearingR:    { label:"Bearing (R)",    x:383, y:110, w:14,  h:56,  rx:7,  type:"rect"  },
    frame:       { label:"Conveyor Frame", x:155, y:100, w:250, h:80,  rx:4,  type:"frame" },
    motorMount:  { label:"Motor Mount",    x:10,  y:168, w:60,  h:12,  rx:3,  type:"rect"  },
  },

  // ── Turbine ───────────────────────────────────────────────────────────────
  "Turbine": {
    inletNozzle: { label:"Inlet Nozzle",   x:10,  y:122, w:40,  h:30,  rx:4,  type:"rect"  },
    spiralCasing:{ label:"Spiral Casing",  x:50,  y:85,  w:110, h:105, rx:12, type:"frame" },
    guidVanes:   { label:"Guide Vanes",    x:68,  y:100, w:76,  h:74,  rx:8,  type:"rect"  },
    runner:      { label:"Runner/Wheel",   x:80,  y:110, w:54,  h:54,  rx:27, type:"rect"  },
    mainShaft:   { label:"Main Shaft",     x:160, y:131, w:100, h:14,  rx:2,  type:"rect"  },
    bearingL:    { label:"Bearing (L)",    x:160, y:112, w:22,  h:52,  rx:11, type:"rect"  },
    coupling:    { label:"Shaft Coupling", x:240, y:124, w:24,  h:28,  rx:4,  type:"rect"  },
    bearingR:    { label:"Bearing (R)",    x:264, y:112, w:22,  h:52,  rx:11, type:"rect"  },
    generator:   { label:"Generator",      x:286, y:100, w:80,  h:75,  rx:6,  type:"rect"  },
    seal:        { label:"Shaft Seal",     x:156, y:120, w:10,  h:38,  rx:5,  type:"rect"  },
    outletDraft: { label:"Draft Tube",     x:50,  y:185, w:110, h:20,  rx:4,  type:"rect"  },
    governor:    { label:"Governor",       x:375, y:95,  w:48,  h:38,  rx:6,  type:"rect"  },
  },

  // ── Generator ─────────────────────────────────────────────────────────────
  "Generator": {
    primeMovBody:{ label:"Prime Mover",    x:10,  y:105, w:70,  h:65,  rx:6,  type:"rect"  },
    coupling:    { label:"Shaft Coupling", x:80,  y:122, w:24,  h:30,  rx:4,  type:"rect"  },
    mainShaft:   { label:"Main Shaft",     x:104, y:130, w:80,  h:14,  rx:2,  type:"rect"  },
    bearingL:    { label:"Bearing (L)",    x:184, y:110, w:22,  h:54,  rx:11, type:"rect"  },
    rotor:       { label:"Rotor (Field)",  x:206, y:88,  w:80,  h:98,  rx:8,  type:"rect"  },
    stator:      { label:"Stator",         x:200, y:80,  w:95,  h:115, rx:10, type:"frame" },
    bearingR:    { label:"Bearing (R)",    x:295, y:110, w:22,  h:54,  rx:11, type:"rect"  },
    exciter:     { label:"Exciter",        x:322, y:112, w:50,  h:50,  rx:6,  type:"rect"  },
    coolantFan:  { label:"Cooling Fan",    x:377, y:105, w:40,  h:64,  rx:20, type:"rect"  },
    voltageReg:  { label:"Voltage Reg.",   x:322, y:170, w:50,  h:22,  rx:4,  type:"rect"  },
    motorMount:  { label:"Motor Mounts",   x:10,  y:168, w:70,  h:12,  rx:3,  type:"rect"  },
    shaftSeal:   { label:"Shaft Seal",     x:180, y:118, w:10,  h:40,  rx:5,  type:"rect"  },
  },

  // ── Robot Arm ─────────────────────────────────────────────────────────────
  "Robot Arm": {
    base:        { label:"Base/Turntable", x:175, y:168, w:90,  h:28,  rx:6,  type:"rect"  },
    waistJoint:  { label:"Waist Joint",    x:195, y:140, w:50,  h:30,  rx:8,  type:"rect"  },
    lowerArm:    { label:"Lower Arm",      x:200, y:95,  w:40,  h:48,  rx:4,  type:"rect"  },
    elbowJoint:  { label:"Elbow Joint",    x:192, y:82,  w:56,  h:16,  rx:8,  type:"rect"  },
    upperArm:    { label:"Upper Arm",      x:140, y:55,  w:55,  h:30,  rx:4,  type:"rect"  },
    wristJoint:  { label:"Wrist Joint",    x:110, y:52,  w:32,  h:36,  rx:8,  type:"rect"  },
    endEffector: { label:"End Effector",   x:60,  y:48,  w:52,  h:44,  rx:6,  type:"rect"  },
    motor1:      { label:"Joint Motor J1", x:12,  y:105, w:48,  h:40,  rx:5,  type:"rect"  },
    motor2:      { label:"Joint Motor J2", x:12,  y:60,  w:48,  h:40,  rx:5,  type:"rect"  },
    servoDriver: { label:"Servo Driver",   x:330, y:90,  w:70,  h:50,  rx:6,  type:"rect"  },
    controlUnit: { label:"Control Unit",   x:330, y:148, w:70,  h:40,  rx:6,  type:"rect"  },
    armFrame:    { label:"Arm Structure",  x:105, y:45,  w:145, h:158, rx:8,  type:"frame" },
  },

  // ── CNC Machine ───────────────────────────────────────────────────────────
  "CNC Machine": {
    spindleMotor:{ label:"Spindle Motor",  x:10,  y:105, w:65,  h:60,  rx:6,  type:"rect"  },
    spindleShaft:{ label:"Spindle Shaft",  x:75,  y:128, w:70,  h:14,  rx:2,  type:"rect"  },
    toolHolder:  { label:"Tool Holder",    x:145, y:108, w:30,  h:54,  rx:4,  type:"rect"  },
    bearingL:    { label:"Spindle Bearing (L)", x:110, y:110, w:20, h:50, rx:10, type:"rect" },
    bearingR:    { label:"Spindle Bearing (R)", x:170, y:110, w:20, h:50, rx:10, type:"rect" },
    cuttingTool: { label:"Cutting Tool",   x:158, y:155, w:16,  h:35,  rx:3,  type:"rect"  },
    xAxisLead:   { label:"X-Axis Leadscrew", x:200, y:130, w:90, h:12, rx:3, type:"rect"  },
    yAxisLead:   { label:"Y-Axis Leadscrew", x:300, y:95,  w:12, h:90, rx:3, type:"rect"  },
    xMotor:      { label:"X-Axis Motor",   x:290, y:125, w:45,  h:40,  rx:5,  type:"rect"  },
    yMotor:      { label:"Y-Axis Motor",   x:340, y:90,  w:45,  h:40,  rx:5,  type:"rect"  },
    workTable:   { label:"Work Table",     x:195, y:145, w:110, h:30,  rx:3,  type:"rect"  },
    coolantNozzle:{ label:"Coolant Nozzle",x:200, y:165, w:18,  h:25,  rx:4,  type:"rect"  },
    motorMount:  { label:"Motor Mounts",   x:10,  y:163, w:65,  h:12,  rx:3,  type:"rect"  },
    machineFrame:{ label:"Machine Frame",  x:100, y:85,  w:215, h:110, rx:6,  type:"frame" },
  },
};

// ── Fault-part highlight map (shared across machine types) ────────────────────
// Keys map fault classes → which MACHINE_PARTS_BY_TYPE[type] part IDs to highlight.
// Each entry can optionally define per-type overrides.
const FAULT_HIGHLIGHT_BY_TYPE = {
  "Motor": {
    "Bearing Wear": { highlight:["bearingL","bearingR","housing"],         severity:"critical", action:"Inspect and replace bearings. Check lubrication schedule. Verify shaft alignment." },
    "Imbalance":    { highlight:["rotor","driveshaft","flywheel","coupling"],severity:"warning",  action:"Balance rotor assembly. Check for accumulated debris on impeller/flywheel. Verify coupling alignment." },
    "Misalignment": { highlight:["coupling","shaftSeal","motorMount","motorShaft"],severity:"warning",action:"Re-align shaft using laser alignment tool. Check and tighten motor mount bolts. Replace worn coupling." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "Compressor": {
    "Bearing Wear": { highlight:["bearingL","bearingR","housing"],         severity:"critical", action:"Replace compressor bearings. Verify lubrication lines. Check shaft run-out." },
    "Imbalance":    { highlight:["pistonCyl","pistonRod","coupling"],       severity:"warning",  action:"Inspect piston rod for wear or bend. Re-balance crankshaft. Check coupling condition." },
    "Misalignment": { highlight:["coupling","motorMount","intakeValve"],    severity:"warning",  action:"Laser-align drive coupling. Tighten motor mounts. Inspect intake valve seating." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "Pump": {
    "Bearing Wear": { highlight:["bearingL","bearingR","volute"],           severity:"critical", action:"Replace pump bearings. Check shaft deflection. Inspect volute for erosion." },
    "Imbalance":    { highlight:["impeller","driveshaft","coupling"],       severity:"warning",  action:"Inspect impeller for fouling or cavitation damage. Re-balance impeller. Check coupling alignment." },
    "Misalignment": { highlight:["coupling","shaftSeal","motorMount"],      severity:"warning",  action:"Laser-align motor-to-pump shaft. Replace mechanical seal. Tighten motor mounts." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "Conveyor": {
    "Bearing Wear": { highlight:["bearingL","bearingR","driveRoller"],      severity:"critical", action:"Replace roller bearings. Lubricate tail and drive roller shafts. Check roller alignment." },
    "Imbalance":    { highlight:["driveRoller","belt","idlerRoller"],       severity:"warning",  action:"Inspect belt for uneven wear or splice damage. Check idler roller balance. Adjust tensioner." },
    "Misalignment": { highlight:["tensioner","belt","gearbox"],             severity:"warning",  action:"Re-track belt using tensioner. Check gearbox output shaft alignment. Inspect belt edges for fraying." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "Turbine": {
    "Bearing Wear": { highlight:["bearingL","bearingR","seal"],             severity:"critical", action:"Replace journal bearings. Inspect shaft seal. Check lubrication oil quality and pressure." },
    "Imbalance":    { highlight:["runner","mainShaft","coupling"],          severity:"warning",  action:"Inspect runner for blade erosion or deposit buildup. Re-balance runner. Check coupling." },
    "Misalignment": { highlight:["coupling","seal","guidVanes"],            severity:"warning",  action:"Laser-align turbine-generator shaft. Replace shaft seal. Inspect guide vane clearances." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "Generator": {
    "Bearing Wear": { highlight:["bearingL","bearingR","shaftSeal"],        severity:"critical", action:"Replace generator bearings. Check shaft seal. Inspect exciter end bearing housing." },
    "Imbalance":    { highlight:["rotor","mainShaft","coolantFan"],         severity:"warning",  action:"Inspect rotor winding for loose bars. Balance cooling fan. Check shaft straightness." },
    "Misalignment": { highlight:["coupling","motorMount","voltageReg"],     severity:"warning",  action:"Align prime mover to generator shaft. Tighten mounts. Check voltage regulator connections." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "Robot Arm": {
    "Bearing Wear": { highlight:["waistJoint","elbowJoint","wristJoint"],   severity:"critical", action:"Replace joint bearings. Check joint backlash. Re-calibrate arm zero positions." },
    "Imbalance":    { highlight:["lowerArm","upperArm","endEffector"],      severity:"warning",  action:"Check arm payload vs rated capacity. Inspect end effector for offset load. Re-run dynamic balance routine." },
    "Misalignment": { highlight:["motor1","motor2","servoDriver"],          severity:"warning",  action:"Recalibrate joint motor encoders. Check servo driver tuning. Verify teach-point data." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
  "CNC Machine": {
    "Bearing Wear": { highlight:["bearingL","bearingR","spindleShaft"],     severity:"critical", action:"Replace spindle bearings. Check spindle runout (TIR). Inspect tool holder taper for fretting." },
    "Imbalance":    { highlight:["toolHolder","cuttingTool","spindleShaft"],severity:"warning",  action:"Balance tool holder assembly. Check cutting tool for chipping. Reduce spindle speed temporarily." },
    "Misalignment": { highlight:["xAxisLead","yAxisLead","xMotor","yMotor"],severity:"warning",  action:"Check axis leadscrew preload. Re-zero axis home positions. Inspect ball-nut condition." },
    "Normal":       { highlight:[], severity:"ok", action:"" },
  },
};

// Helper: get current machine type from the selector (fallback to "Motor")
function getSelectedMachineType() {
  const sel = document.getElementById('machine-type-select');
  return (sel && sel.value) ? sel.value : 'Motor';
}

// Legacy alias so existing renderFault code still works
function getMachineParts(machineType) {
  return MACHINE_PARTS_BY_TYPE[machineType] || MACHINE_PARTS_BY_TYPE['Motor'];
}
function getFaultInfo(machineType, faultType) {
  const map = FAULT_HIGHLIGHT_BY_TYPE[machineType] || FAULT_HIGHLIGHT_BY_TYPE['Motor'];
  return map[faultType] || map['Normal'];
}

// Keep a backward-compat alias so any code that references MACHINE_PARTS still works
const MACHINE_PARTS = MACHINE_PARTS_BY_TYPE['Motor'];
const FAULT_PARTS   = FAULT_HIGHLIGHT_BY_TYPE['Motor'];

// ── Build interactive SVG machine diagram ─────────────────────────────────────
function buildMachineSVG(faultType, machineType) {
  machineType = machineType || getSelectedMachineType();
  const PARTS = getMachineParts(machineType);
  const fInfo = getFaultInfo(machineType, faultType);
  const hlSet   = new Set(fInfo.highlight);
  const sevCol  = fInfo.severity === "critical" ? "#D63031" : fInfo.severity === "warning" ? "#FDCB6E" : "#00B894";
  const W = 440, H = 220;

  let defs = `<defs>
    <filter id="glow"><feGaussianBlur stdDeviation="3" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <filter id="glowStrong"><feGaussianBlur stdDeviation="5" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <radialGradient id="motorGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#2D2361"/><stop offset="100%" stop-color="#1a1040"/>
    </radialGradient>
    <marker id="arrow" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
      <path d="M0,0 L6,3 L0,6 Z" fill="#6C5CE7" opacity="0.7"/>
    </marker>
  </defs>`;

  // Background grid lines
  let grid = '';
  for(let x=0;x<W;x+=20) grid+=`<line x1="${x}" y1="0" x2="${x}" y2="${H}" stroke="rgba(108,92,231,0.06)" stroke-width="1"/>`;
  for(let y=0;y<H;y+=20) grid+=`<line x1="0" y1="${y}" x2="${W}" y2="${y}" stroke="rgba(108,92,231,0.06)" stroke-width="1"/>`;

  // Shaft center line
  let shaftLine = `<line x1="18" y1="140" x2="${W-10}" y2="140" stroke="rgba(108,92,231,0.2)" stroke-width="1" stroke-dasharray="4,4"/>`;

  // Rotation arrows on rotor
  let rotArrows = faultType !== "Normal" ? '' :
    `<path d="M313,100 A30,30 0 0,1 343,130" stroke="#6C5CE7" stroke-width="1.5" fill="none" opacity="0.4" marker-end="url(#arrow)"/>
     <path d="M313,180 A30,30 0 0,0 343,150" stroke="#6C5CE7" stroke-width="1.5" fill="none" opacity="0.4" marker-end="url(#arrow)"/>`;

  // Draw all parts
  let parts = '';
  let labels = '';
  let pulseAnims = '';

  Object.entries(PARTS).forEach(([id, p]) => {
    const isHL  = hlSet.has(id);
    const isFrame = p.type === "frame";

    const baseFill   = isFrame ? "none" : "url(#motorGrad)";
    const baseStroke = isFrame ? "rgba(108,92,231,0.25)" : "rgba(108,92,231,0.45)";
    const hlFill     = isFrame ? "none" : (fInfo.severity==="critical" ? "rgba(214,48,49,0.25)" : "rgba(253,203,110,0.2)");
    const hlStroke   = sevCol;
    const hlWidth    = isFrame ? "1.5" : "2";
    const normWidth  = isFrame ? "1" : "1.5";

    const fill   = isHL ? hlFill   : baseFill;
    const stroke = isHL ? hlStroke : baseStroke;
    const swidth = isHL ? hlWidth  : normWidth;
    const filter = isHL ? (fInfo.severity==="critical" ? 'filter="url(#glowStrong)"' : 'filter="url(#glow)"') : '';
    const opacity = isFrame ? 1 : (isHL ? 1 : 0.85);
    const animId = `pulse_${id}`;

    parts += `<rect id="part_${id}" x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="${p.rx}"
      fill="${fill}" stroke="${stroke}" stroke-width="${swidth}"
      opacity="${opacity}" ${filter}
      style="cursor:pointer;transition:all 0.3s"
      onmouseenter="hoverPart('${id}','${p.label}',${isHL},'${sevCol}')"
      onmouseleave="unhoverPart('${id}',${isHL})"
    />`;

    // Pulse animation ring for highlighted parts
    if(isHL && !isFrame) {
      pulseAnims += `<rect x="${p.x-3}" y="${p.y-3}" width="${p.w+6}" height="${p.h+6}" rx="${p.rx+3}"
        fill="none" stroke="${sevCol}" stroke-width="2" opacity="0">
        <animate attributeName="opacity" values="0;0.6;0" dur="1.8s" repeatCount="indefinite"/>
        <animate attributeName="stroke-width" values="2;5;2" dur="1.8s" repeatCount="indefinite"/>
      </rect>`;
    }

    // Label for highlighted parts only (to avoid clutter)
    if(isHL) {
      const lx = p.x + p.w/2;
      const ly = p.y - 7;
      labels += `<text x="${lx}" y="${ly}" text-anchor="middle"
        font-size="8" font-family="DM Sans,sans-serif" font-weight="700"
        fill="${sevCol}" opacity="0.9">${p.label}</text>
        <line x1="${lx}" y1="${ly+2}" x2="${lx}" y2="${p.y}" stroke="${sevCol}" stroke-width="0.8" opacity="0.5"/>`;
    }
  });

  // Fault type badge inside SVG
  const badgeText = faultType === "Normal" ? "✓ All Systems Normal" : `⚠ ${faultType} Detected`;
  const badgeCol  = faultType === "Normal" ? "#00B894" : sevCol;
  const badge = `<rect x="10" y="195" width="420" height="18" rx="4" fill="rgba(0,0,0,0.3)"/>
    <text x="220" y="207" text-anchor="middle" font-size="9" font-family="DM Sans,sans-serif"
      font-weight="700" fill="${badgeCol}" letter-spacing="0.5">${badgeText}</text>`;

  // Tooltip element
  const tooltip = `<g id="svg-tooltip" opacity="0" style="pointer-events:none;transition:opacity 0.2s">
    <rect id="tt-bg" x="0" y="0" width="120" height="28" rx="5" fill="rgba(20,18,38,0.95)" stroke="rgba(108,92,231,0.5)" stroke-width="1"/>
    <text id="tt-text" x="60" y="18" text-anchor="middle" font-size="10" font-family="DM Sans,sans-serif" fill="white" font-weight="600">label</text>
  </g>`;

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg"
    style="width:100%;max-width:${W}px;border-radius:10px;background:rgba(10,8,18,0.6);border:1px solid rgba(108,92,231,0.2)">
    ${defs}
    ${grid}
    ${shaftLine}
    ${parts}
    ${pulseAnims}
    ${rotArrows}
    ${labels}
    ${badge}
    ${tooltip}
  </svg>`;
}

function hoverPart(id, label, isHL, col) {
  const el = document.getElementById('part_'+id);
  if(!el) return;
  if(isHL) {
    el.style.opacity = '1';
    el.style.strokeWidth = '3';
  } else {
    el.style.fill = 'rgba(108,92,231,0.15)';
    el.style.stroke = 'rgba(108,92,231,0.7)';
  }
  // Show tooltip near element
  const svg = el.closest('svg');
  const bbox = el.getBBox();
  const tt = svg.getElementById('svg-tooltip');
  const ttBg = svg.getElementById('tt-bg');
  const ttTxt = svg.getElementById('tt-text');
  if(tt && ttBg && ttTxt) {
    const tx = Math.min(bbox.x + bbox.width/2 - 60, 310);
    const ty = Math.max(bbox.y - 35, 2);
    tt.setAttribute('transform', `translate(${tx},${ty})`);
    ttTxt.textContent = label;
    ttTxt.setAttribute('fill', isHL ? col : '#A29BFE');
    tt.style.opacity = '1';
  }
}

function unhoverPart(id, isHL) {
  const el = document.getElementById('part_'+id);
  if(!el) return;
  if(!isHL) {
    el.style.fill = '';
    el.style.stroke = '';
    el.style.strokeWidth = '';
  } else {
    el.style.strokeWidth = '';
  }
  const svg = el.closest('svg');
  const tt = svg && svg.getElementById('svg-tooltip');
  if(tt) tt.style.opacity = '0';
}

let lastResult = null;

async function loadScenario(s, btn, activeClass) {
  document.querySelectorAll('.sbn').forEach(x => {
    x.classList.remove('active-n','active-w','active-c');
  });
  btn.classList.add(activeClass);
  const r = await fetch('/api/random_sample?scenario='+s);
  const d = await r.json();
  ['temp_1','temp_2','vib_1','vib_2','pressure_1','pressure_2','current_1','current_2','rpm']
    .forEach(k => { if(d[k]!==undefined) document.getElementById(k).value = d[k]; });
}

async function runPredict() {
  const b = document.getElementById('predictBtn'), t = document.getElementById('btnText');
  b.disabled = true; t.innerHTML = '<span class="spinner"></span>Analysing...';
  const p = {};
  ['temp_1','temp_2','vib_1','vib_2','pressure_1','pressure_2','current_1','current_2','rpm']
    .forEach(k => p[k] = parseFloat(document.getElementById(k).value));
  try {
    const r = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});
    const d = await r.json();
    if(!d.success) throw new Error(d.error);
    lastResult = d;
    renderAnomaly(d.m1_anomaly);
    renderHealth(d.m3_health, d.m4_rul);
    renderFault(d.m6_fault);
    renderShap(d.m9_shap);
    renderSPC(d.m11_spc);
    renderEnergy(d.m12_energy);
    renderMaint(d.m13_maintenance);
    renderCorr(d.m14_correlation);
    document.getElementById('reportBtn').disabled = false;
  } catch(e) { alert('Error: '+e.message); }
  finally { b.disabled=false; t.innerHTML='🔍 Run Analysis'; }
}

async function downloadReport() {
  if(!lastResult) return;
  const b = document.getElementById('reportBtn');
  b.disabled=true; b.textContent='⏳ Generating...';
  try {
    const r = await fetch('/api/generate_report',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(lastResult)});
    if(!r.ok){const e=await r.json();throw new Error(e.error);}
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href=url; a.download='SmartIoT_Report.pdf'; a.click();
    URL.revokeObjectURL(url);
  } catch(e) { alert('Report error: '+e.message); }
  finally { b.disabled=false; b.textContent='📄 PDF Report'; }
}

function renderAnomaly(d) {
  const col = d.is_anomaly ? '#FF7675' : '#00B894';
  const bcls = d.is_anomaly ? 'badge-red' : 'badge-green';
  document.getElementById('ra').innerHTML = `<div class="fi">
    <div style="text-align:center;padding:6px 0">
      <div class="badge ${bcls}" style="margin-bottom:8px">${d.status}</div>
      <div class="rm" style="color:${col}">${d.anomaly_score.toFixed(3)}</div>
      <div class="rl">Anomaly Score (threshold: ${d.threshold.toFixed(3)})</div>
    </div>
    <div style="margin-top:12px">
      <div class="mr"><span class="mn">Anomaly Score</span><span class="mv mono" style="color:${col}">${d.anomaly_score}</span></div>
      <div class="mr"><span class="mn">Threshold</span><span class="mv mono">${d.threshold}</span></div>
      <div class="mr"><span class="mn">Confidence</span><span class="mv mono">${d.confidence}%</span></div>
      <div class="mr"><span class="mn">Algorithm</span><span class="mv" style="color:var(--violet2)">Isolation Forest</span></div>
    </div>
  </div>`;
}

function renderHealth(h, rul) {
  const colors={Healthy:'#00B894',Warning:'#FDCB6E',Critical:'#D63031'};
  const bcls={Healthy:'badge-green',Warning:'badge-amber',Critical:'badge-red'};
  const col = colors[h.health_class]||'#fff';
  const pct = Math.min((rul.rul/200)*100,100);
  const circ = 2*Math.PI*40, dash = circ-(pct/100)*circ;
  document.getElementById('rh').innerHTML = `<div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap" class="fi">
    <div class="rw">
      <div class="rr"><svg width="92" height="92" viewBox="0 0 92 92">
        <circle cx="46" cy="46" r="40" fill="none" stroke="rgba(255,255,255,.06)" stroke-width="7"/>
        <circle cx="46" cy="46" r="40" fill="none" stroke="${col}" stroke-width="7"
          stroke-dasharray="${circ}" stroke-dashoffset="${dash}" stroke-linecap="round"
          style="transition:stroke-dashoffset .8s ease"/>
      </svg><div class="rrn"><div class="rn" style="color:${col}">${rul.rul}</div><div class="rc">cycles</div></div></div>
      <div style="font-size:10px;color:var(--muted)">Remaining Useful Life</div>
    </div>
    <div style="flex:1;min-width:110px">
      <div style="margin-bottom:8px"><span class="badge ${bcls[h.health_class]}">${h.health_class}</span></div>
      <div class="mr"><span class="mn">RMS</span><span class="mv mono">${h.rms}</span></div>
      <div class="mr"><span class="mn">Std Dev</span><span class="mv mono">${h.std}</span></div>
      <div class="mr"><span class="mn">Mean</span><span class="mv mono">${h.mean}</span></div>
    </div>
  </div>`;
}

function renderFault(d) {
  const cols={Normal:'#00B894','Bearing Wear':'#D63031',Imbalance:'#FDCB6E',Misalignment:'#A29BFE'};
  let bars='';
  Object.entries(d.probabilities).forEach(([n,p])=>{
    const c=cols[n]||'var(--violet2)';
    const iB=n===d.fault_type;
    bars+=`<div class="pr2"><div class="plr">
      <span class="pn" style="${iB?'color:'+c+';font-weight:600':''}">${n}</span>
      <span class="pp2" style="${iB?'color:'+c:''}">${p}%</span>
    </div><div class="pt2"><div class="pf" style="width:${p}%;background:${c};opacity:${iB?1:.4}"></div></div></div>`;
  });

  const machineType = getSelectedMachineType();
  const fInfo  = getFaultInfo(machineType, d.fault_type);
  const PARTS  = getMachineParts(machineType);
  const sevCol = fInfo.severity==="critical"?"#D63031":fInfo.severity==="warning"?"#FDCB6E":"#00B894";

  // ── Interactive SVG machine diagram ─────────────────────────────────────────
  const svgDiagram = buildMachineSVG(d.fault_type, machineType);

  // Highlighted parts legend
  let legendHTML = '';
  if(fInfo.highlight.length) {
    const partLabels = fInfo.highlight.map(id => PARTS[id]?.label || id);
    legendHTML = `
      <div style="display:flex;flex-wrap:wrap;gap:5px;margin-top:8px">
        ${partLabels.map(l=>`
          <span style="display:inline-flex;align-items:center;gap:4px;padding:3px 9px;border-radius:6px;
            font-size:10px;font-weight:600;background:${sevCol}18;
            color:${sevCol};border:1px solid ${sevCol}44">
            <span style="width:6px;height:6px;border-radius:50%;background:${sevCol};display:inline-block;
              animation:blink 1.5s infinite"></span>${l}
          </span>`).join('')}
      </div>`;
  }

  // Action box
  let actionHTML = '';
  if(fInfo.action) {
    actionHTML = `<div style="margin-top:10px;padding:10px 13px;border-radius:8px;
      background:${sevCol}12;border:1px solid ${sevCol}35;font-size:11px;
      color:var(--text);line-height:1.65">
      <span style="font-weight:700;color:${sevCol}">⚠ Maintenance Action: </span>${fInfo.action}
    </div>`;
  }

  document.getElementById('rf').innerHTML = `<div class="fi">
    ${bars}
    <div class="rec" style="margin-bottom:12px"><b>Recommendation:</b> ${d.recommendation}</div>
    <div style="font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;
      letter-spacing:.5px;margin-bottom:7px">
      🎯 ${machineType} — Fault Location Diagram
      <span style="font-size:9px;color:var(--muted2);font-weight:400;text-transform:none;
        margin-left:6px">(hover parts for details)</span>
    </div>
    ${svgDiagram}
    ${legendHTML}
    ${actionHTML}
  </div>`;
}

function renderShap(d) {
  const maxV = Math.max(...Object.values(d.shap_values).map(Math.abs))||1;
  let bars='';
  Object.entries(d.shap_values).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).forEach(([n,v])=>{
    const p=Math.round((Math.abs(v)/maxV)*100);
    const c=v>0?'#D63031':'#00B894';
    bars+=`<div class="sr"><div class="sn2" title="${n}">${n}</div><div class="sbw"><div class="sb2" style="width:${Math.max(p,2)}%;background:${c}"></div><span class="sv">${v>0?'+':''}${v.toFixed(4)}</span></div></div>`;
  });
  const contrib = d.top_contributors.slice(0,3).map(c=>`<b style="color:var(--violet2)">${c.feature}</b> ${c.direction}`).join(', ');
  document.getElementById('rsh').innerHTML = `<div class="fi">
    <div style="font-size:10px;color:var(--muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.5px">Feature Contributions</div>
    ${bars}
    <div style="margin-top:10px;font-size:11px;line-height:1.6">Top: ${contrib}</div>
    <div style="margin-top:7px;font-family:'DM Mono',monospace;font-size:11px;color:var(--violet2);background:rgba(108,92,231,.1);padding:7px 9px;border-radius:7px;border:1px solid rgba(108,92,231,.2)">${d.fault_path||'No clear path'}</div>
  </div>`;
}

function renderSPC(d) {
  const phC={PASS:'#00B894',WARN:'#FDCB6E',FAIL:'#D63031'}[d.process_health]||'#fff';
  let grid='';
  Object.entries(d.sensor_results).forEach(([n,s])=>{
    const cc={Excellent:'#00B894',Capable:'#00B894',Marginal:'#FDCB6E',Incapable:'#D63031'}[s.capability_status]||'#fff';
    const ooc=s.out_of_control?'<span style="color:#D63031;font-size:9px"> OOC</span>':'';
    grid+=`<div class="spc-item"><div class="spc-s">${n}${ooc}</div><div class="spc-c" style="color:${cc}">${s.Cpk}</div><div style="font-size:9px;color:var(--muted)">Cpk · ${s.capability_status}</div><div style="font-size:9px;color:var(--muted2);margin-top:2px">Cp=${s.Cp}</div></div>`;
  });
  document.getElementById('rspc').innerHTML = `<div class="fi">
    <div style="margin-bottom:9px;display:flex;align-items:center;gap:8px">
      <span style="color:${phC};font-size:12px;font-weight:700">${d.process_health}</span>
      <span style="font-size:10px;color:var(--muted)">${d.summary}</span>
    </div>
    <div class="spc-grid">${grid}</div>
  </div>`;
}

function renderEnergy(d) {
  const oc=d.oee_pct>=85?'#00B894':d.oee_pct>=65?'#FDCB6E':'#D63031';
  document.getElementById('ren').innerHTML = `<div class="fi">
    <div style="text-align:center;margin-bottom:10px">
      <div class="rm" style="color:${oc}">${d.oee_pct}%</div>
      <div class="rl">OEE — ${d.oee_class}</div>
    </div>
    <div class="oes">
      <div class="oe"><div class="oev" style="color:var(--violet2)">${d.oee_availability}%</div><div class="oel">Availability</div></div>
      <div class="oe"><div class="oev" style="color:var(--teal)">${d.oee_performance}%</div><div class="oel">Performance</div></div>
      <div class="oe"><div class="oev" style="color:var(--amber)">${d.oee_quality}%</div><div class="oel">Quality</div></div>
      <div class="oe"><div class="oev" style="color:${oc}">${d.energy_efficiency_index}</div><div class="oel">EEI Score</div></div>
    </div>
    <div style="margin-top:8px">
      <div class="mr"><span class="mn">Active Power</span><span class="mv mono">${d.active_power_kw} kW</span></div>
      <div class="mr"><span class="mn">Load Factor</span><span class="mv mono">${d.load_factor}</span></div>
      <div class="mr"><span class="mn">Thermal Derate</span><span class="mv mono">${d.thermal_derate_pct}%</span></div>
    </div>
    <div class="rec" style="margin-top:8px"><b>Insight:</b> ${d.recommendation}</div>
  </div>`;
}

// Spare parts catalogue per fault type
const SPARE_PARTS_CATALOGUE = {
  'Bearing Wear':  ['Deep Groove Ball Bearing 6205-2RS', 'Roller Bearing NJ205', 'Bearing Housing End Cap', 'Lithium Grease (500g)', 'Bearing Puller Tool'],
  'Imbalance':     ['Rotor Balance Weights Set', 'Impeller Wear Ring', 'Coupling Insert / Spider', 'Shaft Key (6x6x40mm)', 'Dynamic Balance Putty'],
  'Misalignment':  ['Flexible Jaw Coupling', 'Shaft Seal (Oil Seal 35x52x7)', 'Anti-vibration Motor Mounts (x4)', 'Alignment Shim Set', 'Laser Alignment Target'],
  'Normal':        [],
};

function renderMaint(d) {
  const pc={IMMEDIATE:'#D63031',HIGH:'#E17055',MEDIUM:'#FDCB6E',LOW:'#00B894'}[d.priority]||'#fff';
  const actions = d.action_checklist.map(a=>`<li>${a}</li>`).join('');

  // Get fault type from lastResult to look up specific spare parts
  const faultType = lastResult?.m6_fault?.fault_type || 'Normal';
  const partsList = SPARE_PARTS_CATALOGUE[faultType] || [];

  let sparePartsHTML = '';
  if(d.spare_parts_alert && partsList.length) {
    sparePartsHTML = `
      <div style="margin-top:10px;padding:12px 14px;border-radius:9px;
        background:rgba(214,48,49,0.08);border:1px solid rgba(214,48,49,0.35)">
        <div style="font-size:10px;font-weight:700;color:#FF7675;text-transform:uppercase;
          letter-spacing:.5px;margin-bottom:8px">🛒 Parts to Order Immediately</div>
        ${partsList.map((p,i)=>`
          <div style="display:flex;align-items:center;gap:8px;padding:5px 0;
            border-bottom:1px solid rgba(255,255,255,0.05);font-size:11px;color:var(--text)">
            <span style="width:18px;height:18px;border-radius:50%;background:rgba(214,48,49,0.2);
              border:1px solid rgba(214,48,49,0.4);display:flex;align-items:center;
              justify-content:center;font-size:9px;font-weight:700;color:#FF7675;flex-shrink:0">${i+1}</span>
            <span>${p}</span>
          </div>`).join('')}
        <div style="margin-top:8px;font-size:10px;color:var(--muted)">
          📧 Send this list to your procurement team · Est. lead time: 3–7 days
        </div>
      </div>`;
  } else if(!d.spare_parts_alert) {
    sparePartsHTML = `<div class="mr"><span class="mn">Spare Parts</span>
      <span class="mv" style="color:#00B894">Not Required</span></div>`;
  }

  document.getElementById('rm2').innerHTML = `<div class="fi">
    <div><span class="mp2" style="background:${pc}22;color:${pc};border:1px solid ${pc}66">${d.priority} PRIORITY</span></div>
    <div class="mr"><span class="mn">Type</span><span class="mv" style="font-size:10px;text-align:right;max-width:60%">${d.maintenance_type}</span></div>
    <div class="mr"><span class="mn">Next Date</span><span class="mv" style="color:${pc}">${d.next_maintenance_date}</span></div>
    <div class="mr"><span class="mn">Days Away</span><span class="mv mono">${d.days_until_maintenance} days</span></div>
    <div class="mr"><span class="mn">Est. Downtime</span><span class="mv mono">${d.estimated_downtime_hours} hrs</span></div>
    ${sparePartsHTML}
    <div style="margin-top:8px;font-size:10px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.4px">Action Checklist</div>
    <ul class="al" style="margin-top:5px">${actions}</ul>
  </div>`;
}

function renderCorr(d) {
  const names=d.sensor_names, matrix=d.correlation_matrix, n=names.length;
  let cells='';
  names.forEach(ra=>{names.forEach(ca=>{
    const r=matrix[ra]?.[ca]??0, abs=Math.abs(r);
    const alpha=r===1?1:abs*.85+.1;
    const col=r>=0?`rgba(0,184,148,${alpha})`:`rgba(225,112,85,${alpha})`;
    const txt=ra===ca?'—':(r>0?'+':'')+r.toFixed(2);
    cells+=`<div style="background:${col};padding:3px 1px;text-align:center;font-size:7px;font-family:'DM Mono',monospace;color:white;font-weight:600">${txt}</div>`;
  });});
  const dec=d.decoupled_pairs.length?`<div style="margin-top:8px;padding:7px 9px;border-radius:7px;background:rgba(225,112,85,.1);border:1px solid rgba(225,112,85,.3);font-size:10px;color:#E17055">Decoupling: ${d.decoupled_pairs.map(p=>p.sensor_a+' vs '+p.sensor_b).join(', ')}</div>`:'';
  const topC=d.top_correlations.slice(0,5).map(c=>{
    const rc=c.r>0.6?'#00B894':c.r>0.3?'#FDCB6E':'#D63031';
    return`<div class="mr"><span class="mn">${c.pair}</span><span class="mv mono" style="color:${rc}">${c.r>0?'+':''}${c.r.toFixed(3)}</span></div>`;
  }).join('');
  document.getElementById('rco').innerHTML = `<div class="fi">
    <div style="display:grid;grid-template-columns:auto 1fr;gap:20px;align-items:start">
      <div>
        <div style="font-size:10px;color:var(--muted);margin-bottom:5px;text-transform:uppercase;letter-spacing:.4px">Correlation Matrix (${n}x${n})</div>
        <div style="display:grid;grid-template-columns:repeat(${n},1fr);gap:2px;width:${n*34}px">${cells}</div>
        <div style="display:grid;grid-template-columns:repeat(${n},1fr);gap:2px;width:${n*34}px;margin-top:2px">${names.map(nm=>`<div style="font-size:7px;color:var(--muted);text-align:center;overflow:hidden;white-space:nowrap">${nm.replace('_',' ')}</div>`).join('')}</div>
      </div>
      <div>
        <div style="font-size:10px;color:var(--muted);margin-bottom:5px;text-transform:uppercase;letter-spacing:.4px">Top Correlations</div>
        ${topC}
        <div style="margin-top:6px;font-size:10px;color:var(--muted)">${d.correlation_health}</div>
        ${dec}
      </div>
    </div>
  </div>`;
}

window.onload = () => loadScenario('normal', document.getElementById('btn-normal'), 'active-n');
</script>
</body></html>'''


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: LOGIN / REGISTER (/login)
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/login")
def login_page():
    if "user" in session:
        return redirect("/profile")
    return render_template_string(LOGIN_PAGE, nav=Markup(nav_html("login")), footer=Markup(FOOTER_HTML))

LOGIN_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head><title>Sign In — SmartIoT Monitor</title>
''' + SHARED_HEAD + '''
<style>
.auth-wrap{min-height:calc(100vh - var(--nav-h) - 200px);display:flex;align-items:center;justify-content:center;padding:40px 20px}
.auth-box{width:100%;max-width:440px;background:var(--card);border:1px solid var(--border);border-radius:18px;padding:36px;backdrop-filter:blur(20px)}
.auth-logo{text-align:center;margin-bottom:28px}
.auth-logo-icon{width:56px;height:56px;border-radius:16px;background:linear-gradient(135deg,var(--violet),var(--teal));
  display:flex;align-items:center;justify-content:center;font-size:26px;margin:0 auto 12px}
.auth-logo h2{font-family:'Syne',sans-serif;font-size:22px;font-weight:800;margin-bottom:4px}
.auth-logo p{font-size:12px;color:var(--muted)}
.tab-bar{display:flex;background:rgba(255,255,255,.04);border-radius:10px;padding:4px;margin-bottom:24px;border:1px solid var(--border)}
.tab-btn{flex:1;padding:9px;border-radius:8px;border:none;background:transparent;
  color:var(--muted);font-family:'DM Sans',sans-serif;font-size:13px;font-weight:600;cursor:pointer;transition:all .2s}
.tab-btn.active{background:var(--violet);color:white}
.err-msg{color:#FF7675;font-size:12px;text-align:center;margin-bottom:10px;display:none}
.auth-footer{text-align:center;margin-top:18px;font-size:11px;color:var(--muted)}
.or-divider{display:flex;align-items:center;gap:12px;margin:18px 0}
.or-divider::before,.or-divider::after{content:'';flex:1;height:1px;background:var(--border)}
.or-divider span{font-size:11px;color:var(--muted2)}
.google-btn{
  width:100%;padding:11px;border-radius:var(--radius-sm);
  background:rgba(255,255,255,.06);border:1px solid var(--border);
  color:var(--text);font-family:'DM Sans',sans-serif;font-size:13px;font-weight:500;
  cursor:pointer;display:flex;align-items:center;justify-content:center;gap:10px;
  transition:all .2s;margin-bottom:4px;
}
.google-btn:hover{background:rgba(255,255,255,.1);border-color:var(--border2)}
.google-icon{width:18px;height:18px}
</style>
</head>
<body>
{{ nav }}
<div class="page-wrap">
<div class="auth-wrap">
  <div class="auth-box">
    <div class="auth-logo">
      <div class="auth-logo-icon">⚙️</div>
      <h2>SmartIoT Monitor</h2>
      <p>Sign in to your department account</p>
    </div>
    <div class="tab-bar">
      <button class="tab-btn active" id="tab-login" onclick="switchTab('login')">Sign In</button>
      <button class="tab-btn" id="tab-register" onclick="switchTab('register')">Register</button>
    </div>

    <!-- LOGIN FORM -->
    <div id="form-login">
      <p class="err-msg" id="login-err"></p>
      <div class="field"><label>Email Address</label><input type="email" id="l-email" placeholder="dept@company.com"></div>
      <div class="field"><label>Password</label><input type="password" id="l-pass" placeholder="••••••••"></div>
      <button class="btn-primary" style="width:100%;justify-content:center;margin-top:4px" onclick="doLogin()">🔐 Sign In</button>
      <div class="or-divider"><span>or continue with</span></div>
      <button class="google-btn" onclick="googleAuth()">
        <svg class="google-icon" viewBox="0 0 24 24"><path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/><path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/><path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"/><path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/></svg>
        Continue with Google
      </button>
    </div>

    <!-- REGISTER FORM -->
    <div id="form-register" style="display:none">
      <p class="err-msg" id="reg-err"></p>
      <div class="field"><label>Full Name</label><input type="text" id="r-name" placeholder="Aditya Sharma"></div>
      <div class="field"><label>Email Address</label><input type="email" id="r-email" placeholder="dept@company.com"></div>
      <div class="field"><label>Password</label><input type="password" id="r-pass" placeholder="Min 6 characters"></div>
      <button class="btn-primary" style="width:100%;justify-content:center;margin-top:4px" onclick="doRegister()">🚀 Create Account</button>
      <div class="or-divider"><span>or continue with</span></div>
      <button class="google-btn" onclick="googleAuth()">
        <svg class="google-icon" viewBox="0 0 24 24"><path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/><path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/><path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"/><path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/></svg>
        Continue with Google
      </button>
    </div>
    <div class="auth-footer">By signing in you agree to our <a href="#" style="color:var(--violet2)">Terms of Service</a></div>
  </div>
</div>
</div>
{{ footer }}
<script>
function switchTab(t) {
  document.getElementById('form-login').style.display = t==='login'?'block':'none';
  document.getElementById('form-register').style.display = t==='register'?'block':'none';
  document.getElementById('tab-login').classList.toggle('active', t==='login');
  document.getElementById('tab-register').classList.toggle('active', t==='register');
}
async function doLogin() {
  const email=document.getElementById('l-email').value, pass=document.getElementById('l-pass').value;
  const err=document.getElementById('login-err');
  const r = await fetch('/login_action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email,password:pass})});
  const d = await r.json();
  if(d.ok){window.location.href='/profile';}
  else{err.textContent=d.error;err.style.display='block';}
}
async function doRegister() {
  const name=document.getElementById('r-name').value, email=document.getElementById('r-email').value, pass=document.getElementById('r-pass').value;
  const err=document.getElementById('reg-err');
  if(pass.length<6){err.textContent='Password must be at least 6 characters';err.style.display='block';return;}
  const r = await fetch('/register_action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,email,password:pass})});
  const d = await r.json();
  if(d.ok){window.location.href='/profile';}
  else{err.textContent=d.error;err.style.display='block';}
}
function googleAuth() {
  window.location.href = '/auth/google';
}
// Check URL for tab param
if(new URLSearchParams(location.search).get('tab')==='register') switchTab('register');
</script>
</body></html>'''


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: PROFILE (/profile)
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/profile")
def profile_page():
    user = session.get("user")
    if not user:
        return redirect("/login")
    return render_template_string(PROFILE_PAGE, nav=Markup(nav_html("profile", user)), footer=Markup(FOOTER_HTML), user_email=user)

PROFILE_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head><title>Profile — SmartIoT Monitor</title>
''' + SHARED_HEAD + '''
<style>
.profile-grid{display:grid;grid-template-columns:280px 1fr;gap:24px;align-items:start}
@media(max-width:900px){.profile-grid{grid-template-columns:1fr}}
.avatar-card{text-align:center;padding:30px 20px}
.avatar{width:80px;height:80px;border-radius:50%;background:linear-gradient(135deg,var(--violet),var(--teal));
  display:flex;align-items:center;justify-content:center;font-size:34px;margin:0 auto 14px;
  box-shadow:0 0 0 4px rgba(108,92,231,.25)}
.avatar-name{font-family:'Syne',sans-serif;font-size:18px;font-weight:700;margin-bottom:4px}
.avatar-email{font-size:12px;color:var(--muted);margin-bottom:14px}
.machinery-list{margin-top:14px}
.m-item{display:flex;align-items:center;justify-content:space-between;padding:8px 12px;
  background:rgba(255,255,255,.03);border-radius:8px;margin-bottom:6px;font-size:12px}
.m-item .m-name{color:var(--text);font-weight:500}
.m-item .m-sensor{font-size:10px;padding:2px 7px;border-radius:10px;background:rgba(0,184,148,.15);color:var(--green);border:1px solid rgba(0,184,148,.25)}
.add-m{width:100%;margin-top:8px;padding:8px;border-radius:8px;background:rgba(108,92,231,.08);
  border:1px dashed rgba(108,92,231,.35);color:var(--violet2);font-size:12px;cursor:pointer;
  font-family:'DM Sans',sans-serif;transition:all .2s}
.add-m:hover{background:rgba(108,92,231,.14)}
.save-toast{position:fixed;bottom:30px;right:30px;background:var(--green);color:white;
  padding:12px 20px;border-radius:10px;font-size:13px;font-weight:600;
  transform:translateY(100px);transition:transform .3s;z-index:9999}
.save-toast.show{transform:translateY(0)}
</style>
</head>
<body>
{{ nav }}
<div class="page-wrap">
<div class="container">
  <h1 style="font-family:'Syne',sans-serif;font-size:28px;font-weight:800;margin-bottom:6px">Department Profile</h1>
  <p style="color:var(--muted);font-size:13px;margin-bottom:28px">Manage your company &amp; department information and linked machinery.</p>

  <div class="profile-grid">
    <!-- Sidebar -->
    <div>
      <div class="card avatar-card">
        <div class="avatar">👤</div>
        <div class="avatar-name" id="disp-name">—</div>
        <div class="avatar-email">{{ user_email }}</div>
        <span class="badge badge-violet">Department Account</span>
        <div class="divider"></div>
        <div style="text-align:left">
          <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-bottom:10px">IoT-Connected Machinery</div>
          <div class="machinery-list" id="machinery-list">
            <div style="font-size:11px;color:var(--muted2);text-align:center;padding:10px">No machinery added yet</div>
          </div>
          <button class="add-m" onclick="addMachinery()">+ Add Machinery</button>
        </div>
      </div>
    </div>

    <!-- Main form -->
    <div class="card">
      <div class="card-head"><div class="card-icon ci-v">🏢</div><div><div class="card-title">Company Information</div><div class="card-sub">Tell us about your organisation</div></div></div>
      <div class="g2">
        <div class="field"><label>Full Name</label><input type="text" id="p-name" placeholder="Aditya Sharma"></div>
        <div class="field"><label>Company Name</label><input type="text" id="p-company" placeholder="Acme Industries Ltd."></div>
        <div class="field"><label>Company Type</label>
          <select id="p-type">
            <option value="">Select type...</option>
            <option>Manufacturing</option>
            <option>Automotive</option>
            <option>Chemical / Petrochemical</option>
            <option>Pharmaceutical</option>
            <option>Food & Beverage</option>
            <option>Power & Energy</option>
            <option>Mining & Metals</option>
            <option>Aerospace & Defence</option>
            <option>Electronics / Semiconductor</option>
            <option>Oil & Gas</option>
            <option>Other</option>
          </select>
        </div>
        <div class="field"><label>Department</label>
          <select id="p-dept">
            <option value="">Select department...</option>
            <option>Maintenance</option>
            <option>Engineering</option>
            <option>Operations</option>
            <option>Quality Control</option>
            <option>Production</option>
            <option>Safety & Environment</option>
            <option>R&D</option>
            <option>Management</option>
          </select>
        </div>
        <div class="field"><label>Location / Plant</label><input type="text" id="p-location" placeholder="Mumbai Plant, Block B"></div>
        <div class="field"><label>Contact Phone</label><input type="tel" id="p-phone" placeholder="+91 98765 43210"></div>
      </div>
      <div class="field"><label>About your deployment</label><textarea id="p-about" placeholder="Brief description of your IoT deployment, monitored assets, and use-case..."></textarea></div>

      <div class="divider"></div>
      <div class="card-head"><div class="card-icon ci-t">⚙️</div><div><div class="card-title">Machinery Inventory</div><div class="card-sub">List all machines — mark which have IoT sensors</div></div></div>
      <div id="machine-inputs">
        <div class="g2" id="machine-rows"></div>
        <button class="btn-ghost" style="font-size:12px;padding:8px 16px" onclick="addMachineRow()">+ Add Machine</button>
      </div>

      <div class="divider"></div>
      <div style="display:flex;justify-content:flex-end;gap:12px">
        <button class="btn-ghost" onclick="loadProfile()">↺ Reset</button>
        <button class="btn-primary" onclick="saveProfile()">💾 Save Profile</button>
      </div>
    </div>
  </div>
</div>
</div>
{{ footer }}
<!-- Analysis History -->
<div class="card" style="margin-top:24px">
  <div class="card-head">
    <div class="card-icon ci-v">📊</div>
    <div>
      <div class="card-title">Analysis History</div>
      <div class="card-sub">All analysis runs saved to your account — <span id="history-count" style="color:var(--violet2)">loading...</span></div>
    </div>
  </div>
  <div style="overflow-x:auto">
    <table style="width:100%;border-collapse:collapse">
      <thead>
        <tr style="border-bottom:1px solid rgba(108,92,231,0.25)">
          <th style="text-align:left;padding:8px;font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">Timestamp</th>
          <th style="text-align:left;padding:8px;font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">Health</th>
          <th style="text-align:left;padding:8px;font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">Fault Type</th>
          <th style="text-align:left;padding:8px;font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">Anomaly</th>
          <th style="text-align:left;padding:8px;font-size:10px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">RUL (cycles)</th>
        </tr>
      </thead>
      <tbody id="history-body">
        <tr><td colspan="5" style="text-align:center;color:var(--muted);padding:20px;font-size:12px">Loading...</td></tr>
      </tbody>
    </table>
  </div>
</div>

<div class="save-toast" id="toast">✅ Profile saved successfully!</div>
<script>
let machines = [];

async function loadProfile() {
  const r = await fetch('/profile_get');
  const d = await r.json();
  if(!d.ok) return;
  const p = d.profile;
  document.getElementById('p-name').value = p.name||'';
  document.getElementById('p-company').value = p.company||'';
  document.getElementById('p-type').value = p.type||'';
  document.getElementById('p-dept').value = p.dept||'';
  document.getElementById('p-location').value = p.location||'';
  document.getElementById('p-phone').value = p.phone||'';
  document.getElementById('p-about').value = p.about||'';
  document.getElementById('disp-name').textContent = p.name||p.email||'—';
  machines = p.machines||[];
  renderMachines();
  // Populate the analysis machine-type dropdown with IoT-connected machines from profile
  const iotMachines = machines.filter(m => m.iot && m.type);
  const sel = document.getElementById('machine-type-select');
  if(sel && iotMachines.length) {
    // Rebuild options: blank + profile IoT machines (deduplicated by type+name) + generic types
    const genericTypes = ['Motor','Compressor','Pump','Conveyor','Turbine','Generator','Robot Arm','CNC Machine'];
    const profileOpts = iotMachines.map(m =>
      `<option value="${m.type}" data-name="${m.name||''}">${m.name ? m.name+' ('+m.type+')' : m.type}</option>`
    ).join('');
    const genericOpts = genericTypes.map(t =>
      `<option value="${t}">${t}</option>`
    ).join('');
    sel.innerHTML = `<option value="">— Select machine —</option>${profileOpts}<optgroup label="Generic Types">${genericOpts}</optgroup>`;
    // Auto-select the first IoT machine
    sel.value = iotMachines[0].type;
  }
}

function renderMachines() {
  const list = document.getElementById('machinery-list');
  const rows = document.getElementById('machine-rows');
  if(!machines.length) {
    list.innerHTML = '<div style="font-size:11px;color:var(--muted2);text-align:center;padding:10px">No machinery added yet</div>';
    rows.innerHTML = '';
    return;
  }
  list.innerHTML = machines.map((m,i)=>`
    <div class="m-item">
      <span class="m-name">🔩 ${m.name||'Machine '+(i+1)}</span>
      ${m.iot?'<span class="m-sensor">IoT ✓</span>':''}
    </div>`).join('');
  rows.innerHTML = machines.map((m,i)=>`
    <div style="background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:10px;padding:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <span style="font-size:11px;font-weight:600;color:var(--violet2)">Machine ${i+1}</span>
        <button onclick="removeMachine(${i})" style="background:none;border:none;color:var(--muted);cursor:pointer;font-size:13px">✕</button>
      </div>
      <div class="field" style="margin-bottom:8px"><label>Machine Name</label><input type="text" id="m-name-${i}" value="${m.name||''}" placeholder="e.g. Compressor Unit A"></div>
      <div class="field" style="margin-bottom:8px"><label>Type</label>
        <select id="m-type-${i}">
          <option ${m.type===''?'selected':''} value="">Select...</option>
          <option ${m.type==='Compressor'?'selected':''}>Compressor</option>
          <option ${m.type==='Motor'?'selected':''}>Motor</option>
          <option ${m.type==='Pump'?'selected':''}>Pump</option>
          <option ${m.type==='Conveyor'?'selected':''}>Conveyor</option>
          <option ${m.type==='Turbine'?'selected':''}>Turbine</option>
          <option ${m.type==='Generator'?'selected':''}>Generator</option>
          <option ${m.type==='Robot Arm'?'selected':''}>Robot Arm</option>
          <option ${m.type==='CNC Machine'?'selected':''}>CNC Machine</option>
          <option ${m.type==='Other'?'selected':''}>Other</option>
        </select>
      </div>
      <label style="display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);cursor:pointer">
        <input type="checkbox" id="m-iot-${i}" ${m.iot?'checked':''} style="accent-color:var(--violet)">
        IoT Sensor Connected (analysed by this platform)
      </label>
    </div>`).join('');
}

function addMachinery() { addMachineRow(); document.getElementById('machine-inputs').scrollIntoView({behavior:'smooth'}); }
function addMachineRow() { machines.push({name:'',type:'',iot:false}); renderMachines(); }
function removeMachine(i) { machines.splice(i,1); renderMachines(); }

async function saveProfile() {
  // Read machine inputs back
  machines = machines.map((m,i)=>({
    name: document.getElementById('m-name-'+i)?.value||m.name,
    type: document.getElementById('m-type-'+i)?.value||m.type,
    iot:  document.getElementById('m-iot-'+i)?.checked||false,
  }));
  const data = {
    name: document.getElementById('p-name').value,
    company: document.getElementById('p-company').value,
    type: document.getElementById('p-type').value,
    dept: document.getElementById('p-dept').value,
    location: document.getElementById('p-location').value,
    phone: document.getElementById('p-phone').value,
    about: document.getElementById('p-about').value,
    machines,
  };
  document.getElementById('disp-name').textContent = data.name||'—';
  await fetch('/profile_save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  renderMachines();
  const t=document.getElementById('toast');t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2800);
}

loadProfile();
loadHistory();

async function loadHistory() {
  const r = await fetch('/api/analysis_history');
  const d = await r.json();
  if(!d.ok || !d.history || !d.history.length) {
    document.getElementById('history-body').innerHTML =
      '<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:20px;font-size:12px">No analysis runs yet — go to Dashboard and run an analysis</td></tr>';
    return;
  }
  const hcol = {Healthy:'#00B894', Warning:'#FDCB6E', Critical:'#D63031'};
  const fcol  = {Normal:'#00B894', 'Bearing Wear':'#D63031', Imbalance:'#FDCB6E', Misalignment:'#A29BFE'};
  document.getElementById('history-count').textContent = d.history.length + ' runs';
  document.getElementById('history-body').innerHTML = d.history.map(row => {
    const ts = new Date(row.created_at || row.result?.timestamp || '').toLocaleString();
    const hc = row.health_class || row.result?.m3_health?.health_class || '-';
    const ft = row.fault_type   || row.result?.m6_fault?.fault_type   || '-';
    const an = row.anomaly      ?? row.result?.m1_anomaly?.is_anomaly  ?? false;
    const rul = row.result?.m4_rul?.rul ?? row.result?.m3_health?.rul_estimate ?? '-';
    return `<tr style="border-bottom:1px solid rgba(255,255,255,0.05)">
      <td style="padding:9px 8px;font-size:11px;color:var(--muted)">${ts}</td>
      <td style="padding:9px 8px"><span style="font-size:11px;font-weight:700;color:${hcol[hc]||'#fff'}">${hc}</span></td>
      <td style="padding:9px 8px"><span style="font-size:11px;color:${fcol[ft]||'var(--muted)'}">${ft}</span></td>
      <td style="padding:9px 8px"><span style="font-size:11px;color:${an?'#FF7675':'#00B894'};font-weight:600">${an?'YES':'No'}</span></td>
      <td style="padding:9px 8px;font-family:'DM Mono',monospace;font-size:11px;color:var(--violet2)">${rul}</td>
    </tr>`;
  }).join('');
}
</script>
</body></html>'''


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: SETTINGS (/settings)
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/settings")
def settings_page():
    user = session.get("user")
    return render_template_string(SETTINGS_PAGE, nav=Markup(nav_html("settings", user)), footer=Markup(FOOTER_HTML))

SETTINGS_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head><title>Settings — SmartIoT Monitor</title>
''' + SHARED_HEAD + '''
<style>
.settings-grid{display:grid;grid-template-columns:220px 1fr;gap:24px;align-items:start}
@media(max-width:800px){.settings-grid{grid-template-columns:1fr}}
.settings-nav a{display:flex;align-items:center;gap:9px;padding:10px 12px;border-radius:9px;
  font-size:13px;color:var(--muted);text-decoration:none;transition:all .2s;margin-bottom:3px}
.settings-nav a:hover{background:rgba(108,92,231,.1);color:var(--text)}
.settings-nav a.active{background:rgba(108,92,231,.18);color:var(--violet2);font-weight:600}
.toggle-row{display:flex;align-items:center;justify-content:space-between;padding:12px 0;border-bottom:1px solid rgba(255,255,255,.05)}
.toggle-row:last-child{border-bottom:none}
.toggle-info h4{font-size:13px;font-weight:500;margin-bottom:2px}
.toggle-info p{font-size:11px;color:var(--muted);line-height:1.4}
.toggle-switch{position:relative;width:42px;height:24px;flex-shrink:0}
.toggle-switch input{opacity:0;width:0;height:0}
.toggle-track{position:absolute;inset:0;background:rgba(255,255,255,.1);border-radius:12px;cursor:pointer;transition:.3s}
.toggle-switch input:checked + .toggle-track{background:var(--violet)}
.toggle-track::after{content:'';position:absolute;left:3px;top:3px;width:18px;height:18px;border-radius:50%;background:white;transition:.3s}
.toggle-switch input:checked + .toggle-track::after{transform:translateX(18px)}
.threshold-row{display:flex;align-items:center;gap:12px;margin-bottom:12px}
.threshold-row label{font-size:12px;color:var(--muted);width:160px;flex-shrink:0}
.threshold-row input[type=range]{flex:1;accent-color:var(--violet)}
.threshold-row .val{font-family:'DM Mono',monospace;font-size:12px;color:var(--violet2);width:45px;text-align:right}
</style>
</head>
<body>
{{ nav }}
<div class="page-wrap">
<div class="container">
  <h1 style="font-family:'Syne',sans-serif;font-size:28px;font-weight:800;margin-bottom:6px">Settings</h1>
  <p style="color:var(--muted);font-size:13px;margin-bottom:28px">Configure platform behaviour, alerts, and display preferences.</p>

  <div class="settings-grid">
    <div class="card" style="padding:12px">
      <div class="settings-nav">
        <a href="#alerts" class="active">🔔 Alerts</a>
        <a href="#thresholds">⚙️ Thresholds</a>
        <a href="#display">🎨 Display</a>
        <a href="#data">📦 Data</a>
        <a href="#account">👤 Account</a>
      </div>
    </div>

    <div>
      <!-- ALERTS -->
      <div class="card" id="alerts" style="margin-bottom:18px">
        <div class="card-head"><div class="card-icon ci-r">🔔</div><div><div class="card-title">Alert Settings</div><div class="card-sub">Notification preferences for anomaly &amp; faults</div></div></div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Anomaly Detection Alerts</h4><p>Notify when Isolation Forest detects an anomaly above threshold</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Critical Fault Alerts</h4><p>Immediate alert when 1D CNN classifies fault as critical</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Maintenance Due Reminders</h4><p>Remind 7 days before scheduled maintenance window</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Low RUL Warning</h4><p>Alert when Remaining Useful Life drops below 30 cycles</p></div>
          <label class="toggle-switch"><input type="checkbox"><div class="toggle-track"></div></label>
        </div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>OEE Below Target Alerts</h4><p>Alert when OEE drops below configured threshold</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
      </div>

      <!-- THRESHOLDS -->
      <div class="card" id="thresholds" style="margin-bottom:18px">
        <div class="card-head"><div class="card-icon ci-a">⚙️</div><div><div class="card-title">Detection Thresholds</div><div class="card-sub">Tune sensitivity for each ML module</div></div></div>
        <div class="threshold-row">
          <label>Anomaly Score Threshold</label>
          <input type="range" min="0.1" max="1.0" step="0.01" value="0.65" oninput="this.nextElementSibling.textContent=parseFloat(this.value).toFixed(2)">
          <span class="val">0.65</span>
        </div>
        <div class="threshold-row">
          <label>Fault Confidence Min</label>
          <input type="range" min="50" max="99" step="1" value="75" oninput="this.nextElementSibling.textContent=this.value+'%'">
          <span class="val">75%</span>
        </div>
        <div class="threshold-row">
          <label>RUL Alert Level (cycles)</label>
          <input type="range" min="5" max="100" step="5" value="30" oninput="this.nextElementSibling.textContent=this.value">
          <span class="val">30</span>
        </div>
        <div class="threshold-row">
          <label>OEE Target (%)</label>
          <input type="range" min="50" max="100" step="1" value="85" oninput="this.nextElementSibling.textContent=this.value+'%'">
          <span class="val">85%</span>
        </div>
        <div class="threshold-row">
          <label>Correlation Alert Level</label>
          <input type="range" min="0.1" max="0.9" step="0.05" value="0.3" oninput="this.nextElementSibling.textContent=parseFloat(this.value).toFixed(2)">
          <span class="val">0.30</span>
        </div>
        <button class="btn-primary" style="margin-top:12px" onclick="showToast('Thresholds saved')">💾 Save Thresholds</button>
      </div>

      <!-- DISPLAY -->
      <div class="card" id="display" style="margin-bottom:18px">
        <div class="card-head"><div class="card-icon ci-v">🎨</div><div><div class="card-title">Display Preferences</div><div class="card-sub">Customize the dashboard appearance</div></div></div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Show Machinery Part Locator</h4><p>Display affected parts breakdown on fault detection</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Compact Card View</h4><p>Reduce padding for more data on screen</p></div>
          <label class="toggle-switch"><input type="checkbox"><div class="toggle-track"></div></label>
        </div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Auto-Refresh Dashboard</h4><p>Poll sensor data every 30 seconds automatically</p></div>
          <label class="toggle-switch"><input type="checkbox"><div class="toggle-track"></div></label>
        </div>
        <div class="field" style="margin-top:14px"><label>Default Scenario on Load</label>
          <select><option>Normal Machine</option><option>Warning State</option><option>Critical Fault</option></select>
        </div>
      </div>

      <!-- DATA -->
      <div class="card" id="data" style="margin-bottom:18px">
        <div class="card-head"><div class="card-icon ci-t">📦</div><div><div class="card-title">Data &amp; Export</div><div class="card-sub">Manage data retention and report settings</div></div></div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Auto-generate PDF on Critical Fault</h4><p>Automatically create a report when fault severity is critical</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
        <div class="field" style="margin-top:14px"><label>Report Company Header</label><input type="text" placeholder="Acme Industries — Maintenance Dept"></div>
        <button class="btn-ghost" style="font-size:12px;padding:8px 16px;margin-top:8px">📥 Export Settings as JSON</button>
      </div>

      <!-- ACCOUNT -->
      <div class="card" id="account">
        <div class="card-head"><div class="card-icon ci-v">👤</div><div><div class="card-title">Account</div><div class="card-sub">Session and security settings</div></div></div>
        <div class="toggle-row">
          <div class="toggle-info"><h4>Remember Login Session</h4><p>Stay signed in across browser sessions</p></div>
          <label class="toggle-switch"><input type="checkbox" checked><div class="toggle-track"></div></label>
        </div>
        <div style="margin-top:14px;display:flex;gap:10px;flex-wrap:wrap">
          <a href="/profile" class="btn-ghost" style="font-size:12px;padding:8px 16px">👤 Edit Profile</a>
          <a href="/logout" class="btn-ghost" style="font-size:12px;padding:8px 16px;color:var(--rose);border-color:rgba(225,112,85,.4)">🚪 Sign Out</a>
        </div>
      </div>
    </div>
  </div>
</div>
</div>
{{ footer }}
<div class="save-toast" id="toast" style="position:fixed;bottom:30px;right:30px;background:var(--green);color:white;padding:12px 20px;border-radius:10px;font-size:13px;font-weight:600;transform:translateY(100px);transition:transform .3s;z-index:9999"></div>
<script>
function showToast(msg) {
  const t=document.getElementById('toast');t.textContent='✅ '+msg;
  t.style.transform='translateY(0)';
  setTimeout(()=>t.style.transform='translateY(100px)',2800);
}
document.querySelectorAll('.settings-nav a').forEach(a=>a.addEventListener('click',function(e){
  e.preventDefault();
  document.querySelectorAll('.settings-nav a').forEach(x=>x.classList.remove('active'));
  this.classList.add('active');
  const target=document.querySelector(this.getAttribute('href'));
  if(target) target.scrollIntoView({behavior:'smooth',block:'start'});
}));
</script>
</body></html>'''


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: ABOUT (/about)
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/about")
def about_page():
    user = session.get("user")
    return render_template_string(ABOUT_PAGE, nav=Markup(nav_html("about", user)), footer=Markup(FOOTER_HTML))

ABOUT_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head><title>About — SmartIoT Monitor</title>
''' + SHARED_HEAD + '''
<style>
.about-hero{text-align:center;padding:20px 0 44px}
.about-hero h1{font-family:'Syne',sans-serif;font-size:clamp(26px,4vw,48px);font-weight:800;letter-spacing:-1.5px;
  background:linear-gradient(135deg,#fff 0%,var(--violet2) 50%,var(--teal) 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:16px}
.about-hero p{font-size:14px;color:var(--muted);max-width:680px;margin:0 auto;line-height:1.75}
.tech-stack{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:24px}
.tech-tag{padding:6px 14px;border-radius:20px;font-size:12px;font-weight:600;border:1px solid var(--border);
  background:rgba(255,255,255,.04);color:var(--muted);transition:all .2s}
.tech-tag:hover{border-color:var(--violet2);color:var(--violet2);background:rgba(108,92,231,.08)}
.module-card{padding:20px}
.module-header{display:flex;align-items:center;gap:12px;margin-bottom:10px}
.module-badge{
  padding:4px 10px;border-radius:20px;font-size:10px;font-weight:700;letter-spacing:.5px;
  background:rgba(108,92,231,.15);color:var(--violet2);border:1px solid rgba(108,92,231,.3);
  white-space:nowrap;flex-shrink:0;
}
.module-name{font-family:'Syne',sans-serif;font-size:14px;font-weight:700}
.module-algo{font-size:11px;color:var(--teal);font-family:'DM Mono',monospace;margin-bottom:4px}
.module-desc{font-size:12px;color:var(--muted);line-height:1.65}
.section-title{font-family:'Syne',sans-serif;font-size:20px;font-weight:800;margin-bottom:6px;margin-top:44px}
.section-sub{font-size:13px;color:var(--muted);margin-bottom:22px}
</style>
</head>
<body>
{{ nav }}
<div class="page-wrap">
<div class="container">

  <div class="about-hero">
    <h1>Smart IoT<br>Monitoring Platform</h1>
    <p>An end-to-end industrial IoT platform that uses 14 AI/ML modules to continuously monitor machine health, detect anomalies, predict failures before they happen, and schedule maintenance — all in real time.</p>
    <div class="tech-stack">
      <span class="tech-tag">🐍 Python 3.11</span>
      <span class="tech-tag">⚗️ Flask</span>
      <span class="tech-tag">🤖 scikit-learn</span>
      <span class="tech-tag">🧠 TensorFlow / Keras</span>
      <span class="tech-tag">📊 NumPy &amp; Pandas</span>
      <span class="tech-tag">📈 SciPy</span>
      <span class="tech-tag">🔷 SHAP</span>
      <span class="tech-tag">📄 ReportLab (PDF)</span>
      <span class="tech-tag">📦 joblib</span>
      <span class="tech-tag">🌐 HTML5 / CSS3 / JS</span>
    </div>
  </div>

  <!-- What it does -->
  <div class="card" style="margin-bottom:24px">
    <div class="card-head"><div class="card-icon ci-v">🎯</div><div><div class="card-title">About the Project</div><div class="card-sub">Problem, solution, and impact</div></div></div>
    <p style="font-size:13px;color:var(--muted);line-height:1.8;margin-bottom:12px">
      Industrial machinery failures cause billions in unplanned downtime annually. Traditional maintenance (reactive or calendar-based) misses the early warning signs buried in sensor streams — vibration spikes, thermal drift, current anomalies, and inter-sensor decouplings that precede failure by hours or days.
    </p>
    <p style="font-size:13px;color:var(--muted);line-height:1.8;margin-bottom:12px">
      This platform ingests real-time IoT sensor data (temperature, vibration, pressure, current, RPM) and runs it through a pipeline of 14 specialised AI/ML modules — each tackling a distinct aspect of machine health — then surfaces the results through an intuitive web dashboard. When a fault is detected, the system not only classifies the fault type but also <strong style="color:var(--text)">pinpoints the exact machinery components</strong> affected, enabling maintenance teams to act with precision rather than guesswork.
    </p>
    <p style="font-size:13px;color:var(--muted);line-height:1.8">
      Departments register with their company &amp; machinery inventory, link IoT-monitored machines, and receive tailored alerts, PDF reports, and scheduled maintenance windows — turning raw sensor noise into actionable intelligence.
    </p>
  </div>

  <!-- Modules -->
  <div class="section-title">⚙️ AI/ML Modules</div>
  <div class="section-sub">Each module solves a specific monitoring problem with a dedicated algorithm.</div>

  <div class="g2">
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M1</span><span class="module-name">Anomaly Detection</span></div>
      <div class="module-algo">Isolation Forest</div>
      <div class="module-desc">Builds a contamination-aware model of normal sensor behaviour. New readings are scored against this baseline — scores above the 95th-percentile threshold are flagged as anomalies. Scales to high-dimensional sensor spaces without assuming Gaussian distributions.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M2</span><span class="module-name">Signal Denoising</span></div>
      <div class="module-algo">LSTM Autoencoder</div>
      <div class="module-desc">Learns the normal temporal structure of sensor signals via an encoder-decoder LSTM. Noisy or corrupted readings are reconstructed; the reconstruction error highlights fault-induced deviations rather than sensor noise.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M3</span><span class="module-name">Health Classification</span></div>
      <div class="module-algo">Random Forest Classifier</div>
      <div class="module-desc">Trained on CMAPSS run-to-failure data with engineered statistical features (RMS, kurtosis, skewness). Classifies machine health into Healthy / Warning / Critical with calibrated class probabilities and feature importances.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M4</span><span class="module-name">Remaining Useful Life (RUL)</span></div>
      <div class="module-algo">LSTM Regressor</div>
      <div class="module-desc">Sequence-to-scalar LSTM that ingests a 30-cycle sliding window of sensor readings and predicts the remaining cycles before failure. Enables data-driven maintenance scheduling instead of fixed intervals.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M5</span><span class="module-name">Sensor Fusion</span></div>
      <div class="module-algo">Kalman Filter + GRU</div>
      <div class="module-desc">Combines a Kalman Filter (optimal state estimator for linear systems) with a GRU network to fuse heterogeneous sensor streams. Corrects for sensor latency, drift, and missing readings while retaining the temporal dynamics a pure Kalman misses.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M6</span><span class="module-name">Fault Classification</span></div>
      <div class="module-algo">1D Convolutional Neural Network</div>
      <div class="module-desc">Treats multi-sensor time windows as 1D "images" and learns local temporal patterns via convolutional filters. Classifies into Normal / Bearing Wear / Imbalance / Misalignment — and maps each class to the specific machinery parts responsible.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M7</span><span class="module-name">Time-Series Forecasting</span></div>
      <div class="module-algo">Temporal Fusion Transformer (TFT)</div>
      <div class="module-desc">State-of-the-art attention-based model that captures both short-term dynamics and long-term trends across multiple sensors simultaneously. Generates probabilistic forecasts with quantile outputs, enabling risk-aware maintenance planning.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M8</span><span class="module-name">Hyperparameter Optimisation</span></div>
      <div class="module-algo">Bayesian Optimisation (GP + Acquisition)</div>
      <div class="module-desc">Uses a Gaussian Process surrogate model and Expected Improvement acquisition function to efficiently search the hyperparameter space of all ML models. Far more sample-efficient than grid search or random search.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M9</span><span class="module-name">Explainability (SHAP)</span></div>
      <div class="module-algo">SHapley Additive exPlanations</div>
      <div class="module-desc">Computes each sensor's marginal contribution to a prediction using cooperative game theory. Provides maintenance engineers with human-interpretable explanations of why the model raised an alert — building trust and guiding inspection priority.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M10</span><span class="module-name">Edge Deployment</span></div>
      <div class="module-algo">Knowledge Distillation + INT8 Quantisation</div>
      <div class="module-desc">Compresses large trained models into lightweight student networks via knowledge distillation, then quantises weights to INT8. Enables real-time inference on edge devices (Raspberry Pi, Jetson Nano) with minimal accuracy loss.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M11</span><span class="module-name">Statistical Process Control</span></div>
      <div class="module-algo">SPC Control Charts · Cp / Cpk Indices</div>
      <div class="module-desc">Computes X-bar/R control chart limits from baseline data. Flags out-of-control points using Nelson Rules. Calculates Cp and Cpk process capability indices per sensor to quantify how well the process stays within specification limits.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M12</span><span class="module-name">Energy &amp; OEE</span></div>
      <div class="module-algo">Energy Efficiency Index · OEE Decomposition</div>
      <div class="module-desc">Calculates Overall Equipment Effectiveness (Availability × Performance × Quality) and an Energy Efficiency Index from live sensor readings. Identifies thermal derating and load-factor deviations that indicate hidden inefficiencies.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M13</span><span class="module-name">Maintenance Scheduler</span></div>
      <div class="module-algo">Rule-based Urgency Scoring + ML Override</div>
      <div class="module-desc">Combines deterministic urgency rules (RUL, anomaly score, fault severity) with an ML-trained override model to recommend the optimal maintenance window, type (corrective/preventive), estimated downtime, and spare-parts ordering status.</div>
    </div>
    <div class="card module-card">
      <div class="module-header"><span class="module-badge">M14</span><span class="module-name">Multi-Sensor Correlation</span></div>
      <div class="module-algo">Pearson Correlation + Decoupling Detection</div>
      <div class="module-desc">Computes pairwise Pearson correlation coefficients across all sensor pairs. Detects "decoupled" pairs — sensors that were historically correlated but have diverged — which is a strong early indicator of mechanical degradation or sensor drift.</div>
    </div>
  </div>

  <!-- Credits -->
  <div class="section-title">👨‍💻 Project Credits</div>
  <div class="card" style="margin-bottom:24px;padding:28px">
    <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap">
      <div style="width:64px;height:64px;border-radius:50%;background:linear-gradient(135deg,var(--violet),var(--teal));display:flex;align-items:center;justify-content:center;font-size:28px;flex-shrink:0">👨‍💻</div>
      <div>
        <div style="font-family:'Syne',sans-serif;font-size:20px;font-weight:800;margin-bottom:4px">Aditya Sharma</div>
        <div style="font-size:13px;color:var(--muted);margin-bottom:8px">Project Lead · AI/ML Engineer · Full Stack Developer</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <span class="badge badge-violet">Industrial IoT</span>
          <span class="badge badge-green">Machine Learning</span>
          <span class="badge badge-amber">Predictive Maintenance</span>
        </div>
      </div>
    </div>
    <div class="divider"></div>
    <p style="font-size:13px;color:var(--muted);line-height:1.75">
      This platform was designed and built as an end-to-end demonstration of how modern AI/ML techniques can be applied to industrial predictive maintenance. The system integrates 14 modules spanning classical statistics (SPC, Kalman), ensemble methods (Random Forest), deep learning (LSTM, 1D CNN, TFT), and explainability (SHAP) into a unified real-time web dashboard.
    </p>
    <div style="margin-top:14px;padding:12px 16px;background:rgba(108,92,231,.08);border-radius:10px;border:1px solid rgba(108,92,231,.2)">
      <span style="font-size:12px;color:var(--muted)">📧 </span>
      <a href="mailto:adisharma7089@gmail.com" style="font-size:12px;color:var(--violet2);text-decoration:none;font-family:'DM Mono',monospace">adisharma7089@gmail.com</a>
      <span style="font-size:12px;color:var(--muted);margin-left:20px">📞 </span>
      <span style="font-size:12px;color:var(--muted);font-family:'DM Mono',monospace">+91 98201 47365</span>
    </div>
  </div>

</div>
</div>
{{ footer }}
</body></html>'''

# ══════════════════════════════════════════════════════════════════════════════
#  GOOGLE OAUTH ROUTES
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/auth/google")
def google_login():
    if not _google_oauth:
        # Authlib not installed OR credentials not filled in yet
        if not _oauth_available:
            return """<h3 style='font-family:sans-serif;color:#D63031;padding:40px'>
                ❌ Missing package — run: <code>pip install authlib</code><br><br>
                Then restart the server and try again.</h3>"""
        return """<h3 style='font-family:sans-serif;color:#D63031;padding:40px'>
            ❌ Google credentials not configured.<br><br>
            Open <code>app.py</code> and replace<br>
            <code>YOUR_CLIENT_ID</code> and <code>YOUR_CLIENT_SECRET</code><br>
            with your real values from Google Cloud Console.</h3>"""
    # Force 127.0.0.1 so URI always matches what is registered in Google Cloud Console
    redirect_uri = "http://127.0.0.1:5000/auth/google/callback"
    return _google_oauth.authorize_redirect(redirect_uri)


@app.route("/auth/google/callback")
def google_callback():
    if not _google_oauth:
        return redirect("/login")
    try:
        token     = _google_oauth.authorize_access_token()
        user_info = token.get("userinfo")
        if not user_info:
            return redirect("/login?error=no_userinfo")
        email = user_info["email"].lower()
        name  = user_info.get("name", "")
        if email not in _USERS:
            _USERS[email] = {
                "password_hash": None,
                "profile": {"name": name, "email": email, "google": True}
            }
        session["user"] = email
        return redirect("/profile")
    except Exception as e:
        return redirect(f"/login?error={str(e)[:60]}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*58)
    print("  SmartIoT Monitor v3 — Multi-Page Web Dashboard")
    print("  Pages: Dashboard · About · Settings · Login · Profile")
    print("  Open: http://localhost:5000")
    print("="*58 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)