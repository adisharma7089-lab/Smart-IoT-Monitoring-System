"""
modules/m13_maintenance/maintenance_scheduler.py
M13 — Predictive Maintenance Scheduler
Combines outputs from M1 (anomaly), M3 (health), M4 (RUL), M6 (fault) and raw
sensor readings into a single urgency score, maintenance priority, next-date
estimate, and action checklist.

No neural-network training required — rule-based expert system on top of the
ML module outputs, with an optional Random Forest urgency classifier that can
be trained on labelled historical maintenance records.
"""

import numpy as np
import logging
import os
import json
from datetime import datetime, timedelta

logger = logging.getLogger("M13_Maintenance")


class MaintenanceScheduler:
    """
    Predictive Maintenance Scheduler.

    Urgency scoring weights (additive)
    -----------------------------------
    Health class   : Critical +40, Warning +20
    Anomaly flag   : +20
    Fault type     : Misalignment +25, Bearing Wear +20, Imbalance +15
    High temp      : >85°C +20, >75°C +10
    High vibration : >7 mm/s +15, >4 mm/s +8

    Total urgency → priority bucket → adjusted next-maintenance date.

    Optional RF classifier
    ----------------------
    Call `fit(X, y)` with historical urgency feature vectors and labelled
    priority classes to replace the rule-based bucketing with a trained
    Random Forest classifier.
    """

    PRIORITY_THRESHOLDS = {
        "IMMEDIATE": 60,
        "HIGH":      35,
        "MEDIUM":    15,
    }

    PRIORITY_META = {
        "IMMEDIATE": {"color": "red",   "type": "Emergency Shutdown & Full Inspection",        "downtime_h": 4},
        "HIGH":      {"color": "orange","type": "Planned Corrective Maintenance",               "downtime_h": 2},
        "MEDIUM":    {"color": "amber", "type": "Condition-Based Preventive Maintenance",       "downtime_h": 1},
        "LOW":       {"color": "green", "type": "Routine Scheduled Maintenance",                "downtime_h": 1},
    }

    CYCLES_PER_DAY = 200

    def __init__(self, config: dict = None):
        self.config        = (config or {}).get("m13_maintenance", config or {})
        self.rf_classifier = None      # optional trained RF
        self.is_fitted     = False

    # ── Urgency feature vector ────────────────────────────────────────────────
    @staticmethod
    def _build_features(health: dict, fault: dict, anomaly: dict, sensors: dict) -> np.ndarray:
        """Convert module outputs to a flat numeric feature vector."""
        health_score = {"Critical": 2, "Warning": 1, "Healthy": 0}.get(
            health.get("health_class", "Healthy"), 0)
        fault_score  = {"Misalignment": 3, "Bearing Wear": 2, "Imbalance": 1, "Normal": 0}.get(
            fault.get("fault_type", "Normal"), 0)
        is_anomaly   = int(anomaly.get("is_anomaly", False))
        rul          = health.get("rul_estimate", 200)
        avg_temp     = (sensors.get("temp_1", 60) + sensors.get("temp_2", 55)) / 2
        avg_vib      = (sensors.get("vib_1", 2)  + sensors.get("vib_2", 1.8)) / 2
        avg_curr     = (sensors.get("current_1", 10) + sensors.get("current_2", 9.5)) / 2
        return np.array([health_score, fault_score, is_anomaly, rul,
                         avg_temp, avg_vib, avg_curr], dtype=float)

    # ── Optional RF training ──────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train a Random Forest urgency classifier.

        Parameters
        ----------
        X : (n_samples, 7) float array — feature vectors from `_build_features`
        y : (n_samples,)   int array   — priority labels {0=LOW,1=MED,2=HIGH,3=IMMED}
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder

        logger.info("M13 fitting Random Forest urgency classifier …")
        self.label_enc = LabelEncoder().fit(y)
        y_enc          = self.label_enc.transform(y)
        self.rf_classifier = RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        )
        self.rf_classifier.fit(X, y_enc)
        self.is_fitted = True
        logger.info("M13 RF classifier fitted.")
        return self

    # ── Rule-based urgency (always available) ─────────────────────────────────
    @staticmethod
    def _rule_urgency(health: dict, fault: dict, anomaly: dict, sensors: dict) -> int:
        score = 0
        hcls  = health.get("health_class", "Healthy")
        ftyp  = fault.get("fault_type",    "Normal")
        is_an = anomaly.get("is_anomaly",   False)

        if hcls == "Critical":     score += 40
        elif hcls == "Warning":    score += 20
        if is_an:                  score += 20
        if ftyp == "Misalignment": score += 25
        elif ftyp == "Bearing Wear": score += 20
        elif ftyp == "Imbalance":  score += 15

        avg_temp = (sensors.get("temp_1", 60) + sensors.get("temp_2", 55)) / 2
        if avg_temp > 85:   score += 20
        elif avg_temp > 75: score += 10

        avg_vib = (sensors.get("vib_1", 2) + sensors.get("vib_2", 1.8)) / 2
        if avg_vib > 7:   score += 15
        elif avg_vib > 4: score += 8

        return score

    # ── Schedule one reading ──────────────────────────────────────────────────
    def schedule(self, health: dict, fault: dict, anomaly: dict, sensors: dict,
                 reference_date: datetime = None) -> dict:
        """
        Compute maintenance schedule from ML module outputs.

        Parameters
        ----------
        reference_date : datetime, optional
            Anchor date for next_maintenance_date calculation.
            Defaults to datetime.now().  Pass a fixed value in tests so
            the output is deterministic and assertions can use exact dates.

        Returns
        -------
        dict with priority, next_maintenance_date, action_checklist, etc.
        """
        ref = reference_date or datetime.now()
        rul  = health.get("rul_estimate", 200)
        ftyp = fault.get("fault_type",   "Normal")
        hcls = health.get("health_class", "Healthy")

        days_from_rul = max(1, rul // self.CYCLES_PER_DAY)

        # Urgency score — use RF if available, else rules
        if self.is_fitted and self.rf_classifier is not None:
            feat  = self._build_features(health, fault, anomaly, sensors).reshape(1, -1)
            label = self.label_enc.inverse_transform(self.rf_classifier.predict(feat))[0]
            urgency_score = {"IMMEDIATE": 70, "HIGH": 45, "MEDIUM": 25, "LOW": 5}.get(label, 5)
        else:
            urgency_score = self._rule_urgency(health, fault, anomaly, sensors)

        # Fixed: clamp factor to [0, 0.95] so adjusted_days is never 0 or negative.
        # 150 = max possible rule score (Critical+Anomaly+Misalignment+high temp+high vib)
        urgency_factor = min(0.95, urgency_score / 150.0)
        adjusted_days  = max(1, int(days_from_rul * (1 - urgency_factor)))

        # Priority bucket
        if urgency_score >= self.PRIORITY_THRESHOLDS["IMMEDIATE"] or adjusted_days <= 3:
            priority = "IMMEDIATE"
        elif urgency_score >= self.PRIORITY_THRESHOLDS["HIGH"] or adjusted_days <= 7:
            priority = "HIGH"
        elif urgency_score >= self.PRIORITY_THRESHOLDS["MEDIUM"] or adjusted_days <= 21:
            priority = "MEDIUM"
        else:
            priority = "LOW"

        meta       = self.PRIORITY_META[priority]
        next_date  = (ref + timedelta(days=adjusted_days)).strftime("%Y-%m-%d")

        # Action checklist
        actions = []
        if ftyp == "Bearing Wear":
            actions += ["Inspect and replace bearings",
                        "Check lubrication levels",
                        "Measure bearing clearances"]
        elif ftyp == "Imbalance":
            actions += ["Dynamic balancing of rotating assembly",
                        "Check coupling alignment",
                        "Inspect rotor for mass loss"]
        elif ftyp == "Misalignment":
            actions += ["Laser shaft alignment",
                        "Check foundation bolts",
                        "Inspect flexible couplings"]
        else:
            actions += ["Visual inspection", "Check lubrication", "Verify torque specs"]

        avg_temp = (sensors.get("temp_1", 60) + sensors.get("temp_2", 55)) / 2
        avg_vib  = (sensors.get("vib_1", 2)  + sensors.get("vib_2", 1.8)) / 2
        if avg_temp > 75:           actions.append("Clean heat exchangers and check coolant flow")
        if avg_vib  > 4:            actions.append("Perform vibration spectral analysis")
        if anomaly.get("is_anomaly"): actions.append("Run full diagnostic sensor sweep")

        return {
            "next_maintenance_date":  next_date,
            "days_until_maintenance": adjusted_days,
            "priority":               priority,
            "priority_color":         meta["color"],
            "maintenance_type":       meta["type"],
            "urgency_score":          urgency_score,
            "rul_days_estimate":      days_from_rul,
            "action_checklist":       actions,
            "estimated_downtime_hours": meta["downtime_h"],
            "spare_parts_alert":      ftyp != "Normal",
        }

    # ── Persist ────────────────────────────────────────────────────────────────
    def save(self, path: str = "outputs/models/m13_maintenance_scheduler.pkl"):
        import joblib
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "rf_classifier": self.rf_classifier,
            "label_enc":     getattr(self, "label_enc", None),
            "is_fitted":     self.is_fitted,
        }, path)
        logger.info(f"M13 scheduler saved → {path}")

    @classmethod
    def load(cls, path: str, config: dict = None):
        import joblib
        obj  = cls(config)
        data = joblib.load(path)
        obj.rf_classifier = data["rf_classifier"]
        obj.is_fitted     = data["is_fitted"]
        if data.get("label_enc") is not None:
            obj.label_enc = data["label_enc"]
        logger.info(f"M13 scheduler loaded ← {path}")
        return obj


# ── Standalone pipeline entry point ──────────────────────────────────────────
def run_m13(config: dict, df=None):
    logger.info("=" * 50)
    logger.info("MODULE 13: Predictive Maintenance Scheduler")
    logger.info("=" * 50)

    scheduler = MaintenanceScheduler(config)

    # If historical data with priority labels is available, train the RF
    if df is not None and "priority_label" in df.columns:
        sensor_cols = ["temp_1", "temp_2", "vib_1", "vib_2",
                       "pressure_1", "pressure_2", "current_1", "current_2"]
        features = []
        for _, row in df.iterrows():
            sensors = {c: row[c] for c in sensor_cols if c in row}
            health  = {"health_class": row.get("health_class", "Healthy"),
                       "rul_estimate": row.get("rul_estimate", 200)}
            fault   = {"fault_type": row.get("fault_type", "Normal")}
            anomaly = {"is_anomaly": bool(row.get("is_anomaly", False))}
            features.append(MaintenanceScheduler._build_features(health, fault, anomaly, sensors))
        X = np.array(features)
        y = df["priority_label"].values
        scheduler.fit(X, y)
        scheduler.save()

    # Demo schedule
    health  = {"health_class": "Warning", "rul_estimate": 80}
    fault   = {"fault_type": "Bearing Wear"}
    anomaly = {"is_anomaly": True}
    sensors = {"temp_1": 78, "temp_2": 74, "vib_1": 5.5, "vib_2": 4.8,
               "pressure_1": 118, "pressure_2": 113, "current_1": 13.5, "current_2": 12.8}

    result = scheduler.schedule(health, fault, anomaly, sensors)
    logger.info(f"M13 demo — Priority={result['priority']}, "
                f"Next={result['next_maintenance_date']}")
    logger.info("M13 complete.\n")
    return scheduler, result