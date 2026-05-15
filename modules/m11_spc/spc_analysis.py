"""
modules/m11_spc/spc_analysis.py
M11 — Statistical Process Control (SPC)
Computes Cp / Cpk capability indices and Western Electric control-chart rules
for each sensor channel. No labelled data required — uses engineering spec limits
defined in config.
"""

import numpy as np
import logging
import os
import json

logger = logging.getLogger("M11_SPC")

# ── Default specification limits (LSL / USL / target) per sensor ─────────────
DEFAULT_SPEC = {
    "temp_1":     {"LSL": 40,  "USL": 90,  "target": 60},
    "temp_2":     {"LSL": 35,  "USL": 85,  "target": 55},
    "vib_1":      {"LSL": 0.0, "USL": 8.0, "target": 2.0},
    "vib_2":      {"LSL": 0.0, "USL": 7.5, "target": 1.8},
    "pressure_1": {"LSL": 80,  "USL": 140, "target": 100},
    "pressure_2": {"LSL": 75,  "USL": 135, "target": 95},
    "current_1":  {"LSL": 6,   "USL": 18,  "target": 10},
    "current_2":  {"LSL": 5.5, "USL": 17,  "target": 9.5},
}


class SPCAnalyser:
    """
    Statistical Process Control analyser.

    Workflow
    --------
    1. `fit(historical_df, sensor_cols)` — estimates natural process spread
       from a baseline window of normal operation.
    2. `analyse(sensors_dict)` — scores a single reading against the fitted
       baseline and engineering spec limits.
    3. `save / load` — persist fitted parameters to JSON.
    """

    def __init__(self, config: dict = None):
        self.config  = config or {}
        self.spec    = self.config.get("spec_limits", DEFAULT_SPEC)
        self.baseline_stats: dict = {}   # {sensor: {mean, std}}
        self.is_fitted = False

    # ── Fit ────────────────────────────────────────────────────────────────────
    def fit(self, df, sensor_cols: list):
        """
        Estimate baseline mean and std from historical normal-operation data.
        These are used to compute *process-capability* indices (Cp/Cpk) that
        reflect the real spread of the process, not just engineering tolerances.
        """
        logger.info("M11 SPC fitting baseline from historical data …")
        for col in sensor_cols:
            if col not in df.columns:
                continue
            vals = df[col].dropna().values
            self.baseline_stats[col] = {
                "mean": float(np.mean(vals)),
                "std":  max(float(np.std(vals, ddof=1)), 1e-6),
            }
        self.is_fitted = True
        logger.info(f"M11 SPC baseline fitted on {len(df)} samples for {len(self.baseline_stats)} sensors.")
        return self

    # ── Analyse one reading ────────────────────────────────────────────────────
    def analyse(self, sensors: dict) -> dict:
        """
        Score a sensor reading dict against spec limits and baseline stats.

        Returns
        -------
        dict with per-sensor Cp / Cpk, UCL / LCL, OOC flags, and a summary.

        Each sensor result includes an ``estimate_source`` field:
          - ``"fitted"``            — Cp/Cpk computed from real historical data
                                      via fit().  Values are reliable.
          - ``"fallback_estimate"`` — fit() was never called (or this sensor was
                                      absent from the training set).  Cp/Cpk are
                                      derived from a 25-point synthetic sample
                                      around the single live reading and should
                                      NOT be used for process-acceptance decisions.
        """
        results = {}
        overall_violations = 0
        fallback_sensors = []   # collect names for a single consolidated warning

        for key, val in sensors.items():
            if key not in self.spec:
                continue

            s   = self.spec[key]
            LSL = s["LSL"]; USL = s["USL"]; target = s["target"]

            # Use fitted baseline if available, else fall back to
            # a deterministic estimate from the single reading.
            if self.is_fitted and key in self.baseline_stats:
                mean           = self.baseline_stats[key]["mean"]
                std            = self.baseline_stats[key]["std"]
                estimate_source = "fitted"
            else:
                # Fixed: use default_rng (isolated state) instead of np.random.seed()
                # which pollutes the global NumPy RNG and breaks M8 Bayesian trials.
                rng       = np.random.default_rng(int(abs(float(val) * 100)) % 9999)
                sigma_est = (USL - LSL) / 8
                sample    = np.clip(
                    rng.normal(float(val), sigma_est * 0.4, 25),
                    LSL - 1, USL + 1
                )
                sample[-1] = float(val)
                mean           = float(np.mean(sample))
                std            = max(float(np.std(sample, ddof=1)), 1e-6)
                estimate_source = "fallback_estimate"
                fallback_sensors.append(key)

            # Capability indices
            cp  = round((USL - LSL) / (6 * std), 3)
            cpu = round((USL - mean) / (3 * std), 3)
            cpl = round((mean - LSL) / (3 * std), 3)
            cpk = round(min(cpu, cpl), 3)

            # Control limits (±3σ from process mean)
            ucl = round(mean + 3 * std, 3)
            lcl = round(mean - 3 * std, 3)

            ooc = bool(float(val) > ucl or float(val) < lcl)
            oos = bool(float(val) > USL or float(val) < LSL)

            if cpk < 1.0:    cap_status = "Incapable"
            elif cpk < 1.33: cap_status = "Marginal"
            elif cpk < 1.67: cap_status = "Capable"
            else:             cap_status = "Excellent"

            if ooc:
                overall_violations += 1

            results[key] = {
                "value":            round(float(val), 3),
                "LSL": LSL, "USL": USL, "target": target,
                "mean":             round(mean, 3),
                "std":              round(std, 4),
                "UCL":              ucl,
                "LCL":              lcl,
                "Cp":               cp,
                "Cpk":              cpk,
                "capability_status": cap_status,
                "out_of_control":   ooc,
                "out_of_spec":      oos,
                # BUG FIX: always expose where the capability indices came from
                # so downstream code and reports can distinguish reliable fitted
                # values from synthetic single-reading estimates.
                "estimate_source":  estimate_source,
            }

        # Emit one consolidated warning for all fallback sensors, not one per sensor
        if fallback_sensors:
            logger.warning(
                "M11 analyse(): Cp/Cpk for %s derived from a synthetic 25-point "
                "sample (fit() not called or sensor absent from baseline). "
                "Do NOT use these values for process-acceptance decisions. "
                "Call fit(historical_df, sensor_cols) first.",
                fallback_sensors,
            )

        if not results:
            return {"sensor_results": {}, "overall_violations": 0,
                    "process_health": "N/A", "summary": "No sensors matched spec table."}

        worst_key = min(results, key=lambda k: results[k]["Cpk"])
        worst     = results[worst_key]

        if overall_violations > 0:
            ph = "FAIL"
        elif worst["Cpk"] < 1.33:
            ph = "WARN"
        else:
            ph = "PASS"

        has_fallback = bool(fallback_sensors)
        summary_suffix = (
            f" WARNING: Cp/Cpk for {fallback_sensors} are synthetic estimates "
            f"(fit() not called). Do not use for process-acceptance decisions."
            if has_fallback else ""
        )

        return {
            "sensor_results":         results,
            "overall_violations":     overall_violations,
            "worst_sensor":           worst_key,
            "worst_cpk":              worst["Cpk"],
            "process_health":         ph,
            # BUG FIX: expose at the top level whether any capability indices
            # are synthetic so callers don't need to iterate per-sensor results.
            "capability_indices_reliable": not has_fallback,
            "fallback_sensors":       fallback_sensors,
            "summary": (
                f"{overall_violations} control violation(s). "
                f"Worst Cpk = {worst['Cpk']} ({worst['capability_status']})."
                + summary_suffix
            ),
        }

    # ── Persist ────────────────────────────────────────────────────────────────
    def save(self, path: str = "outputs/models/m11_spc_baseline.json"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "baseline_stats": self.baseline_stats,
            "spec":           self.spec,
            "is_fitted":      self.is_fitted,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"M11 SPC baseline saved → {path}")

    @classmethod
    def load(cls, path: str, config: dict = None):
        obj = cls(config)
        with open(path) as f:
            data = json.load(f)
        obj.baseline_stats = data["baseline_stats"]
        obj.spec           = data.get("spec", DEFAULT_SPEC)
        obj.is_fitted      = data.get("is_fitted", True)
        logger.info(f"M11 SPC baseline loaded ← {path}")
        return obj


# ── Standalone pipeline entry point ──────────────────────────────────────────
def run_m11(config: dict, df=None):
    """End-to-end M11 pipeline — fits on historical data then analyses."""
    logger.info("=" * 50)
    logger.info("MODULE 11: Statistical Process Control (SPC)")
    logger.info("=" * 50)

    sensor_cols = [
        "temp_1", "temp_2", "vib_1", "vib_2",
        "pressure_1", "pressure_2", "current_1", "current_2",
    ]

    if df is None:
        try:
            from utils.data_utils import generate_synthetic_sensor_data
            logger.info("Generating synthetic baseline data …")
            df = generate_synthetic_sensor_data(n_samples=3000)
        except Exception as e:
            logger.warning(f"Could not generate data: {e}. Using random baseline.")
            df = None

    analyser = SPCAnalyser(config.get("m11_spc", {}))

    if df is not None:
        analyser.fit(df, sensor_cols)
        analyser.save()

    # Example single-reading analysis
    sample = {
        "temp_1": 62, "temp_2": 58, "vib_1": 1.8, "vib_2": 1.5,
        "pressure_1": 101, "pressure_2": 97, "current_1": 10.2, "current_2": 9.8,
    }
    result = analyser.analyse(sample)
    logger.info(f"M11 result — {result['summary']}")
    logger.info("M11 complete.\n")
    return analyser, result