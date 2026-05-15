"""
modules/m12_energy/energy_oee.py
M12 — Energy Efficiency & Overall Equipment Effectiveness (OEE)
Computes real-time OEE (Availability × Performance × Quality) and an
Energy Efficiency Index (EEI) from sensor readings and machine nameplate data.
No labelled training data required — physics-based analytical model.
"""

import numpy as np
import logging
import os
import json

logger = logging.getLogger("M12_Energy")


# ── Default nameplate / nominal parameters ────────────────────────────────────
DEFAULT_NAMEPLATE = {
    "nominal_current_A":  10.0,
    "nominal_voltage_V":  415.0,
    "power_factor":       0.85,
    "nominal_rpm":        1500,
    "phases":             3,           # 3-phase motor
    "thermal_warn_C":     70,          # °C above which derating begins
    "thermal_slope":      0.015,       # derating per °C above warn
    "overload_threshold": 1.1,         # load factor above which quality drops
}


class EnergyOEEAnalyser:
    """
    Physics-based energy and OEE analyser.

    Parameters derived from motor nameplate (set via config or defaults).
    `fit()` is optional — used to calibrate thermal baseline from
    historical data if available.

    Outputs
    -------
    OEE % = Availability × Performance × Quality
    EEI   = 0-100 index (higher = more efficient)
    """

    def __init__(self, config: dict = None):
        cfg = (config or {}).get("m12_energy", config or {})
        np_data = cfg.get("nameplate", DEFAULT_NAMEPLATE)
        self.nominal_current  = np_data.get("nominal_current_A",  DEFAULT_NAMEPLATE["nominal_current_A"])
        self.nominal_voltage  = np_data.get("nominal_voltage_V",  DEFAULT_NAMEPLATE["nominal_voltage_V"])
        self.power_factor     = np_data.get("power_factor",       DEFAULT_NAMEPLATE["power_factor"])
        self.nominal_rpm      = np_data.get("nominal_rpm",        DEFAULT_NAMEPLATE["nominal_rpm"])
        self.phases           = np_data.get("phases",             DEFAULT_NAMEPLATE["phases"])
        self.thermal_warn_C   = np_data.get("thermal_warn_C",     DEFAULT_NAMEPLATE["thermal_warn_C"])
        self.thermal_slope    = np_data.get("thermal_slope",      DEFAULT_NAMEPLATE["thermal_slope"])
        self.overload_thresh  = np_data.get("overload_threshold", DEFAULT_NAMEPLATE["overload_threshold"])

        # Phase multiplier (√3 for 3-phase)
        self.phase_mult = np.sqrt(3) if self.phases == 3 else 1.0  # Fixed: √3 is a physics constant, not √(phases)

        # Calibrated thermal offset from fit()
        self.thermal_offset_C = 0.0
        self.is_fitted        = False

    # ── Optional fit on historical data ───────────────────────────────────────
    def fit(self, df, temp_cols: list = None):
        """
        Calibrate the thermal warn point from historical normal-operation data.
        Uses the 95th-percentile average temperature as a more accurate
        thermal baseline than a fixed default.
        """
        temp_cols = temp_cols or ["temp_1", "temp_2"]
        available = [c for c in temp_cols if c in df.columns]
        if not available:
            logger.warning("M12 fit: no temperature columns found — using defaults.")
            return self

        avg_temps = df[available].mean(axis=1)
        p95       = float(np.percentile(avg_temps, 95))
        # Adjust warn threshold: learned baseline + 10 °C headroom
        self.thermal_offset_C = max(0.0, p95 + 10 - self.thermal_warn_C)
        self.is_fitted = True
        logger.info(f"M12 thermal baseline calibrated: offset={self.thermal_offset_C:.2f} °C")
        return self

    # ── Compute OEE + EEI for one reading ─────────────────────────────────────
    def analyse(self, sensors: dict, rpm: float) -> dict:
        """
        Compute OEE and EEI from a sensor reading dict.

        Parameters
        ----------
        sensors : dict  — must contain current_1, current_2, temp_1, temp_2
        rpm     : float — measured shaft speed

        Returns
        -------
        dict with oee_pct, energy_efficiency_index, recommendations, etc.
        """
        i1   = float(sensors.get("current_1", self.nominal_current))
        i2   = float(sensors.get("current_2", self.nominal_current * 0.95))
        t1   = float(sensors.get("temp_1", 60))
        t2   = float(sensors.get("temp_2", 55))
        rpm  = float(rpm)

        avg_current = (i1 + i2) / 2
        avg_temp    = (t1 + t2) / 2

        # ── Power ──────────────────────────────────────────────────────────────
        apparent_power = self.nominal_voltage * avg_current * self.phase_mult
        active_power   = apparent_power * self.power_factor
        nominal_power  = (self.nominal_voltage * self.nominal_current
                          * self.phase_mult * self.power_factor)

        # ── Thermal derating ───────────────────────────────────────────────────
        effective_warn  = self.thermal_warn_C + self.thermal_offset_C
        thermal_derate  = max(0.0, min(1.0, 1.0 - (avg_temp - effective_warn)
                                       * self.thermal_slope))

        # ── Load factor ────────────────────────────────────────────────────────
        load_factor = min(avg_current / max(self.nominal_current, 1e-6), 1.5)

        # ── OEE components ─────────────────────────────────────────────────────
        availability = round(min(1.0, thermal_derate + 0.05), 4)

        speed_ratio  = min(rpm / max(self.nominal_rpm, 1), 1.0)
        performance  = round(speed_ratio * min(1.0, 1.0 / max(load_factor, 0.5)), 4)

        quality      = round(max(0.5, 1.0 - abs(load_factor - 1.0) * 0.3), 4)

        oee = round(availability * performance * quality * 100, 2)

        # ── Energy Efficiency Index ────────────────────────────────────────────
        eei = round(
            min(100, (nominal_power / max(active_power, 1)) * 100 * thermal_derate),
            2,
        )

        oee_class = (
            "World Class" if oee >= 85 else
            "Good"        if oee >= 65 else
            "Fair"        if oee >= 45 else
            "Poor"
        )
        eei_class = (
            "Excellent"   if eei >= 90 else
            "Good"        if eei >= 75 else
            "Fair"        if eei >= 55 else
            "Inefficient"
        )

        if oee >= 65 and eei >= 75:
            recommendation = "Machine operating efficiently."
        elif thermal_derate < 0.85:
            recommendation = "Thermal derating detected — check cooling system."
        elif load_factor > self.overload_thresh:
            recommendation = "Machine running above rated load — reduce throughput."
        else:
            recommendation = "Performance below target — inspect drive and mechanical system."

        return {
            "active_power_kw":       round(active_power / 1000, 3),
            "nominal_power_kw":      round(nominal_power / 1000, 3),
            "load_factor":           round(load_factor, 3),
            "thermal_derate_pct":    round((1 - thermal_derate) * 100, 1),
            "oee_pct":               oee,
            "oee_class":             oee_class,
            "oee_availability":      round(availability * 100, 1),
            "oee_performance":       round(performance  * 100, 1),
            "oee_quality":           round(quality      * 100, 1),
            "energy_efficiency_index": eei,
            "eei_class":             eei_class,
            "recommendation":        recommendation,
        }

    # ── Persist calibration ────────────────────────────────────────────────────
    def save(self, path: str = "outputs/models/m12_energy_calibration.json"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "thermal_offset_C": self.thermal_offset_C,
            "is_fitted":        self.is_fitted,
            "nameplate": {
                "nominal_current_A": self.nominal_current,
                "nominal_voltage_V": self.nominal_voltage,
                "power_factor":      self.power_factor,
                "nominal_rpm":       self.nominal_rpm,
                "phases":            self.phases,
                "thermal_warn_C":    self.thermal_warn_C,
                "thermal_slope":     self.thermal_slope,
                "overload_threshold": self.overload_thresh,
            },
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"M12 calibration saved → {path}")

    @classmethod
    def load(cls, path: str, config: dict = None):
        obj = cls(config)
        with open(path) as f:
            data = json.load(f)
        obj.thermal_offset_C = data.get("thermal_offset_C", 0.0)
        obj.is_fitted        = data.get("is_fitted", True)
        np_data              = data.get("nameplate", {})
        for attr, key in [
            ("nominal_current", "nominal_current_A"),
            ("nominal_voltage", "nominal_voltage_V"),
            ("power_factor",    "power_factor"),
            ("nominal_rpm",     "nominal_rpm"),
            ("phases",          "phases"),
            ("thermal_warn_C",  "thermal_warn_C"),
            ("thermal_slope",   "thermal_slope"),
            ("overload_thresh", "overload_threshold"),
        ]:
            if key in np_data:
                setattr(obj, attr, np_data[key])
        logger.info(f"M12 calibration loaded ← {path}")
        return obj


# ── Standalone pipeline entry point ──────────────────────────────────────────
def run_m12(config: dict, df=None):
    logger.info("=" * 50)
    logger.info("MODULE 12: Energy Efficiency & OEE")
    logger.info("=" * 50)

    analyser = EnergyOEEAnalyser(config)

    if df is not None:
        analyser.fit(df)
        analyser.save()

    sample = {
        "temp_1": 62, "temp_2": 58,
        "current_1": 10.2, "current_2": 9.8,
        "pressure_1": 101, "pressure_2": 97,
        "vib_1": 1.8, "vib_2": 1.5,
    }
    result = analyser.analyse(sample, rpm=1500)
    logger.info(f"M12 result — OEE={result['oee_pct']}% ({result['oee_class']}), "
                f"EEI={result['energy_efficiency_index']}")
    logger.info("M12 complete.\n")
    return analyser, result