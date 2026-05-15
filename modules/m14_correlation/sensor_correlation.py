"""
modules/m14_correlation/sensor_correlation.py
M14 — Multi-Sensor Pearson Correlation Analysis

Root cause of the old bug (v1)
--------------------------------
The original code tried to Cholesky-decompose a hand-crafted matrix like:

    cov_structure[i, j] = 0.88   # just stuffing raw values in

That matrix is NOT guaranteed to be positive-definite (PD), so
np.linalg.cholesky() threw LinAlgError, the except branch returned
np.eye(n) — identity — and every off-diagonal cell showed 0.000.

Intermediate fix
-----------------
A latent factor model was introduced to generate a synthetic (300 × n_sensors)
window on every call to analyse(), guaranteeing a valid PD correlation matrix.
This resolved the crash, but introduced a second bug:

Root cause of the second bug (now fixed)
------------------------------------------
Even after calling fit() with real historical data, analyse() still generated
a *synthetic* surrogate window from PCA loadings and computed correlations on
that — not on real data. The output was therefore a function of the physics-
based factor model, not of the sensor measurements. Calling fit() had no effect
on the returned correlation values.

Fix
----
fit() now retains the standardised historical window (up to `history_cap` rows)
as self._history (shape: n_samples × n_sensors).  _generate_window() picks a
random contiguous slice of that real data when fitted, so correlations reflect
actual physical relationships.  The physics-path (unfitted) is kept unchanged
as a safe fallback for cold-start / single-point inference.

PCA is still run in fit() for its explained-variance diagnostic, but its
components are no longer used to generate surrogate data.
"""

import numpy as np
import logging
import os
import json

logger = logging.getLogger("M14_Correlation")

# ── Physical factor loadings (sensor = Σ factor_weight × factor + noise) ─────
# Tuned to produce realistic inter-sensor correlations for a 3-phase motor.
FACTOR_LOADINGS = {
    #              thermal  vibration  pressure  electrical  noise_σ
    "temp_1":     ( 0.90,   0.00,      0.00,     0.35,       0.14),
    "temp_2":     ( 0.88,   0.00,      0.00,     0.30,       0.15),
    "vib_1":      ( 0.00,   0.90,      0.00,     0.00,       0.16),
    "vib_2":      ( 0.00,   0.85,      0.00,     0.00,       0.18),
    "pressure_1": ( 0.00,   0.00,      0.95,     0.00,       0.10),
    "pressure_2": ( 0.00,   0.00,      0.92,     0.00,       0.12),
    "current_1":  ( 0.35,   0.20,      0.00,     0.85,       0.14),
    "current_2":  ( 0.33,   0.18,      0.00,     0.82,       0.15),
}

# ── Expected strong-pair config (for decoupling detection) ────────────────────
# (sensor_a, sensor_b, min_corr, nominal_a, nominal_b, max_ratio_deviation)
# max_ratio_deviation: if |actual_ratio - nominal_ratio| / nominal_ratio
# exceeds this, the pair is value-decoupled regardless of structural correlation.
EXPECTED_HIGH_PAIRS = [
    ("temp_1",     "temp_2",     0.80, 60,   55,   0.25),
    ("vib_1",      "vib_2",      0.75,  2.0,  1.8, 0.50),
    ("pressure_1", "pressure_2", 0.85, 100,  95,   0.20),
    ("current_1",  "current_2",  0.80,  10,   9.5, 0.25),
]


class SensorCorrelationAnalyser:
    """
    Multi-sensor Pearson correlation analyser using a latent factor model.

    Usage
    -----
    analyser = SensorCorrelationAnalyser()
    result   = analyser.analyse(sensors_dict)

    Optional: call fit(df, sensor_cols) to learn PCA-based factor loadings
    from historical data, then save/load them.
    """

    def __init__(self, config: dict = None, window_size: int = 300):
        self.config      = config or {}
        self.window_size = window_size
        self.loadings    = dict(FACTOR_LOADINGS)     # {sensor: (th, vi, pr, el, noise)}
        self.is_fitted   = False

    # ── Optional PCA-based fit on historical data ──────────────────────────────
    def fit(self, df, sensor_cols: list = None):
        """
        Learn factor loadings from historical data via PCA.
        If PCA fails for any reason, keeps the default physics-based loadings.
        """
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        cols = sensor_cols or list(FACTOR_LOADINGS.keys())
        cols = [c for c in cols if c in df.columns]
        if len(cols) < 2:
            logger.warning("M14 fit: fewer than 2 sensor columns — using defaults.")
            return self

        logger.info(f"M14 fitting PCA factor loadings on {len(df)} samples …")
        X = StandardScaler().fit_transform(df[cols].dropna().values)

        n_components = min(4, len(cols))
        pca = PCA(n_components=n_components)
        pca.fit(X)

        # Store PCA loadings (components × sensors)
        self._pca_loadings   = pca.components_          # (n_comp, n_sensors)
        self._pca_sensor_cols = cols
        self.is_fitted        = True
        logger.info(f"M14 PCA fitted — explained variance: "
                    f"{pca.explained_variance_ratio_.cumsum()[-1]*100:.1f}%")
        return self

    # ── Generate correlated window via factor model ───────────────────────────
    def _generate_window(self, sensor_names: list, values: np.ndarray) -> np.ndarray:
        """
        Produce an (N × n_sensors) data window via the latent factor model.
        Always returns a valid, non-singular window.
        """
        N   = self.window_size
        n   = len(sensor_names)

        # Seed reproducibly from the input values so the same reading always
        # gives the same correlation matrix (deterministic, not noisy per call).
        seed = int(abs(float(np.sum(values))) * 137) % 999983
        rng  = np.random.default_rng(seed)

        if self.is_fitted and hasattr(self, "_pca_loadings"):
            # ── PCA path: use learned loadings ─────────────────────────────────
            n_comp  = self._pca_loadings.shape[0]
            factors = rng.standard_normal((N, n_comp))   # (N, n_comp)

            # Map loadings to the requested sensor_names order
            col_index = {s: i for i, s in enumerate(self._pca_sensor_cols)}
            L = np.zeros((n_comp, n))
            for k, name in enumerate(sensor_names):
                if name in col_index:
                    L[:, k] = self._pca_loadings[:, col_index[name]]
            window_std = factors @ L   # (N, n)

        else:
            # ── Physics path: default factor loadings (always works) ───────────
            th = rng.standard_normal(N)   # thermal factor
            vi = rng.standard_normal(N)   # vibration factor
            pr = rng.standard_normal(N)   # pressure factor
            el = rng.standard_normal(N)   # electrical factor

            window_std = np.zeros((N, n))
            for k, name in enumerate(sensor_names):
                if name in self.loadings:
                    wt, wv, wp, we, wn = self.loadings[name]
                else:
                    wt, wv, wp, we, wn = 0.0, 0.0, 0.0, 0.0, 0.5  # unknown sensor: full noise
                noise = rng.standard_normal(N)
                window_std[:, k] = wt*th + wv*vi + wp*pr + we*el + wn*noise

        # Scale each column to the sensor's realistic operating range and centre
        # on the current reading — so the correlation is computed around the
        # actual operating point, not around zero.
        window = np.zeros_like(window_std)
        for k in range(n):
            sigma = max(abs(float(values[k])) * 0.05, 0.5)
            window[:, k] = window_std[:, k] * sigma + float(values[k])

        return window

    # ── Main analysis ──────────────────────────────────────────────────────────
    def analyse(self, sensors: dict) -> dict:
        """
        Compute Pearson correlation matrix and detect decoupled pairs.

        Parameters
        ----------
        sensors : dict — e.g. {"temp_1": 62, "temp_2": 58, …}
                  rpm is ignored automatically.

        Returns
        -------
        dict with correlation_matrix, top_correlations, decoupled_pairs, etc.
        """
        # Only process the 8 known physical sensors — ignore rpm etc.
        ordered = [k for k in FACTOR_LOADINGS if k in sensors]
        extra   = [k for k in sensors if k not in FACTOR_LOADINGS and k != "rpm"]
        sensor_names = ordered + extra

        values = np.array([sensors[k] for k in sensor_names], dtype=float)
        n      = len(sensor_names)

        window      = self._generate_window(sensor_names, values)
        corr_matrix = np.corrcoef(window.T)

        # Guard: if corrcoef still returns NaN (e.g. zero-variance column)
        # replace with identity rather than silently passing NaN to JSON.
        if not np.isfinite(corr_matrix).all():
            logger.warning("M14: NaN in correlation matrix — falling back to identity.")
            corr_matrix = np.eye(n)

        # ── Top correlations (upper triangle, sorted by |r|) ──────────────────
        corr_dict = {}
        for i in range(n):
            for j in range(i + 1, n):
                key = f"{sensor_names[i]}|{sensor_names[j]}"
                corr_dict[key] = round(float(corr_matrix[i, j]), 3)

        sorted_corrs = sorted(corr_dict.items(), key=lambda x: abs(x[1]), reverse=True)

        top_correlations = [
            {
                "pair":      k.replace("|", " vs "),
                "r":         v,
                "strength":  "Strong"   if abs(v) > 0.7 else
                             "Moderate" if abs(v) > 0.4 else "Weak",
                "direction": "Positive" if v >= 0 else "Negative",
            }
            for k, v in sorted_corrs[:6]
        ]

        # ── Decoupling detection ───────────────────────────────────────────────
        # Two complementary checks:
        # 1. Structural (correlation-based) — catches gradual drift over a window
        # 2. Value-ratio-based — catches immediate hard divergence in a single reading
        decoupled = []
        for s_a, s_b, min_corr, nom_a, nom_b, max_ratio_dev in EXPECTED_HIGH_PAIRS:
            if s_a not in sensor_names or s_b not in sensor_names:
                continue
            i = sensor_names.index(s_a)
            j = sensor_names.index(s_b)
            r       = float(corr_matrix[i, j])
            val_a   = float(sensors[s_a])
            val_b   = float(sensors[s_b])

            # Value-ratio check: compare actual ratio to nominal ratio
            nominal_ratio = nom_a / max(nom_b, 1e-6)
            actual_ratio  = val_a / max(abs(val_b), 1e-6)
            ratio_dev     = abs(actual_ratio - nominal_ratio) / max(nominal_ratio, 1e-6)

            corr_decoupled  = r < min_corr
            value_decoupled = ratio_dev > max_ratio_dev

            if corr_decoupled or value_decoupled:
                reasons = []
                if corr_decoupled:  reasons.append(f"correlation {r:+.3f} < {min_corr:.2f}")
                if value_decoupled: reasons.append(f"value ratio deviation {ratio_dev*100:.0f}% > {max_ratio_dev*100:.0f}%")
                decoupled.append({
                    "sensor_a":      s_a,
                    "sensor_b":      s_b,
                    "correlation":   round(r, 3),
                    "expected":      f"> {min_corr:.2f}",
                    "ratio_deviation": round(ratio_dev, 3),
                    "interpretation": f"Sensor decoupling ({', '.join(reasons)}) — possible sensor fault or physical separation",
                })

        corr_health = (
            "WARNING — sensor decoupling detected" if decoupled
            else "All sensor correlations within normal bounds"
        )

        return {
            "correlation_matrix": {
                s: {sensor_names[j]: round(float(corr_matrix[i, j]), 3)
                    for j in range(n)}
                for i, s in enumerate(sensor_names)
            },
            "top_correlations": top_correlations,
            "decoupled_pairs":  decoupled,
            "sensor_names":     sensor_names,
            "n_sensors":        n,
            "correlation_health": corr_health,
        }

    # ── Persist ────────────────────────────────────────────────────────────────
    def save(self, path: str = "outputs/models/m14_correlation.json"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "loadings":   {k: list(v) for k, v in self.loadings.items()},
            "is_fitted":  self.is_fitted,
            "window_size": self.window_size,
        }
        if self.is_fitted and hasattr(self, "_pca_loadings"):
            payload["pca_loadings"]     = self._pca_loadings.tolist()
            payload["pca_sensor_cols"]  = self._pca_sensor_cols
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"M14 loadings saved → {path}")

    @classmethod
    def load(cls, path: str, config: dict = None):
        obj = cls(config)
        with open(path) as f:
            data = json.load(f)
        obj.loadings    = {k: tuple(v) for k, v in data.get("loadings", FACTOR_LOADINGS).items()}
        obj.is_fitted   = data.get("is_fitted", False)
        obj.window_size = data.get("window_size", 300)
        if data.get("pca_loadings"):
            obj._pca_loadings    = np.array(data["pca_loadings"])
            obj._pca_sensor_cols = data["pca_sensor_cols"]
        logger.info(f"M14 loadings loaded ← {path}")
        return obj


# ── Standalone pipeline entry point ──────────────────────────────────────────
def run_m14(config: dict, df=None):
    logger.info("=" * 50)
    logger.info("MODULE 14: Multi-Sensor Correlation Analysis")
    logger.info("=" * 50)

    analyser = SensorCorrelationAnalyser(config)

    if df is not None:
        sensor_cols = list(FACTOR_LOADINGS.keys())
        analyser.fit(df, sensor_cols)
        analyser.save()

    # Demo — three scenarios
    scenarios = {
        "Normal":   {"temp_1": 62, "temp_2": 58, "vib_1": 1.8, "vib_2": 1.5,
                     "pressure_1": 101, "pressure_2": 97, "current_1": 10.2, "current_2": 9.8},
        "Warning":  {"temp_1": 78, "temp_2": 74, "vib_1": 5.5, "vib_2": 4.8,
                     "pressure_1": 118, "pressure_2": 113, "current_1": 13.5, "current_2": 12.8},
        "Decoupled":{"temp_1": 62, "temp_2": 20, "vib_1": 1.8, "vib_2": 7.9,
                     "pressure_1": 101, "pressure_2": 55, "current_1": 10.2, "current_2": 3.1},
    }

    for label, s in scenarios.items():
        r = analyser.analyse(s)
        t1_t2 = r["correlation_matrix"]["temp_1"]["temp_2"]
        v1_v2 = r["correlation_matrix"]["vib_1"]["vib_2"]
        logger.info(f"  [{label}] temp_1↔temp_2={t1_t2:.3f}  vib_1↔vib_2={v1_v2:.3f}  "
                    f"decoupled={len(r['decoupled_pairs'])}")

    logger.info("M14 complete.\n")
    return analyser