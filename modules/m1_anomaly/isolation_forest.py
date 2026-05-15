"""
modules/m1_anomaly/isolation_forest.py
M1 - Anomaly Detection using Isolation Forest
Detects anomalies in multivariate sensor streams without labelled data.
"""

import numpy as np
import pandas as pd
import logging
import os
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("M1_Anomaly")


class AnomalyDetector:
    """
    Isolation Forest-based anomaly detector for IoT sensor streams.
    Isolates outliers by recursively partitioning the feature space —
    anomalies require fewer splits to isolate.
    """

    def __init__(self, config):
        self.config = config
        self.model = IsolationForest(
            n_estimators=config.get("n_estimators", 100),
            contamination=config.get("contamination", 0.05),
            max_samples=config.get("max_samples", "auto"),
            random_state=config.get("random_state", 42),
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.threshold = None
        self.feature_names = None
        self.is_fitted = False

    def preprocess(self, df, sensor_cols):
        """Extract and scale sensor features."""
        self.feature_names = sensor_cols
        X = df[sensor_cols].values
        return X

    def fit(self, df, sensor_cols):
        """Fit Isolation Forest on normal sensor data."""
        logger.info("Fitting Isolation Forest...")
        X = self.preprocess(df, sensor_cols)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True

        # Compute scores on training data to set threshold
        scores = -self.model.score_samples(X_scaled)  # higher = more anomalous
        pct = self.config.get("threshold_percentile", 95)
        self.threshold = np.percentile(scores, pct)
        logger.info(f"Anomaly threshold set at {pct}th percentile: {self.threshold:.4f}")
        return self

    def predict(self, df, sensor_cols):
        """
        Predict anomaly labels and scores.
        Returns DataFrame with 'anomaly_score' and 'is_anomaly' columns.
        """
        assert self.is_fitted, "Model must be fitted before prediction."
        X = self.preprocess(df, sensor_cols)
        X_scaled = self.scaler.transform(X)

        scores = -self.model.score_samples(X_scaled)
        predictions = (scores > self.threshold).astype(int)

        result = df.copy()
        result["anomaly_score"] = scores
        result["is_anomaly"] = predictions
        return result

    def evaluate(self, df, sensor_cols, true_labels):
        """Evaluate against ground truth labels."""
        result = self.predict(df, sensor_cols)
        scores = result["anomaly_score"].values
        preds = result["is_anomaly"].values

        metrics = {
            "f1": f1_score(true_labels, preds, zero_division=0),
            "roc_auc": roc_auc_score(true_labels, scores),
            "n_anomalies_detected": int(preds.sum()),
            "n_true_anomalies": int(true_labels.sum()),
            "threshold": self.threshold
        }
        logger.info(f"M1 Evaluation: F1={metrics['f1']:.3f}, AUC={metrics['roc_auc']:.3f}")
        print("\nClassification Report:")
        print(classification_report(true_labels, preds, target_names=["Normal", "Anomaly"]))
        return metrics

    def save(self, path="outputs/models/m1_isolation_forest.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "threshold": self.threshold, "features": self.feature_names}, path)
        logger.info(f"M1 model saved to {path}")

    @classmethod
    def load(cls, path, config):
        obj = cls(config)
        data = joblib.load(path)
        obj.model = data["model"]; obj.scaler = data["scaler"]
        obj.threshold = data["threshold"]; obj.feature_names = data["features"]
        obj.is_fitted = True
        return obj


def run_m1(config, df=None):
    """End-to-end M1 pipeline."""
    from utils.data_utils import generate_synthetic_sensor_data
    from utils.plot_utils import plot_sensor_signals, plot_anomaly_scores, save_plot

    logger.info("="*50)
    logger.info("MODULE 1: Anomaly Detection (Isolation Forest)")
    logger.info("="*50)

    if df is None:
        logger.info("Generating synthetic sensor data...")
        df = generate_synthetic_sensor_data(n_samples=3000)

    sensor_cols = ["temp_1", "temp_2", "vib_1", "vib_2", "pressure_1", "pressure_2", "current_1", "current_2"]
    true_labels = df["label"].values if "label" in df.columns else None

    # Split first, then train only on clean (label==0) samples so the
    # Isolation Forest sees genuine normal operation — not injected anomalies.
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

    if "label" in train_df.columns:
        train_clean = train_df[train_df["label"] == 0]
        logger.info(
            f"Filtering training set to clean samples: "
            f"{len(train_clean)}/{len(train_df)} rows retained "
            f"({len(train_df) - len(train_clean)} anomalies excluded)."
        )
    else:
        train_clean = train_df
        logger.warning("No 'label' column found; training on all data (cannot filter anomalies).")

    detector = AnomalyDetector(config["m1_anomaly"])
    detector.fit(train_clean, sensor_cols)

    result_df = detector.predict(test_df, sensor_cols)

    # Plots
    fig1 = plot_sensor_signals(result_df, sensor_cols[:4], anomaly_col="is_anomaly",
                                title="M1: Sensor Signals with Detected Anomalies")
    save_plot(fig1, "m1_sensor_signals.png")

    fig2 = plot_anomaly_scores(result_df["anomaly_score"].values, detector.threshold,
                                labels=test_df["label"].values if true_labels is not None else None,
                                title="M1: Isolation Forest Anomaly Scores")
    save_plot(fig2, "m1_anomaly_scores.png")

    metrics = {}
    if true_labels is not None:
        metrics = detector.evaluate(test_df, sensor_cols, test_df["label"].values)

    detector.save()
    logger.info("M1 complete.\n")
    return detector, result_df, metrics