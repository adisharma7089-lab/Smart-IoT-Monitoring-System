"""
modules/m3_maintenance/random_forest.py
M3 - Predictive Maintenance using Random Forest

IMPROVEMENT APPLIED:
  engineer_features() used pd.Series(sig).skew() and pd.Series(sig).kurtosis()
  inside a tight loop — constructing ~33,600 Series objects on a typical run.
  Replaced with scipy.stats.skew() / scipy.stats.kurtosis() which operate
  directly on numpy arrays and are 5-20x faster for small windows.

  If scipy is not available, falls back to the pandas approach with a warning.
"""

import numpy as np
import pandas as pd
import logging
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger("M3_Maintenance")

# IMPROVEMENT: try scipy first; fall back gracefully
try:
    from scipy.stats import skew as _scipy_skew, kurtosis as _scipy_kurt
    _USE_SCIPY = True
except ImportError:
    _USE_SCIPY = False
    logger.warning("scipy not found — using slower pd.Series fallback for skew/kurtosis. "
                   "Install with: pip install scipy")


def _skew(arr):
    return float(_scipy_skew(arr))          if _USE_SCIPY else float(pd.Series(arr).skew())

def _kurt(arr):
    return float(_scipy_kurt(arr, bias=False)) if _USE_SCIPY else float(pd.Series(arr).kurtosis())


def engineer_features(df, sensor_cols, window_size=50):
    """
    Extract statistical and frequency features from sensor windows.
    Features: mean, std, min, max, rms, peak-to-peak, skewness, kurtosis,
              FFT peak, FFT mean, dominant frequency.
    """
    records = []
    step    = window_size // 2

    for i in range(0, len(df) - window_size, step):
        window = df[sensor_cols].iloc[i:i + window_size]
        row    = {}
        for col in sensor_cols:
            sig = window[col].values
            row[f"{col}_mean"]   = sig.mean()
            row[f"{col}_std"]    = sig.std()
            row[f"{col}_min"]    = sig.min()
            row[f"{col}_max"]    = sig.max()
            row[f"{col}_rms"]    = np.sqrt(np.mean(sig ** 2))
            row[f"{col}_ptp"]    = sig.max() - sig.min()
            # IMPROVEMENT: scipy calls instead of pd.Series construction
            row[f"{col}_skew"]   = _skew(sig)
            row[f"{col}_kurt"]   = _kurt(sig)

            fft   = np.abs(np.fft.rfft(sig))
            freqs = np.fft.rfftfreq(len(sig))
            row[f"{col}_fft_peak"]      = fft.max()
            row[f"{col}_fft_mean"]      = fft.mean()
            row[f"{col}_dominant_freq"] = freqs[np.argmax(fft)]

        if "health_class" in df.columns:
            row["health_class"] = df["health_class"].iloc[i + window_size - 1]
        elif "RUL" in df.columns:
            rul = df["RUL"].iloc[i + window_size - 1]
            if rul <= 30:
                row["health_class"] = "Critical"
            elif rul <= 80:
                row["health_class"] = "Warning"
            else:
                row["health_class"] = "Healthy"
        records.append(row)

    return pd.DataFrame(records)


class MaintenanceClassifier:
    """
    Random Forest classifier for machine health state prediction.
    Provides feature importances for maintenance engineer insights.
    """

    def __init__(self, config):
        self.config  = config
        self.model   = RandomForestClassifier(
            n_estimators    = config.get("n_estimators", 200),
            max_depth       = config.get("max_depth", 15),
            min_samples_split = config.get("min_samples_split", 5),
            min_samples_leaf  = config.get("min_samples_leaf", 2),
            random_state    = config.get("random_state", 42),
            n_jobs          = -1,
            class_weight    = "balanced",
        )
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.classes       = config.get("classes", ["Healthy", "Warning", "Critical"])
        self.is_fitted     = False

    def fit(self, X, y):
        logger.info(f"Fitting Random Forest on {X.shape[0]} samples, {X.shape[1]} features...")
        self.feature_names = (list(X.columns) if isinstance(X, pd.DataFrame)
                              else [f"f{i}" for i in range(X.shape[1])])
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        y_enc = self.label_encoder.fit_transform(y)
        self.model.fit(X_arr, y_enc)
        self.is_fitted = True

        train_pred = self.model.predict(X_arr)
        train_f1   = f1_score(y_enc, train_pred, average="weighted")
        logger.info(f"Train weighted F1: {train_f1:.3f}")

        cv = StratifiedKFold(n_splits=self.config.get("cv_folds", 5), shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_arr, y_enc, cv=cv, scoring="f1_weighted", n_jobs=-1)
        logger.info(f"Cross-val F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        return self

    def predict(self, X):
        X_arr      = X.values if isinstance(X, pd.DataFrame) else X
        pred_enc   = self.model.predict(X_arr)
        pred_proba = self.model.predict_proba(X_arr)
        pred_labels = self.label_encoder.inverse_transform(pred_enc)
        return pred_labels, pred_proba

    def evaluate(self, X, y_true):
        pred_labels, pred_proba = self.predict(X)
        X_arr    = X.values if isinstance(X, pd.DataFrame) else X
        y_enc    = self.label_encoder.transform(y_true)
        pred_enc = self.label_encoder.transform(pred_labels)

        cm = confusion_matrix(y_enc, pred_enc)
        f1 = f1_score(y_enc, pred_enc, average="weighted")

        print("\nClassification Report (M3):")
        print(classification_report(y_true, pred_labels, target_names=self.label_encoder.classes_))

        return {
            "weighted_f1":      f1,
            "confusion_matrix": cm,
            "classes":          list(self.label_encoder.classes_),
        }

    def get_feature_importances(self, top_n=20):
        importances = self.model.feature_importances_
        idx = np.argsort(importances)[-top_n:]
        return np.array(self.feature_names)[idx], importances[idx]

    def save(self, path="outputs/models/m3_random_forest.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "model":         self.model,
            "label_encoder": self.label_encoder,
            "feature_names": self.feature_names,
        }, path)
        logger.info(f"M3 model saved to {path}")

    @classmethod
    def load(cls, path, config):
        obj  = cls(config)
        data = joblib.load(path)
        obj.model         = data["model"]
        obj.label_encoder = data["label_encoder"]
        obj.feature_names = data["feature_names"]
        obj.is_fitted     = True
        # Fixed: verify encoder classes match config — catches silent mis-mapping
        # if production data is missing a class at training time.
        expected = sorted(config["m3_maintenance"]["classes"])
        actual   = sorted(list(obj.label_encoder.classes_))
        assert actual == expected, (
            f"M3 load: label_encoder classes {actual} "
            f"don't match config classes {expected}. "
            "Re-train the model with a dataset that contains all classes."
        )
        return obj


def run_m3(config, df=None):
    from utils.data_utils import generate_cmapss_like_data
    from utils.plot_utils import plot_confusion_matrix, plot_feature_importances, save_plot
    from sklearn.model_selection import train_test_split

    logger.info("=" * 50)
    logger.info("MODULE 3: Predictive Maintenance (Random Forest)")
    logger.info("=" * 50)

    if df is None:
        logger.info("Generating CMAPSS-like engine data...")
        df = generate_cmapss_like_data(n_engines=80)

    sensor_cols = [f"s{i}" for i in range(1, 22)]
    logger.info("Engineering features from sensor windows...")
    feat_df = engineer_features(df, sensor_cols, window_size=30)
    feat_df = feat_df.dropna()

    target  = "health_class"
    X       = feat_df.drop(columns=[target])
    y       = feat_df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    clf     = MaintenanceClassifier(config["m3_maintenance"])
    clf.fit(X_train, y_train)
    # Store split data on clf so downstream modules (e.g. M9 SHAP) can reuse
    # the exact training/test sets without re-generating and re-splitting data.
    clf.X_train = X_train
    clf.X_test  = X_test
    metrics = clf.evaluate(X_test, y_test)

    classes    = metrics["classes"]
    fig1 = plot_confusion_matrix(metrics["confusion_matrix"], classes, "M3: Health State Confusion Matrix")
    save_plot(fig1, "m3_confusion_matrix.png")

    feat_names, importances = clf.get_feature_importances(top_n=15)
    fig2 = plot_feature_importances(importances, feat_names, title="M3: Top 15 Feature Importances")
    save_plot(fig2, "m3_feature_importances.png")

    clf.save()
    logger.info(f"M3 complete. Weighted F1: {metrics['weighted_f1']:.3f}\n")
    return clf, metrics