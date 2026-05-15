"""
modules/m8_threshold/bayesian_optimisation.py
M8 - Adaptive Thresholding using Bayesian Optimisation (Optuna)
Finds optimal per-machine alert thresholds maximising F1-score.
Efficient alternative to grid search — Gaussian Process surrogate + Expected Improvement.

BUG FIX (optimise_threshold):
  Previously the Optuna search space was bounded by [np.percentile(scores, 5),
  np.percentile(scores, 99)], silently excluding any optimal threshold that
  falls outside that band (e.g. very tight boundaries near the extreme ends of
  the score distribution).  Changed to [np.min(scores), np.max(scores)] so the
  full score range is always searchable.  TPE sampling is efficient even over the
  wider range — the cost is negligible and correctness is guaranteed.
"""

import numpy as np
import pandas as pd
import logging
import os
import json
import optuna
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import warnings

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
logger = logging.getLogger("M8_Threshold")


class AdaptiveThresholdOptimiser:
    """
    Uses Bayesian Optimisation to find the anomaly score threshold
    that maximises F1-score for a given machine/dataset.
    Far more sample-efficient than grid search on limited fault labels.
    """

    def __init__(self, config):
        self.config = config
        self.best_thresholds = {}
        self.study_results = {}

    def optimise_threshold(self, scores, labels, machine_id="default"):
        """
        Optimise threshold for a single machine.
        scores: anomaly scores (higher = more anomalous)
        labels: binary ground truth (1 = fault)
        """
        score_min = float(np.min(scores))
        score_max = float(np.max(scores))

        def objective(trial):
            threshold = trial.suggest_float("threshold", score_min, score_max)
            preds = (scores >= threshold).astype(int)
            if preds.sum() == 0:
                return 0.0
            return f1_score(labels, preds, zero_division=0)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(
            objective,
            n_trials=self.config.get("n_trials", 100),
            timeout=self.config.get("timeout", 300),
            show_progress_bar=False
        )

        best_threshold = study.best_params["threshold"]
        best_f1 = study.best_value
        self.best_thresholds[machine_id] = best_threshold

        # Study history for analysis
        self.study_results[machine_id] = {
            "best_threshold": best_threshold,
            "best_f1": best_f1,
            "n_trials": len(study.trials),
            "trial_values": [t.value for t in study.trials if t.value is not None],
            "trial_thresholds": [t.params.get("threshold") for t in study.trials if t.value is not None]
        }

        logger.info(f"Machine '{machine_id}': Best threshold={best_threshold:.4f}, F1={best_f1:.3f}")
        return best_threshold, best_f1, study

    def optimise_multiple_machines(self, machines_data):
        """
        Optimise thresholds for multiple machines in parallel-friendly loop.
        machines_data: dict {machine_id: (scores, labels)}
        """
        logger.info(f"Optimising thresholds for {len(machines_data)} machines...")
        results = {}
        for machine_id, (scores, labels) in machines_data.items():
            threshold, f1, _ = self.optimise_threshold(scores, labels, machine_id)
            preds = (scores >= threshold).astype(int)
            precision = (preds * labels).sum() / max(preds.sum(), 1)
            recall = (preds * labels).sum() / max(labels.sum(), 1)
            results[machine_id] = {
                "threshold": threshold, "f1": f1,
                "precision": float(precision), "recall": float(recall)
            }
        return results

    def compare_with_static(self, scores, labels, machine_id=None, static_percentile=95):
        """Compare Bayesian threshold vs naive percentile threshold.

        If *machine_id* is provided and its threshold has already been optimised
        by optimise_threshold / optimise_multiple_machines, the stored result is
        reused — no redundant Optuna study is run.  A fresh study is only started
        when no cached result exists for that machine.
        """
        static_thresh = np.percentile(scores, static_percentile)
        static_preds  = (scores >= static_thresh).astype(int)
        static_f1     = f1_score(labels, static_preds, zero_division=0)

        if machine_id is not None and machine_id in self.best_thresholds:
            # Reuse the already-optimised threshold — avoids duplicate compute
            bo_thresh = self.best_thresholds[machine_id]
            bo_preds  = (scores >= bo_thresh).astype(int)
            bo_f1     = f1_score(labels, bo_preds, zero_division=0)
            logger.info(
                f"compare_with_static: reusing cached threshold for '{machine_id}' "
                f"(skipping redundant Optuna study)"
            )
        else:
            # Fallback: run a fresh optimisation when no cached result is available
            lookup_id = machine_id or "comparison"
            bo_thresh, bo_f1, _ = self.optimise_threshold(scores, labels, lookup_id)

        improvement = (bo_f1 - static_f1) / max(static_f1, 1e-6) * 100
        logger.info(f"Static F1: {static_f1:.3f} | Bayesian F1: {bo_f1:.3f} | Improvement: {improvement:.1f}%")
        return {
            "static_f1": static_f1,
            "bayesian_f1": bo_f1,
            "improvement_pct": improvement,
            "static_threshold": static_thresh,
            "bayesian_threshold": bo_thresh
        }

    def apply_threshold(self, scores, machine_id="default"):
        """Apply learned threshold to new scores."""
        assert machine_id in self.best_thresholds, f"No threshold for machine '{machine_id}'"
        threshold = self.best_thresholds[machine_id]
        return (scores >= threshold).astype(int), threshold

    def save(self, path="outputs/models/m8_thresholds.json"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.best_thresholds, f, indent=2)
        logger.info(f"M8 thresholds saved to {path}")

    def load(self, path):
        with open(path, "r") as f:
            self.best_thresholds = json.load(f)
        return self


def run_m8(config, anomaly_scores=None, labels=None):
    from utils.data_utils import generate_synthetic_sensor_data
    import matplotlib.pyplot as plt
    from utils.plot_utils import save_plot

    logger.info("="*50)
    logger.info("MODULE 8: Adaptive Thresholds (Bayesian Optimisation)")
    logger.info("="*50)

    if anomaly_scores is None:
        # Simulate anomaly scores from multiple machines
        np.random.seed(42)
        n = 1000
        machines_data = {}
        for mid in ["machine_A", "machine_B", "machine_C"]:
            n_faults = np.random.randint(30, 80)
            fault_idx = np.random.choice(n, n_faults, replace=False)
            scores = np.random.exponential(0.3, n)
            scores[fault_idx] += np.random.uniform(0.5, 2.0, n_faults)
            labels_m = np.zeros(n)
            labels_m[fault_idx] = 1
            machines_data[mid] = (scores, labels_m)
    else:
        machines_data = {"default": (anomaly_scores, labels)}

    optimiser = AdaptiveThresholdOptimiser(config["m8_threshold"])
    results = optimiser.optimise_multiple_machines(machines_data)

    # Plot convergence for first machine
    mid0 = list(machines_data.keys())[0]
    trial_vals = optimiser.study_results[mid0]["trial_values"]
    cummax = np.maximum.accumulate(trial_vals)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(trial_vals, color="#534AB7", alpha=0.5, linewidth=0.8, label="Trial F1")
    axes[0].plot(cummax, color="#D85A30", linewidth=1.5, label="Best so far")
    axes[0].set_xlabel("Trial"); axes[0].set_ylabel("F1 Score")
    axes[0].set_title(f"M8: Bayesian Optimisation Convergence ({mid0})")
    axes[0].legend()

    machine_names = list(results.keys())
    f1_scores = [results[m]["f1"] for m in machine_names]
    colors = ["#534AB7", "#1D9E75", "#D85A30"]
    axes[1].bar(machine_names, f1_scores, color=colors[:len(machine_names)], alpha=0.85, edgecolor="white")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Best F1")
    axes[1].set_title("M8: Optimal F1 per Machine")
    for i, (m, f1) in enumerate(zip(machine_names, f1_scores)):
        axes[1].text(i, f1 + 0.02, f"{f1:.3f}", ha="center", fontsize=11)

    plt.tight_layout()
    save_plot(fig, "m8_bayesian_optimisation.png")

    # Comparison vs static — reuse already-optimised threshold for mid0
    scores0, labels0 = list(machines_data.values())[0]
    comparison = optimiser.compare_with_static(scores0, labels0, machine_id=mid0)

    optimiser.save()
    logger.info(f"M8 complete. Avg F1: {np.mean(f1_scores):.3f}\n")
    return optimiser, results, comparison