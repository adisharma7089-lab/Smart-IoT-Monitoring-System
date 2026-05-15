"""
utils/plot_utils.py
Shared plotting and visualisation utilities.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os


COLORS = {
    "primary": "#534AB7",
    "secondary": "#1D9E75",
    "accent": "#D85A30",
    "neutral": "#888780",
    "info": "#185FA5",
    "warning": "#BA7517",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "figure.facecolor": "white",
    "axes.facecolor": "#F9F9F9",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def save_plot(fig, filename, output_dir="outputs/plots"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"Plot saved: {path}")


def plot_sensor_signals(df, sensor_cols, anomaly_col=None, title="Sensor Signals", n_show=500):
    fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(14, 2.5 * len(sensor_cols)), sharex=True)
    if len(sensor_cols) == 1:
        axes = [axes]

    df_plot = df.iloc[:n_show]
    for ax, col in zip(axes, sensor_cols):
        ax.plot(df_plot.index, df_plot[col], color=COLORS["primary"], linewidth=0.8, label=col)
        if anomaly_col and anomaly_col in df_plot.columns:
            anom = df_plot[df_plot[anomaly_col] == 1]
            ax.scatter(anom.index, anom[col], color=COLORS["accent"], s=30, zorder=5, label="Anomaly")
        ax.set_ylabel(col, fontsize=9)
        ax.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlabel("Time Steps")
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


def plot_anomaly_scores(scores, threshold, labels=None, title="Anomaly Scores"):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(scores, color=COLORS["primary"], linewidth=0.8, label="Anomaly Score")
    ax.axhline(threshold, color=COLORS["accent"], linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.3f})")
    if labels is not None:
        anom_idx = np.where(labels == 1)[0]
        ax.scatter(anom_idx, scores[anom_idx], color=COLORS["accent"], s=20, zorder=5, label="True Anomaly")
    ax.set_xlabel("Sample"); ax.set_ylabel("Score")
    ax.set_title(title); ax.legend()
    plt.tight_layout()
    return fig


def plot_reconstruction(original, reconstructed, n_show=200, title="Autoencoder Reconstruction"):
    fig, axes = plt.subplots(2, 1, figsize=(14, 6))
    t = np.arange(n_show)
    axes[0].plot(t, original[:n_show, 0], color=COLORS["primary"], linewidth=0.8, label="Original")
    axes[0].plot(t, reconstructed[:n_show, 0], color=COLORS["accent"], linewidth=0.8, linestyle="--", label="Reconstructed")
    axes[0].set_title("Signal vs Reconstruction"); axes[0].legend()

    error = np.mean((original - reconstructed) ** 2, axis=1)
    axes[1].plot(error[:n_show], color=COLORS["warning"], linewidth=0.8, label="Reconstruction Error")
    axes[1].set_title("Reconstruction Error"); axes[1].legend()
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_training_curves(train_losses, val_losses, title="Training Curves"):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_losses, color=COLORS["primary"], label="Train Loss")
    ax.plot(val_losses, color=COLORS["accent"], label="Val Loss", linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(title); ax.legend()
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig


def plot_rul_predictions(actual, predicted, title="RUL Predictions vs Actual"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(actual, predicted, color=COLORS["primary"], alpha=0.4, s=15)
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axes[0].plot(lims, lims, color=COLORS["accent"], linestyle="--", linewidth=1.5, label="Perfect")
    axes[0].set_xlabel("Actual RUL"); axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title("Scatter: Actual vs Predicted"); axes[0].legend()

    errors = predicted - actual
    axes[1].hist(errors, bins=40, color=COLORS["primary"], alpha=0.7, edgecolor="white")
    axes[1].axvline(0, color=COLORS["accent"], linestyle="--")
    axes[1].set_xlabel("Prediction Error"); axes[1].set_ylabel("Count")
    axes[1].set_title("Error Distribution")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_feature_importances(importances, feature_names, top_n=15, title="Feature Importances"):
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(idx)), importances[idx], color=COLORS["primary"], alpha=0.85)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx], fontsize=9)
    ax.set_xlabel("Importance"); ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_forecast(actual, predicted, lower=None, upper=None, title="Load Forecast"):
    fig, ax = plt.subplots(figsize=(14, 5))
    t = np.arange(len(actual))
    ax.plot(t, actual, color=COLORS["primary"], linewidth=1, label="Actual")
    ax.plot(t, predicted, color=COLORS["accent"], linewidth=1, linestyle="--", label="Predicted")
    if lower is not None and upper is not None:
        ax.fill_between(t, lower, upper, alpha=0.2, color=COLORS["accent"], label="90% CI")
    ax.set_xlabel("Time Steps"); ax.set_ylabel("Load")
    ax.set_title(title); ax.legend()
    plt.tight_layout()
    return fig
