"""
modules/m5_fusion/kalman_gru.py
M5 - Sensor Fusion using Kalman Filter + GRU

BUG FIX:
  The previous version saved the Kalman filter state at the END of fit(),
  i.e. after processing the entire training sequence.  Restoring that stale
  state in load() and then calling fuse() on new data meant the filter
  continued from a training-data-derived x/P, producing wrong prior
  predictions and corrupted innovations for every inference window.

  Fix: KalmanSensorFusion now stores its initial noise parameters (Q, R, P0)
  and exposes reset_state() which returns the filter to a clean t=0 state.
  fuse() calls reset_state() before processing each new sequence, so it
  always starts from a neutral initialisation regardless of prior fit() or
  load() calls.  save() persists the noise params (not the post-training
  state) so load() can reconstruct an identical clean filter.
"""

import numpy as np
import torch
import torch.nn as nn
import logging
import os
from filterpy.kalman import KalmanFilter

logger = logging.getLogger("M5_Fusion")


class KalmanSensorFusion:
    """
    Kalman Filter for linear multi-sensor state estimation.
    Handles missing sensors and measurement noise.
    """

    def __init__(self, dim_x, dim_z, process_noise=0.01, measurement_noise=0.1):
        self.dim_x             = dim_x
        self.dim_z             = dim_z
        self.process_noise     = process_noise
        self.measurement_noise = measurement_noise
        self._init_filter()

    def _init_filter(self):
        """Create (or reset) the KalmanFilter to its clean t=0 state."""
        self.kf   = KalmanFilter(dim_x=self.dim_x, dim_z=self.dim_z)
        self.kf.F = np.eye(self.dim_x)
        self.kf.H = np.eye(self.dim_z, self.dim_x)
        self.kf.Q = np.eye(self.dim_x) * self.process_noise
        self.kf.R = np.eye(self.dim_z) * self.measurement_noise
        self.kf.P = np.eye(self.dim_x) * 10.0
        self.kf.x = np.zeros((self.dim_x, 1))

    def reset_state(self):
        """Reset to the clean initial state before processing a new sequence."""
        self._init_filter()

    def filter_sequence(self, measurements):
        filtered, innovations = [], []
        for z in measurements:
            self.kf.predict()
            z_arr      = np.array(z).reshape(-1, 1)
            innovation = z_arr - self.kf.H @ self.kf.x
            self.kf.update(z_arr)
            filtered.append(self.kf.x.flatten().copy())
            innovations.append(innovation.flatten().copy())
        return np.array(filtered), np.array(innovations)

    def get_noise_params(self) -> dict:
        """Return the noise hyperparameters needed to reconstruct this filter."""
        return {
            "dim_x":             self.dim_x,
            "dim_z":             self.dim_z,
            "process_noise":     self.process_noise,
            "measurement_noise": self.measurement_noise,
        }


class GRUResidualCorrector(nn.Module):
    """
    GRU network that learns non-linear corrections on Kalman residuals.
    """

    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc  = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out)


class HybridFusionModel:
    """
    Combined Kalman + GRU fusion pipeline.
    Step 1: Kalman Filter provides linear state estimates + innovations.
    Step 2: GRU learns non-linear corrections from innovations.
    """

    def __init__(self, config, n_sensors, device=None):
        self.config   = config
        self.n_sensors = n_sensors
        self.device   = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.kalman = KalmanSensorFusion(
            dim_x=n_sensors, dim_z=n_sensors,
            process_noise=config["process_noise"],
            measurement_noise=config["measurement_noise"],
        )

        gru_input_size = n_sensors * 2
        self.gru = GRUResidualCorrector(
            input_size  = gru_input_size,
            hidden_size = config["gru_hidden"],
            num_layers  = config["gru_layers"],
            output_size = n_sensors,
            dropout     = 0.2,
        ).to(self.device)

        self.optimizer   = torch.optim.Adam(self.gru.parameters(), lr=config["learning_rate"])
        self.criterion   = nn.MSELoss()
        self.train_losses = []

    def fit(self, measurements, clean_targets):
        logger.info("Step 1: Applying Kalman Filter...")
        kalman_estimates, innovations = self.kalman.filter_sequence(measurements)

        window_size = self.config.get("window_size", 30)
        gru_input   = np.concatenate([measurements, innovations], axis=1)

        X_windows, y_windows = [], []
        for i in range(len(gru_input) - window_size):
            X_windows.append(gru_input[i:i + window_size])
            y_windows.append(clean_targets[i:i + window_size])

        X = torch.tensor(np.array(X_windows, dtype=np.float32)).to(self.device)
        y = torch.tensor(np.array(y_windows, dtype=np.float32)).to(self.device)

        logger.info(f"Step 2: Training GRU corrector on {self.device}...")
        epochs     = self.config["epochs"]
        batch_size = self.config["batch_size"]

        for epoch in range(epochs):
            self.gru.train()
            perm       = torch.randperm(len(X))
            epoch_loss = 0.0
            for i in range(0, len(X), batch_size):
                idx  = perm[i:i + batch_size]
                X_b, y_b = X[idx], y[idx]
                self.optimizer.zero_grad()
                pred = self.gru(X_b)
                loss = self.criterion(pred, y_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self.gru.parameters(), 1.0)
                self.optimizer.step()
                epoch_loss += loss.item()
            self.train_losses.append(epoch_loss / max(1, len(X) // batch_size))
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{epochs}] Loss: {self.train_losses[-1]:.5f}")

    def fuse(self, measurements):
        # Reset to clean t=0 before processing so inference never inherits
        # state from a prior fit() or a previous fuse() call.
        self.kalman.reset_state()
        kalman_estimates, innovations = self.kalman.filter_sequence(measurements)
        gru_input   = np.concatenate([measurements, innovations], axis=1)
        window_size = self.config.get("window_size", 30)
        fused       = []

        self.gru.eval()
        with torch.no_grad():
            for i in range(len(gru_input) - window_size + 1):
                window       = torch.tensor(gru_input[i:i + window_size],
                                            dtype=torch.float32).unsqueeze(0).to(self.device)
                correction   = self.gru(window)[0, -1].cpu().numpy()
                kalman_state = kalman_estimates[i + window_size - 1]
                fused.append(kalman_state + correction)

        return np.array(fused)

    def save(self, path="outputs/models/m5_fusion_gru.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "gru_state":        self.gru.state_dict(),
            "config":           self.config,
            "n_sensors":        self.n_sensors,
            # Store noise hyperparameters so load() can reconstruct a clean
            # filter — NOT the post-training x/P state, which is wrong to
            # restore at the start of a new inference sequence.
            "kalman_noise_params": self.kalman.get_noise_params(),
        }, path)
        logger.info(f"M5 model saved to {path}")

    @classmethod
    def load(cls, path, device=None):
        checkpoint = torch.load(path, map_location=device or "cpu")
        config     = checkpoint["config"]
        n_sensors  = checkpoint["n_sensors"]
        obj        = cls(config, n_sensors, device)
        obj.gru.load_state_dict(checkpoint["gru_state"])
        obj.gru.eval()
        # Reconstruct the Kalman filter from saved noise params so it starts
        # in a clean t=0 state.  (Restoring a post-training x/P here was the
        # bug: fuse() would inherit stale training-sequence state.)
        if "kalman_noise_params" in checkpoint:
            p = checkpoint["kalman_noise_params"]
            obj.kalman = KalmanSensorFusion(
                dim_x=p["dim_x"], dim_z=p["dim_z"],
                process_noise=p["process_noise"],
                measurement_noise=p["measurement_noise"],
            )
        else:
            logger.warning("M5 load: no kalman_noise_params in checkpoint — using config defaults.")
        return obj


def run_m5(config, df=None):
    from utils.data_utils import generate_synthetic_sensor_data
    from utils.plot_utils import save_plot
    import matplotlib.pyplot as plt

    logger.info("=" * 50)
    logger.info("MODULE 5: Sensor Fusion (Kalman Filter + GRU)")
    logger.info("=" * 50)

    if df is None:
        df = generate_synthetic_sensor_data(n_samples=2000)

    sensor_cols = ["temp_1", "vib_1", "pressure_1", "current_1"]
    clean = df[sensor_cols].values.astype(np.float32)
    noise = np.random.normal(0, 0.5, clean.shape).astype(np.float32)
    noisy = clean + noise

    # Fixed: explicitly carry data.window_size into m5_fusion config so fit()
    # and fuse() don't silently fall back to a hardcoded 30.
    m5_cfg = dict(config["m5_fusion"])
    m5_cfg.setdefault("window_size", config["data"]["window_size"])
    model = HybridFusionModel(m5_cfg, n_sensors=len(sensor_cols))
    model.fit(noisy, clean)
    fused = model.fuse(noisy)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for i, (ax, col) in enumerate(zip(axes.flatten(), sensor_cols)):
        t = np.arange(min(500, len(fused)))
        ax.plot(t, clean[:len(t), i], label="Clean",  linewidth=1,   color="#534AB7")
        ax.plot(t, noisy[:len(t), i], label="Noisy",  alpha=0.4, linewidth=0.7, color="#888780")
        ax.plot(t, fused[:len(t), i], label="Fused",  linewidth=1,   color="#1D9E75", linestyle="--")
        ax.set_title(col)
        ax.legend(fontsize=8)
    fig.suptitle("M5: Kalman+GRU Sensor Fusion", fontweight="bold")
    plt.tight_layout()
    save_plot(fig, "m5_fusion.png")

    model.save()
    mse = np.mean((fused - clean[:len(fused)]) ** 2)
    logger.info(f"M5 complete. Fusion MSE: {mse:.5f}\n")
    return model, {"fusion_mse": float(mse)}