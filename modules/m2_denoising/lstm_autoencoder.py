"""
modules/m2_denoising/lstm_autoencoder.py
M2 - Signal Denoising using LSTM Autoencoder

IMPROVEMENTS APPLIED:
  1. Scaler is stored on AutoencoderTrainer (self.scaler) so it's available
     at inference time without needing to rebuild it externally.
  2. load() now restores the threshold from the checkpoint (was None after load).
  3. scale_data called once for train/val/test to avoid redundant scaler fitting.
  4. save() serialises the scaler alongside the model state.

BUG FIX (threshold data leak):
  _compute_threshold() was called with train_loader. The model has optimised
  its weights to minimise reconstruction error on training data, so the
  95th-percentile of training errors is lower than the true out-of-sample
  baseline. This sets an artificially tight threshold, causing excessive
  false positives at inference time. Fixed: threshold is now computed on
  val_loader (held-out normal data the model has never seen during training).
"""

import numpy as np
import torch
import torch.nn as nn
import logging
import os
from tqdm import tqdm

logger = logging.getLogger("M2_Denoising")


class LSTMEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, latent_dim, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, latent_dim)

    def forward(self, x):
        out, (hn, _) = self.lstm(x)
        latent = self.fc(hn[-1])
        return latent, out


class LSTMDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_size, num_layers, output_size, seq_len, dropout=0.2):
        super().__init__()
        self.seq_len = seq_len
        self.fc   = nn.Linear(latent_dim, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.out  = nn.Linear(hidden_size, output_size)

    def forward(self, latent):
        h0  = self.fc(latent).unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.lstm(h0)
        return self.out(out)


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, latent_dim, seq_len, dropout=0.2):
        super().__init__()
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers, latent_dim, dropout)
        self.decoder = LSTMDecoder(latent_dim, hidden_size, num_layers, input_size, seq_len, dropout)

    def forward(self, x):
        latent, _ = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent


class AutoencoderTrainer:
    def __init__(self, config, input_size, seq_len, device=None):
        self.config  = config
        self.device  = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = seq_len

        self.model = LSTMAutoencoder(
            input_size  = input_size,
            hidden_size = config["hidden_size"],
            num_layers  = config["num_layers"],
            latent_dim  = config["latent_dim"],
            seq_len     = seq_len,
            dropout     = config["dropout"],
        ).to(self.device)

        self.optimizer   = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"])
        self.criterion   = nn.MSELoss()
        self.threshold   = None
        self.train_losses = []
        self.val_losses   = []
        # IMPROVEMENT 1: scaler stored on trainer for inference
        self.scaler      = None

    def train(self, train_loader, val_loader):
        logger.info(f"Training LSTM Autoencoder on {self.device}...")
        epochs = self.config["epochs"]

        best_val_loss = float("inf")
        best_state = None

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for batch in train_loader:
                x = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
                self.optimizer.zero_grad()
                recon, _ = self.model(x)
                loss = self.criterion(recon, x)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            val_loss    = self._evaluate(val_loader)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            # Save best-state checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                import copy
                best_state = copy.deepcopy(self.model.state_dict())

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{epochs}] Train: {train_loss:.4f}, Val: {val_loss:.4f}")

        # Restore best weights before computing threshold
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info(f"Restored best model (val_loss={best_val_loss:.4f})")

        # BUG FIX: use val_loader, not train_loader.
        # The threshold is the 95th-percentile reconstruction error on *held-out*
        # normal data that the model never optimised against. Using train_loader
        # causes the threshold to be tuned to in-sample error, which is lower and
        # tighter than the true out-of-sample baseline — resulting in an
        # artificially low threshold and a high false-positive rate at inference.
        self.threshold = self._compute_threshold(val_loader)
        logger.info(f"Reconstruction error threshold: {self.threshold:.6f}")

    def _evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in loader:
                x = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
                recon, _ = self.model(x)
                total_loss += self.criterion(recon, x).item()
        return total_loss / len(loader)

    def _compute_threshold(self, loader, percentile=95):
        self.model.eval()
        errors = []
        with torch.no_grad():
            for batch in loader:
                x = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
                recon, _ = self.model(x)
                err = torch.mean((recon - x) ** 2, dim=(1, 2)).cpu().numpy()
                errors.extend(err)
        return float(np.percentile(errors, percentile))

    def reconstruct(self, loader):
        self.model.eval()
        originals, reconstructions, errors = [], [], []
        with torch.no_grad():
            for batch in loader:
                x = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(self.device)
                recon, _ = self.model(x)
                err = torch.mean((recon - x) ** 2, dim=(1, 2)).cpu().numpy()
                originals.append(x.cpu().numpy())
                reconstructions.append(recon.cpu().numpy())
                errors.extend(err)
        return (np.concatenate(originals, axis=0),
                np.concatenate(reconstructions, axis=0),
                np.array(errors))

    # IMPROVEMENT 1 + 4: save includes scaler; IMPROVEMENT 2 handled in load()
    def save(self, path="outputs/models/m2_lstm_autoencoder.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import pickle
        checkpoint = {
            "model_state": self.model.state_dict(),
            "threshold":   self.threshold,
            "config":      self.config,
        }
        # Serialise sklearn scaler as bytes inside the torch checkpoint
        if self.scaler is not None:
            checkpoint["scaler_bytes"] = pickle.dumps(self.scaler)
        torch.save(checkpoint, path)
        logger.info(f"M2 model saved to {path}")

    def load(self, path):
        import pickle
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        # IMPROVEMENT 2: restore threshold (was missing in original)
        self.threshold = checkpoint.get("threshold", None)
        if self.threshold is None:
            logger.warning("M2 load: checkpoint has no 'threshold' — anomaly detection will not work until retrained.")
        # IMPROVEMENT 1: restore scaler
        scaler_bytes = checkpoint.get("scaler_bytes")
        if scaler_bytes:
            self.scaler = pickle.loads(scaler_bytes)
        return self


def run_m2(config, df=None):
    """End-to-end M2 pipeline."""
    from utils.data_utils import (generate_synthetic_sensor_data,
                                   create_sliding_windows, SensorDataset)
    from utils.plot_utils import plot_reconstruction, plot_training_curves, save_plot
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader

    logger.info("=" * 50)
    logger.info("MODULE 2: Signal Denoising (LSTM Autoencoder)")
    logger.info("=" * 50)

    if df is None:
        df = generate_synthetic_sensor_data(n_samples=3000)

    sensor_cols = ["temp_1", "temp_2", "vib_1", "vib_2",
                   "pressure_1", "pressure_2", "current_1", "current_2"]
    X = create_sliding_windows(df[sensor_cols], window_size=config["data"]["window_size"])
    logger.info(f"Created {len(X)} windows of shape {X.shape[1:]}")

    # IMPROVEMENT 3: single scaler fit — no double-fitting of train set
    split     = int(len(X) * 0.8)
    val_split = int(split * 0.9)
    X_train_raw = X[:val_split]
    X_val_raw   = X[val_split:split]
    X_test_raw  = X[split:]

    n, w, f = X_train_raw.shape
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw.reshape(-1, f)).reshape(n, w, f).astype(np.float32)
    X_val   = scaler.transform(X_val_raw.reshape(-1, f)).reshape(X_val_raw.shape).astype(np.float32)
    X_test  = scaler.transform(X_test_raw.reshape(-1, f)).reshape(X_test_raw.shape).astype(np.float32)

    bs = config["m2_denoising"]["batch_size"]
    train_loader = DataLoader(SensorDataset(X_train), batch_size=bs, shuffle=True)
    val_loader   = DataLoader(SensorDataset(X_val),   batch_size=bs)
    test_loader  = DataLoader(SensorDataset(X_test),  batch_size=bs)

    seq_len  = X_train.shape[1]
    input_size = X_train.shape[2]
    trainer  = AutoencoderTrainer(config["m2_denoising"], input_size, seq_len)
    # IMPROVEMENT 1: attach scaler to trainer before saving
    trainer.scaler = scaler
    trainer.train(train_loader, val_loader)

    originals, reconstructions, errors = trainer.reconstruct(test_loader)
    anomalies = (errors > trainer.threshold).astype(int)
    logger.info(f"Detected {anomalies.sum()} anomalous windows from {len(anomalies)} test windows")

    fig1 = plot_reconstruction(originals.reshape(-1, input_size),
                                reconstructions.reshape(-1, input_size),
                                title="M2: LSTM Autoencoder Reconstruction")
    save_plot(fig1, "m2_reconstruction.png")

    fig2 = plot_training_curves(trainer.train_losses, trainer.val_losses, "M2: Training Curves")
    save_plot(fig2, "m2_training_curves.png")

    trainer.save()
    metrics = {"anomaly_threshold": trainer.threshold, "anomalies_detected": int(anomalies.sum())}
    logger.info("M2 complete.\n")
    return trainer, originals, reconstructions, errors, metrics