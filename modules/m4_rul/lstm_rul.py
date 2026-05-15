"""
modules/m4_rul/lstm_rul.py
M4 - Remaining Useful Life (RUL) Estimation using LSTM Regression

IMPROVEMENTS APPLIED:
  1. (Previous) np.random.shuffle(engine_ids) was called without an explicit
     seed — fixed by using np.random.default_rng(seed), isolated from global
     RNG state.

  2. (This fix) scaler_y was declared in __init__ but never used.
     Targets were passed raw (0–125 RUL cycles) into RULDataset, so the MSE
     loss was computed in unscaled units. scaler_y was also never saved in the
     checkpoint, meaning loading the model gave no way to recover the target
     scale. This caused two concrete problems:
       a. Unstable gradients — MSE on 0-125 range is ~100x larger than on 0-1,
          making the loss landscape steep and the LR scheduler trigger too early.
       b. Silent inconsistency — predict() returned values in normalised space
          while actuals were in raw space, so RMSE/MAE numbers were meaningless.

     Fix:
       • fit_transform y_train with scaler_y (reshape to 2D for sklearn).
       • transform y_test consistently.
       • In predict(), inverse_transform the raw model outputs before returning.
       • In evaluate(), clip AFTER inverse transform (in original RUL units).
       • Save scaler_y alongside scaler_X in the checkpoint.
       • Restore scaler_y in load().
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import logging
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

logger = logging.getLogger("M4_RUL")


class RULDataset(torch.utils.data.Dataset):
    def __init__(self, sequences, targets):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y = torch.tensor(targets,   dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMRULModel(nn.Module):
    """
    Multi-layer LSTM for RUL regression.
    Takes a sequence of sensor readings, outputs scalar RUL estimate.
    """

    def __init__(self, input_size, hidden_size, num_layers, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softmax(dim=1),
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        lstm_out, _  = self.lstm(x)                             # (batch, seq, hidden)
        attn_weights = self.attention(lstm_out)                 # (batch, seq, 1)
        context      = (attn_weights * lstm_out).sum(dim=1)     # attention-weighted sum
        rul          = self.regressor(context).squeeze(-1)
        return rul


class RULTrainer:
    def __init__(self, config, input_size, device=None):
        self.config   = config
        self.device   = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()

        self.model = LSTMRULModel(
            input_size  = input_size,
            hidden_size = config["hidden_size"],
            num_layers  = config["num_layers"],
            dropout     = config["dropout"],
        ).to(self.device)

        self.optimizer    = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"])
        self.scheduler    = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=10, factor=0.5)
        self.criterion    = nn.MSELoss()
        self.train_losses = []
        self.val_losses   = []

    def prepare_sequences(self, df, sensor_cols, window_size, max_rul=125):
        sequences, targets = [], []
        for engine_id in df["engine_id"].unique():
            eng_df = df[df["engine_id"] == engine_id].sort_values("cycle")
            rul_values = eng_df["RUL"].clip(upper=max_rul).values
            features   = eng_df[sensor_cols].values

            for i in range(len(eng_df) - window_size + 1):
                sequences.append(features[i:i + window_size])
                targets.append(rul_values[i + window_size - 1])

        X = np.array(sequences, dtype=np.float32)
        y = np.array(targets,   dtype=np.float32)
        return X, y

    def fit(self, train_loader, val_loader):
        logger.info(f"Training LSTM RUL model on {self.device}...")
        epochs         = self.config["epochs"]
        best_val_loss  = float("inf")
        best_state     = None

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                self.optimizer.zero_grad()
                pred = self.model(X_batch)
                loss = self.criterion(pred, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            val_loss    = self._validate(val_loader)
            self.scheduler.step(val_loss)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in self.model.state_dict().items()}

            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch [{epoch+1}/{epochs}] Train: {train_loss:.4f}, Val: {val_loss:.4f}")

        if best_state:
            self.model.load_state_dict(best_state)
        logger.info(f"Best val loss: {best_val_loss:.4f}")

    def _validate(self, loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                pred = self.model(X_b)
                total_loss += self.criterion(pred, y_b).item()
        return total_loss / len(loader)

    def predict(self, loader):
        """Return predictions and actuals in original RUL units (cycles)."""
        self.model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b  = X_b.to(self.device)
                pred = self.model(X_b).cpu().numpy()
                preds.extend(pred)
                actuals.extend(y_b.numpy())

        preds   = np.array(preds)
        actuals = np.array(actuals)

        # Inverse-transform from normalised [0,1] back to raw RUL cycles.
        # scaler_y was fit on y_train; both preds and actuals are in that space.
        preds   = self.scaler_y.inverse_transform(preds.reshape(-1, 1)).flatten()
        actuals = self.scaler_y.inverse_transform(actuals.reshape(-1, 1)).flatten()
        return preds, actuals

    def evaluate(self, loader, max_rul=125):
        preds, actuals = self.predict(loader)
        preds  = np.clip(preds, 0, max_rul)
        rmse   = np.sqrt(mean_squared_error(actuals, preds))
        mae    = mean_absolute_error(actuals, preds)
        score  = self._nasa_score(actuals, preds)
        logger.info(f"M4 Test - RMSE: {rmse:.2f}, MAE: {mae:.2f}, NASA Score: {score:.2f}")
        return {"rmse": rmse, "mae": mae, "nasa_score": score}, preds, actuals

    def _nasa_score(self, actual, predicted):
        """NASA CMAPSS scoring function — asymmetric, penalises late predictions."""
        diff  = predicted - actual
        score = np.sum(np.where(diff < 0, np.exp(-diff / 13) - 1, np.exp(diff / 10) - 1))
        return float(score)

    def save(self, path="outputs/models/m4_lstm_rul.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import pickle
        torch.save({
            "model_state":    self.model.state_dict(),
            "config":         self.config,
            "scaler_X_bytes": pickle.dumps(self.scaler_X),
            "scaler_y_bytes": pickle.dumps(self.scaler_y),  # Fix: persist target scaler
        }, path)
        logger.info(f"M4 model saved to {path}")

    def load(self, path="outputs/models/m4_lstm_rul.pt"):
        """Load model + both scalers from checkpoint."""
        import pickle
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])

        # Support both old key name ("scaler_bytes") and new ("scaler_X_bytes")
        x_bytes = checkpoint.get("scaler_X_bytes") or checkpoint.get("scaler_bytes")
        if x_bytes:
            self.scaler_X = pickle.loads(x_bytes)
        else:
            logger.warning("M4: checkpoint has no scaler_X — feature scaling will be wrong")

        y_bytes = checkpoint.get("scaler_y_bytes")
        if y_bytes:
            self.scaler_y = pickle.loads(y_bytes)
        else:
            logger.warning("M4: checkpoint has no scaler_y — predictions will be in normalised space")

        logger.info(f"M4 model loaded from {path}")


def run_m4(config, df=None):
    from utils.data_utils import generate_cmapss_like_data
    from utils.plot_utils import plot_rul_predictions, plot_training_curves, save_plot
    from torch.utils.data import DataLoader

    logger.info("=" * 50)
    logger.info("MODULE 4: Remaining Useful Life (LSTM Regression)")
    logger.info("=" * 50)

    if df is None:
        df = generate_cmapss_like_data(n_engines=100)

    sensor_cols = [f"s{i}" for i in range(1, 22)]
    cfg         = config["m4_rul"]
    window_size = cfg["window_size"]
    max_rul     = cfg["max_rul"]

    # IMPROVEMENT: explicit seed — reproducible split, isolated from global RNG
    seed       = cfg.get("seed", config.get("project", {}).get("seed", 42))
    rng        = np.random.default_rng(seed)
    engine_ids = df["engine_id"].unique()
    rng.shuffle(engine_ids)                    # ← was np.random.shuffle (un-seeded)

    split     = int(len(engine_ids) * 0.8)
    train_ids, test_ids = engine_ids[:split], engine_ids[split:]

    train_df = df[df["engine_id"].isin(train_ids)]
    test_df  = df[df["engine_id"].isin(test_ids)]

    trainer  = RULTrainer(cfg, input_size=len(sensor_cols))
    X_train, y_train = trainer.prepare_sequences(train_df, sensor_cols, window_size, max_rul)
    X_test,  y_test  = trainer.prepare_sequences(test_df,  sensor_cols, window_size, max_rul)

    # Normalise features via trainer.scaler_X
    n, w, f = X_train.shape
    X_train = trainer.scaler_X.fit_transform(X_train.reshape(-1, f)).reshape(n, w, f)
    X_test  = trainer.scaler_X.transform(X_test.reshape(-1, f)).reshape(X_test.shape)

    # Fix: normalise targets via scaler_y so MSE loss is in [0,1] space.
    # fit only on train targets to prevent data leakage.
    y_train = trainer.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test  = trainer.scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    val_split    = int(len(X_train) * 0.9)
    train_loader = DataLoader(RULDataset(X_train[:val_split], y_train[:val_split]),
                               batch_size=cfg["batch_size"], shuffle=True)
    val_loader   = DataLoader(RULDataset(X_train[val_split:], y_train[val_split:]),
                               batch_size=cfg["batch_size"])
    test_loader  = DataLoader(RULDataset(X_test, y_test), batch_size=cfg["batch_size"])

    trainer.fit(train_loader, val_loader)
    metrics, preds, actuals = trainer.evaluate(test_loader, max_rul)

    fig1 = plot_rul_predictions(actuals, preds, "M4: LSTM RUL Predictions")
    save_plot(fig1, "m4_rul_predictions.png")

    fig2 = plot_training_curves(trainer.train_losses, trainer.val_losses, "M4: LSTM Training Curves")
    save_plot(fig2, "m4_training_curves.png")

    trainer.save()
    logger.info(f"M4 complete. RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}\n")
    return trainer, metrics