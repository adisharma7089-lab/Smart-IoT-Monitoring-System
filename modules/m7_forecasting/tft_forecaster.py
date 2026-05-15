"""
modules/m7_forecasting/tft_forecaster.py
M7 - Load Forecasting using Temporal Fusion Transformer (simplified)
Multi-horizon probabilistic time series forecasting for energy/machine load.
"""

import numpy as np
import torch
import torch.nn as nn
import logging
import os
import math

logger = logging.getLogger("M7_Forecasting")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        # pe[:, 1::2] has ceil((d_model-1)/2) columns when d_model is odd,
        # one fewer than div. Slice div to match exactly so shapes always align.
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class GatedResidualNetwork(nn.Module):
    """Core TFT building block — gated skip connection with layer norm."""
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(hidden_dim, output_dim)
        self.skip = nn.Linear(input_dim, output_dim)
        self.ln = nn.LayerNorm(output_dim)
        self.drop = nn.Dropout(dropout)
        self.elu = nn.ELU()

    def forward(self, x):
        h = self.elu(self.fc1(x))
        h = self.drop(h)
        gate = torch.sigmoid(self.gate(h))
        out = self.fc2(h) * gate
        return self.ln(out + self.skip(x))


class VariableSelectionNetwork(nn.Module):
    """Learns soft feature importance weights at each timestep."""
    def __init__(self, input_dim, num_inputs, hidden_dim, dropout=0.1):
        super().__init__()
        self.grn_flat = GatedResidualNetwork(input_dim * num_inputs, hidden_dim, num_inputs, dropout)
        self.grn_vars = nn.ModuleList([GatedResidualNetwork(input_dim, hidden_dim, hidden_dim, dropout)
                                       for _ in range(num_inputs)])

    def forward(self, x_list):
        flat = torch.cat(x_list, dim=-1)
        weights = torch.softmax(self.grn_flat(flat), dim=-1)
        processed = torch.stack([grn(xi) for grn, xi in zip(self.grn_vars, x_list)], dim=-1)
        return (processed * weights.unsqueeze(-2)).sum(-1), weights


class TFTForecaster(nn.Module):
    """
    Simplified Temporal Fusion Transformer for multi-horizon load forecasting.
    Combines LSTM encoder, multi-head attention, and quantile regression head.
    """

    def __init__(self, input_size, d_model, num_heads, num_encoder_layers,
                 num_decoder_layers, forecast_horizon, dropout=0.1):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.d_model = d_model

        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        # LSTM encoder for temporal processing
        self.lstm_encoder = nn.LSTM(d_model, d_model, num_encoder_layers,
                                    batch_first=True, dropout=dropout if num_encoder_layers > 1 else 0)

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model, num_heads, d_model * 4, dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        # Quantile outputs: p10, p50, p90 (lower, median, upper)
        self.quantile_head = nn.Sequential(
            GatedResidualNetwork(d_model, d_model, d_model // 2, dropout),
            nn.Linear(d_model // 2, 3)  # 3 quantiles
        )

    def forward(self, x, tgt=None):
        # x: (batch, lookback, features)
        emb = self.pos_enc(self.input_proj(x))
        memory, _ = self.lstm_encoder(emb)

        if tgt is None:
            tgt = memory[:, -self.forecast_horizon:, :]  # Use last H steps
        else:
            tgt = self.pos_enc(self.input_proj(tgt))

        decoded = self.transformer_decoder(tgt, memory)
        return self.quantile_head(decoded)  # (batch, H, 3)


class TFTTrainer:
    def __init__(self, config, input_size, device=None):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.forecast_horizon = config["forecast_horizon"]

        self.model = TFTForecaster(
            input_size=input_size,
            d_model=config["d_model"],
            num_heads=config["num_heads"],
            num_encoder_layers=config["num_encoder_layers"],
            num_decoder_layers=config["num_decoder_layers"],
            forecast_horizon=config["forecast_horizon"],
            dropout=config["dropout"]
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config["learning_rate"])
        self.feat_scaler = None   # set by run_m7 before save() so it travels with the checkpoint
        # Fixed: CosineAnnealingLR needs no steps_per_epoch — safe for any dataset size
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config["epochs"])
        self.train_losses, self.val_losses = [], []

    @staticmethod
    def quantile_loss(preds, targets, quantiles=(0.1, 0.5, 0.9)):
        """Pinball / quantile loss for probabilistic forecasting."""
        total = 0.0
        for i, q in enumerate(quantiles):
            err = targets - preds[..., i]
            total += torch.mean(torch.max(q * err, (q - 1) * err))
        return total / len(quantiles)

    def fit(self, train_loader, val_loader):
        logger.info(f"Training TFT Forecaster on {self.device}...")
        epochs = self.config["epochs"]

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for X_b, y_b in train_loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(X_b)
                loss = self.quantile_loss(preds, y_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            self.scheduler.step()   # Fixed: step per epoch, not per batch
            val_loss = self._validate(val_loader)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch [{epoch+1}/{epochs}] Train: {train_loss:.4f}, Val: {val_loss:.4f}")

    def _validate(self, loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                preds = self.model(X_b)
                total_loss += self.quantile_loss(preds, y_b).item()
        return total_loss / len(loader)

    def forecast(self, loader):
        self.model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b = X_b.to(self.device)
                preds = self.model(X_b).cpu().numpy()
                all_preds.append(preds)
                all_targets.append(y_b.numpy())
        return np.concatenate(all_preds, 0), np.concatenate(all_targets, 0)

    def save(self, path="outputs/models/m7_tft_forecaster.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import pickle
        checkpoint = {
            "model_state": self.model.state_dict(),
            "config":      self.config,
        }
        # Persist the feature scaler so inference after load() produces
        # correctly scaled inputs and invertible outputs without the caller
        # having to refit the scaler externally.
        if self.feat_scaler is not None:
            checkpoint["scaler_bytes"] = pickle.dumps(self.feat_scaler)
        torch.save(checkpoint, path)
        logger.info(f"M7 model saved to {path}")

    def load(self, path="outputs/models/m7_tft_forecaster.pt"):
        import pickle
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        scaler_bytes = checkpoint.get("scaler_bytes")
        if scaler_bytes:
            self.feat_scaler = pickle.loads(scaler_bytes)
        else:
            logger.warning("M7 load: checkpoint has no feat_scaler.")
        self.model.eval()
        logger.info(f"M7 model loaded from {path}")
        return self


def generate_load_data(n_timesteps=5000, seed=42):
    np.random.seed(seed)
    t = np.arange(n_timesteps)
    load = (50 + 20 * np.sin(2 * np.pi * t / 24) +       # Daily cycle
            10 * np.sin(2 * np.pi * t / (24 * 7)) +       # Weekly cycle
            5 * np.random.randn(n_timesteps))              # Noise
    hour_of_day = (t % 24) / 24.0
    day_of_week = (t // 24 % 7) / 7.0
    features = np.stack([load, hour_of_day, day_of_week,
                          np.sin(2 * np.pi * hour_of_day),
                          np.cos(2 * np.pi * hour_of_day)], axis=1)
    return features.astype(np.float32)


def run_m7(config):
    from torch.utils.data import TensorDataset, DataLoader
    from utils.plot_utils import plot_forecast, plot_training_curves, save_plot

    logger.info("="*50)
    logger.info("MODULE 7: Load Forecasting (Temporal Fusion Transformer)")
    logger.info("="*50)

    cfg      = config["m7_forecasting"]
    data     = generate_load_data()
    lookback = cfg["lookback"]
    horizon  = cfg["forecast_horizon"]

    # Fixed: per-column StandardScaler so load (~20-80) doesn't dominate
    # 0-1 encoded features (hour_of_day, day_of_week, sin/cos).
    # Fit only on the training portion of raw timesteps to prevent leakage.
    from sklearn.preprocessing import StandardScaler
    raw_train_end = int(len(data) * 0.8)   # approximate train/test boundary
    feat_scaler   = StandardScaler()
    feat_scaler.fit(data[:raw_train_end])   # fit on training rows only
    data_scaled   = feat_scaler.transform(data).astype(np.float32)

    X_seqs, y_seqs = [], []
    for i in range(len(data_scaled) - lookback - horizon):
        X_seqs.append(data_scaled[i:i + lookback])
        # y is scaled load (col 0); inverse-transformed after forecasting
        y_seqs.append(data_scaled[i + lookback:i + lookback + horizon, 0])

    X = np.array(X_seqs, dtype=np.float32)
    y = np.array(y_seqs, dtype=np.float32)

    split = int(len(X) * 0.8)
    val_split = int(split * 0.9)

    train_loader = DataLoader(TensorDataset(torch.tensor(X[:val_split]), torch.tensor(y[:val_split])),
                               batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X[val_split:split]), torch.tensor(y[val_split:split])),
                             batch_size=cfg["batch_size"])
    test_loader = DataLoader(TensorDataset(torch.tensor(X[split:]), torch.tensor(y[split:])),
                              batch_size=cfg["batch_size"])

    trainer = TFTTrainer(cfg, input_size=data.shape[1])
    trainer.feat_scaler = feat_scaler   # attach so save() includes it in checkpoint
    trainer.fit(train_loader, val_loader)
    preds, actuals = trainer.forecast(test_loader)

    # preds: (N, H, 3) quantiles; actuals: (N, H)
    median_preds = preds[:, :, 1].flatten()
    lower        = preds[:, :, 0].flatten()
    upper        = preds[:, :, 2].flatten()
    actual_flat  = actuals.flatten()

    # Fixed: inverse-transform load column back to original scale for
    # interpretable MAE and correct plot axis values.
    def _inv_load(vals):
        """Inverse-transform the load column (col 0) only."""
        dummy = np.zeros((len(vals), feat_scaler.n_features_in_), dtype=np.float32)
        dummy[:, 0] = vals
        return feat_scaler.inverse_transform(dummy)[:, 0]

    median_preds = _inv_load(median_preds)
    lower        = _inv_load(lower)
    upper        = _inv_load(upper)
    actual_flat  = _inv_load(actual_flat)

    mae = np.mean(np.abs(median_preds - actual_flat))
    logger.info(f"M7 Test MAE: {mae:.3f}")

    fig1 = plot_forecast(actual_flat[:200], median_preds[:200], lower[:200], upper[:200],
                          "M7: TFT Load Forecast (first 200 steps)")
    save_plot(fig1, "m7_forecast.png")

    fig2 = plot_training_curves(trainer.train_losses, trainer.val_losses, "M7: TFT Training Curves")
    save_plot(fig2, "m7_training_curves.png")

    trainer.save()
    logger.info(f"M7 complete. MAE={mae:.3f}\n")
    return trainer, {"mae": float(mae)}