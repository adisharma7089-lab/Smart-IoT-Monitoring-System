"""
utils/data_utils.py
Shared data loading, preprocessing, and feature engineering utilities.
"""

import numpy as np
import pandas as pd
import logging
import yaml
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(config):
    os.makedirs("outputs", exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config["logging"]["level"]),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(config["logging"]["file"]),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("IoTPlatform")


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_synthetic_sensor_data(n_samples=5000, n_sensors=8, anomaly_rate=0.05, seed=42):
    """
    Generate synthetic multivariate sensor data with realistic patterns.
    Includes temperature, vibration, pressure, current sensors.
    """
    np.random.seed(seed)
    t = np.linspace(0, 100, n_samples)

    data = {}
    # Temperature sensor (slow drift + noise)
    data["temp_1"] = 60 + 10 * np.sin(0.1 * t) + np.random.normal(0, 1, n_samples)
    data["temp_2"] = 55 + 8 * np.sin(0.15 * t + 0.5) + np.random.normal(0, 0.8, n_samples)

    # Vibration sensors (high-frequency oscillation)
    data["vib_1"] = 2 + 0.5 * np.sin(5 * t) + np.random.normal(0, 0.3, n_samples)
    data["vib_2"] = 1.8 + 0.4 * np.sin(4.5 * t + 1) + np.random.normal(0, 0.25, n_samples)

    # Pressure sensors
    data["pressure_1"] = 100 + 5 * np.cos(0.05 * t) + np.random.normal(0, 0.5, n_samples)
    data["pressure_2"] = 95 + 4 * np.cos(0.07 * t + 0.3) + np.random.normal(0, 0.4, n_samples)

    # Current sensors
    data["current_1"] = 10 + 2 * np.sin(0.2 * t) + np.random.normal(0, 0.2, n_samples)
    data["current_2"] = 9.5 + 1.8 * np.sin(0.18 * t + 0.8) + np.random.normal(0, 0.2, n_samples)

    df = pd.DataFrame(data)
    df["timestamp"] = pd.date_range("2023-01-01", periods=n_samples, freq="1min")

    # Inject anomalies
    n_anomalies = int(n_samples * anomaly_rate)
    anomaly_idx = np.random.choice(n_samples, n_anomalies, replace=False)
    df["label"] = 0
    for idx in anomaly_idx:
        sensor = np.random.choice(["temp_1", "vib_1", "pressure_1"])
        df.loc[idx, sensor] += np.random.choice([-1, 1]) * np.random.uniform(5, 15)
        df.loc[idx, "label"] = 1

    return df


def generate_cmapss_like_data(n_engines=100, seed=42):
    """
    Generate NASA CMAPSS-like turbofan engine degradation data.
    Each engine has multiple sensor readings over its lifetime.
    """
    np.random.seed(seed)
    records = []
    sensor_names = [f"s{i}" for i in range(1, 22)]

    for engine_id in range(1, n_engines + 1):
        max_cycle = np.random.randint(100, 350)
        for cycle in range(1, max_cycle + 1):
            rul = max_cycle - cycle
            degradation = cycle / max_cycle  # 0 to 1

            row = {"engine_id": engine_id, "cycle": cycle, "RUL": rul}
            # Operational settings
            row["op_1"] = np.random.choice([-0.0087, 0.0]); row["op_2"] = np.random.choice([0.0003, 0.0])
            row["op_3"] = np.random.choice([100.0])

            # Sensors with degradation patterns
            baselines = np.random.uniform(0.5, 1.5, 21)
            degradation_factors = np.random.uniform(-0.3, 0.3, 21)
            for j, s in enumerate(sensor_names):
                noise = np.random.normal(0, 0.02)
                row[s] = baselines[j] + degradation * degradation_factors[j] + noise
            records.append(row)

    df = pd.DataFrame(records)
    df["health_class"] = pd.cut(df["RUL"], bins=[-1, 30, 80, 500],
                                 labels=["Critical", "Warning", "Healthy"])
    return df


def generate_bearing_fault_data(n_samples_per_class=500, window_size=1024, seed=42):
    """
    Generate CWRU-like bearing vibration data for fault classification.
    """
    np.random.seed(seed)
    fault_types = ["Normal", "Bearing_Wear", "Imbalance", "Misalignment"]
    X, y = [], []

    for label, fault in enumerate(fault_types):
        for _ in range(n_samples_per_class):
            t = np.linspace(0, 1, window_size)
            if fault == "Normal":
                sig = np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(window_size)
            elif fault == "Bearing_Wear":
                sig = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 162 * t) + \
                      0.3 * np.random.randn(window_size)
            elif fault == "Imbalance":
                sig = 1.5 * np.sin(2 * np.pi * 25 * t) + 0.8 * np.sin(2 * np.pi * 50 * t) + \
                      0.2 * np.random.randn(window_size)
            else:  # Misalignment
                sig = np.sin(2 * np.pi * 50 * t) + 0.7 * np.sin(2 * np.pi * 100 * t) + \
                      0.4 * np.sin(2 * np.pi * 150 * t) + 0.2 * np.random.randn(window_size)
            X.append(sig)
            y.append(label)

    return np.array(X, dtype=np.float32), np.array(y)


def create_sliding_windows(data, window_size, stride=1, target_col=None):
    """Create sliding window sequences from time series data."""
    X, y = [], []
    data_array = data.values if isinstance(data, pd.DataFrame) else data
    feature_cols = list(range(data_array.shape[1]))

    if target_col is not None and isinstance(data, pd.DataFrame):
        target_idx = data.columns.get_loc(target_col)
        feature_cols = [i for i in range(data_array.shape[1]) if i != target_idx]

    for i in range(0, len(data_array) - window_size, stride):
        window = data_array[i:i + window_size]
        X.append(window[:, feature_cols] if target_col else window)
        if target_col is not None:
            y.append(data_array[i + window_size - 1, target_idx])

    X = np.array(X, dtype=np.float32)
    if target_col:
        return X, np.array(y, dtype=np.float32)
    return X


def scale_data(X_train, X_test, scaler_type="standard"):
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    orig_shape = X_train.shape
    X_train_2d = X_train.reshape(-1, orig_shape[-1])
    X_test_2d = X_test.reshape(-1, orig_shape[-1])
    scaler.fit(X_train_2d)
    X_train_scaled = scaler.transform(X_train_2d).reshape(orig_shape)
    X_test_scaled = scaler.transform(X_test_2d).reshape(X_test.shape)
    return X_train_scaled, X_test_scaled, scaler


class SensorDataset(Dataset):
    """PyTorch Dataset for sensor time series."""
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


def get_dataloader(X, y=None, batch_size=32, shuffle=True):
    dataset = SensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def save_results(results_dict, filename, output_dir="outputs/reports"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame([results_dict])
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False)
    print(f"Results saved to {path}")
