"""
tests/test_all_modules.py
Unit tests for all 10 modules.
Run with: pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.data_utils import (
    load_config, generate_synthetic_sensor_data,
    generate_cmapss_like_data, generate_bearing_fault_data,
    create_sliding_windows, scale_data, set_seed
)


@pytest.fixture(scope="session")
def config():
    cfg = load_config("configs/config.yaml")
    # Speed up tests
    cfg["m2_denoising"]["epochs"] = 2
    cfg["m4_rul"]["epochs"] = 2
    cfg["m5_fusion"]["epochs"] = 2
    cfg["m6_fault"]["epochs"] = 2
    cfg["m7_forecasting"]["epochs"] = 2
    cfg["m10_edge"]["distill_epochs"] = 2
    cfg["m8_threshold"]["n_trials"] = 10
    return cfg


@pytest.fixture(scope="session")
def sensor_df():
    set_seed(42)
    return generate_synthetic_sensor_data(n_samples=500)


@pytest.fixture(scope="session")
def cmapss_df():
    set_seed(42)
    return generate_cmapss_like_data(n_engines=20)


# ─── Data Utilities ────────────────────────────────────────────────────────────

class TestDataUtils:
    def test_synthetic_sensor_data_shape(self, sensor_df):
        assert len(sensor_df) == 500
        assert "temp_1" in sensor_df.columns
        assert "label" in sensor_df.columns

    def test_anomaly_rate(self, sensor_df):
        rate = sensor_df["label"].mean()
        assert 0.01 < rate < 0.15, f"Anomaly rate {rate:.3f} out of expected range"

    def test_cmapss_data(self, cmapss_df):
        assert "engine_id" in cmapss_df.columns
        assert "RUL" in cmapss_df.columns
        assert cmapss_df["RUL"].min() >= 0

    def test_sliding_windows(self, sensor_df):
        cols = ["temp_1", "vib_1"]
        X = create_sliding_windows(sensor_df[cols], window_size=20)
        assert X.shape[1] == 20
        assert X.shape[2] == 2

    def test_bearing_fault_data(self):
        X, y = generate_bearing_fault_data(n_samples_per_class=50)
        assert X.shape == (200, 1024)
        assert len(np.unique(y)) == 4

    def test_scale_data(self):
        X_tr = np.random.randn(100, 10, 5).astype(np.float32)
        X_te = np.random.randn(20, 10, 5).astype(np.float32)
        X_tr_s, X_te_s, scaler = scale_data(X_tr, X_te)
        assert X_tr_s.shape == X_tr.shape
        assert X_te_s.shape == X_te.shape


# ─── M1: Anomaly Detection ──────────────────────────────────────────────────

class TestM1AnomalyDetection:
    def test_fit_predict(self, config, sensor_df):
        from modules.m1_anomaly.isolation_forest import AnomalyDetector
        sensor_cols = ["temp_1", "temp_2", "vib_1", "vib_2"]
        detector = AnomalyDetector(config["m1_anomaly"])
        detector.fit(sensor_df, sensor_cols)
        result = detector.predict(sensor_df, sensor_cols)
        assert "anomaly_score" in result.columns
        assert "is_anomaly" in result.columns
        assert result["is_anomaly"].isin([0, 1]).all()

    def test_threshold_set(self, config, sensor_df):
        from modules.m1_anomaly.isolation_forest import AnomalyDetector
        detector = AnomalyDetector(config["m1_anomaly"])
        detector.fit(sensor_df, ["temp_1", "vib_1"])
        assert detector.threshold is not None
        assert detector.threshold > 0

    def test_anomaly_detection_rate(self, config, sensor_df):
        from modules.m1_anomaly.isolation_forest import AnomalyDetector
        detector = AnomalyDetector(config["m1_anomaly"])
        cols = ["temp_1", "temp_2", "vib_1", "vib_2"]
        detector.fit(sensor_df, cols)
        result = detector.predict(sensor_df, cols)
        rate = result["is_anomaly"].mean()
        assert 0 < rate < 0.5, f"Detection rate {rate:.3f} seems off"


# ─── M2: LSTM Autoencoder ───────────────────────────────────────────────────

class TestM2Denoising:
    def test_autoencoder_shapes(self, config):
        import torch
        from modules.m2_denoising.lstm_autoencoder import LSTMAutoencoder
        model = LSTMAutoencoder(
            input_size=8, hidden_size=32, num_layers=2,
            latent_dim=16, seq_len=30
        )
        x = torch.randn(4, 30, 8)
        recon, latent = model(x)
        assert recon.shape == x.shape
        assert latent.shape == (4, 16)

    def test_reconstruction_error(self, config, sensor_df):
        import torch
        from modules.m2_denoising.lstm_autoencoder import LSTMAutoencoder
        from torch.utils.data import DataLoader
        from utils.data_utils import SensorDataset, create_sliding_windows

        cols = ["temp_1", "temp_2", "vib_1", "vib_2"]
        X = create_sliding_windows(sensor_df[cols], window_size=20)
        X = X.astype(np.float32)

        model = LSTMAutoencoder(input_size=4, hidden_size=16, num_layers=1,
                                latent_dim=8, seq_len=20)
        x = torch.tensor(X[:8])
        recon, _ = model(x)
        error = torch.mean((recon - x) ** 2, dim=(1, 2)).detach().numpy()
        assert error.shape == (8,)
        assert (error >= 0).all()


# ─── M3: Random Forest ──────────────────────────────────────────────────────

class TestM3Maintenance:
    def test_feature_engineering(self, cmapss_df):
        from modules.m3_maintenance.random_forest import engineer_features
        sensor_cols = [f"s{i}" for i in range(1, 10)]
        feat_df = engineer_features(cmapss_df, sensor_cols, window_size=20)
        assert len(feat_df) > 0
        assert "health_class" in feat_df.columns
        assert f"s1_mean" in feat_df.columns

    def test_classifier_fit_predict(self, config, cmapss_df):
        from modules.m3_maintenance.random_forest import engineer_features, MaintenanceClassifier
        from sklearn.model_selection import train_test_split

        sensor_cols = [f"s{i}" for i in range(1, 10)]
        feat_df = engineer_features(cmapss_df, sensor_cols, window_size=20).dropna()
        X = feat_df.drop(columns=["health_class"])
        y = feat_df["health_class"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        clf = MaintenanceClassifier(config["m3_maintenance"])
        clf.fit(X_train, y_train)
        preds, proba = clf.predict(X_test)
        assert len(preds) == len(X_test)
        assert proba.shape[1] == 3  # 3 health classes

    def test_feature_importances(self, config, cmapss_df):
        from modules.m3_maintenance.random_forest import engineer_features, MaintenanceClassifier
        sensor_cols = [f"s{i}" for i in range(1, 10)]
        feat_df = engineer_features(cmapss_df, sensor_cols, window_size=20).dropna()
        X = feat_df.drop(columns=["health_class"])
        y = feat_df["health_class"]

        clf = MaintenanceClassifier(config["m3_maintenance"])
        clf.fit(X, y)
        names, importances = clf.get_feature_importances(top_n=5)
        assert len(names) == 5
        assert len(importances) == 5
        assert (importances >= 0).all()


# ─── M4: LSTM RUL ───────────────────────────────────────────────────────────

class TestM4RUL:
    def test_model_forward(self):
        import torch
        from modules.m4_rul.lstm_rul import LSTMRULModel
        model = LSTMRULModel(input_size=21, hidden_size=32, num_layers=2, dropout=0.1)
        x = torch.randn(4, 30, 21)
        out = model(x)
        assert out.shape == (4,)

    def test_sequence_preparation(self, config, cmapss_df):
        from modules.m4_rul.lstm_rul import RULTrainer
        sensor_cols = [f"s{i}" for i in range(1, 22)]
        trainer = RULTrainer(config["m4_rul"], input_size=21)
        X, y = trainer.prepare_sequences(cmapss_df, sensor_cols,
                                          window_size=20, max_rul=125)
        assert X.ndim == 3
        assert X.shape[1] == 20
        assert X.shape[2] == 21
        assert (y >= 0).all()
        assert (y <= 125).all()

    def test_nasa_score(self, config):
        from modules.m4_rul.lstm_rul import RULTrainer
        trainer = RULTrainer(config["m4_rul"], input_size=21)
        actual = np.array([100.0, 50.0, 20.0])
        predicted = np.array([100.0, 50.0, 20.0])  # Perfect
        score = trainer._nasa_score(actual, predicted)
        assert score == pytest.approx(0.0, abs=1e-4)


# ─── M5: Kalman + GRU ───────────────────────────────────────────────────────

class TestM5Fusion:
    def test_kalman_filter(self, config):
        from modules.m5_fusion.kalman_gru import KalmanSensorFusion
        kf = KalmanSensorFusion(dim_x=4, dim_z=4)
        measurements = np.random.randn(50, 4)
        filtered, innovations = kf.filter_sequence(measurements)
        assert filtered.shape == (50, 4)
        assert innovations.shape == (50, 4)

    def test_gru_corrector_shapes(self):
        import torch
        from modules.m5_fusion.kalman_gru import GRUResidualCorrector
        model = GRUResidualCorrector(input_size=8, hidden_size=32,
                                     num_layers=1, output_size=4)
        x = torch.randn(4, 20, 8)
        out = model(x)
        assert out.shape == (4, 20, 4)


# ─── M6: 1D CNN ─────────────────────────────────────────────────────────────

class TestM6FaultCNN:
    def test_model_forward(self):
        import torch
        from modules.m6_fault.cnn_1d import FaultCNN1D
        model = FaultCNN1D(input_length=1024, num_classes=4,
                           filters=[16, 32], kernel_sizes=[7, 5])
        x = torch.randn(4, 1024)
        out = model(x)
        assert out.shape == (4, 4)

    def test_training_step(self, config):
        import torch
        from modules.m6_fault.cnn_1d import FaultCNN1D, FaultClassifierTrainer
        from torch.utils.data import TensorDataset, DataLoader

        X = torch.randn(50, 1024)
        y = torch.randint(0, 4, (50,))
        loader = DataLoader(TensorDataset(X, y), batch_size=16)

        trainer = FaultClassifierTrainer(config["m6_fault"], input_length=1024)
        loss, acc = trainer._run_epoch(loader, train=True)
        assert loss >= 0
        assert 0 <= acc <= 1


# ─── M7: TFT Forecaster ─────────────────────────────────────────────────────

class TestM7Forecasting:
    def test_tft_forward(self, config):
        import torch
        from modules.m7_forecasting.tft_forecaster import TFTForecaster
        cfg = config["m7_forecasting"]
        model = TFTForecaster(
            input_size=5, d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            num_encoder_layers=cfg["num_encoder_layers"],
            num_decoder_layers=cfg["num_decoder_layers"],
            forecast_horizon=cfg["forecast_horizon"],
            dropout=0.0
        )
        x = torch.randn(2, 48, 5)
        out = model(x)
        assert out.shape == (2, cfg["forecast_horizon"], 3)

    def test_quantile_loss(self, config):
        import torch
        from modules.m7_forecasting.tft_forecaster import TFTTrainer
        trainer = TFTTrainer(config["m7_forecasting"], input_size=5)
        preds = torch.randn(4, 24, 3)
        targets = torch.randn(4, 24)
        loss = trainer.quantile_loss(preds, targets)
        assert loss.item() >= 0


# ─── M8: Bayesian Optimisation ──────────────────────────────────────────────

class TestM8Threshold:
    def test_optimise_threshold(self, config):
        from modules.m8_threshold.bayesian_optimisation import AdaptiveThresholdOptimiser
        np.random.seed(42)
        scores = np.random.exponential(0.5, 200)
        labels = (scores > np.percentile(scores, 85)).astype(int)

        opt = AdaptiveThresholdOptimiser(config["m8_threshold"])
        threshold, f1, _ = opt.optimise_threshold(scores, labels, "test_machine")
        assert 0 <= f1 <= 1
        assert threshold > 0

    def test_compare_with_static(self, config):
        from modules.m8_threshold.bayesian_optimisation import AdaptiveThresholdOptimiser
        np.random.seed(42)
        scores = np.random.exponential(0.5, 300)
        labels = (scores > np.percentile(scores, 85)).astype(int)

        opt = AdaptiveThresholdOptimiser(config["m8_threshold"])
        result = opt.compare_with_static(scores, labels)
        assert "static_f1" in result
        assert "bayesian_f1" in result


# ─── M9: SHAP + DoWhy ───────────────────────────────────────────────────────

class TestM9Explainability:
    def test_shap_fallback(self):
        from modules.m9_explainability.shap_dowhy import SHAPExplainer
        from sklearn.ensemble import RandomForestClassifier

        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = (X[:, 0] > 0).astype(int)
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        rf.fit(X, y)

        explainer = SHAPExplainer(rf, model_type="tree",
                                   feature_names=[f"f{i}" for i in range(10)])
        explainer.fit(X)
        sv = explainer.explain(X[:20])
        assert sv is not None

    def test_causal_graph(self, config):
        from modules.m9_explainability.shap_dowhy import CausalAnalyser
        analyser = CausalAnalyser(config["m9_explainability"])
        rels = [("vib", "temp"), ("temp", "fault")]
        G = analyser.build_causal_graph(rels)
        # Either real graph or None (if dowhy not installed)
        # Either way, should not raise

    def test_fault_propagation_path(self, config):
        from modules.m9_explainability.shap_dowhy import CausalAnalyser
        analyser = CausalAnalyser(config["m9_explainability"])
        importances = {"vib_rms": 0.45, "temp_mean": 0.30, "pressure_std": 0.15, "current": 0.05}
        path, ranked = analyser.get_fault_propagation_path(importances, threshold=0.1)
        assert "vib_rms" in path
        assert len(ranked) > 0


# ─── M10: Edge Deployment ───────────────────────────────────────────────────

class TestM10Edge:
    def test_student_model_forward(self):
        import torch
        from modules.m10_edge.distillation_quantisation import StudentFaultCNN
        model = StudentFaultCNN(input_length=1024, num_classes=4)
        x = torch.randn(4, 1024)
        out = model(x)
        assert out.shape == (4, 4)

    def test_distillation_loss(self, config):
        import torch
        from modules.m10_edge.distillation_quantisation import (
            StudentFaultCNN, KnowledgeDistiller
        )
        from modules.m6_fault.cnn_1d import FaultCNN1D

        teacher = FaultCNN1D(1024, 4, [16, 32], [7, 5])
        student = StudentFaultCNN(1024, 4)
        distiller = KnowledgeDistiller(config["m10_edge"], teacher, student)

        s_logits = torch.randn(4, 4)
        t_logits = torch.randn(4, 4)
        labels = torch.randint(0, 4, (4,))
        loss = distiller.distillation_loss(s_logits, t_logits, labels)
        assert loss.item() >= 0

    def test_parameter_compression(self):
        import torch
        from modules.m10_edge.distillation_quantisation import StudentFaultCNN
        from modules.m6_fault.cnn_1d import FaultCNN1D

        teacher = FaultCNN1D(1024, 4, [32, 64, 128], [7, 5, 3])
        student = StudentFaultCNN(1024, 4)
        t_params = sum(p.numel() for p in teacher.parameters())
        s_params = sum(p.numel() for p in student.parameters())
        assert s_params < t_params, "Student should have fewer params than teacher"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
