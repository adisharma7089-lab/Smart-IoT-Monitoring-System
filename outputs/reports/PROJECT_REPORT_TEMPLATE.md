# Smart Industrial IoT Monitoring Platform
## Project Report

**Student:** [Your Name]  
**Institution:** [Your College/University]  
**Department:** [Computer Science / Data Science / AI]  
**Submission Date:** [Date]  
**Guide / Supervisor:** [Name]

---

## Abstract

This project presents a comprehensive AI/ML platform for industrial IoT sensor monitoring, implementing 10 distinct algorithms spanning anomaly detection, predictive maintenance, signal processing, time-series forecasting, explainability, and edge deployment. The platform processes multivariate sensor streams from industrial machinery to enable proactive maintenance, early fault detection, and intelligent automation. All algorithms are implemented in Python using PyTorch and scikit-learn, with a modular architecture suitable for real-world deployment.

---

## 1. Introduction

Industrial IoT systems generate vast amounts of sensor data from machinery including temperature, vibration, pressure, and current sensors. Unplanned equipment failures cost manufacturing industries billions annually. This project builds an end-to-end ML platform addressing:

- **Anomaly Detection**: Identify unusual sensor readings without labelled data
- **Predictive Maintenance**: Classify machine health before failure occurs
- **Remaining Useful Life**: Estimate time-to-failure quantitatively
- **Fault Classification**: Identify specific fault types from vibration signatures
- **Load Forecasting**: Predict future energy/machine loads
- **Explainability**: Explain model decisions to maintenance engineers
- **Edge Deployment**: Run models on resource-constrained IoT hardware

---

## 2. System Architecture

```
Raw Sensor Data
      │
      ▼
┌─────────────┐    ┌─────────────┐
│ M1: Anomaly │    │ M2: Denoise │
│   Detection │    │    Signal   │
└──────┬──────┘    └──────┬──────┘
       │                  │
       ▼                  ▼
┌─────────────────────────────────┐
│         M5: Sensor Fusion       │
│        (Kalman Filter + GRU)    │
└─────────────────┬───────────────┘
                  │
       ┌──────────┼──────────┐
       ▼          ▼          ▼
┌──────────┐ ┌────────┐ ┌────────┐
│M3: Maint.│ │M4: RUL │ │M6:Fault│
│  RF Clf  │ │  LSTM  │ │1D CNN  │
└──────────┘ └────────┘ └────────┘
       │          │          │
       └──────────┼──────────┘
                  ▼
┌─────────────────────────────────┐
│  M7: Load Forecasting (TFT)     │
│  M8: Adaptive Thresholds (BO)   │
│  M9: Root Cause (SHAP+DoWhy)    │
└─────────────────┬───────────────┘
                  ▼
┌─────────────────────────────────┐
│  M10: Edge Deployment           │
│  (Distillation + INT8 Quant)    │
└─────────────────────────────────┘
```

---

## 3. Module Descriptions

### M1 — Anomaly Detection (Isolation Forest)

**Algorithm**: Isolation Forest  
**Type**: Unsupervised  
**Library**: scikit-learn

Isolation Forest detects anomalies by recursively partitioning the feature space using random splits. Anomalous points require fewer splits to isolate and receive higher anomaly scores. No labelled data is required, making it ideal for industrial deployments where fault labels are scarce.

**Key Parameters**: `n_estimators=100`, `contamination=0.05`  
**Metric**: F1-score, AUC-ROC  
**Result**: [Fill in after running]

---

### M2 — Signal Denoising (LSTM Autoencoder)

**Algorithm**: LSTM Autoencoder  
**Type**: Deep Learning (PyTorch)

An LSTM encoder compresses noisy sensor sequences into a latent vector; the decoder reconstructs clean signals. High reconstruction error at inference time indicates signal anomalies or noise spikes. The latent space also enables dimensionality reduction for downstream modules.

**Architecture**: Encoder (LSTM → FC) + Decoder (FC → LSTM → FC)  
**Loss**: MSE reconstruction loss  
**Result**: [Fill in after running]

---

### M3 — Predictive Maintenance (Random Forest)

**Algorithm**: Random Forest Classifier  
**Type**: Supervised  
**Library**: scikit-learn

Engineered features (RMS, peak-to-peak, FFT peaks, skewness, kurtosis) are extracted from sliding windows of sensor data. Random Forest classifies machine health as Healthy / Warning / Critical. Feature importances guide maintenance prioritisation.

**Features**: 11 statistical features × 21 sensors = 231 features  
**Classes**: Healthy, Warning, Critical  
**Cross-val F1**: [Fill in]

---

### M4 — Remaining Useful Life (LSTM Regression)

**Algorithm**: Multi-layer LSTM with Attention  
**Type**: Deep Learning (PyTorch)  
**Dataset**: NASA CMAPSS-like turbofan engine data

A sequence-to-one LSTM with attention mechanism regresses the Remaining Useful Life (cycles until failure) from a sliding window of sensor history. Trained with asymmetric NASA scoring function that penalises late predictions more than early ones.

**Architecture**: 3-layer LSTM → Attention → FC regressor  
**Metric**: RMSE, MAE, NASA Score  
**Result**: [Fill in]

---

### M5 — Sensor Fusion (Kalman Filter + GRU)

**Algorithm**: Kalman Filter + GRU Residual Corrector  
**Type**: Hybrid

Step 1: Kalman Filter provides principled linear state estimates with uncertainty quantification. Step 2: A GRU network learns non-linear residual corrections from the Kalman innovations. This hybrid approach handles both linear dynamics (Kalman) and complex sensor interactions (GRU).

**Result**: Fusion MSE vs noisy input MSE — [Fill in]

---

### M6 — Fault Classification (1D CNN)

**Algorithm**: 1D Convolutional Neural Network  
**Type**: Deep Learning (PyTorch)  
**Dataset**: CWRU Bearing-like vibration data

Stacked 1D conv blocks with batch normalisation extract multi-scale frequency patterns from raw vibration waveforms. Global average pooling reduces spatial dimensions before the classification head. End-to-end training requires no hand-crafted features.

**Classes**: Normal, Bearing Wear, Imbalance, Misalignment  
**Test Accuracy**: [Fill in]

---

### M7 — Load Forecasting (Temporal Fusion Transformer)

**Algorithm**: Simplified Temporal Fusion Transformer  
**Type**: Deep Learning (PyTorch)

TFT combines LSTM encoding, multi-head attention, and Gated Residual Networks for multi-horizon probabilistic forecasting. Outputs three quantiles (p10, p50, p90) enabling confidence interval estimation alongside point forecasts.

**Horizon**: 24 steps  
**Loss**: Quantile (Pinball) loss  
**MAE**: [Fill in]

---

### M8 — Adaptive Thresholds (Bayesian Optimisation)

**Algorithm**: Tree-structured Parzen Estimator (Optuna)  
**Type**: Black-box Optimisation

Instead of fixed percentile thresholds, Bayesian Optimisation finds the threshold that maximises F1-score on labelled fault events. The TPE surrogate model builds a probabilistic model of the objective and focuses trials on promising threshold regions.

**Improvement over static threshold**: [Fill in]%

---

### M9 — Root Cause Analysis (SHAP + DoWhy)

**Algorithm**: SHAP (SHapley Additive exPlanations) + DoWhy  
**Type**: Explainability

SHAP values assign each feature its contribution to the model output based on Shapley values from cooperative game theory. DoWhy constructs a causal graph of sensor relationships to distinguish correlation from causation, tracing fault propagation paths through the system.

**Use case**: Explain why a machine was classified Critical, and trace which sensor triggered the fault chain.

---

### M10 — Edge Deployment (Knowledge Distillation + INT8 Quantisation)

**Algorithm**: Knowledge Distillation + Dynamic INT8 Quantisation + ONNX Export  
**Type**: MLOps / Edge AI

A lightweight student CNN is trained to mimic the teacher's soft probability outputs (temperature-scaled KL divergence) rather than just hard labels. The distilled student is then INT8-quantised using PyTorch's dynamic quantisation, reducing model size ~4x and inference latency ~2-3x on CPU devices like Raspberry Pi or NVIDIA Jetson Nano.

**Compression ratio**: [Fill in]x  
**Accuracy retained**: [Fill in]%

---

## 4. Dataset Summary

| Module | Dataset | Samples | Features |
|--------|---------|---------|----------|
| M1, M2, M5 | Synthetic sensor data | 5,000 | 8 sensors |
| M3, M4, M9 | CMAPSS-like engine data | ~50,000 | 21 sensors |
| M6, M10 | CWRU-like bearing data | 2,000 | Raw vibration (1024 pts) |
| M7 | Synthetic load data | 5,000 | Load + time features |
| M8 | Simulated anomaly scores | 1,000 per machine | — |

---

## 5. Results Summary

| Module | Algorithm | Key Metric | Value |
|--------|-----------|------------|-------|
| M1 | Isolation Forest | AUC-ROC | — |
| M2 | LSTM Autoencoder | Reconstruction MSE | — |
| M3 | Random Forest | Weighted F1 | — |
| M4 | LSTM + Attention | RMSE (RUL) | — |
| M5 | Kalman + GRU | Fusion MSE | — |
| M6 | 1D CNN | Accuracy | — |
| M7 | TFT | MAE | — |
| M8 | Bayesian Opt. | F1 improvement | — |
| M9 | SHAP + DoWhy | Top causal path | — |
| M10 | Distillation | Compression ratio | — |

*Fill in values after running `python main.py --all`*

---

## 6. Conclusion

This project successfully implements a 10-module AI/ML pipeline for industrial IoT monitoring. The modular architecture allows independent development and testing of each algorithm while the unified pipeline enables seamless data flow between modules. Future work could include:

1. Integration with real SCADA systems via MQTT/OPC-UA protocols
2. Online learning to adapt models to distribution shift over time
3. Federated learning across multiple factory sites
4. Deployment to NVIDIA Jetson AGX for GPU-accelerated edge inference

---

## 7. References

1. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. ICDM.
2. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
3. Lim, B., et al. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting.
4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. NeurIPS.
5. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. arXiv.
6. NASA CMAPSS Dataset: https://data.nasa.gov
7. Case Western Reserve University Bearing Data Center: https://engineering.case.edu/bearingdatacenter
