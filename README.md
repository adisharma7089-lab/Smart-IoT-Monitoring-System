# 🏭 Smart Industrial IoT Monitoring Platform

> AI-powered IoT platform with 14 ML modules for real-time industrial machinery fault detection, health monitoring, and predictive maintenance — with per-machine interactive fault locator diagrams.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch) ![Flask](https://img.shields.io/badge/Flask-3.x-black?logo=flask) ![License](https://img.shields.io/badge/License-MIT-green)

---

## 🔍 What It Does

This platform ingests real-time IoT sensor data (temperature, vibration, pressure, current, RPM) and runs it through a pipeline of 14 specialised AI/ML modules — each tackling a distinct aspect of machine health. When a fault is detected, the system not only classifies the fault type but also **pinpoints the exact machinery components affected**, enabling maintenance teams to act with precision rather than guesswork.

Departments register their company, department, and machinery inventory, link IoT-monitored machines, and receive tailored alerts, PDF reports, and scheduled maintenance windows.

---

## ✨ Key Features

- **14 AI/ML modules** covering the full predictive maintenance pipeline
- **Interactive SVG fault locator** — unique diagram per machine type (Motor, Compressor, Pump, Conveyor, Turbine, Generator, Robot Arm, CNC Machine)
- **Per-machine fault mapping** — highlighted parts and maintenance actions specific to each machine type
- **One-click PDF report** generation with full analysis results
- **Real-time sensor input** with Normal / Warning / Critical scenario presets
- **User profiles** with machinery inventory and IoT-connected machine tracking
- **Analysis history** with fault type and health class logging

---

## 🧠 Module Overview

| # | Module | Algorithm | Type |
|---|--------|-----------|------|
| M1 | Anomaly Detection | Isolation Forest | Unsupervised |
| M2 | Signal Denoising | LSTM Autoencoder | Deep Learning |
| M3 | Predictive Maintenance | Random Forest | Supervised |
| M4 | Remaining Useful Life | LSTM Regression | Deep Learning |
| M5 | Sensor Fusion | Kalman Filter + GRU | Hybrid |
| M6 | Fault Classification | 1D CNN | Deep Learning |
| M7 | Load Forecasting | Temporal Fusion Transformer | Deep Learning |
| M8 | Adaptive Thresholds | Bayesian Optimisation | Optimisation |
| M9 | Root Cause Analysis | SHAP + DoWhy | Explainability |
| M10 | Edge Deployment | Knowledge Distillation + INT8 Quant | MLOps |
| M11 | Statistical Process Control | SPC / Cpk Analysis | Statistics |
| M12 | Energy & OEE Monitoring | Energy Analytics | Monitoring |
| M13 | Maintenance Scheduling | Rule-based + ML Override | Scheduling |
| M14 | Sensor Correlation | Cross-sensor Analysis | Analytics |

---

## 🖥️ Tech Stack

| Layer | Libraries |
|-------|-----------|
| Deep Learning | PyTorch, TensorFlow |
| ML | scikit-learn, XGBoost |
| Explainability | SHAP, DoWhy |
| Optimisation | Optuna |
| Edge / MLOps | ONNX Runtime |
| Web | Flask, HTML/CSS/JS |
| Visualisation | Plotly, matplotlib, seaborn |
| Reports | ReportLab (PDF) |

---

## 📁 Project Structure

```
smart_iot_platform/
├── app.py                    # Main Flask app + full dashboard UI
├── main.py                   # CLI pipeline runner
├── configs/
│   └── config.yaml           # Global configuration
├── modules/
│   ├── m1_anomaly/           # Isolation Forest
│   ├── m2_denoising/         # LSTM Autoencoder
│   ├── m3_maintenance/       # Random Forest health classification
│   ├── m4_rul/               # LSTM RUL regression
│   ├── m5_fusion/            # Kalman Filter + GRU sensor fusion
│   ├── m6_fault/             # 1D CNN fault classification
│   ├── m7_forecasting/       # Temporal Fusion Transformer
│   ├── m8_threshold/         # Bayesian Optimisation
│   ├── m9_explainability/    # SHAP + DoWhy
│   ├── m10_edge/             # Knowledge Distillation + Quantisation
│   ├── m11_spc/              # Statistical Process Control
│   ├── m12_energy/           # Energy & OEE monitoring
│   ├── m13_maintenance/      # Maintenance scheduler
│   └── m14_correlation/      # Sensor correlation
├── utils/                    # Shared data and plot utilities
├── notebooks/                # Jupyter demo notebooks
├── tests/                    # Unit tests (pytest)
└── outputs/
    ├── models/               # Trained model files (.pt, .pkl)
    ├── plots/                # Generated visualisations
    └── reports/              # PDF and JSON reports
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/smart-iot-platform.git
cd smart-iot-platform
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the training pipeline (optional — pretrained models included)
```bash
python main.py --all        # Run all 14 modules
python main.py --module m6  # Run a specific module
python main.py --demo       # Quick demo with synthetic data
```

### 4. Launch the web dashboard
```bash
python app.py
```
Then open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 📊 Datasets

| Module | Dataset | Source |
|--------|---------|--------|
| M1, M2 | Synthetic sensor CSV | Auto-generated |
| M3, M4 | NASA CMAPSS | [data.nasa.gov](https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data) |
| M6 | CWRU Bearing Data | [case.edu](https://engineering.case.edu/bearingdatacenter) |
| M7 | Power demand | Auto-generated synthetic |

Place downloaded files in `data/raw/`.

---

## 🔧 Supported Machine Types

The M6 fault locator renders a unique interactive SVG diagram per machine type, with fault-specific part highlighting:

`Motor` · `Compressor` · `Pump` · `Conveyor` · `Turbine` · `Generator` · `Robot Arm` · `CNC Machine`

---

## 📄 License

MIT License — free to use, modify, and distribute.