"""
main.py — Smart Industrial IoT Monitoring Platform - Main Pipeline Orchestrator

IMPROVEMENT: M11 (SPC), M12 (Energy OEE), M13 (Maintenance Scheduler),
and M14 (Sensor Correlation) are now wired into:
  - run_all_modules()
  - module_map (CLI --module flag)
  - print_summary()
  - pipeline_results.json output
"""

import argparse
import logging
import os
import sys
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.data_utils import load_config, setup_logging, set_seed


def run_all_modules(config):
    """Run the full 14-module pipeline with synthetic data."""
    results = {}

    # M1: Anomaly Detection
    from modules.m1_anomaly.isolation_forest import run_m1
    detector, result_df, m1_metrics = run_m1(config)
    results["m1"] = m1_metrics

    # M2: Signal Denoising
    from modules.m2_denoising.lstm_autoencoder import run_m2
    ae_trainer, _, _, _, m2_metrics = run_m2(config)
    results["m2"] = m2_metrics

    # M3: Predictive Maintenance — run first; reuse its model + data in M9
    from modules.m3_maintenance.random_forest import run_m3
    clf, m3_metrics = run_m3(config)
    results["m3"] = {"weighted_f1": m3_metrics["weighted_f1"]}

    # M4: Remaining Useful Life
    from modules.m4_rul.lstm_rul import run_m4
    rul_trainer, m4_metrics = run_m4(config)
    results["m4"] = m4_metrics

    # M5: Sensor Fusion
    from modules.m5_fusion.kalman_gru import run_m5
    fusion_model, m5_metrics = run_m5(config)
    results["m5"] = m5_metrics

    # M6: Fault Classification
    from modules.m6_fault.cnn_1d import run_m6
    fault_trainer, m6_metrics = run_m6(config)
    results["m6"] = {k: v for k, v in m6_metrics.items() if k == "accuracy"}

    # M7: Load Forecasting
    from modules.m7_forecasting.tft_forecaster import run_m7
    tft_trainer, m7_metrics = run_m7(config)
    results["m7"] = m7_metrics

    # M8: Adaptive Thresholds
    from modules.m8_threshold.bayesian_optimisation import run_m8
    optimiser, m8_results, comparison = run_m8(config)
    results["m8"] = {"comparison": comparison}

    # M9: Root Cause Analysis — reuse M3's trained model + data splits to avoid
    # retraining from scratch (single source of truth for the RF model).
    from modules.m9_explainability.shap_dowhy import run_m9
    explainer, causal, m9_metrics = run_m9(
        config,
        model=clf.model,
        X_train=clf.X_train,
        X_test=clf.X_test,
        feature_names=list(clf.X_train.columns),
    )
    results["m9"] = m9_metrics

    # M10: Edge Deployment
    from modules.m10_edge.distillation_quantisation import run_m10
    student, quantised, m10_metrics = run_m10(config)
    results["m10"] = {k: v for k, v in m10_metrics.items() if k != "onnx_path"}

    # ── M11 / M12 / M13 / M14 run in parallel — they are mutually independent ─
    # Shared sensor DataFrame for M11, M12, M14.
    from utils.data_utils import generate_synthetic_sensor_data
    df_sensor = generate_synthetic_sensor_data(n_samples=3000)

    def _run_m11():
        from modules.m11_spc.spc_analysis import run_m11
        analyser, result = run_m11(config, df=df_sensor)
        analyser.save()   # explicit save — guaranteed regardless of run_m11 internals
        return analyser, result

    def _run_m12():
        from modules.m12_energy.energy_oee import run_m12
        analyser, result = run_m12(config, df=df_sensor)
        analyser.save()   # explicit save — guaranteed regardless of run_m12 internals
        return analyser, result

    def _run_m13():
        from modules.m13_maintenance.maintenance_scheduler import run_m13
        return run_m13(config)

    def _run_m14():
        from modules.m14_correlation.sensor_correlation import run_m14
        analyser = run_m14(config, df=df_sensor)
        demo_sensors = {
            "temp_1": 62, "temp_2": 58, "vib_1": 1.8, "vib_2": 1.5,
            "pressure_1": 101, "pressure_2": 97, "current_1": 10.2, "current_2": 9.8,
        }
        return analyser, analyser.analyse(demo_sensors)

    futures_map = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures_map[pool.submit(_run_m11)] = "m11"
        futures_map[pool.submit(_run_m12)] = "m12"
        futures_map[pool.submit(_run_m13)] = "m13"
        futures_map[pool.submit(_run_m14)] = "m14"

        for fut in as_completed(futures_map):
            key = futures_map[fut]
            try:
                if key == "m11":
                    spc_analyser, spc_result = fut.result()
                    results["m11"] = {
                        "process_health":     spc_result["process_health"],
                        "overall_violations": spc_result["overall_violations"],
                        "worst_sensor":       spc_result.get("worst_sensor", ""),
                        "worst_cpk":          spc_result.get("worst_cpk", 0.0),
                        "summary":            spc_result["summary"],
                    }
                elif key == "m12":
                    energy_analyser, energy_result = fut.result()
                    results["m12"] = {
                        "oee_pct":                 energy_result["oee_pct"],
                        "oee_class":               energy_result["oee_class"],
                        "energy_efficiency_index": energy_result["energy_efficiency_index"],
                        "eei_class":               energy_result["eei_class"],
                    }
                elif key == "m13":
                    scheduler, maint_result = fut.result()
                    results["m13"] = {
                        "priority":              maint_result["priority"],
                        "next_maintenance_date": maint_result["next_maintenance_date"],
                        "urgency_score":         maint_result["urgency_score"],
                        "maintenance_type":      maint_result["maintenance_type"],
                    }
                elif key == "m14":
                    corr_analyser, corr_result = fut.result()
                    results["m14"] = {
                        "correlation_health": corr_result["correlation_health"],
                        "decoupled_pairs":    len(corr_result["decoupled_pairs"]),
                        "n_sensors":          corr_result["n_sensors"],
                    }
            except Exception as exc:
                logging.getLogger(__name__).error(f"Module {key} raised: {exc}", exc_info=True)
                results[key] = {"error": str(exc)}

    return results


def print_summary(results):
    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    module_names = {
        "m1":  "Anomaly Detection (Isolation Forest)",
        "m2":  "Signal Denoising (LSTM Autoencoder)",
        "m3":  "Predictive Maintenance (Random Forest)",
        "m4":  "Remaining Useful Life (LSTM Regression)",
        "m5":  "Sensor Fusion (Kalman + GRU)",
        "m6":  "Fault Classification (1D CNN)",
        "m7":  "Load Forecasting (TFT)",
        "m8":  "Adaptive Thresholds (Bayesian Opt.)",
        "m9":  "Root Cause Analysis (SHAP + DoWhy)",
        "m10": "Edge Deployment (Distillation + Quant.)",
        "m11": "Statistical Process Control (SPC / Cpk)",
        "m12": "Energy Efficiency & OEE",
        "m13": "Predictive Maintenance Scheduler",
        "m14": "Multi-Sensor Correlation Analysis",
    }
    for key, name in module_names.items():
        if key in results:
            print(f"  {key.upper()}: {name}")
            for metric, val in results[key].items():
                if not isinstance(val, dict):
                    print(f"        {metric}: {val}")
    print("=" * 60)
    print("Outputs saved to: outputs/")
    print("  Models:  outputs/models/")
    print("  Plots:   outputs/plots/")
    print("  Reports: outputs/reports/")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Smart IoT ML Platform")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--module", default=None, help="Run single module (m1..m14)")
    parser.add_argument("--all",  action="store_true", help="Run all 14 modules")
    parser.add_argument("--demo", action="store_true", help="Quick demo with reduced epochs")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.demo:
        config["m2_denoising"]["epochs"]   = 3
        config["m4_rul"]["epochs"]         = 5
        config["m5_fusion"]["epochs"]      = 3
        config["m6_fault"]["epochs"]       = 3
        config["m7_forecasting"]["epochs"] = 3
        config["m10_edge"]["distill_epochs"] = 3
        config["m8_threshold"]["n_trials"] = 20
        print("Demo mode: reduced epochs for quick run.")

    logger = setup_logging(config)
    set_seed(config["project"]["seed"])

    for d in ["outputs/models", "outputs/plots", "outputs/reports"]:
        os.makedirs(d, exist_ok=True)

    logger.info("Smart Industrial IoT Monitoring Platform")
    logger.info(f"Version: {config['project']['version']}")

    if args.all or args.demo:
        logger.info("Running full pipeline (all 14 modules)...")
        results = run_all_modules(config)
        print_summary(results)

        results_path = "outputs/reports/pipeline_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to {results_path}")

    elif args.module:
        module = args.module.lower()
        logger.info(f"Running module: {module}")

        module_map = {
            "m1":  ("modules.m1_anomaly.isolation_forest",           "run_m1"),
            "m2":  ("modules.m2_denoising.lstm_autoencoder",         "run_m2"),
            "m3":  ("modules.m3_maintenance.random_forest",          "run_m3"),
            "m4":  ("modules.m4_rul.lstm_rul",                       "run_m4"),
            "m5":  ("modules.m5_fusion.kalman_gru",                  "run_m5"),
            "m6":  ("modules.m6_fault.cnn_1d",                       "run_m6"),
            "m7":  ("modules.m7_forecasting.tft_forecaster",         "run_m7"),
            "m8":  ("modules.m8_threshold.bayesian_optimisation",    "run_m8"),
            "m9":  ("modules.m9_explainability.shap_dowhy",          "run_m9"),
            "m10": ("modules.m10_edge.distillation_quantisation",    "run_m10"),
            "m11": ("modules.m11_spc.spc_analysis",                  "run_m11"),
            "m12": ("modules.m12_energy.energy_oee",                 "run_m12"),
            "m13": ("modules.m13_maintenance.maintenance_scheduler", "run_m13"),
            "m14": ("modules.m14_correlation.sensor_correlation",    "run_m14"),
        }

        if module not in module_map:
            print(f"Unknown module '{module}'. Choose from: {list(module_map.keys())}")
            sys.exit(1)

        mod_path, func_name = module_map[module]
        import importlib
        mod = importlib.import_module(mod_path)
        run_func = getattr(mod, func_name)
        run_func(config)
        logger.info(f"Module {module} complete.")

    else:
        parser.print_help()
        print("\nExamples:")
        print("  python main.py --demo            # Quick demo of all 14 modules")
        print("  python main.py --all             # Full training pipeline")
        print("  python main.py --module m1       # Run only anomaly detection")
        print("  python main.py --module m11      # Run only SPC analysis")
        print("  python main.py --module m14      # Run only correlation analysis")


if __name__ == "__main__":
    main()