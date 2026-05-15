"""
modules/m9_explainability/shap_dowhy.py
M9 - Root Cause Analysis using SHAP + Causal Graph (DoWhy)
SHAP explains which features drove a prediction.
DoWhy identifies causal fault propagation paths.
"""

import numpy as np
import pandas as pd
import logging
import os
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger("M9_Explainability")


class SHAPExplainer:
    """
    SHAP-based feature attribution for tree and neural network models.
    Explains individual predictions and generates global importance summaries.
    """

    def __init__(self, model, model_type="tree", feature_names=None):
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None

    def fit(self, X_background):
        """Initialise SHAP explainer with background data."""
        try:
            import shap
            if self.model_type == "tree":
                self.explainer = shap.TreeExplainer(self.model)
            elif self.model_type == "deep":
                X_bg = X_background[:100]  # Sample background
                self.explainer = shap.DeepExplainer(self.model, X_bg)
            else:
                self.explainer = shap.KernelExplainer(self.model.predict_proba, X_background[:50])
            logger.info(f"SHAP explainer initialised (type={self.model_type})")
        except ImportError:
            logger.warning("SHAP not installed. Run: pip install shap")
            self.explainer = None

    def explain(self, X, n_samples=None):
        """Compute SHAP values for a set of samples."""
        if self.explainer is None:
            return self._fallback_explain(X)
        try:
            import shap
            X_arr = X.values if isinstance(X, pd.DataFrame) else X
            if n_samples:
                X_arr = X_arr[:n_samples]
            self.shap_values = self.explainer.shap_values(X_arr)
            return self.shap_values
        except Exception as e:
            logger.warning(f"SHAP explain failed: {e}. Using fallback.")
            return self._fallback_explain(X)

    def _fallback_explain(self, X):
        """Fallback: use permutation importance when SHAP is unavailable.

        Computes mean absolute change in model output when each feature is
        shuffled independently.  Returns an array of shape (n_features,)
        broadcast to (n_samples, n_features) so the rest of the pipeline
        (get_global_importance, plot_summary, explain_prediction) works
        without modification.
        """
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.array(X)
        n_samples, n_features = X_arr.shape

        # Try to get a callable predict function
        predict_fn = None
        if hasattr(self.model, "predict_proba"):
            predict_fn = lambda a: self.model.predict_proba(a)[:, 1]
        elif hasattr(self.model, "predict"):
            predict_fn = self.model.predict
        elif callable(self.model):
            predict_fn = self.model

        if predict_fn is None:
            # Last resort: return zeros so downstream code doesn't crash
            logger.warning("_fallback_explain: model has no predict method; returning zero importances.")
            shap_approx = np.zeros((n_samples, n_features), dtype=np.float32)
            self.shap_values = shap_approx
            return shap_approx

        try:
            baseline_preds = predict_fn(X_arr)
            importances = np.zeros(n_features, dtype=np.float64)
            rng = np.random.default_rng(42)
            for i in range(n_features):
                X_perm = X_arr.copy()
                X_perm[:, i] = rng.permutation(X_perm[:, i])
                perm_preds = predict_fn(X_perm)
                importances[i] = np.mean(np.abs(baseline_preds - perm_preds))

            # Broadcast to (n_samples, n_features) so existing callers work
            shap_approx = np.tile(importances, (n_samples, 1)).astype(np.float32)
            self.shap_values = shap_approx
            logger.info("_fallback_explain: used permutation importance (SHAP not available).")
            return shap_approx
        except Exception as e:
            logger.warning(f"_fallback_explain permutation step failed ({e}); returning zero importances.")
            shap_approx = np.zeros((n_samples, n_features), dtype=np.float32)
            self.shap_values = shap_approx
            return shap_approx

    def get_global_importance(self):
        """Compute mean absolute SHAP value per feature."""
        if self.shap_values is None:
            return None
        sv = self.shap_values
        if isinstance(sv, list):  # Multi-class
            sv = np.abs(np.array(sv)).mean(0)
        return np.mean(np.abs(sv), axis=0)

    def explain_prediction(self, x_single, prediction_label=None):
        """Generate text explanation for a single prediction."""
        if self.shap_values is None or self.feature_names is None:
            return "SHAP explanation not available."

        sv = self.shap_values

        # Multi-class: list of arrays (one per class) → take mean absolute across classes
        if isinstance(sv, list):
            sv = np.mean(np.abs(np.array(sv)), axis=0)  # (n_samples, n_features)

        # Ensure sv is 2D (n_samples, n_features)
        sv = np.array(sv)
        if sv.ndim == 1:
            sv = sv.reshape(1, -1)

        # Flatten each feature's value to a scalar (mean across classes if still 2D per feature)
        row = sv[0]  # shape: (n_features,) or (n_features, n_classes)
        if row.ndim > 1:
            row = row.mean(axis=-1)

        scalar_row = [float(np.mean(v)) for v in row]
        contributions = dict(zip(self.feature_names, scalar_row))
        top_pos = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:3]
        top_neg = sorted(contributions.items(), key=lambda x: x[1])[:3]

        explanation = []
        if prediction_label:
            explanation.append(f"Prediction: {prediction_label}")
        explanation.append("Top features INCREASING fault probability:")
        for feat, val in top_pos:
            explanation.append(f"  + {feat}: {val:+.4f}")
        explanation.append("Top features DECREASING fault probability:")
        for feat, val in top_neg:
            explanation.append(f"  - {feat}: {val:+.4f}")

        return "\n".join(explanation)

    def plot_summary(self, X, output_path="outputs/plots/m9_shap_summary.png"):
        """Generate SHAP summary bar plot."""
        try:
            import matplotlib.pyplot as plt
            sv = self.shap_values

            # Handle multi-class: list of arrays → stack and average absolute values
            if isinstance(sv, list):
                sv = np.mean(np.abs(np.array(sv)), axis=0)  # (n_samples, n_features)
            sv = np.array(sv)
            # Handle 3D case (n_classes, n_samples, n_features)
            if sv.ndim == 3:
                sv = np.mean(np.abs(sv), axis=0)

            # Compute per-feature importance as 1D float array
            importances = np.mean(np.abs(sv), axis=0)
            if importances.ndim > 1:
                importances = importances.mean(axis=-1)
            importances = importances.flatten().astype(float)

            feat_names = self.feature_names or [f"f{i}" for i in range(len(importances))]
            n_show = min(15, len(importances))
            idx = np.argsort(importances)[-n_show:]

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(range(len(idx)), importances[idx], color="#534AB7", alpha=0.85)
            ax.set_yticks(range(len(idx)))
            ax.set_yticklabels([feat_names[i] for i in idx], fontsize=9)
            ax.set_xlabel("Mean |SHAP Value|")
            ax.set_title("M9: SHAP Feature Importance (Global)", fontweight="bold")
            plt.tight_layout()
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            fig.savefig(output_path, bbox_inches="tight", dpi=120)
            plt.close(fig)
            logger.info(f"SHAP summary plot saved: {output_path}")
        except Exception as e:
            logger.warning(f"Could not generate SHAP plot: {e}")


class CausalAnalyser:
    """
    DoWhy-based causal graph analysis for fault propagation.
    Distinguishes correlation from causation in sensor relationships.
    """

    def __init__(self, config):
        self.config = config
        self.model = None
        self.causal_effects = {}

    def build_causal_graph(self, causal_relationships):
        """
        causal_relationships: list of (cause, effect) tuples.
        E.g. [("vib_1", "temp_1"), ("temp_1", "fault")]
        """
        try:
            import dowhy
            from dowhy import CausalModel
            import networkx as nx

            G = nx.DiGraph()
            for cause, effect in causal_relationships:
                G.add_edge(cause, effect)

            gml = "graph [\n"
            for node in G.nodes():
                gml += f'  node [ id "{node}" label "{node}" ]\n'
            for u, v in G.edges():
                gml += f'  edge [ source "{u}" target "{v}" ]\n'
            gml += "]"

            self.graph_gml = gml
            self.causal_graph = G
            logger.info(f"Causal graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            return G
        except ImportError:
            logger.warning("DoWhy not installed. Run: pip install dowhy")
            return None

    def estimate_causal_effect(self, df, treatment, outcome):
        """Estimate causal effect of treatment on outcome using backdoor criterion."""
        try:
            from dowhy import CausalModel
            model = CausalModel(
                data=df,
                treatment=treatment,
                outcome=outcome,
                graph=self.graph_gml
            )
            identified = model.identify_effect(proceed_when_unidentifiable=True)
            estimate = model.estimate_effect(
                identified,
                method_name="backdoor.linear_regression"
            )
            effect = estimate.value
            self.causal_effects[f"{treatment}->{outcome}"] = effect
            logger.info(f"Causal effect {treatment} -> {outcome}: {effect:.4f}")
            return effect
        except Exception as e:
            logger.warning(f"Causal estimation failed: {e}. Returning correlation proxy.")
            effect = df[treatment].corr(df[outcome])
            self.causal_effects[f"{treatment}->{outcome}"] = effect
            return effect

    def get_fault_propagation_path(self, sensor_importances, threshold=0.1):
        """Identify likely fault propagation path from SHAP importances."""
        # Cast to scalar float to avoid numpy array comparison ambiguity
        cleaned = {k: float(np.mean(v)) for k, v in sensor_importances.items()}
        important_sensors = {k: v for k, v in cleaned.items() if v > threshold}
        sorted_sensors = sorted(important_sensors.items(), key=lambda x: x[1], reverse=True)
        path = " → ".join([s for s, _ in sorted_sensors[:5]])
        logger.info(f"Fault propagation path: {path}")
        return path, sorted_sensors


def run_m9(config, model=None, X_train=None, X_test=None, feature_names=None):
    from utils.data_utils import generate_cmapss_like_data
    from modules.m3_maintenance.random_forest import engineer_features, MaintenanceClassifier
    import matplotlib.pyplot as plt
    from utils.plot_utils import save_plot

    logger.info("="*50)
    logger.info("MODULE 9: Root Cause Analysis (SHAP + DoWhy)")
    logger.info("="*50)

    # Use Random Forest from M3 as the model to explain
    if model is None:
        df = generate_cmapss_like_data(n_engines=60)
        sensor_cols = [f"s{i}" for i in range(1, 22)]
        feat_df = engineer_features(df, sensor_cols, window_size=30).dropna()
        target = "health_class"
        X = feat_df.drop(columns=[target])
        y = feat_df[target]

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        clf = MaintenanceClassifier(config["m3_maintenance"])
        clf.fit(X_train, y_train)
        rf_model = clf.model
        feature_names = list(X_train.columns)
    else:
        rf_model = model
        if X_train is None or X_test is None:
            raise ValueError("Must provide X_train and X_test when passing a pre-trained model")

    # SHAP Explanations
    explainer = SHAPExplainer(rf_model, model_type="tree", feature_names=feature_names)
    X_bg = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
    explainer.fit(X_bg)
    shap_vals = explainer.explain(X_test, n_samples=config["m9_explainability"]["n_shap_samples"])

    explainer.plot_summary(X_test, "outputs/plots/m9_shap_summary.png")

    # Text explanation for a single fault sample
    explanation_text = explainer.explain_prediction(
        X_test.iloc[0] if isinstance(X_test, pd.DataFrame) else X_test[0],
        prediction_label="Critical"
    )
    print("\n" + "="*40)
    print("Sample SHAP Explanation:")
    print(explanation_text)

    # Causal analysis
    causal = CausalAnalyser(config["m9_explainability"])
    causal_rels = [
        ("vib_1_rms", "temp_1_mean"), ("vib_1_rms", "pressure_1_mean"),
        ("temp_1_mean", "current_1_mean"), ("pressure_1_mean", "current_1_mean")
    ]
    valid_rels = [(c, e) for c, e in causal_rels
                  if c in feature_names and e in feature_names][:4]
    if valid_rels:
        G = causal.build_causal_graph(valid_rels)

    # Fault path from SHAP importances
    global_imp = explainer.get_global_importance()
    if global_imp is not None:
        imp_dict = dict(zip(feature_names, global_imp))
        path, ranked = causal.get_fault_propagation_path(imp_dict, threshold=0.01)
        print(f"\nFault Propagation Path: {path}")

    logger.info("M9 complete.\n")
    return explainer, causal, {"explanation": explanation_text}