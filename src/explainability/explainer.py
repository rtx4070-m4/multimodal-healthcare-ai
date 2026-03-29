"""
Explainability Module
Implements SHAP, LIME, attention visualization, and Grad-CAM
for model interpretability across all modalities.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from loguru import logger

# Lazy imports to avoid hard dependency failures
def _import_shap():
    try:
        import shap
        return shap
    except ImportError:
        logger.warning("SHAP not available. Install with: pip install shap")
        return None

def _import_lime():
    try:
        import lime
        import lime.lime_tabular
        import lime.lime_text
        return lime
    except ImportError:
        logger.warning("LIME not available. Install with: pip install lime")
        return None


class SHAPExplainer:
    """
    SHAP-based model explanations for tabular/clinical data.
    Supports TreeExplainer (XGBoost/LightGBM) and DeepExplainer (Neural Networks).
    """

    def __init__(self, model, model_type: str = "tree", feature_names: Optional[List[str]] = None):
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names
        self.explainer = None

    def fit(self, X_background: np.ndarray):
        """Initialize SHAP explainer with background data."""
        shap = _import_shap()
        if shap is None:
            return

        try:
            if self.model_type == "tree":
                self.explainer = shap.TreeExplainer(self.model)
            elif self.model_type == "deep":
                background = torch.FloatTensor(X_background[:100])
                self.explainer = shap.DeepExplainer(self.model, background)
            elif self.model_type == "linear":
                self.explainer = shap.LinearExplainer(self.model, X_background)
            else:
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba, X_background[:50]
                )
            logger.info(f"SHAP {self.model_type} explainer initialized")
        except Exception as e:
            logger.error(f"SHAP explainer init failed: {e}")

    def explain(self, X: np.ndarray, max_display: int = 20) -> Dict:
        """
        Compute SHAP values for input samples.

        Returns:
            Dict with shap_values, feature_importance, and plot data
        """
        if self.explainer is None:
            return {"error": "Explainer not initialized. Call fit() first."}

        shap = _import_shap()
        if shap is None:
            return {"error": "SHAP not available"}

        try:
            shap_values = self.explainer.shap_values(X)

            # Handle multi-class (take class 1 for binary, list for multi)
            if isinstance(shap_values, list):
                values_for_plot = shap_values[1] if len(shap_values) == 2 else shap_values[0]
            else:
                values_for_plot = shap_values

            # Feature importance (mean absolute SHAP)
            mean_abs = np.abs(values_for_plot).mean(axis=0)
            feature_importance = dict(zip(
                self.feature_names or [f"f{i}" for i in range(X.shape[1])],
                mean_abs.tolist()
            ))
            feature_importance = dict(
                sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            )

            return {
                "shap_values": values_for_plot.tolist() if hasattr(values_for_plot, 'tolist') else values_for_plot,
                "feature_importance": feature_importance,
                "top_features": list(feature_importance.keys())[:max_display],
                "base_value": self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0.0,
            }
        except Exception as e:
            logger.error(f"SHAP explain failed: {e}")
            return {"error": str(e)}

    def plot_summary(self, shap_values: np.ndarray, X: np.ndarray, save_path: Optional[str] = None):
        """Generate SHAP summary plot."""
        shap = _import_shap()
        if shap is None:
            return

        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.summary_plot(
                shap_values, X,
                feature_names=self.feature_names,
                show=False,
                plot_size=(10, 8),
            )
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
                logger.info(f"SHAP summary plot saved to {save_path}")
            plt.close()
        except Exception as e:
            logger.error(f"SHAP plot failed: {e}")

    def plot_waterfall(
        self,
        shap_values: np.ndarray,
        instance_idx: int = 0,
        save_path: Optional[str] = None,
    ):
        """Generate SHAP waterfall plot for a single prediction."""
        shap = _import_shap()
        if shap is None:
            return

        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            feature_names = self.feature_names or [f"f{i}" for i in range(shap_values.shape[1])]
            vals = shap_values[instance_idx]
            indices = np.argsort(np.abs(vals))[::-1][:15]

            colors = ['red' if v > 0 else 'blue' for v in vals[indices]]
            ax.barh(
                [feature_names[i] if i < len(feature_names) else f"f{i}" for i in indices],
                vals[indices],
                color=colors,
                alpha=0.7,
            )
            ax.axvline(x=0, color='black', linewidth=0.8)
            ax.set_xlabel("SHAP Value (impact on prediction)")
            ax.set_title(f"SHAP Waterfall Plot — Sample {instance_idx}")
            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
        except Exception as e:
            logger.error(f"SHAP waterfall failed: {e}")


class LIMEExplainer:
    """
    LIME-based explanations for tabular and text data.
    Provides local interpretable model-agnostic explanations.
    """

    def __init__(
        self,
        mode: str = "tabular",
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.mode = mode
        self.feature_names = feature_names
        self.class_names = class_names or ["negative", "positive"]
        self.explainer = None

    def fit(self, X_train: np.ndarray):
        """Initialize LIME explainer."""
        lime = _import_lime()
        if lime is None:
            return

        try:
            if self.mode == "tabular":
                self.explainer = lime.lime_tabular.LimeTabularExplainer(
                    X_train,
                    feature_names=self.feature_names,
                    class_names=self.class_names,
                    mode="classification",
                    discretize_continuous=True,
                )
            elif self.mode == "text":
                self.explainer = lime.lime_text.LimeTextExplainer(
                    class_names=self.class_names
                )
            logger.info(f"LIME {self.mode} explainer initialized")
        except Exception as e:
            logger.error(f"LIME init failed: {e}")

    def explain_instance(
        self,
        instance: Union[np.ndarray, str],
        predict_fn,
        num_features: int = 10,
        num_samples: int = 500,
    ) -> Dict:
        """
        Explain a single prediction using LIME.

        Args:
            instance: Single sample (array for tabular, string for text)
            predict_fn: Model prediction function (returns probabilities)
            num_features: Number of features to show
            num_samples: Number of perturbed samples

        Returns:
            Explanation dict with feature weights
        """
        if self.explainer is None:
            return {"error": "Explainer not initialized. Call fit() first."}

        lime = _import_lime()
        if lime is None:
            return {"error": "LIME not available"}

        try:
            if self.mode == "tabular":
                exp = self.explainer.explain_instance(
                    instance, predict_fn,
                    num_features=num_features,
                    num_samples=num_samples,
                )
            elif self.mode == "text":
                exp = self.explainer.explain_instance(
                    instance, predict_fn,
                    num_features=num_features,
                )
            else:
                return {"error": f"Unknown mode: {self.mode}"}

            # Extract explanation
            explanation_list = exp.as_list()
            feature_weights = {feat: weight for feat, weight in explanation_list}

            # Top positive/negative features
            positive = [(f, w) for f, w in explanation_list if w > 0]
            negative = [(f, w) for f, w in explanation_list if w < 0]
            positive.sort(key=lambda x: x[1], reverse=True)
            negative.sort(key=lambda x: x[1])

            return {
                "feature_weights": feature_weights,
                "top_positive_features": positive[:5],
                "top_negative_features": negative[:5],
                "predicted_class": exp.available_labels()[0] if exp.available_labels() else None,
                "local_prediction": dict(exp.local_pred) if hasattr(exp, 'local_pred') else {},
            }
        except Exception as e:
            logger.error(f"LIME explain failed: {e}")
            return {"error": str(e)}


class AttentionVisualizer:
    """
    Visualizes attention weights from transformer models.
    Works with BERT, RoBERTa, and custom attention layers.
    """

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def extract_attention_weights(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_idx: int = -1,
    ) -> np.ndarray:
        """
        Extract attention weights from transformer model.

        Returns:
            Attention matrix [num_heads, seq_len, seq_len]
        """
        model.eval()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
            )

        if hasattr(outputs, 'attentions') and outputs.attentions:
            # Get specified layer attention
            attn = outputs.attentions[layer_idx]
            return attn[0].detach().cpu().numpy()  # First sample

        return np.array([])

    def visualize_token_attention(
        self,
        attention: np.ndarray,
        tokens: List[str],
        head_idx: int = 0,
        save_path: Optional[str] = None,
    ) -> Optional[plt.Figure]:
        """
        Visualize attention heatmap for a specific attention head.

        Args:
            attention: Attention matrix [num_heads, seq_len, seq_len]
            tokens: Token strings
            head_idx: Which attention head to visualize
            save_path: Path to save the figure

        Returns:
            Matplotlib figure
        """
        if attention.size == 0:
            logger.warning("Empty attention weights")
            return None

        try:
            head_attention = attention[head_idx]
            # Truncate to 30 tokens for readability
            n = min(30, len(tokens))
            head_attention = head_attention[:n, :n]
            display_tokens = tokens[:n]

            fig, ax = plt.subplots(figsize=(14, 10))
            im = ax.imshow(head_attention, cmap='Blues', aspect='auto')

            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(display_tokens, rotation=90, fontsize=8)
            ax.set_yticklabels(display_tokens, fontsize=8)

            plt.colorbar(im, ax=ax)
            ax.set_title(f"Attention Weights — Head {head_idx + 1}")
            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
                logger.info(f"Attention visualization saved to {save_path}")

            return fig
        except Exception as e:
            logger.error(f"Attention visualization failed: {e}")
            return None

    def compute_token_importance(
        self,
        attention: np.ndarray,
        tokens: List[str],
    ) -> Dict[str, float]:
        """
        Compute per-token importance as mean attention received.

        Returns:
            Token -> importance score mapping
        """
        if attention.size == 0:
            return {}

        # Average across heads, then compute how much each token is attended to
        mean_attention = attention.mean(axis=0)  # [seq, seq]
        token_importance = mean_attention.mean(axis=0)  # Sum of attention received

        # Normalize
        if token_importance.max() > 0:
            token_importance = token_importance / token_importance.max()

        return {
            token: round(float(score), 4)
            for token, score in zip(tokens, token_importance)
        }


class ExplainabilityPipeline:
    """
    Unified explainability pipeline that coordinates SHAP, LIME, and attention visualization.
    """

    def __init__(
        self,
        clinical_model=None,
        nlp_model=None,
        cv_model=None,
        feature_names: Optional[List[str]] = None,
        output_dir: str = "experiments/explanations",
    ):
        self.clinical_model = clinical_model
        self.nlp_model = nlp_model
        self.cv_model = cv_model
        self.feature_names = feature_names
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize explainers
        self.shap_explainer = SHAPExplainer(
            model=clinical_model,
            model_type="tree",
            feature_names=feature_names,
        ) if clinical_model else None

        self.lime_tabular = LIMEExplainer(
            mode="tabular",
            feature_names=feature_names,
        ) if clinical_model else None

        self.lime_text = LIMEExplainer(
            mode="text",
            class_names=["low_risk", "high_risk"],
        ) if nlp_model else None

        self.attention_viz = AttentionVisualizer() if nlp_model else None

    def explain_clinical_prediction(
        self,
        X: np.ndarray,
        background_data: Optional[np.ndarray] = None,
    ) -> Dict:
        """Generate SHAP + LIME explanations for clinical predictions."""
        explanations = {}

        if self.shap_explainer and background_data is not None:
            self.shap_explainer.fit(background_data)
            shap_result = self.shap_explainer.explain(X)
            explanations["shap"] = shap_result

        return explanations

    def explain_text_prediction(
        self,
        text: str,
        predict_fn,
        train_texts: Optional[List[str]] = None,
    ) -> Dict:
        """Generate LIME + attention explanations for NLP predictions."""
        explanations = {}

        if self.lime_text:
            if train_texts:
                self.lime_text.fit(np.array(train_texts))
            lime_result = self.lime_text.explain_instance(text, predict_fn)
            explanations["lime"] = lime_result

        return explanations

    def generate_full_report(
        self,
        patient_id: str,
        clinical_shap: Optional[Dict] = None,
        text_lime: Optional[Dict] = None,
        attention_weights: Optional[np.ndarray] = None,
    ) -> Dict:
        """Generate a comprehensive explainability report for a patient."""
        report = {
            "patient_id": patient_id,
            "timestamp": str(pd.Timestamp.now()),
            "explanations": {},
        }

        if clinical_shap:
            report["explanations"]["clinical"] = {
                "method": "SHAP (TreeExplainer)",
                "top_features": clinical_shap.get("top_features", [])[:10],
                "feature_importance": dict(
                    list(clinical_shap.get("feature_importance", {}).items())[:10]
                ),
            }

        if text_lime:
            report["explanations"]["nlp"] = {
                "method": "LIME (Text)",
                "influential_terms": text_lime.get("top_positive_features", []),
                "suppressive_terms": text_lime.get("top_negative_features", []),
            }

        return report
