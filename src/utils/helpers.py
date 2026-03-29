"""
Utility functions for the Multimodal Health AI system.
Covers: metrics, data loading, visualization, FHIR parsing, model helpers.
"""

import os
import json
import hashlib
import time
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger


# ─────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute comprehensive classification metrics."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        roc_auc_score, average_precision_score, confusion_matrix,
    )

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "precision_weighted": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "recall_weighted": round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }

    if y_proba is not None:
        try:
            n_classes = len(np.unique(y_true))
            if n_classes == 2:
                proba = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                metrics["roc_auc"] = round(roc_auc_score(y_true, proba), 4)
                metrics["avg_precision"] = round(average_precision_score(y_true, proba), 4)
            else:
                metrics["roc_auc_ovr"] = round(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"), 4
                )
        except Exception as e:
            logger.warning(f"ROC-AUC computation failed: {e}")

    return metrics


def compute_segmentation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute segmentation metrics: Dice, IoU, Precision, Recall."""
    y_pred_binary = (y_pred > threshold).astype(float)
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred_binary.flatten()

    intersection = (y_true_flat * y_pred_flat).sum()
    union = y_true_flat.sum() + y_pred_flat.sum() - intersection

    dice = (2 * intersection) / (y_true_flat.sum() + y_pred_flat.sum() + 1e-8)
    iou = intersection / (union + 1e-8)

    tp = intersection
    fp = y_pred_flat.sum() - tp
    fn = y_true_flat.sum() - tp

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    return {
        "dice": round(float(dice), 4),
        "iou": round(float(iou), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
    }


# ─────────────────────────────────────────────────
# DATA UTILITIES
# ─────────────────────────────────────────────────

def load_config(config_path: str = "configs/config.yaml") -> Dict:
    """Load YAML configuration file."""
    import yaml
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def hash_dataframe(df: pd.DataFrame) -> str:
    """Compute SHA256 hash of a DataFrame for data versioning."""
    csv_string = df.to_csv(index=False)
    return hashlib.sha256(csv_string.encode()).hexdigest()


def hash_file(file_path: str) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def split_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    stratify: bool = True,
    random_state: int = 42,
) -> Tuple:
    """Split dataset into train, val, test sets."""
    from sklearn.model_selection import train_test_split

    strat = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=strat, random_state=random_state
    )

    adjusted_val = val_size / (1 - test_size)
    strat2 = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=adjusted_val, stratify=strat2, random_state=random_state
    )

    logger.info(f"Dataset split — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_medical_image(
    image_path: str,
    target_size: Tuple[int, int] = (224, 224),
    normalize: bool = True,
) -> np.ndarray:
    """Load and preprocess a medical image."""
    import cv2
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot load image from {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, target_size)

    if normalize:
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std

    return image


# ─────────────────────────────────────────────────
# FHIR UTILITIES
# ─────────────────────────────────────────────────

class FHIRParser:
    """Parse FHIR R4 resources and extract clinical features."""

    @staticmethod
    def extract_patient_demographics(patient_resource: Dict) -> Dict:
        """Extract demographics from FHIR Patient resource."""
        demographics = {}
        try:
            birthDate = patient_resource.get("birthDate", "")
            if birthDate:
                from datetime import date
                birth_year = int(birthDate[:4])
                demographics["age"] = date.today().year - birth_year

            gender = patient_resource.get("gender", "")
            demographics["gender"] = 1 if gender.lower() in ["male", "m"] else 0

            for ext in patient_resource.get("extension", []):
                url = ext.get("url", "")
                if "bmi" in url.lower():
                    demographics["bmi"] = ext.get("valueDecimal", 25.0)

        except Exception as e:
            logger.warning(f"FHIR patient parsing error: {e}")
        return demographics

    @staticmethod
    def extract_observations(observation_bundle: Dict) -> Dict:
        """Extract vital signs and lab values from FHIR Observation bundle."""
        LOINC_MAP = {
            "8867-4": "heart_rate",
            "8480-6": "blood_pressure_sys",
            "8462-4": "blood_pressure_dia",
            "8310-5": "temperature",
            "2708-6": "spo2",
            "9279-1": "respiratory_rate",
            "6690-2": "wbc",
            "718-7": "hemoglobin",
            "2345-7": "glucose",
            "2160-0": "creatinine",
            "3094-0": "bun",
            "2951-2": "sodium",
            "2823-3": "potassium",
            "32693-4": "lactate",
        }

        features = {}
        entries = observation_bundle.get("entry", [])
        for entry in entries:
            resource = entry.get("resource", {})
            coding = resource.get("code", {}).get("coding", [])
            for code in coding:
                loinc = code.get("code", "")
                if loinc in LOINC_MAP:
                    value = resource.get("valueQuantity", {}).get("value")
                    if value is not None:
                        features[LOINC_MAP[loinc]] = float(value)
        return features

    @staticmethod
    def create_patient_risk_request(
        patient_resource: Dict,
        observation_bundle: Dict,
        clinical_notes: Optional[str] = None,
    ) -> Dict:
        """Build a complete patient risk request from FHIR resources."""
        demographics = FHIRParser.extract_patient_demographics(patient_resource)
        observations = FHIRParser.extract_observations(observation_bundle)

        return {
            "patient_id": patient_resource.get("id", "FHIR-UNKNOWN"),
            "clinical_data": {**demographics, **observations},
            "text_notes": clinical_notes,
        }


# ─────────────────────────────────────────────────
# MODEL HELPERS
# ─────────────────────────────────────────────────

def count_parameters(model) -> int:
    """Count trainable parameters in a PyTorch model."""
    import torch.nn as nn
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_parameters(count: int) -> str:
    """Format parameter count for display."""
    if count >= 1e9:
        return f"{count / 1e9:.2f}B"
    elif count >= 1e6:
        return f"{count / 1e6:.1f}M"
    elif count >= 1e3:
        return f"{count / 1e3:.1f}K"
    return str(count)


def get_device_info() -> Dict:
    """Get available compute device information."""
    info = {"cpu_available": True}
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            info["cuda_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
        info["mps_available"] = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    except ImportError:
        info["cuda_available"] = False
    return info


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = ""):
        self.name = name

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
        if self.name:
            logger.debug(f"{self.name}: {self.elapsed * 1000:.1f}ms")

    @property
    def elapsed_ms(self):
        return self.elapsed * 1000


# ─────────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix",
):
    """Plot and optionally save a confusion matrix."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, fmt, t in [
        (axes[0], cm, "d", f"{title} (Raw)"),
        (axes[1], cm_normalized, ".2f", f"{title} (Normalized)"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(t)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
):
    """Plot ROC curves for multi-class classification."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]

    for i, (name, color) in enumerate(zip(class_names, colors)):
        if i < y_proba.shape[1]:
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    metrics: Optional[Dict[str, List[float]]] = None,
    save_path: Optional[str] = None,
):
    """Plot training and validation loss curves."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n_plots = 1 + (len(metrics) if metrics else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, "b-", label="Train Loss")
    axes[0].plot(epochs, val_losses, "r-", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Curves")
    axes[0].legend()

    if metrics:
        for i, (metric_name, values) in enumerate(metrics.items(), 1):
            axes[i].plot(epochs[:len(values)], values, "g-", label=metric_name)
            axes[i].set_xlabel("Epoch")
            axes[i].set_title(metric_name)
            axes[i].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
