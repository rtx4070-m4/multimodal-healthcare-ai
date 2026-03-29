#!/usr/bin/env python3
"""
Evaluation & Benchmarking Script
Evaluates all trained models and generates a comprehensive report.
Usage: python scripts/evaluate.py --all
       python scripts/evaluate.py --module nlp --task depression
"""

import argparse
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import mlflow
from loguru import logger
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--all", action="store_true", help="Evaluate all modules")
    parser.add_argument("--module", choices=["nlp", "cv", "predictive", "multimodal"])
    parser.add_argument("--task", default=None)
    parser.add_argument("--output_dir", default="experiments/evaluation")
    parser.add_argument("--mlflow_uri", default="http://localhost:5000")
    return parser.parse_args()


def evaluate_nlp_module(output_dir: Path):
    """Evaluate NLP mental health detection models."""
    logger.info("Evaluating NLP module...")

    from src.nlp.mental_health_model import NLPPreprocessor, MentalHealthClassifier
    from src.utils.helpers import compute_classification_metrics

    # Use synthetic data for evaluation
    texts = [
        "I feel wonderful and happy today.",
        "Life is good and I am grateful.",
        "Some stress but managing okay.",
        "Feeling a bit tired lately.",
        "Cannot find motivation anymore.",
        "Everything feels heavy and dark.",
        "Complete hopelessness and despair.",
        "Cannot function, totally overwhelmed.",
    ]
    labels = [0, 0, 1, 1, 2, 2, 3, 3]

    preprocessor = NLPPreprocessor(model_name="bert", max_length=128)
    model = MentalHealthClassifier(model_name="bert", task="depression", num_labels=4)
    model.eval()

    import torch
    encoded = preprocessor.preprocess(texts)
    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1).numpy()
        preds = np.argmax(probs, axis=1)

    metrics = compute_classification_metrics(np.array(labels), preds, probs)
    logger.info(f"NLP Metrics (untrained baseline): {metrics}")

    report = {
        "module": "nlp",
        "timestamp": datetime.now().isoformat(),
        "model": "bert-depression",
        "n_samples": len(texts),
        "metrics": metrics,
        "note": "Baseline metrics with pretrained weights only, no fine-tuning"
    }

    save_path = output_dir / "nlp_evaluation.json"
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"NLP evaluation saved: {save_path}")
    return report


def evaluate_cv_module(output_dir: Path):
    """Evaluate computer vision medical image models."""
    logger.info("Evaluating CV module...")

    import torch
    from src.computer_vision.medical_image_model import MedicalImageClassifier, MedicalImagePreprocessor
    from src.utils.helpers import compute_classification_metrics

    model = MedicalImageClassifier(backbone="resnet50", num_classes=3, pretrained=False)
    model.eval()
    preprocessor = MedicalImagePreprocessor(modality="xray")

    # Synthetic evaluation
    np.random.seed(42)
    n_samples = 60
    images = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(n_samples)]
    true_labels = np.repeat([0, 1, 2], n_samples // 3)

    all_preds, all_probs = [], []
    for img in images:
        tensor = preprocessor.preprocess_array(img)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1)[0].numpy()
        all_probs.append(probs)
        all_preds.append(np.argmax(probs))

    metrics = compute_classification_metrics(
        true_labels, np.array(all_preds), np.array(all_probs),
        labels=["no_tumor", "benign", "malignant"]
    )
    logger.info(f"CV Metrics (random weights baseline): {metrics}")

    report = {
        "module": "cv",
        "timestamp": datetime.now().isoformat(),
        "model": "resnet50-tumor",
        "backbone": "resnet50",
        "n_samples": n_samples,
        "metrics": metrics,
        "note": "Baseline with random weights. Train with train_cv.py for real metrics."
    }

    save_path = output_dir / "cv_evaluation.json"
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"CV evaluation saved: {save_path}")
    return report


def evaluate_predictive_module(output_dir: Path):
    """Train and evaluate predictive models with cross-validation."""
    logger.info("Evaluating predictive module...")

    from src.predictive_models.clinical_prediction import SepsisPredictionModel
    from scripts.train_predictive import generate_synthetic_clinical_data
    from sklearn.model_selection import train_test_split

    df = generate_synthetic_clinical_data(1000, task="sepsis")
    feature_cols = [c for c in df.columns if c not in ["label", "patient_id", "sepsis_label", "readmission_label"]]
    X = df[feature_cols]
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = SepsisPredictionModel()
    train_metrics = model.train(X_train, y_train, mlflow_run=False)
    test_preds = model.predict(X_test)

    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
    test_proba = test_preds["sepsis_probabilities"]
    test_pred_labels = test_preds["predictions"]

    test_metrics = {
        "accuracy": round(accuracy_score(y_test, test_pred_labels), 4),
        "f1": round(f1_score(y_test, test_pred_labels, average="weighted"), 4),
        "roc_auc": round(roc_auc_score(y_test, test_proba), 4),
    }
    logger.info(f"Sepsis Prediction Test Metrics: {test_metrics}")

    fi = model.get_feature_importance().head(10)
    logger.info(f"Top features:\n{fi.to_string()}")

    report = {
        "module": "predictive",
        "timestamp": datetime.now().isoformat(),
        "model": "xgboost-sepsis",
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "top_features": fi.to_dict(orient="records"),
    }

    save_path = output_dir / "predictive_evaluation.json"
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Predictive evaluation saved: {save_path}")
    return report


def evaluate_multimodal_module(output_dir: Path):
    """Evaluate multimodal fusion model."""
    logger.info("Evaluating multimodal fusion module...")

    import torch
    from src.multimodal.fusion_model import MultimodalFusionTransformer
    from src.utils.helpers import compute_classification_metrics

    model = MultimodalFusionTransformer(
        nlp_dim=768, cv_dim=2048, clinical_dim=64,
        fusion_dim=256, num_heads=8, num_fusion_layers=3,
    )
    model.eval()

    np.random.seed(42)
    n = 100
    nlp_emb = torch.randn(n, 768)
    cv_emb = torch.randn(n, 2048)
    clin_emb = torch.randn(n, 64)
    true_labels = np.random.randint(0, 4, n)

    batch_size = 16
    all_preds, all_scores = [], []

    for i in range(0, n, batch_size):
        with torch.no_grad():
            out = model(
                nlp_embedding=nlp_emb[i:i+batch_size],
                cv_embedding=cv_emb[i:i+batch_size],
                clinical_embedding=clin_emb[i:i+batch_size],
            )
        probs = torch.softmax(out["risk_class_logits"], dim=-1).numpy()
        all_preds.extend(np.argmax(probs, axis=1).tolist())
        all_scores.extend(out["risk_score"].squeeze().numpy().tolist())

    metrics = compute_classification_metrics(true_labels, np.array(all_preds))
    logger.info(f"Multimodal Metrics (random weights): {metrics}")

    report = {
        "module": "multimodal",
        "timestamp": datetime.now().isoformat(),
        "model": "multimodal-fusion-v1",
        "n_samples": n,
        "modalities": ["nlp", "cv", "clinical"],
        "metrics": metrics,
        "avg_risk_score": round(float(np.mean(all_scores)), 4),
        "note": "Baseline with random weights. Train with train_multimodal.py for real metrics."
    }

    save_path = output_dir / "multimodal_evaluation.json"
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Multimodal evaluation saved: {save_path}")
    return report


def generate_summary_report(reports: List[Dict], output_dir: Path):
    """Generate an HTML summary report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = ""
    for r in reports:
        metrics = r.get("metrics") or r.get("test_metrics") or {}
        rows += f"""
        <tr>
            <td><strong>{r.get('module', '').upper()}</strong></td>
            <td>{r.get('model', 'N/A')}</td>
            <td>{metrics.get('accuracy', metrics.get('f1_weighted', 'N/A'))}</td>
            <td>{metrics.get('f1_weighted', metrics.get('f1', 'N/A'))}</td>
            <td>{metrics.get('roc_auc', metrics.get('roc_auc_ovr', 'N/A'))}</td>
            <td>{r.get('n_samples', r.get('n_test', 'N/A'))}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Multimodal Health AI — Evaluation Report</title>
    <style>
        body {{ font-family: -apple-system, sans-serif; max-width: 1000px; margin: 40px auto; padding: 0 20px; }}
        h1 {{ color: #1a1a2e; }} h2 {{ color: #333; margin-top: 32px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
        th {{ background: #1a1a2e; color: white; padding: 10px 14px; text-align: left; }}
        td {{ padding: 10px 14px; border-bottom: 1px solid #e9ecef; }}
        tr:hover {{ background: #f8f9fa; }}
        .badge {{ padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
        .good {{ background: #d4edda; color: #155724; }}
        .meta {{ color: #888; font-size: 13px; margin-bottom: 24px; }}
    </style>
</head>
<body>
    <h1>🏥 Multimodal Health AI — Evaluation Report</h1>
    <p class="meta">Generated: {timestamp} | System Version: 1.0.0</p>
    <h2>Model Performance Summary</h2>
    <table>
        <thead>
            <tr><th>Module</th><th>Model</th><th>Accuracy / F1</th><th>F1 Weighted</th><th>ROC-AUC</th><th>Test Samples</th></tr>
        </thead>
        <tbody>{rows}</tbody>
    </table>
    <p><em>Note: Metrics shown are baseline/untrained values. Run training scripts for production metrics.</em></p>
    <h2>System Architecture</h2>
    <ul>
        <li><strong>NLP:</strong> BERT, BioBERT, RoBERTa — Depression, Anxiety, PTSD, Suicide Risk</li>
        <li><strong>CV:</strong> ResNet50, EfficientNet-B4, ViT — Tumor Detection, Lesion Segmentation</li>
        <li><strong>Predictive:</strong> XGBoost, LightGBM, RF+NN — Sepsis, Readmission, Mortality</li>
        <li><strong>Multimodal:</strong> Attention-based fusion — Patient Risk Score [0,1]</li>
        <li><strong>Explainability:</strong> SHAP, LIME, Grad-CAM, Attention Visualization</li>
    </ul>
</body>
</html>"""

    report_path = output_dir / "evaluation_report.html"
    with open(report_path, "w") as f:
        f.write(html)
    logger.info(f"HTML report saved: {report_path}")


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = []

    if args.all or args.module == "nlp":
        reports.append(evaluate_nlp_module(output_dir))

    if args.all or args.module == "predictive":
        reports.append(evaluate_predictive_module(output_dir))

    if args.all or args.module == "cv":
        reports.append(evaluate_cv_module(output_dir))

    if args.all or args.module == "multimodal":
        reports.append(evaluate_multimodal_module(output_dir))

    if reports:
        generate_summary_report(reports, output_dir)
        logger.info(f"\n✅ Evaluation complete. Reports saved to: {output_dir}")
        logger.info(f"   Open {output_dir / 'evaluation_report.html'} for the full report.")


if __name__ == "__main__":
    main()
