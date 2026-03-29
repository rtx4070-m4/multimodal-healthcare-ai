#!/usr/bin/env python3
"""
Predictive Models Training Script
Usage: python scripts/train_predictive.py --model xgboost --task sepsis
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import joblib
import mlflow
from loguru import logger
from sklearn.model_selection import train_test_split

from src.predictive_models.clinical_prediction import (
    SepsisPredictionModel,
    ReadmissionPredictionModel,
    MortalityRiskModel,
    ClinicalFeatureProcessor,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xgboost", choices=["xgboost", "lightgbm", "random_forest", "neural_network"])
    parser.add_argument("--task", default="sepsis", choices=["sepsis", "readmission", "mortality"])
    parser.add_argument("--data_path", default="data/processed/clinical_data.csv")
    parser.add_argument("--output_dir", default="models/predictive")
    parser.add_argument("--mlflow_uri", default="http://localhost:5000")
    return parser.parse_args()


def generate_synthetic_clinical_data(n_samples: int = 2000, task: str = "sepsis") -> pd.DataFrame:
    """Generate realistic-looking synthetic clinical data."""
    np.random.seed(42)
    n = n_samples

    df = pd.DataFrame({
        "age": np.random.normal(60, 15, n).clip(18, 100),
        "gender": np.random.choice([0, 1], n),
        "bmi": np.random.normal(27, 5, n).clip(15, 50),
        "heart_rate": np.random.normal(80, 20, n).clip(40, 180),
        "blood_pressure_sys": np.random.normal(120, 20, n).clip(70, 200),
        "blood_pressure_dia": np.random.normal(80, 15, n).clip(40, 130),
        "temperature": np.random.normal(37, 0.8, n).clip(35, 41),
        "spo2": np.random.normal(97, 3, n).clip(80, 100),
        "respiratory_rate": np.random.normal(16, 4, n).clip(8, 40),
        "wbc": np.random.normal(8, 3, n).clip(1, 30),
        "rbc": np.random.normal(4.5, 0.7, n).clip(2, 7),
        "hemoglobin": np.random.normal(13, 2, n).clip(5, 20),
        "hematocrit": np.random.normal(40, 6, n).clip(15, 60),
        "platelets": np.random.normal(250, 80, n).clip(50, 600),
        "glucose": np.random.normal(100, 30, n).clip(50, 400),
        "creatinine": np.random.lognormal(0.1, 0.5, n).clip(0.3, 10),
        "bun": np.random.lognormal(3.0, 0.5, n).clip(5, 100),
        "sodium": np.random.normal(140, 5, n).clip(120, 160),
        "potassium": np.random.normal(4.0, 0.6, n).clip(2.5, 7),
        "lactate": np.random.lognormal(0.0, 0.6, n).clip(0.5, 15),
    })

    # Generate realistic labels based on clinical logic
    if task == "sepsis":
        # Sepsis risk factors
        risk = (
            (df["heart_rate"] > 100).astype(float) * 0.3 +
            (df["temperature"] > 38.3).astype(float) * 0.25 +
            (df["wbc"] > 12).astype(float) * 0.2 +
            (df["lactate"] > 2).astype(float) * 0.4 +
            (df["respiratory_rate"] > 20).astype(float) * 0.2 +
            (df["spo2"] < 94).astype(float) * 0.3 +
            np.random.normal(0, 0.1, n)
        ).clip(0, 1)
        df["label"] = (risk > 0.7).astype(int)
    elif task == "readmission":
        risk = (
            (df["age"] > 70).astype(float) * 0.3 +
            (df["creatinine"] > 2).astype(float) * 0.25 +
            (df["hemoglobin"] < 10).astype(float) * 0.2 +
            np.random.normal(0, 0.15, n)
        ).clip(0, 1)
        df["label"] = (risk > 0.6).astype(int)
    else:  # mortality
        risk = (
            (df["age"] > 75).astype(float) * 0.35 +
            (df["lactate"] > 4).astype(float) * 0.5 +
            (df["spo2"] < 88).astype(float) * 0.4 +
            np.random.normal(0, 0.1, n)
        ).clip(0, 1)
        df["label"] = (risk > 0.75).astype(int)

    pos_rate = df["label"].mean()
    logger.info(f"Generated {n} samples. Positive rate: {pos_rate:.2%}")
    return df


def main():
    args = parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(f"predictive_{args.task}_{args.model}")

    # Load data
    if Path(args.data_path).exists():
        df = pd.read_csv(args.data_path)
        logger.info(f"Loaded {len(df)} samples from {args.data_path}")
    else:
        logger.warning("No data found. Generating synthetic clinical data.")
        df = generate_synthetic_clinical_data(2000, args.task)

    # Split features and labels
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols]
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run():
        mlflow.log_params({"model": args.model, "task": args.task, "n_train": len(X_train)})

        # Train model based on task
        if args.task == "sepsis":
            model = SepsisPredictionModel()
            metrics = model.train(X_train, y_train, X_test, y_test, mlflow_run=False)

            # Evaluate on test set
            test_preds = model.predict(X_test)
            from sklearn.metrics import roc_auc_score, classification_report
            test_auc = roc_auc_score(y_test, test_preds["sepsis_probabilities"])
            logger.info(f"\nTest ROC-AUC: {test_auc:.4f}")
            mlflow.log_metric("test_roc_auc", test_auc)

            # Save model
            model_path = output_dir / "xgboost_sepsis.pkl"
            processor_path = output_dir / "sepsis_processor.pkl"
            model.save(str(model_path), str(processor_path))

            # Feature importance
            fi = model.get_feature_importance()
            logger.info(f"\nTop 10 features:\n{fi.head(10).to_string()}")

        elif args.task == "readmission":
            model = ReadmissionPredictionModel()
            metrics = model.train(X_train, y_train)
            mlflow.log_metrics(metrics)

            model_path = output_dir / "lgbm_readmission.pkl"
            joblib.dump(model, str(model_path))

        else:  # mortality
            model = MortalityRiskModel()
            metrics = model.train(X_train, y_train)
            mlflow.log_metrics(metrics)

            model_path = output_dir / "mortality_risk.pkl"
            joblib.dump(model, str(model_path))

        logger.info(f"\n{'='*50}")
        logger.info(f"Training complete: {args.task}")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")
        logger.info(f"Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
