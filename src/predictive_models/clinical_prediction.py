"""
Predictive Healthcare Analytics Module
Models: XGBoost, LightGBM, Random Forest, Neural Network, AutoML
Tasks: Sepsis prediction, hospital readmission, mortality risk, disease progression
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
import xgboost as xgb
import lightgbm as lgb
import joblib
import mlflow
import mlflow.sklearn
from loguru import logger


class ClinicalFeatureProcessor:
    """
    Feature engineering pipeline for EHR/clinical data.
    Handles vitals, lab values, demographics, and derived features.
    """

    VITAL_FEATURES = [
        "heart_rate", "blood_pressure_sys", "blood_pressure_dia",
        "temperature", "spo2", "respiratory_rate"
    ]

    LAB_FEATURES = [
        "wbc", "rbc", "hemoglobin", "hematocrit", "platelets",
        "glucose", "creatinine", "bun", "sodium", "potassium",
        "lactate", "bilirubin", "alt", "ast", "inr"
    ]

    DEMOGRAPHIC_FEATURES = ["age", "gender", "bmi"]

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived clinical features."""
        df = df.copy()

        # Shock index (HR / SBP)
        if "heart_rate" in df and "blood_pressure_sys" in df:
            df["shock_index"] = df["heart_rate"] / (df["blood_pressure_sys"] + 1e-6)

        # SIRS criteria (simplified)
        if "temperature" in df and "heart_rate" in df:
            df["temp_abnormal"] = ((df["temperature"] > 38.3) | (df["temperature"] < 36)).astype(int)
            df["hr_high"] = (df["heart_rate"] > 90).astype(int)

        # NEWS2 components
        if "respiratory_rate" in df:
            df["rr_abnormal"] = ((df["respiratory_rate"] > 20) | (df["respiratory_rate"] < 12)).astype(int)

        # Oxygenation index
        if "spo2" in df:
            df["low_spo2"] = (df["spo2"] < 95).astype(int)

        # Creatinine to BUN ratio (kidney function)
        if "creatinine" in df and "bun" in df:
            df["bun_creatinine_ratio"] = df["bun"] / (df["creatinine"] + 1e-6)

        # Neutrophil to lymphocyte ratio (inflammation)
        if "wbc" in df:
            df["wbc_high"] = (df["wbc"] > 11.0).astype(int)

        # Age groups
        if "age" in df:
            df["age_group"] = pd.cut(
                df["age"],
                bins=[0, 18, 40, 65, 120],
                labels=["pediatric", "young_adult", "adult", "elderly"]
            ).astype(str)

        return df

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit and transform the dataset."""
        df = self.engineer_features(df)

        # Encode categorical features
        for col in df.select_dtypes(include=["object", "category"]).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))

        self.feature_names = df.columns.tolist()
        X = self.scaler.fit_transform(df)
        self.is_fitted = True
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted parameters."""
        if not self.is_fitted:
            raise ValueError("Processor not fitted. Call fit_transform first.")

        df = self.engineer_features(df)

        for col, le in self.label_encoders.items():
            if col in df.columns:
                df[col] = df[col].map(lambda x: x if x in le.classes_ else le.classes_[0])
                df[col] = le.transform(df[col].astype(str))

        df = df.fillna(0)

        # Ensure same features as training
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]

        return self.scaler.transform(df)

    def save(self, path: str):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "ClinicalFeatureProcessor":
        return joblib.load(path)


class SepsisPredictionModel:
    """
    XGBoost-based sepsis onset prediction model.
    Uses early warning features from vitals and labs.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "scale_pos_weight": 3,  # Handle class imbalance
            "random_state": 42,
            "n_jobs": -1,
        }
        self.model = xgb.XGBClassifier(**self.config)
        self.processor = ClinicalFeatureProcessor()
        self.is_trained = False

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
        mlflow_run: bool = True,
    ) -> Dict[str, float]:

        X_processed = self.processor.fit_transform(X_train)

        eval_set = []
        if X_val is not None and y_val is not None:
            X_val_processed = self.processor.transform(X_val)
            eval_set = [(X_val_processed, y_val)]

        if mlflow_run:
            mlflow.log_params(self.config)

        self.model.fit(
            X_processed, y_train,
            eval_set=eval_set,
            early_stopping_rounds=50 if eval_set else None,
            verbose=False,
        )

        self.is_trained = True

        # Evaluate
        y_pred_proba = self.model.predict_proba(X_processed)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)
        metrics = self._compute_metrics(y_train, y_pred, y_pred_proba)

        if mlflow_run:
            mlflow.log_metrics({f"train_{k}": v for k, v in metrics.items()})

        logger.info(f"Sepsis model trained. Metrics: {metrics}")
        return metrics

    def predict(self, X: pd.DataFrame) -> Dict:
        """Predict sepsis risk for new patient data."""
        if not self.is_trained:
            raise ValueError("Model not trained.")

        X_processed = self.processor.transform(X)
        proba = self.model.predict_proba(X_processed)
        predictions = (proba[:, 1] > 0.5).astype(int)

        risk_levels = []
        for p in proba[:, 1]:
            if p < 0.3:
                risk_levels.append("low")
            elif p < 0.6:
                risk_levels.append("medium")
            elif p < 0.8:
                risk_levels.append("high")
            else:
                risk_levels.append("critical")

        return {
            "predictions": predictions.tolist(),
            "sepsis_probabilities": proba[:, 1].tolist(),
            "risk_levels": risk_levels,
        }

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
    ) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score, f1_score

        return {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "f1": round(f1_score(y_true, y_pred, average="weighted"), 4),
            "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
            "avg_precision": round(average_precision_score(y_true, y_proba), 4),
        }

    def get_feature_importance(self) -> pd.DataFrame:
        """Return sorted feature importances."""
        importance = self.model.feature_importances_
        feature_names = self.processor.feature_names or [f"feature_{i}" for i in range(len(importance))]
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)

    def save(self, model_path: str, processor_path: str):
        joblib.dump(self.model, model_path)
        self.processor.save(processor_path)

    @classmethod
    def load(cls, model_path: str, processor_path: str) -> "SepsisPredictionModel":
        instance = cls()
        instance.model = joblib.load(model_path)
        instance.processor = ClinicalFeatureProcessor.load(processor_path)
        instance.is_trained = True
        return instance


class ReadmissionPredictionModel:
    """LightGBM-based 30-day hospital readmission model."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            "n_estimators": 300,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "class_weight": "balanced",
            "n_jobs": -1,
        }
        self.model = lgb.LGBMClassifier(**self.config)
        self.processor = ClinicalFeatureProcessor()
        self.is_trained = False

    def train(self, X: pd.DataFrame, y: np.ndarray) -> Dict[str, float]:
        X_processed = self.processor.fit_transform(X)
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_auc = cross_val_score(self.model, X_processed, y, cv=kfold, scoring="roc_auc")

        self.model.fit(X_processed, y)
        self.is_trained = True

        metrics = {
            "cv_auc_mean": round(cv_auc.mean(), 4),
            "cv_auc_std": round(cv_auc.std(), 4),
        }
        logger.info(f"Readmission model trained. CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
        return metrics

    def predict(self, X: pd.DataFrame) -> Dict:
        if not self.is_trained:
            raise ValueError("Model not trained.")
        X_processed = self.processor.transform(X)
        proba = self.model.predict_proba(X_processed)
        return {
            "readmission_probability": proba[:, 1].tolist(),
            "predictions": (proba[:, 1] > 0.5).astype(int).tolist(),
        }


class ClinicalNeuralNetwork(nn.Module):
    """
    Deep neural network for clinical prediction tasks.
    Supports multi-task learning across different outcomes.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = None,
        output_dims: Dict[str, int] = None,
        dropout: float = 0.3,
        batch_norm: bool = True,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 128, 64]
        output_dims = output_dims or {"main": 1}

        # Shared feature extraction layers
        layers = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            if batch_norm:
                layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev_dim = dim

        self.shared_layers = nn.Sequential(*layers)

        # Task-specific output heads
        self.output_heads = nn.ModuleDict({
            task: nn.Linear(prev_dim, out_dim)
            for task, out_dim in output_dims.items()
        })

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:

        features = self.shared_layers(x)

        if task:
            return {task: self.output_heads[task](features)}

        return {
            task_name: head(features)
            for task_name, head in self.output_heads.items()
        }

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Extract shared feature representations."""
        with torch.no_grad():
            return self.shared_layers(x)


class MortalityRiskModel:
    """
    Random Forest + Neural Network ensemble for mortality risk prediction.
    """

    def __init__(self):
        self.rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self.processor = ClinicalFeatureProcessor()
        self.nn_model = None
        self.is_trained = False

    def train(self, X: pd.DataFrame, y: np.ndarray) -> Dict[str, float]:
        X_processed = self.processor.fit_transform(X)

        # Train RF
        self.rf_model.fit(X_processed, y)

        # Train NN
        X_tensor = torch.FloatTensor(X_processed)
        y_tensor = torch.FloatTensor(y)

        input_dim = X_processed.shape[1]
        self.nn_model = ClinicalNeuralNetwork(
            input_dim=input_dim,
            hidden_dims=[256, 128, 64],
            output_dims={"mortality": 1},
        )

        optimizer = torch.optim.Adam(self.nn_model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]))

        for epoch in range(50):
            self.nn_model.train()
            optimizer.zero_grad()
            outputs = self.nn_model(X_tensor)["mortality"].squeeze()
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()

        self.is_trained = True

        # Ensemble predictions
        rf_proba = self.rf_model.predict_proba(X_processed)[:, 1]
        self.nn_model.eval()
        with torch.no_grad():
            nn_logits = self.nn_model(X_tensor)["mortality"].squeeze()
            nn_proba = torch.sigmoid(nn_logits).numpy()

        ensemble_proba = 0.5 * rf_proba + 0.5 * nn_proba

        metrics = {
            "roc_auc": round(roc_auc_score(y, ensemble_proba), 4),
            "avg_precision": round(average_precision_score(y, ensemble_proba), 4),
        }
        logger.info(f"Mortality model trained. Metrics: {metrics}")
        return metrics

    def predict(self, X: pd.DataFrame) -> Dict:
        if not self.is_trained:
            raise ValueError("Model not trained.")

        X_processed = self.processor.transform(X)
        X_tensor = torch.FloatTensor(X_processed)

        rf_proba = self.rf_model.predict_proba(X_processed)[:, 1]
        self.nn_model.eval()
        with torch.no_grad():
            nn_logits = self.nn_model(X_tensor)["mortality"].squeeze()
            nn_proba = torch.sigmoid(nn_logits).numpy()

        ensemble_proba = 0.5 * rf_proba + 0.5 * nn_proba

        risk_levels = []
        for p in ensemble_proba:
            if p < 0.2:
                risk_levels.append("low")
            elif p < 0.5:
                risk_levels.append("medium")
            else:
                risk_levels.append("high")

        return {
            "mortality_probability": ensemble_proba.tolist(),
            "risk_levels": risk_levels,
        }
