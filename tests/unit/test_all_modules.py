"""
Unit Tests — Multimodal Health AI System
Tests all core modules: NLP, CV, Predictive, Multimodal, API
"""

import pytest
import numpy as np
import pandas as pd
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ─────────────────────────────────────────────────
# NLP TESTS
# ─────────────────────────────────────────────────

class TestNLPPreprocessor:
    def setup_method(self):
        from src.nlp.mental_health_model import NLPPreprocessor
        self.preprocessor = NLPPreprocessor(model_name="bert", max_length=128)

    def test_preprocess_single_text(self):
        texts = ["I feel very sad and hopeless today."]
        encoded = self.preprocessor.preprocess(texts)
        assert "input_ids" in encoded
        assert "attention_mask" in encoded
        assert encoded["input_ids"].shape[0] == 1

    def test_preprocess_batch(self):
        texts = ["Text one.", "Text two.", "Text three."]
        encoded = self.preprocessor.preprocess(texts)
        assert encoded["input_ids"].shape[0] == 3

    def test_url_cleaning(self):
        texts = ["Visit http://example.com for more info"]
        encoded = self.preprocessor.preprocess(texts)
        assert encoded is not None

    def test_user_mention_cleaning(self):
        texts = ["@user123 I feel anxious all the time"]
        encoded = self.preprocessor.preprocess(texts)
        assert encoded is not None

    def test_max_length_truncation(self):
        long_text = "word " * 600
        encoded = self.preprocessor.preprocess([long_text])
        assert encoded["input_ids"].shape[1] <= 128


class TestMentalHealthClassifier:
    def setup_method(self):
        from src.nlp.mental_health_model import MentalHealthClassifier
        self.model = MentalHealthClassifier(
            model_name="bert", task="depression", num_labels=4
        )

    def test_model_initialization(self):
        assert self.model is not None
        assert self.model.num_labels == 4
        assert self.model.task == "depression"

    def test_forward_pass(self):
        batch_size = 2
        seq_len = 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        assert outputs.logits.shape == (batch_size, 4)

    def test_embedding_extraction(self):
        batch_size = 2
        seq_len = 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)

        embeddings = self.model.get_embeddings(input_ids, attention_mask)
        assert embeddings.shape[0] == batch_size
        assert len(embeddings.shape) == 2


# ─────────────────────────────────────────────────
# COMPUTER VISION TESTS
# ─────────────────────────────────────────────────

class TestMedicalImageClassifier:
    def setup_method(self):
        from src.computer_vision.medical_image_model import MedicalImageClassifier
        self.model = MedicalImageClassifier(
            backbone="resnet50", num_classes=3, pretrained=False
        )

    def test_model_initialization(self):
        assert self.model is not None
        assert self.model.num_classes == 3

    def test_forward_pass(self):
        batch = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = self.model(batch)
        assert output.shape == (2, 3)

    def test_feature_extraction(self):
        batch = torch.randn(1, 3, 224, 224)
        features = self.model.get_features(batch)
        assert features.shape[0] == 1
        assert len(features.shape) == 2


class TestMedicalImagePreprocessor:
    def setup_method(self):
        from src.computer_vision.medical_image_model import MedicalImagePreprocessor
        self.preprocessor = MedicalImagePreprocessor(modality="xray")

    def test_preprocess_array(self):
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = self.preprocessor.preprocess_array(image)
        assert tensor.shape == (1, 3, 224, 224)

    def test_preprocess_grayscale(self):
        image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        tensor = self.preprocessor.preprocess_array(image)
        assert tensor.shape == (1, 3, 224, 224)


class TestSegmentationModel:
    def setup_method(self):
        from src.computer_vision.medical_image_model import MedicalImageSegmentation
        self.model = MedicalImageSegmentation(in_channels=3, out_channels=1)

    def test_segmentation_output(self):
        batch = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            output = self.model(batch)
        assert output.shape == (1, 1, 256, 256)
        assert output.min() >= 0.0
        assert output.max() <= 1.0


# ─────────────────────────────────────────────────
# PREDICTIVE MODEL TESTS
# ─────────────────────────────────────────────────

class TestClinicalFeatureProcessor:
    def setup_method(self):
        from src.predictive_models.clinical_prediction import ClinicalFeatureProcessor
        self.processor = ClinicalFeatureProcessor()
        self.sample_df = pd.DataFrame({
            "age": [65, 45, 72], "heart_rate": [90, 75, 110],
            "blood_pressure_sys": [140, 120, 90],
            "blood_pressure_dia": [90, 80, 60],
            "temperature": [37.2, 36.8, 38.9],
            "spo2": [97, 99, 93],
            "respiratory_rate": [16, 14, 24],
            "wbc": [8.5, 7.2, 15.3],
            "lactate": [1.2, 0.8, 2.9],
        })

    def test_feature_engineering(self):
        df_engineered = self.processor.engineer_features(self.sample_df.copy())
        assert "shock_index" in df_engineered.columns
        assert "hr_high" in df_engineered.columns

    def test_fit_transform(self):
        X = self.processor.fit_transform(self.sample_df.copy())
        assert X.shape[0] == 3
        assert self.processor.is_fitted

    def test_transform_consistency(self):
        self.processor.fit_transform(self.sample_df.copy())
        X_new = self.processor.transform(self.sample_df.copy())
        assert X_new.shape[0] == 3

    def test_missing_value_handling(self):
        df_missing = self.sample_df.copy()
        df_missing.loc[0, "wbc"] = np.nan
        X = self.processor.fit_transform(df_missing)
        assert not np.isnan(X).any()


class TestSepsisPredictionModel:
    def setup_method(self):
        from src.predictive_models.clinical_prediction import SepsisPredictionModel
        self.model = SepsisPredictionModel()
        np.random.seed(42)
        n = 100
        self.X_train = pd.DataFrame({
            "age": np.random.normal(60, 15, n).clip(18, 100),
            "heart_rate": np.random.normal(85, 20, n).clip(40, 180),
            "temperature": np.random.normal(37.2, 0.9, n).clip(35, 41),
            "spo2": np.random.normal(97, 3, n).clip(80, 100),
            "respiratory_rate": np.random.normal(16, 4, n).clip(8, 40),
            "wbc": np.random.normal(9, 4, n).clip(1, 30),
            "lactate": np.random.lognormal(0, 0.6, n).clip(0.5, 15),
            "creatinine": np.random.lognormal(0.1, 0.5, n).clip(0.3, 10),
        })
        self.y_train = np.random.randint(0, 2, n)

    def test_model_training(self):
        metrics = self.model.train(self.X_train, self.y_train, mlflow_run=False)
        assert "accuracy" in metrics
        assert "f1" in metrics
        assert self.model.is_trained

    def test_model_prediction(self):
        self.model.train(self.X_train, self.y_train, mlflow_run=False)
        preds = self.model.predict(self.X_train.iloc[:5])
        assert "sepsis_probabilities" in preds
        assert "risk_levels" in preds
        assert len(preds["sepsis_probabilities"]) == 5

    def test_feature_importance(self):
        self.model.train(self.X_train, self.y_train, mlflow_run=False)
        fi = self.model.get_feature_importance()
        assert "feature" in fi.columns
        assert "importance" in fi.columns
        assert len(fi) > 0


class TestClinicalNeuralNetwork:
    def setup_method(self):
        from src.predictive_models.clinical_prediction import ClinicalNeuralNetwork
        self.model = ClinicalNeuralNetwork(
            input_dim=20,
            hidden_dims=[64, 32],
            output_dims={"mortality": 1, "readmission": 1},
        )

    def test_forward_all_tasks(self):
        x = torch.randn(4, 20)
        outputs = self.model(x)
        assert "mortality" in outputs
        assert "readmission" in outputs
        assert outputs["mortality"].shape == (4, 1)

    def test_forward_single_task(self):
        x = torch.randn(4, 20)
        outputs = self.model(x, task="mortality")
        assert "mortality" in outputs
        assert "readmission" not in outputs

    def test_embedding_extraction(self):
        x = torch.randn(4, 20)
        embeddings = self.model.get_embeddings(x)
        assert embeddings.shape[0] == 4


# ─────────────────────────────────────────────────
# MULTIMODAL FUSION TESTS
# ─────────────────────────────────────────────────

class TestMultimodalFusionTransformer:
    def setup_method(self):
        from src.multimodal.fusion_model import MultimodalFusionTransformer
        self.model = MultimodalFusionTransformer(
            nlp_dim=64, cv_dim=128, clinical_dim=32,
            fusion_dim=64, num_heads=4, num_fusion_layers=1,
        )
        self.bs = 2

    def test_all_modalities(self):
        nlp = torch.randn(self.bs, 64)
        cv = torch.randn(self.bs, 128)
        clinical = torch.randn(self.bs, 32)
        out = self.model(nlp_embedding=nlp, cv_embedding=cv, clinical_embedding=clinical)
        assert "risk_class_logits" in out
        assert "risk_score" in out
        assert out["risk_score"].shape == (self.bs, 1)

    def test_nlp_only(self):
        nlp = torch.randn(self.bs, 64)
        out = self.model(nlp_embedding=nlp)
        assert out["risk_score"].shape == (self.bs, 1)

    def test_cv_only(self):
        cv = torch.randn(self.bs, 128)
        out = self.model(cv_embedding=cv)
        assert out["risk_score"].shape == (self.bs, 1)

    def test_risk_score_range(self):
        nlp = torch.randn(self.bs, 64)
        out = self.model(nlp_embedding=nlp)
        scores = out["risk_score"]
        assert (scores >= 0).all()
        assert (scores <= 1).all()

    def test_no_modalities_raises(self):
        with pytest.raises(ValueError):
            self.model()


# ─────────────────────────────────────────────────
# API TESTS
# ─────────────────────────────────────────────────

class TestAPIModels:
    def test_mental_health_request_validation(self):
        from src.api.models import MentalHealthRequest
        req = MentalHealthRequest(
            patient_id="PT-001",
            text="I have been feeling really down lately and nothing helps.",
            tasks=["depression"],
        )
        assert req.patient_id == "PT-001"
        assert "depression" in req.tasks

    def test_mental_health_request_invalid_task(self):
        from src.api.models import MentalHealthRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            MentalHealthRequest(
                patient_id="PT-001",
                text="some text here for testing",
                tasks=["invalid_task"],
            )

    def test_mental_health_request_short_text(self):
        from src.api.models import MentalHealthRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            MentalHealthRequest(patient_id="PT-001", text="short")

    def test_sepsis_request(self):
        from src.api.models import SepsisRequest
        req = SepsisRequest(
            patient_id="PT-002",
            clinical_features={"heart_rate": 110.0, "temperature": 38.9, "wbc": 15.0},
        )
        assert req.patient_id == "PT-002"
        assert req.clinical_features["heart_rate"] == 110.0


@pytest.mark.asyncio
class TestAPIEndpoints:
    async def test_health_check(self):
        from httpx import AsyncClient
        from src.api.main import app
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data

    async def test_mental_health_endpoint_demo(self):
        from httpx import AsyncClient
        from src.api.main import app
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post("/mental_health_predict", json={
                "patient_id": "TEST-001",
                "text": "I have been feeling very sad and hopeless for weeks now.",
                "tasks": ["depression"],
                "model": "bert",
            })
        assert response.status_code == 200
        data = response.json()
        assert "patient_id" in data
        assert "overall_risk_score" in data
        assert "risk_level" in data


# ─────────────────────────────────────────────────
# UTILS / INTEGRATION TESTS
# ─────────────────────────────────────────────────

class TestDatabaseModels:
    def test_patient_model(self):
        from src.database.models import Patient
        p = Patient(patient_id="PT-999", age=55, gender="M", bmi=25.0)
        assert p.patient_id == "PT-999"
        assert p.age == 55

    def test_model_registry(self):
        from src.database.models import ModelRegistry
        m = ModelRegistry(
            model_name="bert-depression-v1",
            model_version="1.0.0",
            task="depression",
            val_accuracy=0.89,
        )
        assert m.model_name == "bert-depression-v1"
        assert m.val_accuracy == 0.89

    def test_prediction_model(self):
        from src.database.models import Prediction
        p = Prediction(
            patient_id=1,
            prediction_type="mental_health",
            predicted_label="moderate",
            confidence=0.76,
        )
        assert p.prediction_type == "mental_health"
        assert p.confidence == 0.76
