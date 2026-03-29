"""
Model Loader — Loads all trained models into memory at startup.
"""

import os
from typing import Dict, Any
from pathlib import Path
from loguru import logger


class ModelLoader:
    """Loads and caches all ML models."""

    def __init__(self):
        self.model_dir = Path(os.getenv("MODEL_DIR", "./models"))
        self.device = None

    def load_all(self) -> Dict[str, Any]:
        """Load all available models."""
        models = {}

        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {self.device}")
        except ImportError:
            self.device = "cpu"

        # Load NLP model
        try:
            from src.nlp.mental_health_model import MentalHealthDetector
            nlp_path = str(self.model_dir / "nlp" / "bert_mental_health")
            models["nlp_detector"] = MentalHealthDetector(
                model_path=nlp_path,
                model_name="bert",
                task="depression",
                device=self.device,
            )
            logger.info("NLP model loaded")
        except Exception as e:
            logger.warning(f"NLP model not available: {e}")

        # Load CV model
        try:
            from src.computer_vision.medical_image_model import MedicalImageDiagnosticSystem
            cv_path = str(self.model_dir / "cv" / "resnet50_tumor")
            models["cv_diagnostic"] = MedicalImageDiagnosticSystem(
                classifier_path=cv_path,
                backbone="resnet50",
                task="tumor_detection",
                device=self.device,
            )
            logger.info("CV model loaded")
        except Exception as e:
            logger.warning(f"CV model not available: {e}")

        # Load sepsis model
        try:
            from src.predictive_models.clinical_prediction import SepsisPredictionModel
            sepsis_model_path = str(self.model_dir / "predictive" / "xgboost_sepsis.pkl")
            sepsis_processor_path = str(self.model_dir / "predictive" / "sepsis_processor.pkl")

            if Path(sepsis_model_path).exists():
                models["sepsis_model"] = SepsisPredictionModel.load(
                    sepsis_model_path, sepsis_processor_path
                )
                logger.info("Sepsis model loaded")
            else:
                # Initialize untrained model for demo
                models["sepsis_model"] = SepsisPredictionModel()
        except Exception as e:
            logger.warning(f"Sepsis model not available: {e}")

        # Load multimodal risk scorer
        try:
            from src.multimodal.fusion_model import PatientRiskScorer
            fusion_path = str(self.model_dir / "multimodal" / "fusion_model.pt")
            models["risk_scorer"] = PatientRiskScorer(
                nlp_detector=models.get("nlp_detector"),
                cv_diagnostic=models.get("cv_diagnostic"),
                clinical_predictor=models.get("sepsis_model"),
                fusion_model_path=fusion_path,
                device=self.device,
            )
            logger.info("Multimodal risk scorer loaded")
        except Exception as e:
            logger.warning(f"Risk scorer not available: {e}")

        logger.info(f"Model loading complete. {len(models)} models available.")
        return models
