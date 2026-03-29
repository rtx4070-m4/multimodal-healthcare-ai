"""
MLflow Configuration and Experiment Setup
Run: python scripts/setup_mlflow.py
"""

import mlflow
from loguru import logger


def setup_experiments():
    """Create all MLflow experiments."""
    experiments = [
        "nlp_depression_bert",
        "nlp_depression_biobert",
        "nlp_depression_roberta",
        "nlp_anxiety_bert",
        "nlp_suicide_risk_bert",
        "nlp_ptsd_biobert",
        "cv_tumor_resnet50",
        "cv_tumor_efficientnet_b4",
        "cv_tumor_vit",
        "cv_segmentation_unet",
        "predictive_sepsis_xgboost",
        "predictive_readmission_lightgbm",
        "predictive_mortality_rf",
        "multimodal_fusion",
    ]

    mlflow.set_tracking_uri("http://localhost:5000")

    for exp_name in experiments:
        try:
            exp = mlflow.get_experiment_by_name(exp_name)
            if exp is None:
                mlflow.create_experiment(
                    exp_name,
                    artifact_location=f"./experiments/artifacts/{exp_name}",
                    tags={"project": "multimodal_health_ai", "version": "1.0.0"},
                )
                logger.info(f"Created experiment: {exp_name}")
            else:
                logger.info(f"Experiment exists: {exp_name}")
        except Exception as e:
            logger.warning(f"Could not create {exp_name}: {e}")

    logger.info(f"MLflow setup complete. {len(experiments)} experiments configured.")


if __name__ == "__main__":
    setup_experiments()
