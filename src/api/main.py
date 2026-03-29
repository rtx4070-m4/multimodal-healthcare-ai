"""
FastAPI Application — Multimodal Health AI
Main API gateway with all prediction endpoints.
"""

import os
import time
import hashlib
import io
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import (
    FastAPI, HTTPException, UploadFile, File, Form,
    Depends, BackgroundTasks, Request
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
import mlflow
from loguru import logger

from src.api.models import (
    MentalHealthRequest, MentalHealthResponse,
    SepsisRequest, SepsisResponse,
    TumorDetectionResponse, PatientRiskResponse,
    PatientDataUploadResponse, HealthCheckResponse,
)


# Prometheus metrics
PREDICTION_COUNTER = Counter(
    "health_ai_predictions_total",
    "Total predictions made",
    ["endpoint", "model", "prediction_type"]
)
PREDICTION_LATENCY = Histogram(
    "health_ai_prediction_duration_seconds",
    "Prediction duration in seconds",
    ["endpoint"]
)
ERROR_COUNTER = Counter(
    "health_ai_errors_total",
    "Total errors",
    ["endpoint", "error_type"]
)


# Global model registry
_models: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle — load models on startup."""
    logger.info("Starting Multimodal Health AI API...")

    # Load models (lazy loading to avoid startup delays)
    _models["ready"] = False

    try:
        from src.api.model_loader import ModelLoader
        loader = ModelLoader()
        _models.update(loader.load_all())
        _models["ready"] = True
        logger.info("All models loaded successfully")
    except Exception as e:
        logger.warning(f"Model loading partially failed: {e}. Running in limited mode.")
        _models["ready"] = False

    yield

    # Cleanup
    logger.info("Shutting down...")
    _models.clear()


app = FastAPI(
    title="Multimodal Health AI API",
    description="""
    ## Multimodal AI System for Healthcare

    Combines NLP, Computer Vision, and Predictive Analytics for comprehensive patient risk assessment.

    ### Features
    - **Mental Health Detection**: BERT/BioBERT-based text analysis
    - **Sepsis Prediction**: XGBoost clinical data prediction
    - **Tumor Detection**: ResNet/ViT medical image analysis
    - **Patient Risk Score**: Multimodal fusion risk assessment
    - **Explainability**: SHAP, LIME, Grad-CAM explanations
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(round(process_time, 4))
    return response


# ─────────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────────

@app.get("/health", response_model=HealthCheckResponse, tags=["System"])
async def health_check():
    """System health check endpoint."""
    return {
        "status": "healthy" if _models.get("ready") else "degraded",
        "version": "1.0.0",
        "models_loaded": {
            "nlp": "nlp_detector" in _models,
            "cv": "cv_diagnostic" in _models,
            "clinical": "sepsis_model" in _models,
            "multimodal": "risk_scorer" in _models,
        },
        "timestamp": time.time(),
    }


@app.get("/metrics", tags=["System"])
async def prometheus_metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ─────────────────────────────────────────────────
# MENTAL HEALTH PREDICTION
# ─────────────────────────────────────────────────

@app.post("/mental_health_predict", response_model=MentalHealthResponse, tags=["NLP"])
async def mental_health_predict(
    request: MentalHealthRequest,
    background_tasks: BackgroundTasks,
):
    """
    Predict mental health risk from patient text.

    Supports depression, suicide risk, anxiety, and PTSD detection
    using transformer-based NLP models (BERT, BioBERT, RoBERTa).
    """
    start = time.time()

    try:
        detector = _models.get("nlp_detector")

        if detector is None:
            # Fallback: return mock response for demo
            logger.warning("NLP detector not loaded. Returning demo response.")
            return _mock_mental_health_response(request.text)

        results = {}
        for task in request.tasks:
            if task in _models.get("nlp_detectors", {}):
                task_detector = _models["nlp_detectors"][task]
                results[task] = task_detector.predict_single(request.text)
            else:
                results[task] = detector.predict_single(request.text)

        # Overall risk from multi-task results
        risk_scores = [r.get("confidence", 0) for r in results.values()]
        overall_risk = max(risk_scores) if risk_scores else 0.0

        latency = time.time() - start
        PREDICTION_COUNTER.labels("mental_health_predict", "bert", "mental_health").inc()
        PREDICTION_LATENCY.labels("mental_health_predict").observe(latency)

        background_tasks.add_task(
            _log_prediction,
            "mental_health",
            request.patient_id,
            results,
            latency,
        )

        return {
            "patient_id": request.patient_id,
            "task_predictions": results,
            "overall_risk_score": round(overall_risk, 4),
            "risk_level": _score_to_risk_level(overall_risk),
            "model_version": "bert-mental-health-v1.0",
            "processing_time_ms": round(latency * 1000, 2),
        }

    except Exception as e:
        ERROR_COUNTER.labels("mental_health_predict", type(e).__name__).inc()
        logger.error(f"Mental health prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────
# SEPSIS PREDICTION
# ─────────────────────────────────────────────────

@app.post("/sepsis_prediction", response_model=SepsisResponse, tags=["Predictive"])
async def sepsis_prediction(request: SepsisRequest):
    """
    Predict sepsis onset from clinical/EHR data.

    Uses XGBoost trained on vitals, lab values, and demographic features.
    Provides SHAP-based feature importance for each prediction.
    """
    start = time.time()

    try:
        model = _models.get("sepsis_model")

        if model is None:
            logger.warning("Sepsis model not loaded. Returning demo response.")
            return _mock_sepsis_response(request)

        # Convert request to DataFrame
        clinical_df = pd.DataFrame([request.clinical_features])
        predictions = model.predict(clinical_df)

        # Feature importance (SHAP)
        feature_importance = {}
        explainer = _models.get("shap_explainer")
        if explainer:
            X_processed = model.processor.transform(clinical_df)
            shap_result = explainer.explain(X_processed)
            feature_importance = dict(
                list(shap_result.get("feature_importance", {}).items())[:10]
            )

        latency = time.time() - start
        PREDICTION_COUNTER.labels("sepsis_prediction", "xgboost", "sepsis").inc()

        return {
            "patient_id": request.patient_id,
            "sepsis_probability": predictions["sepsis_probabilities"][0],
            "sepsis_predicted": bool(predictions["predictions"][0]),
            "risk_level": predictions["risk_levels"][0],
            "top_risk_factors": feature_importance,
            "model_version": "xgboost-sepsis-v1.0",
            "processing_time_ms": round(latency * 1000, 2),
        }

    except Exception as e:
        ERROR_COUNTER.labels("sepsis_prediction", type(e).__name__).inc()
        logger.error(f"Sepsis prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────
# TUMOR DETECTION
# ─────────────────────────────────────────────────

@app.post("/tumor_detection", response_model=TumorDetectionResponse, tags=["Computer Vision"])
async def tumor_detection(
    patient_id: str = Form(...),
    image_type: str = Form("xray"),
    file: UploadFile = File(...),
):
    """
    Detect tumors/anomalies in medical images (MRI, CT, X-ray).

    Returns tumor classification, confidence scores, and Grad-CAM visualization.
    Supported formats: JPEG, PNG, DICOM (converted)
    """
    start = time.time()

    # Validate file type
    allowed_types = ["image/jpeg", "image/png", "image/tiff"]
    if file.content_type not in allowed_types and not file.filename.endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type: {file.content_type}. Use JPEG or PNG."
        )

    try:
        # Read image
        from PIL import Image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_array = np.array(image)

        cv_model = _models.get("cv_diagnostic")

        if cv_model is None:
            logger.warning("CV model not loaded. Returning demo response.")
            return _mock_tumor_response(patient_id, image_type)

        # Analyze image
        result = cv_model.analyze_image(
            image_array,
            generate_heatmap=True,
            generate_segmentation=False,
        )

        latency = time.time() - start
        PREDICTION_COUNTER.labels("tumor_detection", "resnet50", "tumor").inc()

        return {
            "patient_id": patient_id,
            "image_type": image_type,
            "filename": file.filename,
            "tumor_detected": result["predicted_class"] != "no_tumor",
            "tumor_class": result["predicted_class"],
            "confidence": result["confidence"],
            "class_probabilities": result.get("class_probabilities", {}),
            "gradcam_available": result.get("has_visualization", False),
            "model_version": "resnet50-medical-v1.0",
            "processing_time_ms": round(latency * 1000, 2),
        }

    except Exception as e:
        ERROR_COUNTER.labels("tumor_detection", type(e).__name__).inc()
        logger.error(f"Tumor detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────
# PATIENT RISK SCORE (MULTIMODAL)
# ─────────────────────────────────────────────────

@app.post("/patient_risk_score", response_model=PatientRiskResponse, tags=["Multimodal"])
async def patient_risk_score(
    patient_id: str = Form(...),
    text_notes: Optional[str] = Form(None),
    clinical_data: Optional[str] = Form(None),  # JSON string
    image: Optional[UploadFile] = File(None),
):
    """
    Generate comprehensive patient risk score from all available modalities.

    Combines NLP (text notes), Computer Vision (medical images),
    and Clinical Data (EHR) via attention-based multimodal fusion.
    Returns a holistic patient risk assessment with explanations and recommendations.
    """
    start = time.time()

    try:
        risk_scorer = _models.get("risk_scorer")

        if risk_scorer is None:
            logger.warning("Risk scorer not loaded. Returning demo response.")
            return _mock_risk_response(patient_id)

        # Process image if provided
        image_array = None
        if image:
            from PIL import Image
            contents = await image.read()
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            image_array = np.array(pil_img)

        # Parse clinical data if provided
        clinical_df = None
        if clinical_data:
            import json
            data_dict = json.loads(clinical_data)
            clinical_df = pd.DataFrame([data_dict])

        # Run multimodal fusion
        result = risk_scorer.compute_patient_risk(
            text_input=text_notes,
            image_input=image_array,
            clinical_data=clinical_df,
            return_explanations=True,
        )

        latency = time.time() - start
        PREDICTION_COUNTER.labels("patient_risk_score", "multimodal_fusion", "risk").inc()

        return {
            "patient_id": patient_id,
            "patient_risk_score": result.get("patient_risk_score", 0.0),
            "risk_level": result.get("risk_level", "unknown"),
            "risk_class": result.get("risk_class", "unknown"),
            "risk_class_probabilities": result.get("risk_class_probabilities", {}),
            "modalities_used": result.get("modalities_used", []),
            "modality_scores": result.get("modality_scores", {}),
            "explanations": result.get("explanations", {}),
            "recommendations": result.get("recommendations", []),
            "model_version": "multimodal-fusion-v1.0",
            "processing_time_ms": round(latency * 1000, 2),
        }

    except Exception as e:
        ERROR_COUNTER.labels("patient_risk_score", type(e).__name__).inc()
        logger.error(f"Patient risk scoring failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────
# PATIENT DATA UPLOAD
# ─────────────────────────────────────────────────

@app.post("/upload_patient_data", response_model=PatientDataUploadResponse, tags=["Data"])
async def upload_patient_data(
    patient_id: str = Form(...),
    data_type: str = Form(...),  # "ehr", "text", "image", "fhir"
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Upload patient data for processing.
    Supports EHR (CSV/JSON), clinical notes (TXT), medical images (JPEG/PNG), and FHIR (JSON).
    """
    upload_dir = Path(os.getenv("UPLOAD_DIR", "./data/uploads")) / patient_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    try:
        contents = await file.read()
        file_hash = hashlib.sha256(contents).hexdigest()
        file_path = upload_dir / file.filename

        with open(file_path, "wb") as f:
            f.write(contents)

        background_tasks.add_task(
            _process_uploaded_data,
            patient_id, data_type, str(file_path), file_hash
        )

        return {
            "patient_id": patient_id,
            "data_type": data_type,
            "filename": file.filename,
            "file_size": len(contents),
            "file_hash": file_hash,
            "status": "uploaded",
            "message": "File uploaded successfully. Processing in background.",
        }

    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────

def _score_to_risk_level(score: float) -> str:
    if score < 0.25: return "low"
    elif score < 0.50: return "medium"
    elif score < 0.75: return "high"
    else: return "critical"


async def _log_prediction(pred_type: str, patient_id: str, result: dict, latency: float):
    logger.info(f"Prediction logged: type={pred_type}, patient={patient_id}, latency={latency:.3f}s")


async def _process_uploaded_data(patient_id: str, data_type: str, file_path: str, file_hash: str):
    logger.info(f"Processing uploaded {data_type} for patient {patient_id}: {file_path}")


def _mock_mental_health_response(text: str) -> Dict:
    """Demo response when models not loaded."""
    return {
        "patient_id": "demo",
        "task_predictions": {
            "depression": {"predicted_label": "mild", "confidence": 0.62},
            "anxiety": {"predicted_label": "moderate", "confidence": 0.71},
        },
        "overall_risk_score": 0.71,
        "risk_level": "high",
        "model_version": "demo-mode",
        "processing_time_ms": 12.5,
    }


def _mock_sepsis_response(request) -> Dict:
    return {
        "patient_id": request.patient_id,
        "sepsis_probability": 0.34,
        "sepsis_predicted": False,
        "risk_level": "medium",
        "top_risk_factors": {"lactate": 0.45, "heart_rate": 0.32, "wbc": 0.28},
        "model_version": "demo-mode",
        "processing_time_ms": 8.3,
    }


def _mock_tumor_response(patient_id: str, image_type: str) -> Dict:
    return {
        "patient_id": patient_id,
        "image_type": image_type,
        "filename": "upload.jpg",
        "tumor_detected": False,
        "tumor_class": "no_tumor",
        "confidence": 0.87,
        "class_probabilities": {"no_tumor": 0.87, "benign": 0.10, "malignant": 0.03},
        "gradcam_available": False,
        "model_version": "demo-mode",
        "processing_time_ms": 45.0,
    }


def _mock_risk_response(patient_id: str) -> Dict:
    return {
        "patient_id": patient_id,
        "patient_risk_score": 0.42,
        "risk_level": "medium",
        "risk_class": "medium",
        "risk_class_probabilities": {"low": 0.15, "medium": 0.58, "high": 0.20, "critical": 0.07},
        "modalities_used": ["demo"],
        "modality_scores": {},
        "explanations": {},
        "recommendations": ["Schedule follow-up within 48 hours"],
        "model_version": "demo-mode",
        "processing_time_ms": 75.0,
    }
