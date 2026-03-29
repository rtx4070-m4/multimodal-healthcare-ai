"""
Pydantic API Models — Request and Response schemas
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, validator
import time


# ─────────────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────────────

class MentalHealthRequest(BaseModel):
    patient_id: str = Field(..., description="Unique patient identifier")
    text: str = Field(..., min_length=10, max_length=5000, description="Patient text/notes")
    tasks: List[str] = Field(
        default=["depression", "anxiety"],
        description="Tasks to run: depression, suicide_risk, anxiety, ptsd"
    )
    model: str = Field(default="bert", description="Model: bert, biobert, roberta")

    @validator("tasks")
    def validate_tasks(cls, v):
        valid_tasks = {"depression", "suicide_risk", "anxiety", "ptsd"}
        for task in v:
            if task not in valid_tasks:
                raise ValueError(f"Invalid task: {task}. Must be one of {valid_tasks}")
        return v

    class Config:
        schema_extra = {
            "example": {
                "patient_id": "PT-12345",
                "text": "I've been feeling really down lately and can't find motivation to do anything.",
                "tasks": ["depression", "anxiety"],
                "model": "bert"
            }
        }


class SepsisRequest(BaseModel):
    patient_id: str = Field(..., description="Unique patient identifier")
    clinical_features: Dict[str, float] = Field(
        ..., description="Clinical features (vitals and lab values)"
    )

    class Config:
        schema_extra = {
            "example": {
                "patient_id": "PT-12345",
                "clinical_features": {
                    "age": 65,
                    "heart_rate": 110,
                    "blood_pressure_sys": 90,
                    "blood_pressure_dia": 60,
                    "temperature": 38.9,
                    "spo2": 93,
                    "respiratory_rate": 24,
                    "wbc": 15.2,
                    "lactate": 2.8,
                    "creatinine": 1.8,
                }
            }
        }


class PatientDataUploadRequest(BaseModel):
    patient_id: str
    data_type: str  # "ehr", "text", "image", "fhir"


# ─────────────────────────────────────────────────
# RESPONSE MODELS
# ─────────────────────────────────────────────────

class HealthCheckResponse(BaseModel):
    status: str
    version: str
    models_loaded: Dict[str, bool]
    timestamp: float


class MentalHealthResponse(BaseModel):
    patient_id: str
    task_predictions: Dict[str, Any]
    overall_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    model_version: str
    processing_time_ms: float

    class Config:
        schema_extra = {
            "example": {
                "patient_id": "PT-12345",
                "task_predictions": {
                    "depression": {
                        "predicted_label": "moderate",
                        "confidence": 0.76,
                        "probabilities": {
                            "no_depression": 0.05,
                            "mild": 0.19,
                            "moderate": 0.76,
                            "severe": 0.00
                        }
                    }
                },
                "overall_risk_score": 0.76,
                "risk_level": "high",
                "model_version": "bert-mental-health-v1.0",
                "processing_time_ms": 245.3
            }
        }


class SepsisResponse(BaseModel):
    patient_id: str
    sepsis_probability: float = Field(..., ge=0.0, le=1.0)
    sepsis_predicted: bool
    risk_level: str
    top_risk_factors: Dict[str, float]
    model_version: str
    processing_time_ms: float


class TumorDetectionResponse(BaseModel):
    patient_id: str
    image_type: str
    filename: str
    tumor_detected: bool
    tumor_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_probabilities: Dict[str, float]
    gradcam_available: bool
    model_version: str
    processing_time_ms: float


class PatientRiskResponse(BaseModel):
    patient_id: str
    patient_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    risk_class: str
    risk_class_probabilities: Dict[str, float]
    modalities_used: List[str]
    modality_scores: Dict[str, Any]
    explanations: Dict[str, Any]
    recommendations: List[str]
    model_version: str
    processing_time_ms: float


class PatientDataUploadResponse(BaseModel):
    patient_id: str
    data_type: str
    filename: str
    file_size: int
    file_hash: str
    status: str
    message: str
