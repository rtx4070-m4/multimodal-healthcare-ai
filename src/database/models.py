"""
Database Models — SQLAlchemy ORM
Tables: patients, predictions, images, experiments, audit_logs
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean,
    DateTime, Text, JSON, ForeignKey, Index, Enum
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import enum

Base = declarative_base()


class RiskLevel(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PredictionType(str, enum.Enum):
    MENTAL_HEALTH = "mental_health"
    SEPSIS = "sepsis"
    READMISSION = "readmission"
    MORTALITY = "mortality"
    TUMOR = "tumor"
    MULTIMODAL = "multimodal"


class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(50), unique=True, index=True, nullable=False)
    age = Column(Integer)
    gender = Column(String(10))
    bmi = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    predictions = relationship("Prediction", back_populates="patient")
    images = relationship("MedicalImage", back_populates="patient")
    ehr_records = relationship("EHRRecord", back_populates="patient")

    __table_args__ = (
        Index("idx_patient_id", "patient_id"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    prediction_type = Column(String(50), nullable=False)
    model_name = Column(String(100))
    model_version = Column(String(50))

    # Prediction results
    predicted_label = Column(String(50))
    predicted_index = Column(Integer)
    confidence = Column(Float)
    risk_score = Column(Float)
    risk_level = Column(String(20))

    # Full prediction data (JSON)
    prediction_data = Column(JSON)
    explanation_data = Column(JSON)
    input_data_hash = Column(String(64))  # SHA256 of input

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    patient = relationship("Patient", back_populates="predictions")

    __table_args__ = (
        Index("idx_pred_patient", "patient_id"),
        Index("idx_pred_type", "prediction_type"),
        Index("idx_pred_created", "created_at"),
    )


class MedicalImage(Base):
    __tablename__ = "medical_images"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    image_type = Column(String(20))  # xray, mri, ct
    file_path = Column(String(500))
    file_size = Column(Integer)
    width = Column(Integer)
    height = Column(Integer)
    modality = Column(String(50))
    body_part = Column(String(50))
    acquisition_date = Column(DateTime)
    upload_date = Column(DateTime, default=datetime.utcnow)

    # Analysis results
    analysis_complete = Column(Boolean, default=False)
    tumor_detected = Column(Boolean)
    tumor_class = Column(String(50))
    tumor_confidence = Column(Float)
    gradcam_path = Column(String(500))
    segmentation_path = Column(String(500))

    # Relationships
    patient = relationship("Patient", back_populates="images")


class EHRRecord(Base):
    __tablename__ = "ehr_records"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    record_date = Column(DateTime, default=datetime.utcnow)

    # Vitals
    heart_rate = Column(Float)
    blood_pressure_sys = Column(Float)
    blood_pressure_dia = Column(Float)
    temperature = Column(Float)
    spo2 = Column(Float)
    respiratory_rate = Column(Float)

    # Labs
    wbc = Column(Float)
    rbc = Column(Float)
    hemoglobin = Column(Float)
    hematocrit = Column(Float)
    platelets = Column(Float)
    glucose = Column(Float)
    creatinine = Column(Float)
    bun = Column(Float)
    sodium = Column(Float)
    potassium = Column(Float)
    lactate = Column(Float)

    # FHIR metadata
    fhir_id = Column(String(100))
    fhir_resource_type = Column(String(50))
    raw_fhir_data = Column(JSON)

    # Relationships
    patient = relationship("Patient", back_populates="ehr_records")


class MLExperiment(Base):
    __tablename__ = "ml_experiments"

    id = Column(Integer, primary_key=True, index=True)
    experiment_name = Column(String(200), nullable=False)
    model_type = Column(String(100))
    model_version = Column(String(50))
    mlflow_run_id = Column(String(100))

    # Hyperparameters and metrics
    hyperparameters = Column(JSON)
    train_metrics = Column(JSON)
    val_metrics = Column(JSON)
    test_metrics = Column(JSON)

    # Status
    status = Column(String(20), default="running")
    error_message = Column(Text)

    started_at = Column(DateTime, default=datetime.utcnow)
    finished_at = Column(DateTime)
    duration_seconds = Column(Float)

    # Artifacts
    model_path = Column(String(500))
    artifact_paths = Column(JSON)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    user_id = Column(String(100))
    action = Column(String(100))
    resource_type = Column(String(50))
    resource_id = Column(String(100))
    ip_address = Column(String(50))
    user_agent = Column(String(200))
    request_data = Column(JSON)
    response_status = Column(Integer)
    duration_ms = Column(Float)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(200), nullable=False)
    model_version = Column(String(50), nullable=False)
    model_type = Column(String(100))
    task = Column(String(100))

    # Model metadata
    architecture = Column(String(100))
    parameters_count = Column(Integer)
    training_data_hash = Column(String(64))

    # Performance
    val_accuracy = Column(Float)
    val_f1 = Column(Float)
    val_roc_auc = Column(Float)

    # Deployment
    is_production = Column(Boolean, default=False)
    is_staging = Column(Boolean, default=False)
    model_path = Column(String(500))
    mlflow_run_id = Column(String(100))

    registered_at = Column(DateTime, default=datetime.utcnow)
    deployed_at = Column(DateTime)

    __table_args__ = (
        Index("idx_model_name_version", "model_name", "model_version"),
    )


def get_engine(database_url: str):
    """Create SQLAlchemy engine."""
    return create_engine(
        database_url,
        pool_size=10,
        max_overflow=20,
        pool_timeout=30,
        pool_pre_ping=True,
    )


def create_tables(engine):
    """Create all database tables."""
    Base.metadata.create_all(engine)


def get_session_factory(engine):
    """Create session factory."""
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)
