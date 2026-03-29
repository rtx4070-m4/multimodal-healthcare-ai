# Multimodal AI System for Mental Health Detection, Predictive Healthcare Analytics, and Medical Image Diagnosis

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

A production-ready, research-grade multimodal AI system combining:
- **NLP** for mental health detection (BERT, BioBERT, RoBERTa)
- **Predictive Analytics** for clinical outcomes (XGBoost, LightGBM, Neural Networks)
- **Computer Vision** for medical image diagnosis (ResNet, EfficientNet, Vision Transformers)
- **Multimodal Fusion** for holistic patient risk scoring
- **Explainable AI** (SHAP, LIME, Grad-CAM)
- **Full MLOps** pipeline (MLflow, DVC, monitoring)

## Quick Start

```bash
# Clone and setup
git clone <repo>
cd multimodal_health_ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
cp .env.example .env
# Edit .env with your configuration

# Initialize database
python scripts/init_db.py

# Start API server
uvicorn src.api.main:app --reload --port 8000

# Start frontend (separate terminal)
cd frontend && npm install && npm start
```

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Web Dashboard (React)                      │
└─────────────────────────────┬───────────────────────────────┘
                               │ REST API
┌─────────────────────────────▼───────────────────────────────┐
│                  FastAPI Gateway (Port 8000)                  │
├───────────────┬─────────────────┬───────────────────────────┤
│  NLP Module   │  CV Module      │  Predictive Module        │
│  (BERT/Bio)   │  (ResNet/ViT)   │  (XGBoost/LightGBM)      │
└───────┬───────┴────────┬────────┴──────────┬────────────────┘
        │                │                    │
┌───────▼────────────────▼────────────────────▼────────────────┐
│              Multimodal Fusion (Attention-based)              │
│                  → Patient Risk Score                         │
└───────────────────────────┬──────────────────────────────────┘
                             │
┌────────────────────────────▼─────────────────────────────────┐
│         Explainability Layer (SHAP, LIME, Grad-CAM)           │
└──────────────────────────────────────────────────────────────┘
```

## Module Documentation

### Module 1: NLP Mental Health Detection
- Models: BERT, BioBERT, RoBERTa, Longformer
- Tasks: Depression, Suicide Risk, Anxiety, PTSD classification
- See: `src/nlp/`

### Module 2: Predictive Healthcare Analytics
- Models: Random Forest, XGBoost, LightGBM, Neural Networks
- Tasks: Hospital readmission, sepsis onset, mortality risk
- See: `src/predictive_models/`

### Module 3: Computer Vision Medical Diagnosis
- Models: CNN, ResNet50, EfficientNet-B4, Vision Transformer
- Tasks: Tumor detection, lesion segmentation, anomaly detection
- See: `src/computer_vision/`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/mental_health_predict` | POST | NLP-based mental health risk |
| `/sepsis_prediction` | POST | Sepsis onset prediction |
| `/tumor_detection` | POST | Medical image analysis |
| `/patient_risk_score` | POST | Multimodal patient risk |
| `/upload_patient_data` | POST | Upload EHR data |
| `/health` | GET | System health check |
| `/metrics` | GET | Prometheus metrics |

## Training

```bash
# Train NLP models
python scripts/train_nlp.py --model bert --epochs 10

# Train CV models
python scripts/train_cv.py --model resnet50 --epochs 50

# Train predictive models
python scripts/train_predictive.py --model xgboost

# Train multimodal fusion
python scripts/train_multimodal.py --epochs 20
```

## Deployment

```bash
# Docker (single node)
docker-compose up -d

# Kubernetes (production)
kubectl apply -f deployment/kubernetes/
```

## Research

Research paper template: `docs/research_paper_template.md`
Experiment logs: `experiments/`
Ablation studies: `notebooks/ablation_study.ipynb`

## License

MIT License — see LICENSE file.
