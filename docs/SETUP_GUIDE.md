# Setup, Training & Deployment Guide

## Prerequisites

- Python 3.9+
- 8GB+ RAM (16GB recommended for GPU training)
- CUDA 11.8+ (optional, for GPU acceleration)
- Docker & Docker Compose (for containerized deployment)
- Node.js 18+ (for frontend)

---

## 1. Quick Setup (Development)

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate       # Linux/Mac
# venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy English model
python -m spacy download en_core_web_sm

# 4. Configure environment
cp .env.example .env
# Edit .env — set DATABASE_URL, REDIS_URL, etc.

# 5. Initialize database (SQLite for dev, PostgreSQL for prod)
python scripts/init_db.py

# 6. Generate sample datasets
python data/generate_samples.py

# 7. Start the API server
uvicorn src.api.main:app --reload --port 8000

# 8. Start the frontend (new terminal)
cd frontend
npm install
npm start
# → Opens http://localhost:3000
```

API docs available at: http://localhost:8000/docs

---

## 2. Training All Models

### NLP Models

```bash
# Train BERT for depression detection
python scripts/train_nlp.py --model bert --task depression --epochs 10

# Train BioBERT for clinical notes
python scripts/train_nlp.py --model biobert --task depression --epochs 8

# Train RoBERTa for anxiety
python scripts/train_nlp.py --model roberta --task anxiety --epochs 10

# Train for suicide risk
python scripts/train_nlp.py --model bert --task suicide_risk --epochs 10
```

### Computer Vision Models

```bash
# Train ResNet50 for tumor detection
python scripts/train_cv.py --model resnet50 --task tumor_detection --epochs 50

# Train EfficientNet-B4
python scripts/train_cv.py --model efficientnet_b4 --task tumor_detection --epochs 30

# Train Vision Transformer
python scripts/train_cv.py --model vit --task anomaly_detection --epochs 30
```

### Predictive Models

```bash
# Train XGBoost for sepsis prediction
python scripts/train_predictive.py --model xgboost --task sepsis

# Train LightGBM for readmission
python scripts/train_predictive.py --model lightgbm --task readmission

# Train ensemble for mortality
python scripts/train_predictive.py --model random_forest --task mortality
```

### Multimodal Fusion

```bash
# Train multimodal fusion model
python scripts/train_multimodal.py --epochs 20 --batch_size 16
```

---

## 3. Evaluation

```bash
# Evaluate all modules
python scripts/evaluate.py --all

# Evaluate specific module
python scripts/evaluate.py --module nlp
python scripts/evaluate.py --module cv
python scripts/evaluate.py --module predictive
python scripts/evaluate.py --module multimodal

# Results saved to: experiments/evaluation/
# HTML report: experiments/evaluation/evaluation_report.html
```

---

## 4. Ablation Studies

```bash
python notebooks/ablation_study.py
# Results: experiments/ablation_results.csv
```

---

## 5. Docker Deployment (Single Node)

```bash
# Build and start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f api

# Stop services
docker-compose down
```

Services:
| Service | Port | URL |
|---------|------|-----|
| API | 8000 | http://localhost:8000 |
| Frontend | 3000 | http://localhost:3000 |
| MLflow | 5000 | http://localhost:5000 |
| Prometheus | 9090 | http://localhost:9090 |
| Grafana | 3001 | http://localhost:3001 (admin/admin) |
| PostgreSQL | 5432 | — |
| Redis | 6379 | — |

---

## 6. Kubernetes Deployment (Production)

```bash
# Create namespace
kubectl create namespace health-ai

# Create secrets
kubectl create secret generic health-ai-secrets \
  --from-literal=database-url="postgresql://user:pass@db:5432/health_ai" \
  --from-literal=redis-url="redis://redis:6379/0" \
  -n health-ai

# Apply configurations
kubectl apply -f deployment/kubernetes/
kubectl get pods -n health-ai

# Scale manually
kubectl scale deployment health-ai-api --replicas=5 -n health-ai

# Auto-scaling is configured via HPA (triggers at 70% CPU)
```

---

## 7. Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run unit tests only
pytest tests/unit/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test class
pytest tests/unit/test_all_modules.py::TestSepsisPredictionModel -v

# Skip slow tests
pytest tests/ -v -m "not slow"
```

---

## 8. API Usage Examples

### Mental Health Prediction
```bash
curl -X POST http://localhost:8000/mental_health_predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "PT-001",
    "text": "I have been feeling hopeless and cannot find motivation for anything.",
    "tasks": ["depression", "anxiety"],
    "model": "bert"
  }'
```

### Sepsis Prediction
```bash
curl -X POST http://localhost:8000/sepsis_prediction \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "PT-002",
    "clinical_features": {
      "age": 65, "heart_rate": 115, "temperature": 39.1,
      "spo2": 92, "respiratory_rate": 26, "wbc": 16.5,
      "lactate": 3.2, "creatinine": 2.1
    }
  }'
```

### Tumor Detection
```bash
curl -X POST http://localhost:8000/tumor_detection \
  -F "patient_id=PT-003" \
  -F "image_type=xray" \
  -F "file=@/path/to/chest_xray.jpg"
```

### Patient Risk Score (All Modalities)
```bash
curl -X POST http://localhost:8000/patient_risk_score \
  -F "patient_id=PT-004" \
  -F "text_notes=Patient reports persistent sadness and difficulty sleeping." \
  -F 'clinical_data={"age":70,"heart_rate":105,"lactate":2.8,"spo2":93}' \
  -F "image=@/path/to/scan.jpg"
```

---

## 9. Monitoring

### Prometheus Metrics
- `health_ai_predictions_total` — Total predictions by endpoint/model
- `health_ai_prediction_duration_seconds` — Prediction latency histogram
- `health_ai_errors_total` — Error counts by type

### Grafana Dashboards
Import dashboards from: `deployment/monitoring/grafana/dashboards/`

---

## 10. MLflow Experiment Tracking

```bash
# Start MLflow UI
mlflow ui --port 5000

# Or use Docker MLflow service
# Access at: http://localhost:5000
```

All training runs automatically log:
- Hyperparameters
- Training/validation metrics per epoch
- Model artifacts
- Feature importance plots

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `CUDA out of memory` | Reduce `batch_size` in training args |
| API returns 503 | Models loading — wait ~30s after startup |
| Database connection fails | Check `DATABASE_URL` in `.env` |
| Frontend can't connect | Verify `REACT_APP_API_URL` in frontend `.env` |
| MLflow not tracking | Start MLflow server: `mlflow ui --port 5000` |
