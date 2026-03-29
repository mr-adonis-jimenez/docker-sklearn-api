# docker-sklearn-api

Production-ready template for deploying a **FastAPI** + **scikit-learn** model as a Dockerized REST API.

## Features

- FastAPI app with `/health`, `/predict`, and `/model-info` endpoints
- Sklearn model trained via `train/train_model.py`, stored under `models/`
- Dockerfile + docker-compose for local and production use
- GitHub Actions:
  - `ci-tests.yml`: tests and Docker build
  - `lint-security.yml`: linting and security scanning
  - `codeql.yml`: CodeQL security analysis

## Quickstart

### Prerequisites

- Python 3.12+
- Docker & Docker Compose

### 1. Clone repository and train model

```bash
git clone https://github.com/mr-adonis-jimenez/docker-sklearn-api.git
cd docker-sklearn-api
python train/train_model.py
```

### 2. Run the API with Docker

```bash
docker compose up --build
```

### 3. Test the API

```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model-info

# Predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Root — links to docs and health |
| GET | `/health` | Health check, reports model load status |
| GET | `/model-info` | Model version, type, and feature count |
| POST | `/predict` | Run inference on input features |
| GET | `/docs` | Interactive Swagger UI |
| GET | `/redoc` | ReDoc API documentation |

## Project Structure

```
docker-sklearn-api/
├── serve/
│   └── main.py          # FastAPI application
├── train/
│   └── train_model.py   # Model training script
├── models/              # Saved model artifacts (model.joblib)
├── tests/               # Test suite
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```
