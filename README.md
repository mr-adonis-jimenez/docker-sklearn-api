# docker-sklearn-api

Production-ready template for deploying a **FastAPI** + **scikit-learn** model as a Dockerized REST API.

## Features

- FastAPI app with `/health` and `/predict` endpoints
- Sklearn model trained via `model/train_model.py`, stored under `model/artifacts`
- Dockerfile + docker-compose for local and production use
- GitHub Actions:
  - `ci.yml`: tests and Docker build
  - `docker-publish-ghcr.yml`: build & push to GHCR

## Quickstart

### 1. Clone and train

```bash
git clone https://github.com/<you>/docker-sklearn-api.git
cd docker-sklearn-api
make train
