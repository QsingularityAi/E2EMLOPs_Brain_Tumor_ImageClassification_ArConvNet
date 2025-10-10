# Brain Tumor Classification MLOps Pipeline - Complete Guide

## Overview
End-to-end MLOps pipeline for brain tumor classification using Apache Airflow 3.1.0, MLflow, Docker, and ArConvNet model.

## System Architecture

### Services Running
1. **PostgreSQL** (`postgres:16`) - Airflow metadata database
2. **Airflow API Server** - REST API for Airflow (replaces Webserver in 3.x)
3. **Airflow Scheduler** - Schedules and manages DAG execution
4. **Airflow DAG Processor** - Parses and processes DAGs
5. **Airflow Triggerer** - Handles deferred tasks
6. **MLflow** - Experiment tracking and model registry
7. **Prometheus** - Metrics collection
8. **Grafana** - Metrics visualization

### Ports
- **Airflow UI**: http://localhost:8080 (username: `admin`, password: `admin`)
- **MLflow UI**: http://localhost:5000
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000

## Critical Configuration Changes

### Airflow 3.x Breaking Changes Applied
1. ✅ `schedule_interval` → `schedule` in DAG definition
2. ✅ `airflow webserver` → `airflow apiserver`
3. ✅ `airflow db init` → `airflow db migrate`
4. ✅ Authentication: Using FabAuthManager (new default)

### Executor Configuration
**Issue**: Airflow 3.1.0 has a bug where SequentialExecutor cannot be configured via environment variables.

**Solution**: Using LocalExecutor with `parallelism=1` to force sequential execution:
```yaml
AIRFLOW__CORE__EXECUTOR: LocalExecutor
AIRFLOW__CORE__PARALLELISM: 1
AIRFLOW__CORE__MAX_ACTIVE_TASKS_PER_DAG: 1
AIRFLOW__CORE__MAX_ACTIVE_RUNS_PER_DAG: 1
```

This avoids the fork() deadlock issues seen with higher parallelism in Python 3.12.

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A production-ready end-to-end MLOps pipeline for brain tumor classification using the ArConvNet architecture. This project demonstrates modern MLOps practices including automated training, deployment, monitoring, and orchestration.

## 🎯 Features

- **ArConvNet Model**: State-of-the-art CNN architecture for 4-class tumor classification (glioma, meningioma, no_tumor, pituitary)
- **Automated Pipeline**: Complete workflow from data validation to model deployment
- **Containerization**: Docker-based deployment with multi-stage builds
- **Orchestration**: Apache Airflow for workflow management
- **Experiment Tracking**: MLflow for model versioning and tracking
- **Cloud Integration**: AWS (ECR, S3, EKS) ready
- **Kubernetes**: Production-ready manifests with Kustomize overlays
- **CI/CD**: GitHub Actions for automated testing and deployment
- **Monitoring**: Prometheus + Grafana dashboards
- **API**: FastAPI with automatic documentation

## 📊 Model Performance

- **Accuracy**: ~85%+ (configurable threshold)
- **Classes**: 4 (glioma, meningioma, no_tumor, pituitary)
- **Input**: 224x224 RGB images
- **Inference Time**: < 100ms per image

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Sources                            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  Airflow Pipeline                           │
│  ┌──────────┐  ┌────────────┐  ┌─────────┐  ┌──────────┐  │
│  │ Validate │─▶│ Preprocess │─▶│  Train  │─▶│ Evaluate │  │
│  └──────────┘  └────────────┘  └─────────┘  └──────────┘  │
│                                      │                       │
│                                      ▼                       │
│                              ┌──────────────┐               │
│                              │ MLflow Track │               │
│                              └──────────────┘               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  Model Registry (S3)                        │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│         Kubernetes Deployment (EKS)                         │
│  ┌─────────────────────────────────────────────────┐       │
│  │              FastAPI Service                     │       │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐      │       │
│  │  │  Pod 1   │  │  Pod 2   │  │  Pod N   │      │       │
│  │  └──────────┘  └──────────┘  └──────────┘      │       │
│  └─────────────────────────────────────────────────┘       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│            Monitoring (Prometheus + Grafana)                │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
├── airflow/                    # Airflow configuration
│   ├── dags/
│   │   └── brain_tumor_pipeline.py   # Main ML pipeline DAG
│   ├── plugins/
│   └── config/
├── aws/                        # AWS infrastructure
│   └── cloudformation.yml      # CloudFormation template
├── docker/                     # Docker configuration
│   └── Dockerfile              # Multi-stage Docker build
├── k8s/                        # Kubernetes manifests
│   ├── base/                   # Base configurations
│   │   ├── deployment.yaml
│   │   ├── configmap.yaml
│   │   ├── secrets.yaml
│   │   └── ingress.yaml
│   └── overlays/               # Environment-specific configs
│       ├── dev/
│       └── prod/
├── src/                        # Source code
│   ├── api/
│   │   └── app.py              # FastAPI application
│   ├── data/
│   │   ├── data_loader.py      # Data loading utilities
│   │   ├── preprocessing.py    # Data validation & cleaning
│   │   └── augmentation.py     # Data augmentation
│   ├── model/
│   │   └── arconvnet.py        # ArConvNet architecture
│   ├── pipeline/
│   │   ├── training.py         # Training pipeline
│   │   ├── evaluation.py       # Evaluation utilities
│   │   └── inference.py        # Inference utilities
│   └── utils/
│       ├── config.py            # Configuration management
│       ├── logger.py            # Logging utilities
│       └── metrics.py           # Metrics tracking
├── .github/
│   └── workflows/
│       └── mlops-pipeline.yml  # CI/CD pipeline
├── monitoring/                 # Monitoring configuration
│   ├── prometheus.yml
│   ├── dashboards/
│   └── datasources/
├── scripts/                    # Utility scripts
│   ├── deploy.sh              # Deployment script
│   ├── build.sh               # Build script
│   └── test.sh                # Test script
├── tests/                      # Test files
│   ├── test_model.py
│   ├── test_data.py
│   └── test_api.py
├── config/                     # Configuration files
│   ├── config.yaml            # Main configuration
│   └── model_config.yaml      # Model configuration
├── requirements.txt           # Python dependencies
├── docker-compose.yml         # Local development environment
├── setup.py                   # Automated setup script
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Docker & Docker Compose
- AWS CLI (configured) - for cloud deployment
- kubectl - for Kubernetes operations
- 8GB+ RAM recommended

### Option 1: Automated Setup (Recommended)

```bash
# Clone the repository
git clone <repository-url>
cd brain-tumor-classification-mlops

# Run automated setup
python setup.py
```

### Option 2: Manual Setup

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Create required directories
mkdir -p models logs data/{raw,processed,merged} evaluation_results outputs

# 3. Start all services
docker-compose up -d

# 4. Wait for services to be ready (30-60 seconds)
docker-compose ps

# 5. Access services (see URLs below)
```

## 🌐 Service Access Points

| Service | URL | Credentials |
|---------|-----|-------------|
| **Airflow UI** | http://localhost:8080 | admin / admin |
| **MLflow UI** | http://localhost:5000 | - |
| **Grafana** | http://localhost:3000 | admin / admin |
| **Prometheus** | http://localhost:9090 | - |
| **API** | http://localhost:8000 | - |
| **API Docs** | http://localhost:8000/docs | - |

## 📝 Usage

### 1. Running the ML Pipeline

```bash
# Access Airflow UI
open http://localhost:8080

# Enable the DAG: brain_tumor_classification_pipeline
# Trigger a run manually or wait for scheduled run
```

### 2. Making Predictions via API

```python
import requests
from PIL import Image

# Single prediction
with open('brain_scan.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict',
        files={'file': f}
    )

print(response.json())
# Output:
# {
#   "prediction": "glioma",
#   "confidence": 0.95,
#   "inference_time_ms": 45.2,
#   "probabilities": {
#     "glioma": 0.95,
#     "meningioma": 0.03,
#     "no_tumor": 0.01,
#     "pituitary": 0.01
#   }
# }
```

### 3. Monitoring

```bash
# View Prometheus metrics
open http://localhost:9090

# View Grafana dashboards
open http://localhost:3000
# Dashboard: "Brain Tumor Classification - Model Performance"
```

## ☁️ Cloud Deployment (AWS)

### 1. Setup AWS Infrastructure

```bash
# Deploy CloudFormation stack
aws cloudformation create-stack \
  --stack-name brain-tumor-mlops \
  --template-body file://aws/cloudformation.yml \
  --capabilities CAPABILITY_IAM

# Wait for stack creation
aws cloudformation wait stack-create-complete \
  --stack-name brain-tumor-mlops
```

### 2. Build and Push Docker Image

```bash
# Set variables
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export AWS_REGION=us-east-1
export ECR_REPOSITORY=brain-tumor-classification

# Build and push
./scripts/build.sh
aws ecr get-login-password --region $AWS_REGION | \
  docker login --username AWS --password-stdin \
  $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

docker tag brain-tumor-classification:latest \
  $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest

docker push $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest
```

### 3. Deploy to Kubernetes (EKS)

```bash
# Update kubeconfig
aws eks update-kubeconfig --name brain-tumor-eks --region us-east-1

# Deploy to development
kubectl kustomize k8s/overlays/dev | kubectl apply -f -

# Deploy to production
kubectl kustomize k8s/overlays/prod | kubectl apply -f -

# Or use the deployment script
./scripts/deploy.sh prod
```

## 🧪 Testing

```bash
# Run all tests
./scripts/test.sh

# Run specific test files
pytest tests/test_model.py -v
pytest tests/test_api.py -v
pytest tests/test_data.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📊 Configuration

### Main Configuration (`config/config.yaml`)

```yaml
# Training
num_epochs: 20
batch_size: 32
learning_rate: 0.0001

# Data
balance_dataset: true
augment_data: true
test_size: 0.2

# Deployment
min_deployment_accuracy: 0.85
```

### Environment Variables

```bash
# Data
export DATA_PATH=/path/to/data
export MODEL_DIR=models

# AWS
export AWS_REGION=us-east-1
export S3_BUCKET=brain-tumor-data
export ECR_REPOSITORY=brain-tumor-classification

# MLflow
export MLFLOW_TRACKING_URI=http://localhost:5000
```

## 🔍 Monitoring & Observability

### Metrics Collected

- **Model Metrics**:
  - Prediction count by class
  - Prediction confidence distribution
  - Inference latency
  - Model accuracy/loss

- **API Metrics**:
  - Request rate
  - Response time (p50, p95, p99)
  - Error rate
  - Status code distribution

- **System Metrics**:
  - CPU/Memory usage
  - Container health
  - Service availability

### Grafana Dashboards

Access pre-configured dashboards at http://localhost:3000:
- Model Performance
- API Performance
- System Health

## 🛠️ Troubleshooting

### Services won't start
```bash
# Check Docker logs
docker-compose logs -f

# Restart services
docker-compose down
docker-compose up -d
```

### Airflow DAG not appearing
```bash
# Check DAG syntax
python -m py_compile airflow/dags/brain_tumor_pipeline.py

# Restart Airflow
docker-compose restart airflow-webserver airflow-scheduler
```

### Model not loading in API
```bash
# Check model path
ls -la models/

# Check API logs
docker logs <api-container-id>
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📚 References

- [ArConvNet Paper](link-to-paper)
- [Brain Tumor Dataset](https://www.kaggle.com/datasets/brisc2025)
- [MLOps Best Practices](https://ml-ops.org/)

## 👥 Authors

- Your Name - [GitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- ArConvNet architecture authors
- Brain tumor dataset providers
- Open-source community

---

For questions or support, please open an issue on GitHub.
