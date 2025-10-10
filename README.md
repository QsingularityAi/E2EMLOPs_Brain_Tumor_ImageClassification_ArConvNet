# Brain Tumor Classification MLOps Pipeline

A complete end-to-end MLOps pipeline for brain tumor classification using ArConvNet, featuring automated deployment, monitoring, and orchestration with modern DevOps tools.

## � Architecture Overview

### Airflow Pipeline
![Airflow Pipeline](image/airflow.png)

### Docker Architecture
![Docker Architecture](image/docker.png)

### MLflow Tracking
![MLflow Tracking](image/mlflow.png)

## �🚀 Features

- **ArConvNet Model**: Custom CNN architecture for brain tumor classification
- **End-to-End Pipeline**: Complete ML workflow from data validation to deployment
- **Containerization**: Docker-based deployment with multi-stage builds
- **Orchestration**: Apache Airflow for workflow management
- **Cloud Integration**: AWS services (ECR, S3, EKS, CloudFormation)
- **Kubernetes**: Production-ready K8s manifests with Kustomize
- **CI/CD**: GitHub Actions for automated testing and deployment
- **Monitoring**: Prometheus and Grafana for observability
- **Experiment Tracking**: MLflow for model versioning and tracking

## 📁 Project Structure

```
├── airflow/                    # Airflow DAGs and configuration
│   ├── dags/
│   │   └── brain_tumor_pipeline.py
│   ├── plugins/
│   └── config/
├── aws/                        # AWS infrastructure as code
│   └── cloudformation.yml
├── docker/                     # Docker configuration
│   └── Dockerfile
├── k8s/                        # Kubernetes manifests
│   ├── base/
│   │   └── deployment.yaml
│   └── overlays/
│       ├── dev/
│       └── prod/
├── src/                        # Source code
│   ├── api/                    # FastAPI application
│   │   └── app.py
│   ├── model/                  # ArConvNet model
│   │   └── arconvnet.py
│   ├── data/                   # Data processing utilities
│   ├── pipeline/               # ML pipeline components
│   └── utils/                  # Utility functions
├── .github/                    # GitHub Actions workflows
│   └── workflows/
│       └── mlops-pipeline.yml
├── monitoring/                 # Monitoring configuration
│   └── prometheus.yml
├── tests/                      # Test files
├── config/                     # Configuration files
├── logs/                       # Application logs
├── scripts/                    # Utility scripts
├── requirements.txt            # Python dependencies
├── docker-compose.yml          # Local development environment
├── setup.sh                    # Quick setup script
└── mlops-pipeline-setup.py     # Pipeline setup automation
```

## 🛠️ Quick Start

### 1. Prerequisites

- Python 3.9+
- Docker & Docker Compose
- AWS CLI (configured)
- kubectl (for Kubernetes operations)
- Git

### 2. Local Development Setup

```bash
# Clone the repository
git clone <repository-url>
cd brain-tumor-classification-mlops

# Run the setup script
./setup.sh

# Or manually run the setup
python3 mlops-pipeline-setup.py
```

### 3. Start Local Environment

```bash
# Start all services
docker-compose up -d

# Check service status
docker-compose ps
```

### 4. Access Points

- **Airflow**: http://localhost:8080 (admin/admin)
- **MLflow**: http://localhost:5000
- **Grafana**: http://localhost:3000 (admin/admin)
- **API**: http://localhost:8000

## 🚢 Deployment

### AWS Infrastructure

1. **Deploy CloudFormation Stack**:
```bash
aws cloudformation create-stack \
  --stack-name brain-tumor-classification-infra \
  --template-body file://aws/cloudformation.yml \
  --capabilities CAPABILITY_IAM
```

2. **Build and Push Docker Image**:
```bash
# Build image
docker build -t brain-tumor-classification:latest -f docker/Dockerfile .

# Tag for ECR
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account-id>.dkr.ecr.<region>.amazonaws.com

docker tag brain-tumor-classification:latest <account-id>.dkr.ecr.<region>.amazonaws.com/brain-tumor-classification:latest

# Push to ECR
docker push <account-id>.dkr.ecr.<region>.amazonaws.com/brain-tumor-classification:latest
```

3. **Deploy to Kubernetes**:
```bash
# Update kubeconfig
aws eks update-kubeconfig --region <region> --name brain-tumor-classification-cluster

# Deploy application
kubectl apply -k k8s/overlays/prod/

# Check deployment status
kubectl get pods,services,ingress
```

## 🔄 CI/CD Pipeline

The GitHub Actions workflow automatically:

1. **Runs tests** on every push/PR
2. **Builds and pushes** Docker image to ECR on main branch
3. **Deploys** to EKS cluster on successful build
4. **Sends notifications** on failures

### Manual Trigger

```bash
# Trigger deployment manually
curl -X POST \
  -H "Authorization: token <github-token>" \
  -H "Accept: application/vnd.github.v3+json" \
  https://api.github.com/repos/<owner>/<repo>/actions/workflows/mlops-pipeline.yml/dispatches \
  -d '{"ref":"main"}'
```

## 📊 Monitoring

### Prometheus Metrics

The application exposes metrics at `/metrics` endpoint:

- `prediction_total`: Total number of predictions
- `prediction_duration_seconds`: Prediction latency
- `model_accuracy`: Model accuracy (if available)

### Grafana Dashboards

Access Grafana at http://localhost:3000 and import dashboards for:

- Application metrics
- System performance
- Custom business KPIs

### Logging

Application logs are available in:

- **Local**: `./logs/` directory
- **Kubernetes**: `kubectl logs -f deployment/brain-tumor-classification`

## 🔧 Configuration

### Environment Variables

```bash
# API Configuration
MODEL_PATH=models/brain_tumor_model.pth
AWS_REGION=us-east-1
S3_BUCKET=brain-tumor-classification-data

# Airflow Configuration
AIRFLOW__CORE__EXECUTOR=LocalExecutor
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:airflow@postgres/airflow

# MLflow Configuration
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_S3_ENDPOINT_URL=https://s3.amazonaws.com
```

### Model Configuration

The ArConvNet model supports:

- **Input Size**: 224x224 RGB images
- **Classes**: glioma, meningioma, no_tumor, pituitary
- **Architecture**: Custom CNN with ArConv blocks
- **Framework**: PyTorch

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_api.py -v
python -m pytest tests/test_model.py -v

# Run with coverage
python -m pytest --cov=src tests/
```

## 📈 Scaling

### Horizontal Pod Autoscaling

```bash
kubectl autoscale deployment brain-tumor-classification \
  --cpu-percent=70 \
  --min=3 \
  --max=10
```

### Load Testing

```bash
# Install locust
pip install locust

# Run load test
locust -f tests/load_test.py --host http://localhost:8000
```

## 🔒 Security

- **Container Security**: Non-root user, minimal base image
- **Network Policies**: Restrict pod-to-pod communication
- **Secrets Management**: AWS Secrets Manager integration
- **RBAC**: Kubernetes Role-Based Access Control

## 🚨 Troubleshooting

### Common Issues

1. **Airflow Connection Issues**:
   ```bash
   # Reset Airflow database
   docker-compose down
   rm -rf airflow/logs airflow/config
   docker-compose up -d
   ```

2. **Model Loading Errors**:
   ```bash
   # Check model file exists
   ls -la models/
   # Verify model format
   python -c "import torch; torch.load('models/brain_tumor_model.pth', map_location='cpu')"
   ```

3. **Kubernetes Issues**:
   ```bash
   # Check pod status
   kubectl describe pod <pod-name>
   # View logs
   kubectl logs <pod-name>
   # Debug with shell
   kubectl exec -it <pod-name> -- /bin/bash
   ```

## 📚 API Documentation

### Prediction Endpoint

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_image.jpg"
```

**Response**:
```json
{
  "prediction": "glioma",
  "confidence": 0.95,
  "probabilities": {
    "glioma": 0.95,
    "meningioma": 0.03,
    "no_tumor": 0.01,
    "pituitary": 0.01
  }
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- ArConvNet architecture for brain tumor classification
- Apache Airflow for workflow orchestration
- FastAPI for the REST API framework
- Kubernetes for container orchestration

## 📞 Support

For support and questions:

- Create an issue in the repository
- Contact the MLOps team
- Check the troubleshooting guide above

---

**Happy MLOps! 🚀**
