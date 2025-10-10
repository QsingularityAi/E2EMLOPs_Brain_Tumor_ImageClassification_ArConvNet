#!/usr/bin/env python3
"""
MLOps Pipeline Setup Script for Brain Tumor Classification
This script sets up the complete MLOps infrastructure including:
- Project structure
- Docker configuration
- Airflow DAGs
- AWS configuration
- Kubernetes manifests
- CI/CD pipeline
"""

import os
import subprocess
import sys
from pathlib import Path

class MLOpsPipelineSetup:
    def __init__(self, project_root="."):
        self.project_root = Path(project_root)
        self.project_name = "brain-tumor-classification-mlops"

    def create_project_structure(self):
        """Create the complete project directory structure"""
        directories = [
            "airflow/dags",
            "airflow/plugins",
            "airflow/config",
            "docker",
            "aws",
            "k8s/base",
            "k8s/overlays/dev",
            "k8s/overlays/prod",
            "src/model",
            "src/data",
            "src/pipeline",
            "src/api",
            "src/utils",
            "tests",
            "scripts",
            "config",
            "monitoring",
            "logs"
        ]

        for dir_path in directories:
            full_path = self.project_root / dir_path
            full_path.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {full_path}")

    def create_dockerfile(self):
        """Create Dockerfile for the ML application"""
        dockerfile_content = '''FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    libgomp1 \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY config/ ./config/

# Create non-root user
RUN useradd -m -u 1000 mluser && chown -R mluser:mluser /app
USER mluser

# Expose port for API
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
'''
        with open(self.project_root / "docker" / "Dockerfile", 'w') as f:
            f.write(dockerfile_content)

    def create_requirements(self):
        """Create requirements.txt file"""
        requirements_content = '''torch>=1.12.0
torchvision>=0.13.0
torchaudio>=0.12.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
Pillow>=8.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
fastapi>=0.68.0
uvicorn[standard]>=0.15.0
python-multipart>=0.0.5
python-dotenv>=0.19.0
boto3>=1.24.0
apache-airflow>=2.3.0
apache-airflow-providers-docker>=3.0.0
apache-airflow-providers-amazon>=3.0.0
apache-airflow-providers-kubernetes>=3.0.0
mlflow>=1.26.0
prometheus-client>=0.14.0
'''
        with open(self.project_root / "requirements.txt", 'w') as f:
            f.write(requirements_content)

    def create_docker_compose(self):
        """Create docker-compose.yml for local development"""
        compose_content = '''version: '3.8'

services:
  airflow-webserver:
    image: apache/airflow:2.7.0
    environment:
      - AIRFLOW__CORE__EXECUTOR=LocalExecutor
      - AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:airflow@postgres/airflow
      - AIRFLOW__CORE__LOAD_EXAMPLES=False
      - AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/dags
    volumes:
      - ./airflow/dags:/opt/airflow/dags
      - ./airflow/config:/opt/airflow/config
    ports:
      - "8080:8080"
    depends_on:
      - postgres
    command: webserver

  airflow-scheduler:
    image: apache/airflow:2.7.0
    environment:
      - AIRFLOW__CORE__EXECUTOR=LocalExecutor
      - AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:airflow@postgres/airflow
      - AIRFLOW__CORE__LOAD_EXAMPLES=False
    volumes:
      - ./airflow/dags:/opt/airflow/dags
    depends_on:
      - postgres
    command: scheduler

  postgres:
    image: postgres:13
    environment:
      - POSTGRES_USER=airflow
      - POSTGRES_PASSWORD=airflow
      - POSTGRES_DB=airflow
    ports:
      - "5432:5432"

  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.7.0
    environment:
      - BACKEND_URI=postgresql://mlflow:mlflow@postgres/mlflow
      - ARTIFACT_ROOT=/mlruns
    volumes:
      - mlflow_data:/mlruns
    ports:
      - "5000:5000"
    depends_on:
      - postgres

  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
    ports:
      - "9090:9090"

  grafana:
    image: grafana/grafana:latest
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana
    ports:
      - "3000:3000"

volumes:
  mlflow_data:
  grafana_data:
'''
        with open(self.project_root / "docker-compose.yml", 'w') as f:
            f.write(compose_content)

    def create_airflow_dag(self):
        """Create main Airflow DAG for ML pipeline"""
        dag_content = '''from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.providers.amazon.aws.operators.ecs import EcsOperator
from airflow.providers.kubernetes.operators.kubernetes_pod import KubernetesPodOperator

default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'brain_tumor_classification_pipeline',
    default_args=default_args,
    description='End-to-end ML pipeline for brain tumor classification',
    schedule_interval='@daily',
    catchup=False,
    tags=['ml', 'classification', 'brain-tumor'],
)

def data_validation():
    """Validate input data quality"""
    import pandas as pd
    import numpy as np
    from pathlib import Path

    # Data validation logic here
    print("Data validation completed")

def preprocess_data():
    """Preprocess and augment data"""
    print("Data preprocessing completed")

def train_model():
    """Train the ArConvNet model"""
    print("Model training completed")

def evaluate_model():
    """Evaluate model performance"""
    print("Model evaluation completed")

def deploy_model():
    """Deploy model to production"""
    print("Model deployment completed")

# Task definitions
validate_data = PythonOperator(
    task_id='validate_data',
    python_callable=data_validation,
    dag=dag,
)

preprocess = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag,
)

train = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
)

evaluate = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
)

deploy = PythonOperator(
    task_id='deploy_model',
    python_callable=deploy_model,
    dag=dag,
)

# Set task dependencies
validate_data >> preprocess >> train >> evaluate >> deploy
'''
        with open(self.project_root / "airflow" / "dags" / "brain_tumor_pipeline.py", 'w') as f:
            f.write(dag_content)

    def create_aws_config(self):
        """Create AWS configuration files"""
        # CloudFormation template for infrastructure
        cf_template = '''AWSTemplateFormatVersion: '2010-09-09'
Description: 'Brain Tumor Classification MLOps Infrastructure'

Resources:
  ECRRepository:
    Type: AWS::ECR::Repository
    Properties:
      RepositoryName: brain-tumor-classification
      ImageTagMutability: MUTABLE

  S3Bucket:
    Type: AWS::S3::Bucket
    Properties:
      BucketName: brain-tumor-classification-data
      VersioningConfiguration:
        Status: Enabled

  ECSCluster:
    Type: AWS::ECS::Cluster
    Properties:
      ClusterName: brain-tumor-classification-cluster

  RDSInstance:
    Type: AWS::RDS::DBInstance
    Properties:
      DBInstanceIdentifier: brain-tumor-classification-db
      DBInstanceClass: db.t3.micro
      Engine: postgres
      EngineVersion: '13.7'
      MasterUsername: mlopsuser
      MasterUserPassword: '{{resolve:secretsmanager:/mlops/database/password}}'
      AllocatedStorage: '20'
      VPCSecurityGroups:
        - !Ref DatabaseSecurityGroup

  DatabaseSecurityGroup:
    Type: AWS::EC2::SecurityGroup
    Properties:
      GroupDescription: Security group for database access
      SecurityGroupIngress:
        - IpProtocol: tcp
          FromPort: 5432
          ToPort: 5432
          SourceSecurityGroupId: !Ref ApplicationSecurityGroup

  ApplicationSecurityGroup:
    Type: AWS::EC2::SecurityGroup
    Properties:
      GroupDescription: Security group for application
      SecurityGroupIngress:
        - IpProtocol: tcp
          FromPort: 8000
          ToPort: 8000
          CidrIp: 0.0.0.0/0

Outputs:
  ECRRepositoryURI:
    Description: ECR Repository URI
    Value: !Sub '${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/brain-tumor-classification'
    Export:
      Name: ECRRepositoryURI

  S3BucketName:
    Description: S3 Bucket Name
    Value: !Ref S3Bucket
    Export:
      Name: S3BucketName
'''
        with open(self.project_root / "aws" / "cloudformation.yml", 'w') as f:
            f.write(cf_template)

    def create_k8s_manifests(self):
        """Create Kubernetes manifests"""
        # Base deployment
        base_deployment = '''apiVersion: apps/v1
kind: Deployment
metadata:
  name: brain-tumor-classification
  labels:
    app: brain-tumor-classification
spec:
  replicas: 3
  selector:
    matchLabels:
      app: brain-tumor-classification
  template:
    metadata:
      labels:
        app: brain-tumor-classification
    spec:
      containers:
      - name: brain-tumor-classification
        image: ${ECR_REPOSITORY_URI}:latest
        ports:
        - containerPort: 8000
        env:
        - name: AWS_REGION
          value: ${AWS_REGION}
        - name: S3_BUCKET
          value: ${S3_BUCKET}
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: brain-tumor-classification-service
spec:
  selector:
    app: brain-tumor-classification
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
'''
        os.makedirs(self.project_root / "k8s" / "base", exist_ok=True)
        with open(self.project_root / "k8s" / "base" / "deployment.yaml", 'w') as f:
            f.write(base_deployment)

    def create_ci_cd_pipeline(self):
        """Create GitHub Actions workflow for CI/CD"""
        workflow_content = '''name: MLOps Pipeline

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'

    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt

    - name: Run tests
      run: |
        python -m pytest tests/ -v

    - name: Lint code
      run: |
        python -m flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics

  build-and-push:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'

    steps:
    - uses: actions/checkout@v3

    - name: Configure AWS credentials
      uses: aws-actions/configure-aws-credentials@v2
      with:
        aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
        aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
        aws-region: ${{ secrets.AWS_REGION }}

    - name: Login to Amazon ECR
      id: login-ecr
      uses: aws-actions/amazon-ecr-login@v1

    - name: Build, tag, and push image to Amazon ECR
      env:
        ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
        ECR_REPOSITORY: brain-tumor-classification
        IMAGE_TAG: ${{ github.sha }}
      run: |
        docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG .
        docker push $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG

  deploy:
    needs: build-and-push
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'

    steps:
    - name: Configure AWS credentials
      uses: aws-actions/configure-aws-credentials@v2
      with:
        aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
        aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
        aws-region: ${{ secrets.AWS_REGION }}

    - name: Deploy to EKS
      run: |
        aws eks update-kubeconfig --region ${{ secrets.AWS_REGION }} --name brain-tumor-classification-cluster
        kubectl apply -k k8s/overlays/prod/
        kubectl rollout restart deployment/brain-tumor-classification
'''
        github_dir = self.project_root / ".github"
        github_dir.mkdir(exist_ok=True)
        workflows_dir = github_dir / "workflows"
        workflows_dir.mkdir(exist_ok=True)

        with open(workflows_dir / "mlops-pipeline.yml", 'w') as f:
            f.write(workflow_content)

    def create_monitoring_config(self):
        """Create monitoring configuration"""
        prometheus_config = '''global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  # - "first_rules.yml"
  # - "second_rules.yml"

scrape_configs:
  - job_name: 'brain-tumor-classification'
    static_configs:
      - targets: ['brain-tumor-classification-service:8000']
    metrics_path: '/metrics'
    scrape_interval: 30s

  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']
'''
        with open(self.project_root / "monitoring" / "prometheus.yml", 'w') as f:
            f.write(prometheus_config)

    def create_fastapi_app(self):
        """Create FastAPI application for model serving"""
        app_content = '''from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import io
import numpy as np
from src.model.arconvnet import ArConvNet
import os

app = FastAPI(title="Brain Tumor Classification API", version="1.0.0")

# Load model
MODEL_PATH = os.getenv("MODEL_PATH", "models/brain_tumor_model.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    model = ArConvNet(num_classes=4)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    model = None

# Class labels
LABEL_MAP = {0: 'glioma', 1: 'meningioma', 2: 'no_tumor', 3: 'pituitary'}

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@app.get("/")
async def root():
    return {"message": "Brain Tumor Classification API", "status": "healthy"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')

        # Preprocess
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()

        return {
            "prediction": LABEL_MAP[predicted_class],
            "confidence": confidence,
            "probabilities": {
                label: prob.item() for label, prob in zip(LABEL_MAP.values(), probabilities[0])
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        os.makedirs(self.project_root / "src" / "api", exist_ok=True)
        with open(self.project_root / "src" / "api" / "app.py", 'w') as f:
            f.write(app_content)

    def create_model_file(self):
        """Create the ArConvNet model file"""
        model_content = '''import torch
import torch.nn as nn
import torch.nn.functional as F

class ArConv(nn.Module):
    def __init__(self, channels, kernel_size=3, stride=1, padding=1):
        super(ArConv, self).__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=(1, kernel_size),
                                stride=(1, stride), padding=(0, padding),
                                groups=channels, bias=False)

    def forward(self, x):
        y = self.dw_conv(x)
        y = y.permute(0, 1, 3, 2)
        y = self.dw_conv(y)
        y = y.permute(0, 1, 3, 2)
        return y

class ArConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, stride=1):
        super(ArConvBlock, self).__init__()
        exp_channels = in_channels * expansion
        self.expand = nn.Conv2d(in_channels, exp_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(exp_channels)

        if stride == 2:
            self.dw = nn.Conv2d(exp_channels, exp_channels, kernel_size=3,
                              stride=2, padding=1, groups=exp_channels, bias=False)
        else:
            self.dw = ArConv(exp_channels, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(exp_channels)
        self.project = nn.Conv2d(exp_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.stride = stride
        self.equal_dim = (in_channels == out_channels and stride == 1)

    def forward(self, x):
        identity = x
        out = self.expand(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dw(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.project(out)
        out = self.bn3(out)
        if self.equal_dim:
            out = out + identity
        return out

class ArConvNet(nn.Module):
    def __init__(self, num_classes=4):
        super(ArConvNet, self).__init__()
        self.initial = nn.Conv2d(3, 24, kernel_size=4, stride=4, padding=0)
        self.blocks = nn.Sequential(
            ArConvBlock(24, 24, 4, 1),
            ArConvBlock(24, 24, 4, 1),
            ArConvBlock(24, 24, 4, 1),
            ArConvBlock(24, 32, 8, 2),
            ArConvBlock(32, 32, 8, 1),
            ArConvBlock(32, 32, 8, 1),
            ArConvBlock(32, 48, 12, 2),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 96, 16, 2),
            ArConvBlock(96, 96, 16, 1),
            ArConvBlock(96, 96, 16, 1),
        )
        self.dense = nn.Conv2d(96, 1536, kernel_size=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.output = nn.Linear(1536, num_classes)

    def forward(self, x):
        x = self.initial(x)
        x = self.blocks(x)
        x = self.dense(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.output(x)
        return x
'''
        os.makedirs(self.project_root / "src" / "model", exist_ok=True)
        with open(self.project_root / "src" / "model" / "arconvnet.py", 'w') as f:
            f.write(model_content)

    def create_setup_script(self):
        """Create setup script"""
        setup_content = '''#!/bin/bash

# MLOps Pipeline Setup Script

echo "🚀 Setting up Brain Tumor Classification MLOps Pipeline..."

# Create directories
echo "📁 Creating project structure..."
python3 mlops-pipeline-setup.py

# Build Docker image
echo "🐳 Building Docker image..."
cd docker
docker build -t brain-tumor-classification:latest .
cd ..

# Start local development environment
echo "🔧 Starting local development environment..."
docker-compose up -d

# Wait for services to be ready
echo "⏳ Waiting for services to start..."
sleep 30

# Run tests
echo "🧪 Running tests..."
python -m pytest tests/ -v

echo "✅ MLOps Pipeline setup completed!"
echo ""
echo "🌐 Access points:"
echo "  - Airflow: http://localhost:8080"
echo "  - MLflow: http://localhost:5000"
echo "  - Grafana: http://localhost:3000"
echo "  - Application: http://localhost:8000"
echo ""
echo "🔑 Credentials:"
echo "  - Airflow: admin/admin"
echo "  - Grafana: admin/admin"
'''
        with open(self.project_root / "setup.sh", 'w') as f:
            f.write(setup_content)

        # Make script executable
        os.chmod(self.project_root / "setup.sh", 0o755)

    def run(self):
        """Run the complete setup"""
        print("🚀 Setting up MLOps Pipeline for Brain Tumor Classification")
        print("=" * 60)

        self.create_project_structure()
        self.create_dockerfile()
        self.create_requirements()
        self.create_docker_compose()
        self.create_airflow_dag()
        self.create_aws_config()
        self.create_k8s_manifests()
        self.create_ci_cd_pipeline()
        self.create_monitoring_config()
        self.create_fastapi_app()
        self.create_model_file()
        self.create_setup_script()

        print("=" * 60)
        print("✅ MLOps Pipeline setup completed!")
        print("")
        print("📋 Next steps:")
        print("1. Run './setup.sh' to start the local environment")
        print("2. Configure AWS credentials and deploy infrastructure")
        print("3. Push code to trigger CI/CD pipeline")
        print("4. Monitor the application through Grafana dashboard")

if __name__ == "__main__":
    setup = MLOpsPipelineSetup()
    setup.run()
