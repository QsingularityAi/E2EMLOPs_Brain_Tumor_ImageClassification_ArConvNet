#!/bin/bash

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
