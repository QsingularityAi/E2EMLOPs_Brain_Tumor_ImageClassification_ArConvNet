# 🔧 Troubleshooting Guide

## Common Issues and Solutions

### 1. Docker Compose Issues

#### Services won't start
```bash
# Check if ports are already in use
lsof -i :8080  # Airflow
lsof -i :5000  # MLflow
lsof -i :3000  # Grafana
lsof -i :5432  # Postgres

# Stop conflicting services
docker-compose down
docker system prune -f

# Restart with fresh containers
docker-compose up -d --force-recreate
```

#### Database connection errors
```bash
# Wait for Postgres to be ready
docker-compose logs postgres

# Manually initialize Airflow DB
docker-compose run airflow-webserver airflow db init
docker-compose run airflow-webserver airflow users create \
    --username admin --password admin \
    --firstname Admin --lastname User \
    --role Admin --email admin@example.com
```

### 2. Airflow DAG Issues

#### DAG not appearing in UI
```bash
# Check DAG syntax
python -m py_compile airflow/dags/brain_tumor_pipeline.py

# Check Airflow logs
docker-compose logs airflow-scheduler

# Verify DAG folder mapping
docker-compose exec airflow-webserver ls -la /opt/airflow/dags/

# Restart scheduler
docker-compose restart airflow-scheduler
```

#### Import errors in DAG
```bash
# Ensure src/ is in Python path
docker-compose exec airflow-webserver python -c "import sys; print(sys.path)"

# Install missing packages in Airflow container
docker-compose exec airflow-webserver pip install torch torchvision
```

### 3. API Issues

#### Model not loading
```bash
# Check model path
ls -la models/

# Create dummy model for testing
python -c "
import torch
from src.model.arconvnet import ArConvNet
model = ArConvNet(num_classes=4)
torch.save(model.state_dict(), 'models/brain_tumor_model.pth')
"

# Check API logs
docker logs $(docker ps -q --filter name=brain-tumor)
```

#### Slow inference
```bash
# Check GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Monitor resource usage
docker stats

# Reduce batch size in config
# Edit config/config.yaml: batch_size: 16
```

### 4. Kubernetes Deployment Issues

#### Pods not starting
```bash
# Check pod status
kubectl get pods -n production

# Describe pod for errors
kubectl describe pod <pod-name> -n production

# Check logs
kubectl logs <pod-name> -n production

# Common fixes:
# - Verify ECR image exists
# - Check resource limits
# - Verify secrets/configmaps
# - Check node capacity
```

#### Image pull errors
```bash
# Verify ECR login
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  $(aws sts get-caller-identity --query Account --output text).dkr.ecr.us-east-1.amazonaws.com

# Check if image exists
aws ecr describe-images --repository-name brain-tumor-classification

# Push image if missing
./scripts/build.sh
docker push <ecr-uri>:latest
```

### 5. MLflow Issues

#### Tracking server not accessible
```bash
# Check MLflow logs
docker-compose logs mlflow

# Verify PostgreSQL connection
docker-compose exec mlflow env | grep BACKEND_URI

# Restart MLflow
docker-compose restart mlflow
```

#### Experiments not logging
```bash
# Verify tracking URI
python -c "import mlflow; print(mlflow.get_tracking_uri())"

# Set tracking URI explicitly
export MLFLOW_TRACKING_URI=http://localhost:5000

# Test connection
python -c "
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('test')
with mlflow.start_run():
    mlflow.log_param('test', 1)
print('MLflow working!')
"
```

### 6. Prometheus/Grafana Issues

#### Metrics not showing
```bash
# Check Prometheus targets
open http://localhost:9090/targets

# Verify metrics endpoint
curl http://localhost:8000/metrics

# Check Prometheus config
cat monitoring/prometheus.yml

# Restart Prometheus
docker-compose restart prometheus
```

#### Grafana dashboard not loading
```bash
# Check datasource
# Go to http://localhost:3000 → Configuration → Data Sources

# Import dashboard manually
# http://localhost:3000 → + → Import → Upload monitoring/dashboards/model-performance.json

# Check Grafana logs
docker-compose logs grafana
```

### 7. AWS Deployment Issues

#### CloudFormation stack fails
```bash
# Check stack events
aws cloudformation describe-stack-events \
  --stack-name brain-tumor-mlops

# Common issues:
# - Insufficient IAM permissions
# - Service limits exceeded
# - Invalid parameters

# Delete failed stack
aws cloudformation delete-stack --stack-name brain-tumor-mlops
```

#### EKS connection issues
```bash
# Update kubeconfig
aws eks update-kubeconfig --name brain-tumor-eks --region us-east-1

# Verify connection
kubectl cluster-info

# Check AWS credentials
aws sts get-caller-identity

# Verify IAM permissions
aws iam get-user
```

### 8. Training Issues

#### Out of memory
```bash
# Reduce batch size
# Edit config/config.yaml:
# batch_size: 16  # or smaller

# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache()"

# Monitor GPU usage
nvidia-smi -l 1
```

#### Training too slow
```bash
# Use GPU if available
# Check: python -c "import torch; print(torch.cuda.is_available())"

# Increase num_workers
# Edit config/config.yaml:
# num_workers: 4

# Use mixed precision training
# Edit config/model_config.yaml:
# mixed_precision: true
```

### 9. Testing Issues

#### Tests failing
```bash
# Install test dependencies
pip install pytest pytest-cov black flake8

# Run specific test file
pytest tests/test_model.py -v

# Skip slow tests
pytest -m "not slow"

# Update test fixtures if needed
```

#### Import errors in tests
```bash
# Install package in development mode
pip install -e .

# Add src to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"

# Run tests from project root
cd /path/to/project
pytest tests/
```

### 10. Configuration Issues

#### Environment variables not loading
```bash
# Check current environment
env | grep -E 'AWS|MLFLOW|DATA'

# Load from .env file
set -a
source .env
set +a

# Export manually
export DATA_PATH=/path/to/data
export MLFLOW_TRACKING_URI=http://localhost:5000
```

#### Config file not found
```bash
# Verify config path
ls -la config/

# Use absolute path
export CONFIG_PATH=$(pwd)/config/config.yaml

# Check from Python
python -c "
from src.utils.config import load_config
config = load_config('config/config.yaml')
print(config.to_dict())
"
```

## Debugging Commands

### Check Service Health
```bash
# Docker services
docker-compose ps
docker-compose logs -f

# Kubernetes services
kubectl get all -n production
kubectl top pods -n production

# API health
curl http://localhost:8000/health
```

### View Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f airflow-scheduler

# Kubernetes
kubectl logs -f <pod-name> -n production

# Application logs
tail -f logs/*.log
```

### Monitor Resources
```bash
# Docker stats
docker stats

# System resources
htop

# GPU usage (if available)
nvidia-smi

# Kubernetes resources
kubectl top nodes
kubectl top pods -n production
```

## Performance Optimization

### Speed up training
1. Use GPU: Ensure CUDA is available
2. Increase batch size (if memory allows)
3. Reduce image size
4. Use mixed precision training
5. Optimize data loading (num_workers)

### Speed up inference
1. Use model.eval() mode
2. Disable gradient calculation
3. Batch predictions
4. Use ONNX export for production
5. Consider model quantization

### Reduce memory usage
1. Decrease batch size
2. Use gradient accumulation
3. Clear cache regularly
4. Use mixed precision
5. Optimize model architecture

## Getting Help

1. **Check logs first**: Most issues are visible in logs
2. **Verify configuration**: Double-check all config files
3. **Test components individually**: Isolate the problem
4. **Check documentation**: Refer to service-specific docs
5. **Search for errors**: Google error messages
6. **Ask for help**: Open an issue with:
   - Error message
   - Steps to reproduce
   - System information
   - Relevant logs

## Useful Resources

- **Docker**: https://docs.docker.com/
- **Kubernetes**: https://kubernetes.io/docs/
- **Airflow**: https://airflow.apache.org/docs/
- **MLflow**: https://mlflow.org/docs/
- **FastAPI**: https://fastapi.tiangolo.com/
- **PyTorch**: https://pytorch.org/docs/
- **Prometheus**: https://prometheus.io/docs/
- **Grafana**: https://grafana.com/docs/

## Emergency Fixes

### Reset everything
```bash
# Stop all services
docker-compose down -v

# Remove all containers and images
docker system prune -a -f

# Remove all data
rm -rf data/ models/ logs/ outputs/

# Start fresh
python setup.py
```

### Quick test
```bash
# Test model
python -c "
from src.model.arconvnet import ArConvNet
import torch
model = ArConvNet(num_classes=4)
x = torch.randn(1, 3, 224, 224)
y = model(x)
print(f'Output shape: {y.shape}')
"

# Test API
curl -X POST http://localhost:8000/health
```

---

If all else fails, start from scratch with `python setup.py` 🚀
