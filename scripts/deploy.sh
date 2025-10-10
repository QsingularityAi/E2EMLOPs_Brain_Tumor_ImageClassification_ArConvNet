#!/bin/bash
#
# Deployment script for Brain Tumor Classification MLOps Pipeline
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
ENVIRONMENT=${1:-dev}
AWS_REGION=${AWS_REGION:-us-east-1}
ECR_REPOSITORY=${ECR_REPOSITORY:-brain-tumor-classification}
EKS_CLUSTER=${EKS_CLUSTER:-brain-tumor-eks}

echo -e "${GREEN}=== Brain Tumor Classification Deployment ===${NC}"
echo -e "${YELLOW}Environment: $ENVIRONMENT${NC}"
echo ""

# Validate environment
if [[ ! "$ENVIRONMENT" =~ ^(dev|prod)$ ]]; then
    echo -e "${RED}Error: Environment must be 'dev' or 'prod'${NC}"
    exit 1
fi

# Check prerequisites
echo -e "${YELLOW}Checking prerequisites...${NC}"

if ! command -v aws &> /dev/null; then
    echo -e "${RED}Error: AWS CLI is not installed${NC}"
    exit 1
fi

if ! command -v kubectl &> /dev/null; then
    echo -e "${RED}Error: kubectl is not installed${NC}"
    exit 1
fi

if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Prerequisites checked${NC}"

# Login to ECR
echo -e "${YELLOW}Logging in to Amazon ECR...${NC}"
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com
echo -e "${GREEN}✓ Logged in to ECR${NC}"

# Build Docker image
echo -e "${YELLOW}Building Docker image...${NC}"
IMAGE_TAG=$(date +%Y%m%d-%H%M%S)
ECR_URI=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY

docker build -f docker/Dockerfile -t $ECR_URI:$IMAGE_TAG -t $ECR_URI:latest .
echo -e "${GREEN}✓ Docker image built${NC}"

# Push to ECR
echo -e "${YELLOW}Pushing image to ECR...${NC}"
docker push $ECR_URI:$IMAGE_TAG
docker push $ECR_URI:latest
echo -e "${GREEN}✓ Image pushed to ECR${NC}"

# Update kubeconfig
echo -e "${YELLOW}Updating kubeconfig...${NC}"
aws eks update-kubeconfig --name $EKS_CLUSTER --region $AWS_REGION
echo -e "${GREEN}✓ Kubeconfig updated${NC}"

# Deploy to Kubernetes
echo -e "${YELLOW}Deploying to Kubernetes ($ENVIRONMENT)...${NC}"

if [ "$ENVIRONMENT" == "dev" ]; then
    kubectl kustomize k8s/overlays/dev | kubectl apply -f -
    kubectl rollout status deployment/dev-brain-tumor-classification -n dev
else
    kubectl kustomize k8s/overlays/prod | kubectl apply -f -
    kubectl rollout status deployment/prod-brain-tumor-classification -n production
fi

echo -e "${GREEN}✓ Deployment successful${NC}"

# Verify deployment
echo -e "${YELLOW}Verifying deployment...${NC}"

if [ "$ENVIRONMENT" == "dev" ]; then
    kubectl get pods -n dev
    kubectl get services -n dev
else
    kubectl get pods -n production
    kubectl get services -n production
fi

echo ""
echo -e "${GREEN}=== Deployment Complete ===${NC}"
echo -e "${GREEN}Image: $ECR_URI:$IMAGE_TAG${NC}"
echo -e "${GREEN}Environment: $ENVIRONMENT${NC}"
