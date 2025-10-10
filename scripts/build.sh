#!/bin/bash
#
# Build script for Brain Tumor Classification Docker image
#

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}=== Building Brain Tumor Classification Docker Image ===${NC}"

# Configuration
IMAGE_NAME=${1:-brain-tumor-classification}
IMAGE_TAG=${2:-latest}

echo -e "${YELLOW}Building image: $IMAGE_NAME:$IMAGE_TAG${NC}"

# Build image
docker build \
    -f docker/Dockerfile \
    -t $IMAGE_NAME:$IMAGE_TAG \
    --build-arg BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ') \
    --build-arg VCS_REF=$(git rev-parse --short HEAD) \
    .

echo -e "${GREEN}✓ Docker image built successfully${NC}"

# Show image details
echo ""
echo -e "${YELLOW}Image Details:${NC}"
docker images | grep $IMAGE_NAME | head -n 1

# Run basic tests
echo ""
echo -e "${YELLOW}Running container health check...${NC}"
docker run --rm $IMAGE_NAME:$IMAGE_TAG python -c "import torch; import torchvision; print('✓ PyTorch installed'); print(f'CUDA available: {torch.cuda.is_available()}')"

echo ""
echo -e "${GREEN}=== Build Complete ===${NC}"
