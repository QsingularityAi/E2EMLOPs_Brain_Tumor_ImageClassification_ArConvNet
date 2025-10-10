#!/bin/bash
#
# Test script for Brain Tumor Classification
#

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}=== Running Tests ===${NC}"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Install test dependencies
echo -e "${YELLOW}Installing test dependencies...${NC}"
pip install pytest pytest-cov pytest-xdist black flake8 mypy

# Code formatting check
echo -e "${YELLOW}Checking code formatting with black...${NC}"
black --check src/ tests/ || true

# Linting
echo -e "${YELLOW}Running flake8 linter...${NC}"
flake8 src/ tests/ --max-line-length=100 --ignore=E203,W503 || true

# Type checking
echo -e "${YELLOW}Running type checks with mypy...${NC}"
mypy src/ --ignore-missing-imports || true

# Run unit tests
echo -e "${YELLOW}Running unit tests...${NC}"
pytest tests/ \
    -v \
    --cov=src \
    --cov-report=html \
    --cov-report=term-missing \
    --cov-report=xml \
    -n auto

# Display coverage report
echo ""
echo -e "${GREEN}=== Test Coverage Report ===${NC}"
coverage report

# Check coverage threshold
COVERAGE=$(coverage report | tail -n 1 | awk '{print $NF}' | sed 's/%//')
THRESHOLD=70

if (( $(echo "$COVERAGE < $THRESHOLD" | bc -l) )); then
    echo -e "${RED}Warning: Coverage ($COVERAGE%) is below threshold ($THRESHOLD%)${NC}"
else
    echo -e "${GREEN}✓ Coverage ($COVERAGE%) meets threshold ($THRESHOLD%)${NC}"
fi

echo ""
echo -e "${GREEN}=== Tests Complete ===${NC}"
