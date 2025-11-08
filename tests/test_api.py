"""Tests for FastAPI application."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import torch
from PIL import Image
import io
import numpy as np


@pytest.fixture
def client():
    """Create test client."""
    # Mock the model loading to avoid needing actual model file
    with patch('src.api.app.model') as mock_model:
        mock_model.eval.return_value = None
        from src.api.app import app
        return TestClient(app)


class TestAPIEndpoints:
    """Test API endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        
        assert response.status_code == 200
        assert "message" in response.json()
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        
        assert response.status_code in [200, 500]
        assert "status" in response.json()
        assert "model_loaded" in response.json()
    
    def test_metrics_endpoint(self, client):
        """Test metrics endpoint."""
        response = client.get("/metrics")
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/plain; charset=utf-8"
    
    @patch('src.api.app.model')
    def test_predict_endpoint_no_model(self, mock_model, client):
        """Test predict endpoint when model is not loaded."""
        mock_model = None
        
        # Create dummy image
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG')
        img_bytes.seek(0)
        
        response = client.post(
            "/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")}
        )
        
        # Should fail without model
        assert response.status_code == 500

    @patch('src.api.app.model')
    def test_predict_batch_endpoint(self, mock_model, client):
        """Test predict/batch endpoint."""
        # Mock model output
        mock_model.return_value = torch.randn(1, 4)

        # Create dummy images
        img1 = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        img2 = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

        img_bytes1 = io.BytesIO()
        img1.save(img_bytes1, format='JPEG')
        img_bytes1.seek(0)

        img_bytes2 = io.BytesIO()
        img2.save(img_bytes2, format='JPEG')
        img_bytes2.seek(0)

        files = [
            ("files", ("test1.jpg", img_bytes1, "image/jpeg")),
            ("files", ("test2.jpg", img_bytes2, "image/jpeg"))
        ]

        # Patch metrics_tracker to inspect calls
        with patch('src.api.app.metrics_tracker.record_prediction') as mock_record_prediction:
            response = client.post("/predict/batch", files=files)

            assert response.status_code == 200
            results = response.json()["results"]
            assert len(results) == 2

            # Verify that latency is not 0
            for call in mock_record_prediction.call_args_list:
                assert "latency" in call.kwargs
                assert call.kwargs["latency"] > 0, "Latency should be greater than 0"


class TestAPIValidation:
    """Test API input validation."""
    
    def test_predict_without_file(self, client):
        """Test predict endpoint without file."""
        response = client.post("/predict")
        
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_predict_with_invalid_file(self, client):
        """Test predict endpoint with invalid file."""
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        
        assert response.status_code == 500
