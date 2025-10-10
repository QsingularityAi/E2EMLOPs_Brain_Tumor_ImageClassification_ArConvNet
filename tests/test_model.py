"""Tests for ArConvNet model."""

import pytest
import torch
import torch.nn as nn
from src.model.arconvnet import ArConv, ArConvBlock, ArConvNet


class TestArConv:
    """Test ArConv layer."""
    
    def test_arconv_forward(self):
        """Test forward pass of ArConv."""
        batch_size = 4
        channels = 24
        height, width = 56, 56
        
        layer = ArConv(channels=channels)
        x = torch.randn(batch_size, channels, height, width)
        
        output = layer(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
    
    def test_arconv_dimensions(self):
        """Test ArConv preserves dimensions."""
        layer = ArConv(channels=32, kernel_size=3, padding=1)
        x = torch.randn(2, 32, 28, 28)
        output = layer(x)
        
        assert output.shape == (2, 32, 28, 28)


class TestArConvBlock:
    """Test ArConvBlock."""
    
    def test_arconvblock_forward(self):
        """Test forward pass of ArConvBlock."""
        block = ArConvBlock(in_channels=24, out_channels=24, expansion=4, stride=1)
        x = torch.randn(2, 24, 56, 56)
        
        output = block(x)
        
        assert output.shape == (2, 24, 56, 56)
        assert not torch.isnan(output).any()
    
    def test_arconvblock_downsample(self):
        """Test ArConvBlock with downsampling."""
        block = ArConvBlock(in_channels=24, out_channels=32, expansion=4, stride=2)
        x = torch.randn(2, 24, 56, 56)
        
        output = block(x)
        
        assert output.shape == (2, 32, 28, 28)
    
    def test_arconvblock_residual(self):
        """Test residual connection in ArConvBlock."""
        block = ArConvBlock(in_channels=24, out_channels=24, expansion=4, stride=1)
        x = torch.randn(2, 24, 56, 56)
        
        output = block(x)
        
        # Output should be different from input due to residual connection
        assert not torch.allclose(output, x)


class TestArConvNet:
    """Test ArConvNet model."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = ArConvNet(num_classes=4)
        
        assert isinstance(model, nn.Module)
        assert model.output.out_features == 4
    
    def test_model_forward(self):
        """Test forward pass."""
        model = ArConvNet(num_classes=4)
        x = torch.randn(2, 3, 224, 224)
        
        output = model(x)
        
        assert output.shape == (2, 4)
        assert not torch.isnan(output).any()
    
    def test_model_output_range(self):
        """Test model output logits."""
        model = ArConvNet(num_classes=4)
        model.eval()
        
        x = torch.randn(4, 3, 224, 224)
        output = model(x)
        
        # Apply softmax to get probabilities
        probs = torch.nn.functional.softmax(output, dim=1)
        
        # Check probabilities sum to 1
        assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)
        
        # Check probabilities are in valid range
        assert (probs >= 0).all() and (probs <= 1).all()
    
    def test_model_parameter_count(self):
        """Test model has reasonable number of parameters."""
        model = ArConvNet(num_classes=4)
        num_params = sum(p.numel() for p in model.parameters())
        
        # ArConvNet should have reasonable number of parameters
        assert 1_000_000 < num_params < 20_000_000
    
    def test_model_different_num_classes(self):
        """Test model with different number of classes."""
        for num_classes in [2, 4, 10, 100]:
            model = ArConvNet(num_classes=num_classes)
            x = torch.randn(2, 3, 224, 224)
            output = model(x)
            
            assert output.shape == (2, num_classes)
    
    def test_model_batch_independence(self):
        """Test that samples in batch are processed independently."""
        model = ArConvNet(num_classes=4)
        model.eval()
        
        x1 = torch.randn(1, 3, 224, 224)
        x2 = torch.randn(1, 3, 224, 224)
        x_batch = torch.cat([x1, x2], dim=0)
        
        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)
            out_batch = model(x_batch)
        
        assert torch.allclose(out_batch[0], out1[0], atol=1e-5)
        assert torch.allclose(out_batch[1], out2[0], atol=1e-5)
