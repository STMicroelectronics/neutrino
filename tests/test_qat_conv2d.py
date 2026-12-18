###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.algorithms.qat.qat_conv2d module.

Tests cover:
- QATConv2D creation and initialization
- Forward pass
- Gradient flow
- Export modes
- Different quantization configurations
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat import QATConv2D


# =============================================================================
# Test QATConv2D Creation
# =============================================================================

class TestQATConv2DCreation:
    """Tests for QATConv2D creation and initialization."""
    
    @pytest.mark.unit
    def test_create_from_conv2d(self):
        """Test QATConv2D can be created from nn.Conv2d."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        
        assert qat_conv is not None
        assert qat_conv.in_channels == 3
        assert qat_conv.out_channels == 16
        assert qat_conv.kernel_size == (3, 3)
    
    @pytest.mark.unit
    def test_create_with_all_params(self):
        """Test QATConv2D with all parameters."""
        conv = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, 
                        dilation=1, groups=1, bias=True)
        qat_conv = QATConv2D(
            conv, 
            wbits=8, 
            abits=8, 
            act_symmetric=True,
            polarity='bipolar',
            channel_quant=False,
            act_bipolar=False
        )
        
        assert qat_conv.stride == (2, 2)
        assert qat_conv.padding == (1, 1)
        assert qat_conv.wbits == 8
        assert qat_conv.abits == 8
    
    @pytest.mark.unit
    def test_create_without_bias(self):
        """Test QATConv2D without bias."""
        conv = nn.Conv2d(3, 16, kernel_size=3, bias=False)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        
        assert qat_conv.bias is None
    
    @pytest.mark.unit
    def test_create_with_bias(self):
        """Test QATConv2D with bias."""
        conv = nn.Conv2d(3, 16, kernel_size=3, bias=True)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        
        assert qat_conv.bias is not None
    
    @pytest.mark.unit
    def test_weights_copied(self):
        """Test that weights are properly copied from original layer."""
        conv = nn.Conv2d(3, 16, kernel_size=3)
        original_weight = conv.weight.clone()
        
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        
        assert torch.allclose(qat_conv.weight, original_weight)
    
    @pytest.mark.unit
    def test_invalid_input_type(self):
        """Test that non-Conv2d input raises error."""
        linear = nn.Linear(64, 32)
        
        with pytest.raises(AssertionError):
            QATConv2D(linear, wbits=8, abits=8)


# =============================================================================
# Test QATConv2D Forward Pass
# =============================================================================

class TestQATConv2DForward:
    """Tests for QATConv2D forward pass."""
    
    @pytest.mark.unit
    def test_forward_output_shape(self, device):
        """Test forward pass produces correct output shape."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_forward_with_stride(self, device):
        """Test forward pass with stride."""
        conv = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 16, 16)
    
    @pytest.mark.unit
    def test_forward_batch_sizes(self, device):
        """Test forward pass with different batch sizes."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        for batch_size in [1, 4, 8, 16]:
            x = torch.randn(batch_size, 3, 32, 32).to(device)
            y = qat_conv(x)
            assert y.shape[0] == batch_size
    
    @pytest.mark.unit
    def test_forward_dtype_preserved(self, device):
        """Test that output dtype matches input dtype."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.dtype == x.dtype


# =============================================================================
# Test QATConv2D Gradient Flow
# =============================================================================

class TestQATConv2DGradients:
    """Tests for gradient flow through QATConv2D."""
    
    @pytest.mark.unit
    def test_gradient_flow(self, device):
        """Test that gradients flow through the layer."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
        y = qat_conv(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert qat_conv.weight.grad is not None
    
    @pytest.mark.unit
    def test_gradient_not_nan(self, device):
        """Test that gradients are not NaN."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
        y = qat_conv(x)
        loss = y.sum()
        loss.backward()
        
        assert not torch.isnan(x.grad).any()
        assert not torch.isnan(qat_conv.weight.grad).any()
    
    @pytest.mark.unit
    def test_gradient_not_zero(self, device):
        """Test that gradients are not all zeros."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
        y = qat_conv(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad.abs().sum() > 0
        assert qat_conv.weight.grad.abs().sum() > 0


# =============================================================================
# Test QATConv2D Bit Widths
# =============================================================================

class TestQATConv2DBitWidths:
    """Tests for different bit width configurations."""
    
    @pytest.mark.unit
    def test_4bit_weights(self, device):
        """Test with 4-bit weights."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=4, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
        assert qat_conv.wbits == 4
    
    @pytest.mark.unit
    def test_16bit_activations(self, device):
        """Test with 16-bit activations."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=16).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
        assert qat_conv.abits == 16
    
    @pytest.mark.unit
    def test_weights_nbits_property(self):
        """Test weights_nbits property."""
        conv = nn.Conv2d(3, 16, kernel_size=3)
        qat_conv = QATConv2D(conv, wbits=4, abits=8)
        
        assert qat_conv.weights_nbits == 4
    
    @pytest.mark.unit
    def test_activations_nbits_property(self):
        """Test activations_nbits property."""
        conv = nn.Conv2d(3, 16, kernel_size=3)
        qat_conv = QATConv2D(conv, wbits=8, abits=16)
        
        assert qat_conv.activations_nbits == 16


# =============================================================================
# Test QATConv2D Quantization Modes
# =============================================================================

class TestQATConv2DQuantizationModes:
    """Tests for different quantization modes."""
    
    @pytest.mark.unit
    def test_per_channel_quantization(self, device):
        """Test per-channel weight quantization."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8, channel_quant=True).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
        assert qat_conv.channel_quant == True
    
    @pytest.mark.unit
    def test_unipolar_weights(self, device):
        """Test unipolar weight quantization."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8, polarity='unipolar').to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_asymmetric_activation(self, device):
        """Test asymmetric activation quantization."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8, act_symmetric=False).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)


# =============================================================================
# Test QATConv2D Export Modes
# =============================================================================

class TestQATConv2DExport:
    """Tests for export functionality."""
    
    @pytest.mark.unit
    def test_prepare_for_export_manual(self, device):
        """Test prepare_for_export_manual method."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        # Initialize quantizers
        x = torch.randn(2, 3, 32, 32).to(device)
        _ = qat_conv(x)
        
        qat_conv.prepare_for_export_manual()
        
        assert qat_conv._prepared_for_export_manual == True
    
    @pytest.mark.unit
    def test_prepare_for_export_fakequant(self, device):
        """Test prepare_for_export_fakequant method."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        # Initialize quantizers
        x = torch.randn(2, 3, 32, 32).to(device)
        _ = qat_conv(x)
        
        qat_conv.prepare_for_export_fakequant()
        
        assert qat_conv._prepared_for_export_fakequant == True
    
    @pytest.mark.unit
    def test_forward_after_export_manual(self, device):
        """Test forward pass after prepare_for_export_manual."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        _ = qat_conv(x)  # Initialize
        
        qat_conv.prepare_for_export_manual()
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_forward_after_export_fakequant(self, device):
        """Test forward pass after prepare_for_export_fakequant."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        _ = qat_conv(x)  # Initialize
        
        qat_conv.prepare_for_export_fakequant()
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)


# =============================================================================
# Test QATConv2D Special Cases
# =============================================================================

class TestQATConv2DSpecialCases:
    """Tests for special cases and edge conditions."""
    
    @pytest.mark.unit
    def test_grouped_convolution(self, device):
        """Test with grouped convolution."""
        conv = nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=4).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_depthwise_convolution(self, device):
        """Test with depthwise convolution."""
        conv = nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=16).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_pointwise_convolution(self, device):
        """Test with 1x1 pointwise convolution."""
        conv = nn.Conv2d(16, 32, kernel_size=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 32, 32, 32)
    
    @pytest.mark.unit
    def test_dilated_convolution(self, device):
        """Test with dilated convolution."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=2, dilation=2).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_train_eval_modes(self, device):
        """Test behavior in train and eval modes."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        
        qat_conv.train()
        y_train = qat_conv(x)
        
        qat_conv.eval()
        y_eval = qat_conv(x)
        
        assert y_train.shape == y_eval.shape


# =============================================================================
# Test QATConv2D Compute Complexity
# =============================================================================

class TestQATConv2DComplexity:
    """Tests for compute_module_complexity method."""
    
    @pytest.mark.unit
    def test_compute_complexity(self, device):
        """Test compute_module_complexity method."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
        qat_conv = QATConv2D(conv, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = qat_conv(x)
        
        complexity = qat_conv.compute_module_complexity(x, y)
        
        assert 'flops' in complexity
        assert 'param_size' in complexity
        assert 'activation_size' in complexity
        assert complexity['flops'] > 0
