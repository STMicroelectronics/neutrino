###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.algorithms.qat.qat_linear module.

Tests cover:
- QATLinear creation and initialization
- Forward pass
- Gradient flow
- Export modes
- Different quantization configurations
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat import QATLinear


# =============================================================================
# Test QATLinear Creation
# =============================================================================

class TestQATLinearCreation:
    """Tests for QATLinear creation and initialization."""
    
    @pytest.mark.unit
    def test_create_from_linear(self):
        """Test QATLinear can be created from nn.Linear."""
        linear = nn.Linear(128, 64)
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        
        assert qat_linear is not None
        assert qat_linear.in_features == 128
        assert qat_linear.out_features == 64
    
    @pytest.mark.unit
    def test_create_with_all_params(self):
        """Test QATLinear with all parameters."""
        linear = nn.Linear(128, 64, bias=True)
        qat_linear = QATLinear(
            linear, 
            wbits=8, 
            abits=8, 
            act_symmetric=True,
            polarity='bipolar',
            channel_quant=False,
            act_bipolar=False
        )
        
        assert qat_linear.wbits == 8
        assert qat_linear.abits == 8
        assert qat_linear.polarity == 'bipolar'
    
    @pytest.mark.unit
    def test_create_without_bias(self):
        """Test QATLinear from Linear without bias.
        
        Note: QATLinear inherits from nn.Linear and may initialize its own bias.
        This test checks that the layer can be created from a bias-less Linear.
        """
        linear = nn.Linear(128, 64, bias=False)
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        
        # QATLinear is created successfully
        assert qat_linear is not None
        assert qat_linear.in_features == 128
        assert qat_linear.out_features == 64
    
    @pytest.mark.unit
    def test_create_with_bias(self):
        """Test QATLinear with bias."""
        linear = nn.Linear(128, 64, bias=True)
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        
        assert qat_linear.bias is not None
    
    @pytest.mark.unit
    def test_weights_copied(self):
        """Test that weights are properly copied from original layer."""
        linear = nn.Linear(128, 64)
        original_weight = linear.weight.clone()
        
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        
        assert torch.allclose(qat_linear.weight, original_weight)
    
    @pytest.mark.unit
    def test_bias_copied(self):
        """Test that bias is properly copied from original layer."""
        linear = nn.Linear(128, 64, bias=True)
        original_bias = linear.bias.clone()
        
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        
        assert torch.allclose(qat_linear.bias, original_bias)


# =============================================================================
# Test QATLinear Forward Pass
# =============================================================================

class TestQATLinearForward:
    """Tests for QATLinear forward pass."""
    
    @pytest.mark.unit
    def test_forward_2d_input(self, device):
        """Test forward pass with 2D input."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
    
    @pytest.mark.unit
    def test_forward_3d_input(self, device):
        """Test forward pass with 3D input (sequence)."""
        linear = nn.Linear(64, 32).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        # Shape: (batch, seq_len, features)
        x = torch.randn(2, 16, 64).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 16, 32)
    
    @pytest.mark.unit
    def test_forward_batch_sizes(self, device):
        """Test forward pass with different batch sizes."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        for batch_size in [1, 4, 16, 64]:
            x = torch.randn(batch_size, 128).to(device)
            y = qat_linear(x)
            assert y.shape == (batch_size, 64)
    
    @pytest.mark.unit
    def test_forward_dtype_preserved(self, device):
        """Test that output dtype matches input dtype."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.dtype == x.dtype


# =============================================================================
# Test QATLinear Gradient Flow
# =============================================================================

class TestQATLinearGradients:
    """Tests for gradient flow through QATLinear."""
    
    @pytest.mark.unit
    def test_gradient_flow(self, device):
        """Test that gradients flow through the layer."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128, device=device, requires_grad=True)
        y = qat_linear(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert qat_linear.weight.grad is not None
    
    @pytest.mark.unit
    def test_gradient_not_nan(self, device):
        """Test that gradients are not NaN."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128, device=device, requires_grad=True)
        y = qat_linear(x)
        loss = y.sum()
        loss.backward()
        
        assert not torch.isnan(x.grad).any()
        assert not torch.isnan(qat_linear.weight.grad).any()
    
    @pytest.mark.unit
    def test_gradient_not_zero(self, device):
        """Test that gradients are not all zeros."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128, device=device, requires_grad=True)
        y = qat_linear(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad.abs().sum() > 0
        assert qat_linear.weight.grad.abs().sum() > 0


# =============================================================================
# Test QATLinear Bit Widths
# =============================================================================

class TestQATLinearBitWidths:
    """Tests for different bit width configurations."""
    
    @pytest.mark.unit
    def test_4bit_weights(self, device):
        """Test with 4-bit weights."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=4, abits=8).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
        assert qat_linear.wbits == 4
    
    @pytest.mark.unit
    def test_16bit_activations(self, device):
        """Test with 16-bit activations."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=16).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
        assert qat_linear.abits == 16
    
    @pytest.mark.unit
    def test_weights_nbits_property(self):
        """Test weights_nbits property."""
        linear = nn.Linear(128, 64)
        qat_linear = QATLinear(linear, wbits=4, abits=8)
        
        assert qat_linear.weights_nbits == 4
    
    @pytest.mark.unit
    def test_activations_nbits_property(self):
        """Test activations_nbits property."""
        linear = nn.Linear(128, 64)
        qat_linear = QATLinear(linear, wbits=8, abits=16)
        
        assert qat_linear.activations_nbits == 16


# =============================================================================
# Test QATLinear Quantization Modes
# =============================================================================

class TestQATLinearQuantizationModes:
    """Tests for different quantization modes."""
    
    @pytest.mark.unit
    def test_per_channel_quantization(self, device):
        """Test per-channel weight quantization."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8, channel_quant=True).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
        assert qat_linear.channel_quant == True
    
    @pytest.mark.unit
    def test_unipolar_weights(self, device):
        """Test unipolar weight quantization."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8, polarity='unipolar').to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
    
    @pytest.mark.unit
    def test_asymmetric_activation(self, device):
        """Test asymmetric activation quantization."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8, act_symmetric=False).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)


# =============================================================================
# Test QATLinear Export Modes
# =============================================================================

class TestQATLinearExport:
    """Tests for export functionality."""
    
    @pytest.mark.unit
    def test_prepare_for_export_manual(self, device):
        """Test prepare_for_export_manual method."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        # Initialize quantizers
        x = torch.randn(2, 128).to(device)
        _ = qat_linear(x)
        
        qat_linear.prepare_for_export_manual()
        
        assert qat_linear._prepared_for_export_manual == True
    
    @pytest.mark.unit
    def test_prepare_for_export_fakequant(self, device):
        """Test prepare_for_export_fakequant method."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        # Initialize quantizers
        x = torch.randn(2, 128).to(device)
        _ = qat_linear(x)
        
        qat_linear.prepare_for_export_fakequant()
        
        assert qat_linear._prepared_for_export_fakequant == True
    
    @pytest.mark.unit
    def test_forward_after_export_manual(self, device):
        """Test forward pass after prepare_for_export_manual."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128).to(device)
        _ = qat_linear(x)  # Initialize
        
        qat_linear.prepare_for_export_manual()
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
    
    @pytest.mark.unit
    def test_forward_after_export_fakequant(self, device):
        """Test forward pass after prepare_for_export_fakequant."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128).to(device)
        _ = qat_linear(x)  # Initialize
        
        qat_linear.prepare_for_export_fakequant()
        y = qat_linear(x)
        
        assert y.shape == (2, 64)


# =============================================================================
# Test QATLinear Train/Eval Modes
# =============================================================================

class TestQATLinearModes:
    """Tests for train/eval modes."""
    
    @pytest.mark.unit
    def test_train_mode(self, device):
        """Test behavior in training mode."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        qat_linear.train()
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
    
    @pytest.mark.unit
    def test_eval_mode(self, device):
        """Test behavior in evaluation mode."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        qat_linear.eval()
        
        x = torch.randn(2, 128).to(device)
        y = qat_linear(x)
        
        assert y.shape == (2, 64)
    
    @pytest.mark.unit
    def test_mode_switch(self, device):
        """Test switching between train and eval modes."""
        linear = nn.Linear(128, 64).to(device)
        qat_linear = QATLinear(linear, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 128).to(device)
        
        qat_linear.train()
        y_train = qat_linear(x)
        
        qat_linear.eval()
        y_eval = qat_linear(x)
        
        assert y_train.shape == y_eval.shape


# =============================================================================
# Test QATLinear in Model Context
# =============================================================================

class TestQATLinearInModel:
    """Tests for QATLinear in a model context."""
    
    @pytest.mark.unit
    def test_in_sequential(self, device):
        """Test QATLinear in a Sequential model."""
        linear1 = nn.Linear(128, 64)
        linear2 = nn.Linear(64, 32)
        
        qat_linear1 = QATLinear(linear1, wbits=8, abits=8)
        qat_linear2 = QATLinear(linear2, wbits=8, abits=8)
        
        model = nn.Sequential(
            qat_linear1,
            nn.ReLU(),
            qat_linear2
        ).to(device)
        
        x = torch.randn(2, 128).to(device)
        y = model(x)
        
        assert y.shape == (2, 32)
    
    @pytest.mark.unit
    def test_multiple_layers(self, device):
        """Test multiple QATLinear layers."""
        layers = []
        sizes = [256, 128, 64, 32, 10]
        
        for i in range(len(sizes) - 1):
            linear = nn.Linear(sizes[i], sizes[i+1])
            qat_linear = QATLinear(linear, wbits=8, abits=8)
            layers.append(qat_linear)
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        
        model = nn.Sequential(*layers).to(device)
        
        x = torch.randn(2, 256).to(device)
        y = model(x)
        
        assert y.shape == (2, 10)
