###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Comprehensive unit tests for neutrino QATConv1D module.

Tests cover:
- QATConv1D creation and initialization
- Forward pass in various configurations
- Quantization parameters
- Export modes (manual, fakequant)
- Gradient flow
- Complexity computation
"""

import pytest
import torch
import torch.nn as nn
import numpy as np

from neutrino.primitives.quantization.algorithms.qat.qat_conv1d import QATConv1D


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_conv1d():
    """Create a simple Conv1d layer."""
    return nn.Conv1d(16, 32, kernel_size=3, padding=1)


@pytest.fixture
def conv1d_with_bias():
    """Create Conv1d with bias."""
    return nn.Conv1d(8, 16, kernel_size=5, padding=2, bias=True)


@pytest.fixture
def conv1d_no_bias():
    """Create Conv1d without bias."""
    return nn.Conv1d(8, 16, kernel_size=5, padding=2, bias=False)


@pytest.fixture
def grouped_conv1d():
    """Create grouped Conv1d."""
    return nn.Conv1d(16, 32, kernel_size=3, padding=1, groups=4)


@pytest.fixture
def strided_conv1d():
    """Create strided Conv1d."""
    return nn.Conv1d(8, 16, kernel_size=3, stride=2, padding=1)


@pytest.fixture
def dilated_conv1d():
    """Create dilated Conv1d."""
    return nn.Conv1d(8, 16, kernel_size=3, dilation=2, padding=2)


# =============================================================================
# Test QATConv1D Creation
# =============================================================================

class TestQATConv1DCreation:
    """Tests for QATConv1D creation and initialization."""

    @pytest.mark.unit
    def test_create_basic(self, simple_conv1d):
        """Test basic QATConv1D creation."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=8,
            abits=8
        )
        
        assert qat_conv.in_channels == 16
        assert qat_conv.out_channels == 32
        assert qat_conv.kernel_size == (3,)
        assert qat_conv.wbits == 8
        assert qat_conv.abits == 8

    @pytest.mark.unit
    def test_create_with_bias(self, conv1d_with_bias):
        """Test QATConv1D creation with bias."""
        qat_conv = QATConv1D(conv1d_with_bias, wbits=8, abits=8)
        
        assert qat_conv.bias is not None
        assert qat_conv.bias.shape == (16,)

    @pytest.mark.unit
    def test_create_without_bias(self, conv1d_no_bias):
        """Test QATConv1D creation without bias."""
        qat_conv = QATConv1D(conv1d_no_bias, wbits=8, abits=8)
        
        assert qat_conv.bias is None

    @pytest.mark.unit
    def test_create_bipolar(self, simple_conv1d):
        """Test QATConv1D with bipolar quantization."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=8,
            abits=8,
            polarity='bipolar'
        )
        
        assert qat_conv.polarity == 'bipolar'

    @pytest.mark.unit
    def test_create_unipolar(self, simple_conv1d):
        """Test QATConv1D with unipolar quantization."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=8,
            abits=8,
            polarity='unipolar'
        )
        
        assert qat_conv.polarity == 'unipolar'

    @pytest.mark.unit
    def test_create_per_channel(self, simple_conv1d):
        """Test QATConv1D with per-channel quantization."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=8,
            abits=8,
            channel_quant=True
        )
        
        assert qat_conv.channel_quant is True

    @pytest.mark.unit
    def test_create_4bit(self, simple_conv1d):
        """Test QATConv1D with 4-bit quantization."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=4,
            abits=4
        )
        
        assert qat_conv.wbits == 4
        assert qat_conv.abits == 4

    @pytest.mark.unit
    def test_create_2bit(self, simple_conv1d):
        """Test QATConv1D with 2-bit quantization."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=2,
            abits=2
        )
        
        assert qat_conv.wbits == 2
        assert qat_conv.abits == 2

    @pytest.mark.unit
    def test_create_asymmetric_activation(self, simple_conv1d):
        """Test QATConv1D with asymmetric activation quantization."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=8,
            abits=8,
            act_symmetric=False
        )
        
        # Should create without error
        assert qat_conv is not None

    @pytest.mark.unit
    def test_create_act_bipolar(self, simple_conv1d):
        """Test QATConv1D with bipolar activation."""
        qat_conv = QATConv1D(
            simple_conv1d,
            wbits=8,
            abits=8,
            act_bipolar=True
        )
        
        assert qat_conv.act_bipolar is True

    @pytest.mark.unit
    def test_weights_copied(self, simple_conv1d):
        """Test that weights are copied from original layer."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        torch.testing.assert_close(
            qat_conv.weight,
            simple_conv1d.weight
        )

    @pytest.mark.unit
    def test_bias_copied(self, conv1d_with_bias):
        """Test that bias is copied from original layer."""
        qat_conv = QATConv1D(conv1d_with_bias, wbits=8, abits=8)
        
        torch.testing.assert_close(
            qat_conv.bias,
            conv1d_with_bias.bias
        )


# =============================================================================
# Test QATConv1D Properties
# =============================================================================

class TestQATConv1DProperties:
    """Tests for QATConv1D properties."""

    @pytest.mark.unit
    def test_weights_nbits(self, simple_conv1d):
        """Test weights_nbits property."""
        qat_conv = QATConv1D(simple_conv1d, wbits=4, abits=8)
        
        assert qat_conv.weights_nbits == 4

    @pytest.mark.unit
    def test_activations_nbits(self, simple_conv1d):
        """Test activations_nbits property."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=4)
        
        assert qat_conv.activations_nbits == 4


# =============================================================================
# Test QATConv1D Forward Pass
# =============================================================================

class TestQATConv1DForward:
    """Tests for QATConv1D forward pass."""

    @pytest.mark.unit
    def test_forward_basic(self, simple_conv1d):
        """Test basic forward pass."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_forward_different_batch_sizes(self, simple_conv1d):
        """Test forward with different batch sizes."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        for batch_size in [1, 2, 4, 8, 16]:
            x = torch.randn(batch_size, 16, 100)
            out = qat_conv(x)
            assert out.shape[0] == batch_size

    @pytest.mark.unit
    def test_forward_different_lengths(self, simple_conv1d):
        """Test forward with different sequence lengths."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        for length in [50, 100, 200, 500]:
            x = torch.randn(1, 16, length)
            out = qat_conv(x)
            assert out.shape[2] == length  # Same length due to padding=1

    @pytest.mark.unit
    def test_forward_grouped(self, grouped_conv1d):
        """Test forward with grouped convolution."""
        qat_conv = QATConv1D(grouped_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_forward_strided(self, strided_conv1d):
        """Test forward with strided convolution."""
        qat_conv = QATConv1D(strided_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 8, 100)
        out = qat_conv(x)
        
        # Output length = (100 + 2*1 - 3) / 2 + 1 = 50
        assert out.shape == (2, 16, 50)

    @pytest.mark.unit
    def test_forward_dilated(self, dilated_conv1d):
        """Test forward with dilated convolution."""
        qat_conv = QATConv1D(dilated_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 8, 100)
        out = qat_conv(x)
        
        assert out.shape[0] == 2
        assert out.shape[1] == 16

    @pytest.mark.unit
    def test_forward_train_mode(self, simple_conv1d):
        """Test forward in training mode."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        qat_conv.train()
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_forward_eval_mode(self, simple_conv1d):
        """Test forward in eval mode."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        qat_conv.eval()
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_forward_dtype_preserved(self, simple_conv1d):
        """Test that dtype is preserved."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(1, 16, 100, dtype=torch.float32)
        out = qat_conv(x)
        
        assert out.dtype == torch.float32


# =============================================================================
# Test QATConv1D Gradient Flow
# =============================================================================

class TestQATConv1DGradients:
    """Tests for gradient flow through QATConv1D."""

    @pytest.mark.unit
    def test_gradient_flow(self, simple_conv1d):
        """Test gradient flows through the layer."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100, requires_grad=True)
        out = qat_conv(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert qat_conv.weight.grad is not None

    @pytest.mark.unit
    def test_gradient_not_nan(self, simple_conv1d):
        """Test gradients are not NaN."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100, requires_grad=True)
        out = qat_conv(x)
        loss = out.sum()
        loss.backward()
        
        assert not torch.isnan(x.grad).any()
        assert not torch.isnan(qat_conv.weight.grad).any()

    @pytest.mark.unit
    def test_gradient_not_zero(self, simple_conv1d):
        """Test gradients are not all zero."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100, requires_grad=True)
        out = qat_conv(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad.abs().sum() > 0
        assert qat_conv.weight.grad.abs().sum() > 0

    @pytest.mark.unit
    def test_gradient_4bit(self, simple_conv1d):
        """Test gradient flow with 4-bit quantization."""
        qat_conv = QATConv1D(simple_conv1d, wbits=4, abits=4)
        
        x = torch.randn(2, 16, 100, requires_grad=True)
        out = qat_conv(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None


# =============================================================================
# Test QATConv1D Export Modes
# =============================================================================

class TestQATConv1DExport:
    """Tests for QATConv1D export modes."""

    @pytest.mark.unit
    def test_prepare_export_manual(self, simple_conv1d):
        """Test preparing for manual export."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        qat_conv.eval()
        
        qat_conv.prepare_for_export_manual()
        
        assert qat_conv._prepared_for_export_manual is True

    @pytest.mark.unit
    def test_prepare_export_fakequant(self, simple_conv1d):
        """Test preparing for fake quant export."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        qat_conv.eval()
        
        qat_conv.prepare_for_export_fakequant()
        
        assert qat_conv._prepared_for_export_fakequant is True

    @pytest.mark.unit
    def test_forward_after_manual_export(self, simple_conv1d):
        """Test forward after manual export preparation."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        qat_conv.eval()
        qat_conv.prepare_for_export_manual()
        
        x = torch.randn(1, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (1, 32, 100)

    @pytest.mark.unit
    def test_forward_after_fakequant_export(self, simple_conv1d):
        """Test forward after fake quant export preparation."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        qat_conv.eval()
        qat_conv.prepare_for_export_fakequant()
        
        x = torch.randn(1, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (1, 32, 100)


# =============================================================================
# Test QATConv1D Complexity
# =============================================================================

class TestQATConv1DComplexity:
    """Tests for QATConv1D complexity computation."""

    @pytest.mark.unit
    def test_compute_complexity(self, simple_conv1d):
        """Test complexity computation."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(1, 16, 100)
        out = qat_conv(x)
        
        complexity = qat_conv.compute_module_complexity(x, out)
        
        assert 'flops' in complexity
        assert 'param_size' in complexity
        assert 'activation_size' in complexity
        assert complexity['flops'] > 0

    @pytest.mark.unit
    def test_complexity_4bit(self, simple_conv1d):
        """Test complexity with 4-bit quantization."""
        qat_conv = QATConv1D(simple_conv1d, wbits=4, abits=4)
        
        x = torch.randn(1, 16, 100)
        out = qat_conv(x)
        
        complexity = qat_conv.compute_module_complexity(x, out)
        
        # 4-bit should have smaller param_size
        assert complexity['param_size']['weight'] == 4 / 8


# =============================================================================
# Test QATConv1D Edge Cases
# =============================================================================

class TestQATConv1DEdgeCases:
    """Tests for edge cases."""

    @pytest.mark.unit
    def test_single_sample(self, simple_conv1d):
        """Test with single sample."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(1, 16, 10)
        out = qat_conv(x)
        
        assert out.shape == (1, 32, 10)

    @pytest.mark.unit
    def test_short_sequence(self, simple_conv1d):
        """Test with short sequence."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(1, 16, 5)
        out = qat_conv(x)
        
        assert out.shape[2] == 5

    @pytest.mark.unit
    def test_long_sequence(self, simple_conv1d):
        """Test with long sequence."""
        qat_conv = QATConv1D(simple_conv1d, wbits=8, abits=8)
        
        x = torch.randn(1, 16, 10000)
        out = qat_conv(x)
        
        assert out.shape == (1, 32, 10000)

    @pytest.mark.unit
    def test_invalid_input_type(self, simple_conv1d):
        """Test that non-Conv1d raises assertion."""
        linear = nn.Linear(16, 32)
        
        with pytest.raises(AssertionError):
            QATConv1D(linear, wbits=8, abits=8)
