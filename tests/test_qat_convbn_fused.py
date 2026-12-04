###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Comprehensive unit tests for fused Conv+BN QAT modules.

Tests cover:
- QATConv2DBN (qat_convbn_fused.py)
- QATConv1DBN (qat_convbn1d_fused.py)
- Fused forward pass
- BN freezing/updating
- Export modes
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat.qat_convbn_fused import QATConv2DBN
from neutrino.primitives.quantization.algorithms.qat.qat_convbn1d_fused import QATConv1DBN


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def conv2d_bn_pair():
    """Create Conv2d + BatchNorm2d pair."""
    conv = nn.Conv2d(3, 16, 3, padding=1)
    bn = nn.BatchNorm2d(16)
    # Initialize BN running stats
    bn.running_mean = torch.zeros(16)
    bn.running_var = torch.ones(16)
    return conv, bn


@pytest.fixture
def conv2d_bn_pair_no_bias():
    """Create Conv2d (no bias) + BatchNorm2d pair."""
    conv = nn.Conv2d(3, 16, 3, padding=1, bias=False)
    bn = nn.BatchNorm2d(16)
    bn.running_mean = torch.zeros(16)
    bn.running_var = torch.ones(16)
    return conv, bn


@pytest.fixture
def conv1d_bn_pair():
    """Create Conv1d + BatchNorm1d pair."""
    conv = nn.Conv1d(8, 16, 3, padding=1)
    bn = nn.BatchNorm1d(16)
    bn.running_mean = torch.zeros(16)
    bn.running_var = torch.ones(16)
    return conv, bn


@pytest.fixture
def conv1d_bn_pair_no_bias():
    """Create Conv1d (no bias) + BatchNorm1d pair."""
    conv = nn.Conv1d(8, 16, 3, padding=1, bias=False)
    bn = nn.BatchNorm1d(16)
    bn.running_mean = torch.zeros(16)
    bn.running_var = torch.ones(16)
    return conv, bn


# =============================================================================
# Test QATConv2DBN Creation
# =============================================================================

class TestQATConv2DBNCreation:
    """Tests for QATConv2DBN creation."""

    @pytest.mark.unit
    def test_create_basic(self, conv2d_bn_pair):
        """Test basic QATConv2DBN creation."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.in_channels == 3
        assert qat_conv_bn.out_channels == 16
        assert qat_conv_bn.wbits == 8
        assert qat_conv_bn.abits == 8

    @pytest.mark.unit
    def test_create_with_bias(self, conv2d_bn_pair):
        """Test creation with conv bias."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.bias is not None

    @pytest.mark.unit
    def test_create_without_bias(self, conv2d_bn_pair_no_bias):
        """Test creation without conv bias."""
        conv, bn = conv2d_bn_pair_no_bias
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.bias is None

    @pytest.mark.unit
    def test_create_bipolar(self, conv2d_bn_pair):
        """Test creation with bipolar polarity."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, polarity='bipolar')
        
        assert qat_conv_bn.polarity == 'bipolar'

    @pytest.mark.unit
    def test_create_unipolar(self, conv2d_bn_pair):
        """Test creation with unipolar polarity."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, polarity='unipolar')
        
        assert qat_conv_bn.polarity == 'unipolar'

    @pytest.mark.unit
    def test_create_per_channel(self, conv2d_bn_pair):
        """Test creation with per-channel quantization."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, channel_quant=True)
        
        assert qat_conv_bn.channel_quant is True

    @pytest.mark.unit
    def test_create_4bit(self, conv2d_bn_pair):
        """Test creation with 4-bit quantization."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=4, abits=4)
        
        assert qat_conv_bn.wbits == 4
        assert qat_conv_bn.abits == 4

    @pytest.mark.unit
    def test_create_freeze_bn(self, conv2d_bn_pair):
        """Test creation with frozen BN."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, freeze_bn_stats=True)
        
        # Should be frozen
        assert qat_conv_bn.bn_frozen is True

    @pytest.mark.unit
    def test_create_asymmetric_activation(self, conv2d_bn_pair):
        """Test creation with asymmetric activation."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, act_symmetric=False)
        
        # Should create without error
        assert qat_conv_bn is not None

    @pytest.mark.unit
    def test_bn_copied(self, conv2d_bn_pair):
        """Test that BN parameters are copied."""
        conv, bn = conv2d_bn_pair
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.bn is not None
        assert qat_conv_bn.bn.running_mean is not None
        assert qat_conv_bn.bn.running_var is not None


# =============================================================================
# Test QATConv2DBN Properties
# =============================================================================

class TestQATConv2DBNProperties:
    """Tests for QATConv2DBN properties."""

    @pytest.mark.unit
    def test_weights_nbits(self, conv2d_bn_pair):
        """Test weights_nbits property."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=4, abits=8)
        
        assert qat_conv_bn.weights_nbits == 4

    @pytest.mark.unit
    def test_activations_nbits(self, conv2d_bn_pair):
        """Test activations_nbits property."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=4)
        
        assert qat_conv_bn.activations_nbits == 4

    @pytest.mark.unit
    def test_is_quantized(self, conv2d_bn_pair):
        """Test is_quantized property."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.is_quantized is True


# =============================================================================
# Test QATConv2DBN Forward Pass
# =============================================================================

class TestQATConv2DBNForward:
    """Tests for QATConv2DBN forward pass."""

    @pytest.mark.unit
    def test_forward_basic(self, conv2d_bn_pair):
        """Test basic forward pass."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(2, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (2, 16, 32, 32)

    @pytest.mark.unit
    def test_forward_train_mode(self, conv2d_bn_pair):
        """Test forward in training mode."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.train()
        qat_conv_bn.update_bn_stats()
        
        x = torch.randn(4, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (4, 16, 32, 32)

    @pytest.mark.unit
    def test_forward_eval_mode(self, conv2d_bn_pair):
        """Test forward in eval mode."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 32, 32)

    @pytest.mark.unit
    def test_forward_frozen_bn(self, conv2d_bn_pair):
        """Test forward with frozen BN."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, freeze_bn_stats=True)
        qat_conv_bn.train()
        
        x = torch.randn(4, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (4, 16, 32, 32)

    @pytest.mark.unit
    def test_forward_different_batch_sizes(self, conv2d_bn_pair):
        """Test forward with different batch sizes."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        for batch_size in [1, 2, 4, 8]:
            x = torch.randn(batch_size, 3, 32, 32)
            out = qat_conv_bn(x)
            assert out.shape[0] == batch_size

    @pytest.mark.unit
    def test_forward_no_bias(self, conv2d_bn_pair_no_bias):
        """Test forward without conv bias."""
        conv, bn = conv2d_bn_pair_no_bias
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(2, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (2, 16, 32, 32)


# =============================================================================
# Test QATConv2DBN BN Control
# =============================================================================

class TestQATConv2DBNBNControl:
    """Tests for BN freeze/update control."""

    @pytest.mark.unit
    def test_freeze_bn_stats(self, conv2d_bn_pair):
        """Test freezing BN stats."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        qat_conv_bn.freeze_bn_stats()
        
        assert qat_conv_bn.bn_frozen is True

    @pytest.mark.unit
    def test_update_bn_stats(self, conv2d_bn_pair):
        """Test enabling BN stats update."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8, freeze_bn_stats=True)
        
        qat_conv_bn.update_bn_stats()
        
        assert qat_conv_bn.bn_frozen is False

    @pytest.mark.unit
    def test_reset_bn_parameters(self, conv2d_bn_pair):
        """Test resetting BN parameters."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        # Should not raise
        qat_conv_bn.reset_bn_parameters()

    @pytest.mark.unit
    def test_train_mode_switch(self, conv2d_bn_pair):
        """Test switching train mode."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        qat_conv_bn.train(True)
        assert qat_conv_bn.training is True
        
        qat_conv_bn.train(False)
        assert qat_conv_bn.training is False


# =============================================================================
# Test QATConv2DBN Export Modes
# =============================================================================

class TestQATConv2DBNExport:
    """Tests for QATConv2DBN export modes."""

    @pytest.mark.unit
    def test_prepare_export_manual(self, conv2d_bn_pair):
        """Test preparing for manual export."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        qat_conv_bn.prepare_for_export_manual()
        
        assert qat_conv_bn._prepared_for_export_manual is True

    @pytest.mark.unit
    def test_prepare_export_fakequant(self, conv2d_bn_pair):
        """Test preparing for fake quant export."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        qat_conv_bn.prepare_for_export_fakequant()
        
        assert qat_conv_bn._prepared_for_export_fakequant is True

    @pytest.mark.unit
    def test_forward_after_manual_export(self, conv2d_bn_pair):
        """Test forward after manual export."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        qat_conv_bn.prepare_for_export_manual()
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 32, 32)

    @pytest.mark.unit
    def test_forward_after_fakequant_export(self, conv2d_bn_pair):
        """Test forward after fake quant export."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        qat_conv_bn.prepare_for_export_fakequant()
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 32, 32)


# =============================================================================
# Test QATConv2DBN Gradients
# =============================================================================

class TestQATConv2DBNGradients:
    """Tests for gradient flow."""

    @pytest.mark.unit
    def test_gradient_flow(self, conv2d_bn_pair):
        """Test gradient flows through the layer."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.train()
        qat_conv_bn.update_bn_stats()
        
        x = torch.randn(4, 3, 32, 32, requires_grad=True)
        out = qat_conv_bn(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert qat_conv_bn.weight.grad is not None

    @pytest.mark.unit
    def test_gradient_not_nan(self, conv2d_bn_pair):
        """Test gradients are not NaN."""
        conv, bn = conv2d_bn_pair
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.train()
        qat_conv_bn.update_bn_stats()
        
        x = torch.randn(4, 3, 32, 32, requires_grad=True)
        out = qat_conv_bn(x)
        loss = out.sum()
        loss.backward()
        
        assert not torch.isnan(x.grad).any()


# =============================================================================
# Test QATConv1DBN Creation
# =============================================================================

class TestQATConv1DBNCreation:
    """Tests for QATConv1DBN creation."""

    @pytest.mark.unit
    def test_create_basic(self, conv1d_bn_pair):
        """Test basic QATConv1DBN creation."""
        conv, bn = conv1d_bn_pair
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.in_channels == 8
        assert qat_conv_bn.out_channels == 16
        assert qat_conv_bn.wbits == 8
        assert qat_conv_bn.abits == 8

    @pytest.mark.unit
    def test_create_with_bias(self, conv1d_bn_pair):
        """Test creation with conv bias."""
        conv, bn = conv1d_bn_pair
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.bias is not None

    @pytest.mark.unit
    def test_create_without_bias(self, conv1d_bn_pair_no_bias):
        """Test creation without conv bias."""
        conv, bn = conv1d_bn_pair_no_bias
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.bias is None

    @pytest.mark.unit
    def test_create_4bit(self, conv1d_bn_pair):
        """Test creation with 4-bit quantization."""
        conv, bn = conv1d_bn_pair
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=4, abits=4)
        
        assert qat_conv_bn.wbits == 4
        assert qat_conv_bn.abits == 4


# =============================================================================
# Test QATConv1DBN Forward Pass
# =============================================================================

class TestQATConv1DBNForward:
    """Tests for QATConv1DBN forward pass."""

    @pytest.mark.unit
    def test_forward_basic(self, conv1d_bn_pair):
        """Test basic forward pass."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(2, 8, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (2, 16, 100)

    @pytest.mark.unit
    def test_forward_train_mode(self, conv1d_bn_pair):
        """Test forward in training mode."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.train()
        qat_conv_bn.update_bn_stats()
        
        x = torch.randn(4, 8, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (4, 16, 100)

    @pytest.mark.unit
    def test_forward_eval_mode(self, conv1d_bn_pair):
        """Test forward in eval mode."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(1, 8, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 100)

    @pytest.mark.unit
    def test_forward_different_lengths(self, conv1d_bn_pair):
        """Test forward with different sequence lengths."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        for length in [50, 100, 200]:
            x = torch.randn(1, 8, length)
            out = qat_conv_bn(x)
            assert out.shape[2] == length


# =============================================================================
# Test QATConv1DBN Export Modes
# =============================================================================

class TestQATConv1DBNExport:
    """Tests for QATConv1DBN export modes."""

    @pytest.mark.unit
    def test_prepare_export_manual(self, conv1d_bn_pair):
        """Test preparing for manual export."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        qat_conv_bn.prepare_for_export_manual()
        
        assert qat_conv_bn._prepared_for_export_manual is True

    @pytest.mark.unit
    def test_prepare_export_fakequant(self, conv1d_bn_pair):
        """Test preparing for fake quant export."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        qat_conv_bn.prepare_for_export_fakequant()
        
        assert qat_conv_bn._prepared_for_export_fakequant is True

    @pytest.mark.unit
    def test_forward_after_manual_export(self, conv1d_bn_pair):
        """Test forward after manual export."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        qat_conv_bn.prepare_for_export_manual()
        
        x = torch.randn(1, 8, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 100)

    @pytest.mark.unit
    def test_forward_after_fakequant_export(self, conv1d_bn_pair):
        """Test forward after fake quant export."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        qat_conv_bn.prepare_for_export_fakequant()
        
        x = torch.randn(1, 8, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 100)


# =============================================================================
# Test QATConv1DBN Properties
# =============================================================================

class TestQATConv1DBNProperties:
    """Tests for QATConv1DBN properties."""

    @pytest.mark.unit
    def test_weights_nbits(self, conv1d_bn_pair):
        """Test weights_nbits property."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=4, abits=8)
        
        assert qat_conv_bn.weights_nbits == 4

    @pytest.mark.unit
    def test_activations_nbits(self, conv1d_bn_pair):
        """Test activations_nbits property."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=4)
        
        assert qat_conv_bn.activations_nbits == 4

    @pytest.mark.unit
    def test_is_quantized(self, conv1d_bn_pair):
        """Test is_quantized property."""
        conv, bn = conv1d_bn_pair
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.is_quantized is True


# =============================================================================
# Test Assertion Errors
# =============================================================================

class TestFusedAssertions:
    """Tests for assertion errors."""

    @pytest.mark.unit
    def test_qat_conv2dbn_wrong_conv_type(self):
        """Test QATConv2DBN with wrong conv type."""
        conv = nn.Conv1d(8, 16, 3)  # Wrong type
        bn = nn.BatchNorm2d(16)
        
        with pytest.raises(AssertionError):
            QATConv2DBN(conv, bn, wbits=8, abits=8)

    @pytest.mark.unit
    def test_qat_conv2dbn_wrong_bn_type(self):
        """Test QATConv2DBN with wrong BN type."""
        conv = nn.Conv2d(3, 16, 3)
        bn = nn.BatchNorm1d(16)  # Wrong type
        
        with pytest.raises(AssertionError):
            QATConv2DBN(conv, bn, wbits=8, abits=8)

    @pytest.mark.unit
    def test_qat_conv1dbn_wrong_conv_type(self):
        """Test QATConv1DBN with wrong conv type."""
        conv = nn.Conv2d(3, 16, 3)  # Wrong type
        bn = nn.BatchNorm1d(16)
        
        with pytest.raises(AssertionError):
            QATConv1DBN(conv, bn, wbits=8, abits=8)

    @pytest.mark.unit
    def test_qat_conv1dbn_wrong_bn_type(self):
        """Test QATConv1DBN with wrong BN type."""
        conv = nn.Conv1d(8, 16, 3)
        bn = nn.BatchNorm2d(16)  # Wrong type
        
        with pytest.raises(AssertionError):
            QATConv1DBN(conv, bn, wbits=8, abits=8)
