###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Extended unit tests for QAT modules.

Tests cover:
- QATConv1D extended functionality
- QATConv1DBN fused layer
- QATMultiheadAttention extended functionality
- QATConv2DBN fused layer
- Export modes for various QAT layers
- Compute complexity
- Integration tests
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat import (
    QATConv2D,
    QATLinear,
)
from neutrino.primitives.quantization.algorithms.qat.qat_conv1d import QATConv1D
from neutrino.primitives.quantization.algorithms.qat.qat_convbn1d_fused import QATConv1DBN
from neutrino.primitives.quantization.algorithms.qat.qat_convbn_fused import QATConv2DBN
from neutrino.primitives.quantization.algorithms.qat.qat_attention import QATMultiheadAttention


# =============================================================================
# Test QATConv1D Extended
# =============================================================================

class TestQATConv1DExtended:
    """Extended tests for QATConv1D."""

    @pytest.mark.unit
    def test_create_basic(self):
        """Test basic QATConv1D creation."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=8, abits=8)
        
        assert qat_conv.in_channels == 16
        assert qat_conv.out_channels == 32
        assert qat_conv.wbits == 8
        assert qat_conv.abits == 8

    @pytest.mark.unit
    def test_create_with_all_params(self):
        """Test QATConv1D with all parameters."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(
            conv,
            wbits=4,
            abits=8,
            act_symmetric=True,
            polarity='bipolar',
            channel_quant=True,
            act_bipolar=True
        )
        
        assert qat_conv.wbits == 4
        assert qat_conv.abits == 8
        assert qat_conv.polarity == 'bipolar'
        assert qat_conv.channel_quant is True

    @pytest.mark.unit
    def test_forward_1d(self):
        """Test QATConv1D forward pass."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_forward_different_lengths(self):
        """Test QATConv1D with different sequence lengths."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=8, abits=8)
        
        for length in [50, 100, 200, 500]:
            x = torch.randn(1, 16, length)
            out = qat_conv(x)
            assert out.shape[2] == length

    @pytest.mark.unit
    def test_gradient_flow_conv1d(self):
        """Test gradient flow through QATConv1D."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100, requires_grad=True)
        out = qat_conv(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert qat_conv.weight.grad is not None

    @pytest.mark.unit
    def test_conv1d_4bit_weights(self):
        """Test QATConv1D with 4-bit weights."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=4, abits=8)
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)
        assert qat_conv.wbits == 4

    @pytest.mark.unit
    def test_conv1d_per_channel(self):
        """Test QATConv1D with per-channel quantization."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=8, abits=8, channel_quant=True)
        
        x = torch.randn(2, 16, 100)
        out = qat_conv(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_conv1d_train_eval_modes(self):
        """Test QATConv1D in train and eval modes."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        qat_conv = QATConv1D(conv, wbits=8, abits=8)
        
        x = torch.randn(2, 16, 100)
        
        # Training mode
        qat_conv.train()
        out_train = qat_conv(x)
        
        # Eval mode
        qat_conv.eval()
        out_eval = qat_conv(x)
        
        assert out_train.shape == out_eval.shape


# =============================================================================
# Test QATConv1DBN
# =============================================================================

class TestQATConv1DBN:
    """Tests for QATConv1DBN fused layer."""

    @pytest.mark.unit
    def test_create_from_conv_bn(self):
        """Test QATConv1DBN creation."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        bn = nn.BatchNorm1d(32)
        bn.running_mean = torch.zeros(32)
        bn.running_var = torch.ones(32)
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.in_channels == 16
        assert qat_conv_bn.out_channels == 32

    @pytest.mark.unit
    def test_forward_conv1d_bn(self):
        """Test QATConv1DBN forward pass."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        bn = nn.BatchNorm1d(32)
        bn.running_mean = torch.zeros(32)
        bn.running_var = torch.ones(32)
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(2, 16, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (2, 32, 100)

    @pytest.mark.unit
    def test_conv1d_bn_train_mode(self):
        """Test QATConv1DBN in training mode."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        bn = nn.BatchNorm1d(32)
        bn.running_mean = torch.zeros(32)
        bn.running_var = torch.ones(32)
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.train()
        qat_conv_bn.update_bn_stats()
        
        x = torch.randn(4, 16, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (4, 32, 100)

    @pytest.mark.unit
    def test_conv1d_bn_eval_mode(self):
        """Test QATConv1DBN in eval mode."""
        conv = nn.Conv1d(16, 32, 3, padding=1)
        bn = nn.BatchNorm1d(32)
        bn.running_mean = torch.zeros(32)
        bn.running_var = torch.ones(32)
        
        qat_conv_bn = QATConv1DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(1, 16, 100)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 32, 100)


# =============================================================================
# Test QATMultiheadAttention Extended
# =============================================================================

class TestQATMultiheadAttentionExtended:
    """Extended tests for QATMultiheadAttention."""

    @pytest.mark.unit
    def test_create_with_different_embed_dims(self):
        """Test QATMultiheadAttention with different embed dims."""
        for embed_dim in [32, 64, 128, 256]:
            mha = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
            qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
            
            assert qat_mha.embed_dim == embed_dim

    @pytest.mark.unit
    def test_create_with_different_num_heads(self):
        """Test QATMultiheadAttention with different num_heads."""
        for num_heads in [1, 2, 4, 8]:
            mha = nn.MultiheadAttention(64, num_heads=num_heads, batch_first=True)
            qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
            
            assert qat_mha.num_heads == num_heads

    @pytest.mark.unit
    def test_forward_basic(self):
        """Test basic forward pass."""
        mha = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        x = torch.randn(2, 10, 64)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 10, 64)

    @pytest.mark.unit
    def test_forward_with_key_value_different(self):
        """Test forward with different key/value."""
        mha = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        q = torch.randn(2, 10, 64)
        k = torch.randn(2, 20, 64)
        v = torch.randn(2, 20, 64)
        
        out, _ = qat_mha(q, k, v)
        
        assert out.shape == (2, 10, 64)

    @pytest.mark.unit
    def test_attention_4bit_quantization(self):
        """Test QATMultiheadAttention with 4-bit quantization."""
        mha = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=4, abits=4)
        
        x = torch.randn(2, 10, 64)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 10, 64)

    @pytest.mark.unit
    def test_attention_gradient_flow(self):
        """Test gradient flow through QATMultiheadAttention."""
        mha = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        x = torch.randn(2, 10, 64, requires_grad=True)
        out, _ = qat_mha(x, x, x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None

    @pytest.mark.unit
    def test_attention_train_eval_switch(self):
        """Test QATMultiheadAttention train/eval mode switching."""
        mha = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        x = torch.randn(2, 10, 64)
        
        qat_mha.train()
        out_train, _ = qat_mha(x, x, x)
        
        qat_mha.eval()
        out_eval, _ = qat_mha(x, x, x)
        
        assert out_train.shape == out_eval.shape


# =============================================================================
# Test QATConv2DBN Fused
# =============================================================================

class TestQATConv2DBNFused:
    """Tests for QATConv2DBN fused layer."""

    @pytest.mark.unit
    def test_create_from_conv_bn(self):
        """Test QATConv2DBN creation."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        bn = nn.BatchNorm2d(16)
        bn.running_mean = torch.zeros(16)
        bn.running_var = torch.ones(16)
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        
        assert qat_conv_bn.in_channels == 3
        assert qat_conv_bn.out_channels == 16

    @pytest.mark.unit
    def test_forward_fused(self):
        """Test QATConv2DBN forward pass."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        bn = nn.BatchNorm2d(16)
        bn.running_mean = torch.zeros(16)
        bn.running_var = torch.ones(16)
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(2, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (2, 16, 32, 32)

    @pytest.mark.unit
    def test_fused_train_mode(self):
        """Test QATConv2DBN in training mode."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        bn = nn.BatchNorm2d(16)
        bn.running_mean = torch.zeros(16)
        bn.running_var = torch.ones(16)
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.train()
        qat_conv_bn.update_bn_stats()
        
        x = torch.randn(4, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (4, 16, 32, 32)

    @pytest.mark.unit
    def test_fused_eval_mode(self):
        """Test QATConv2DBN in eval mode."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        bn = nn.BatchNorm2d(16)
        bn.running_mean = torch.zeros(16)
        bn.running_var = torch.ones(16)
        
        qat_conv_bn = QATConv2DBN(conv, bn, wbits=8, abits=8)
        qat_conv_bn.eval()
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv_bn(x)
        
        assert out.shape == (1, 16, 32, 32)


# =============================================================================
# Test QAT Export Modes
# =============================================================================

class TestQATExportModes:
    """Tests for QAT layer export modes."""

    @pytest.mark.unit
    def test_conv2d_prepare_export_manual(self):
        """Test Conv2D prepare for manual export."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        qat_conv.eval()
        
        qat_conv.prepare_for_export_manual()
        
        assert qat_conv._prepared_for_export_manual is True

    @pytest.mark.unit
    def test_conv2d_prepare_export_fakequant(self):
        """Test Conv2D prepare for fake quant export."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        qat_conv.eval()
        
        qat_conv.prepare_for_export_fakequant()
        
        assert qat_conv._prepared_for_export_fakequant is True

    @pytest.mark.unit
    def test_conv2d_forward_after_manual_export(self):
        """Test Conv2D forward after manual export."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        qat_conv.eval()
        qat_conv.prepare_for_export_manual()
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv(x)
        
        assert out.shape == (1, 16, 32, 32)

    @pytest.mark.unit
    def test_conv2d_forward_after_fakequant_export(self):
        """Test Conv2D forward after fake quant export."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        qat_conv.eval()
        qat_conv.prepare_for_export_fakequant()
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv(x)
        
        assert out.shape == (1, 16, 32, 32)

    @pytest.mark.unit
    def test_linear_prepare_export_manual(self):
        """Test Linear prepare for manual export."""
        linear = nn.Linear(64, 32)
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        qat_linear.eval()
        
        qat_linear.prepare_for_export_manual()
        
        assert qat_linear._prepared_for_export_manual is True

    @pytest.mark.unit
    def test_linear_prepare_export_fakequant(self):
        """Test Linear prepare for fake quant export."""
        linear = nn.Linear(64, 32)
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        qat_linear.eval()
        
        qat_linear.prepare_for_export_fakequant()
        
        assert qat_linear._prepared_for_export_fakequant is True


# =============================================================================
# Test Compute Complexity
# =============================================================================

class TestComputeComplexity:
    """Tests for compute_module_complexity."""

    @pytest.mark.unit
    def test_conv2d_complexity(self):
        """Test Conv2D complexity computation."""
        conv = nn.Conv2d(3, 16, 3, padding=1)
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        
        x = torch.randn(1, 3, 32, 32)
        out = qat_conv(x)
        
        complexity = qat_conv.compute_module_complexity(x, out)
        
        assert 'flops' in complexity
        assert 'param_size' in complexity
        assert complexity['flops'] > 0

    @pytest.mark.unit
    def test_linear_forward(self):
        """Test Linear forward pass."""
        linear = nn.Linear(64, 32)
        qat_linear = QATLinear(linear, wbits=8, abits=8)
        
        x = torch.randn(1, 64)
        out = qat_linear(x)
        
        assert out.shape == (1, 32)


# =============================================================================
# Test QAT Integration
# =============================================================================

class TestQATIntegration:
    """Integration tests for QAT layers."""

    @pytest.mark.unit
    def test_mixed_precision_model(self):
        """Test model with mixed precision QAT layers."""
        conv1 = nn.Conv2d(3, 16, 3, padding=1)
        conv2 = nn.Conv2d(16, 32, 3, padding=1)
        
        qat_conv1 = QATConv2D(conv1, wbits=8, abits=8)
        qat_conv2 = QATConv2D(conv2, wbits=4, abits=8)
        
        model = nn.Sequential(qat_conv1, nn.ReLU(), qat_conv2)
        
        x = torch.randn(1, 3, 32, 32)
        out = model(x)
        
        assert out.shape == (1, 32, 32, 32)

    @pytest.mark.unit
    def test_sequential_qat_layers(self):
        """Test sequential QAT layers."""
        conv1 = nn.Conv2d(3, 16, 3, padding=1)
        conv2 = nn.Conv2d(16, 32, 3, padding=1)
        
        model = nn.Sequential(
            QATConv2D(conv1, wbits=8, abits=8),
            nn.ReLU(),
            QATConv2D(conv2, wbits=8, abits=8),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        
        assert out.shape == (2, 32)

    @pytest.mark.unit
    def test_training_step(self):
        """Test training step with QAT model."""
        conv1 = nn.Conv2d(3, 16, 3, padding=1)
        conv2 = nn.Conv2d(16, 32, 3, padding=1)
        
        model = nn.Sequential(
            QATConv2D(conv1, wbits=8, abits=8),
            nn.ReLU(),
            QATConv2D(conv2, wbits=8, abits=8),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10),
        )
        
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        x = torch.randn(4, 3, 32, 32)
        target = torch.randint(0, 10, (4,))
        
        model.train()
        optimizer.zero_grad()
        out = model(x)
        loss = nn.functional.cross_entropy(out, target)
        loss.backward()
        optimizer.step()
        
        # Loss should be a valid number
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
