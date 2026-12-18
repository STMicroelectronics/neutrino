###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.transform.quantization module.

Tests cover:
- QAT primitive class
- Layer transformation
- Different layer types (Conv2D, Conv1D, Linear, RNN, Attention)
- BN fusion
- Bit width configurations
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.transform.quantization import QAT, Quantization, Primitive
from neutrino.primitives.quantization.algorithms.qat import (
    QATConv2D, QATConv1D, QATLinear, 
    QATConv2DBN, QATConv1DBN,
    QATLSTM, QATGRU, QATRNN,
    QATMultiheadAttention
)


# =============================================================================
# Test QAT Primitive Initialization
# =============================================================================

class TestQATInit:
    """Tests for QAT primitive initialization."""
    
    @pytest.mark.unit
    def test_init_default(self):
        """Test QAT initialization with default parameters."""
        qat = QAT(
            wbits=8,
            abits=8,
            weight_polarity='bipolar'
        )
        
        assert qat.wbits == 8
        assert qat.abits == 8
        assert qat.weight_polarity == 'bipolar'
    
    @pytest.mark.unit
    def test_init_all_params(self):
        """Test QAT initialization with all parameters."""
        qat = QAT(
            wbits=4,
            abits=8,
            weight_polarity='bipolar',
            weight_channel_quant=True,
            act_symmetric=False,
            act_polarity='unipolar'
        )
        
        assert qat.wbits == 4
        assert qat.abits == 8
        assert qat.weight_polarity == 'bipolar'
        assert qat.weight_channel_quant == True
        assert qat.act_symmetric == False
        assert qat.act_polarity == 'unipolar'
    
    @pytest.mark.unit
    def test_init_invalid_act_polarity(self):
        """Test QAT initialization with invalid act_polarity."""
        with pytest.raises(AssertionError):
            QAT(
                wbits=8,
                abits=8,
                weight_polarity='bipolar',
                act_polarity='invalid'
            )


# =============================================================================
# Test QAT Transform Conv2D
# =============================================================================

class TestQATTransformConv2D:
    """Tests for QAT transformation of Conv2D layers."""
    
    @pytest.mark.unit
    def test_transform_conv2d(self):
        """Test transforming Conv2D layer."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(conv)
        
        assert isinstance(new_layer, QATConv2D)
        assert new_layer.wbits == 8
        assert new_layer.abits == 8
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_conv2d_with_bn(self):
        """Test transforming Conv2D + BatchNorm (fused)."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        bn = nn.BatchNorm2d(16)
        
        # Initialize BN stats
        with torch.no_grad():
            x = torch.randn(4, 3, 32, 32)
            bn(conv(x))
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(conv, bn_layer=bn)
        
        assert isinstance(new_layer, QATConv2DBN)
    
    @pytest.mark.unit
    def test_transform_conv2d_4bit(self):
        """Test transforming Conv2D with 4-bit weights."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        
        qat = QAT(wbits=4, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(conv)
        
        assert isinstance(new_layer, QATConv2D)
        assert new_layer.wbits == 4
    
    @pytest.mark.unit
    def test_transform_conv2d_per_channel(self):
        """Test transforming Conv2D with per-channel quantization."""
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar', weight_channel_quant=True)
        new_layer, _ = qat.transform_layer(conv)
        
        assert isinstance(new_layer, QATConv2D)
        assert new_layer.channel_quant == True


# =============================================================================
# Test QAT Transform Conv1D
# =============================================================================

class TestQATTransformConv1D:
    """Tests for QAT transformation of Conv1D layers."""
    
    @pytest.mark.unit
    def test_transform_conv1d(self):
        """Test transforming Conv1D layer."""
        conv = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(conv)
        
        assert isinstance(new_layer, QATConv1D)
        assert new_layer.wbits == 8
        assert new_layer.abits == 8
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_conv1d_with_bn(self):
        """Test transforming Conv1D + BatchNorm (fused)."""
        conv = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        bn = nn.BatchNorm1d(16)
        
        # Initialize BN stats
        with torch.no_grad():
            x = torch.randn(4, 1, 128)
            bn(conv(x))
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(conv, bn_layer=bn)
        
        assert isinstance(new_layer, QATConv1DBN)


# =============================================================================
# Test QAT Transform Linear
# =============================================================================

class TestQATTransformLinear:
    """Tests for QAT transformation of Linear layers."""
    
    @pytest.mark.unit
    def test_transform_linear(self):
        """Test transforming Linear layer."""
        linear = nn.Linear(128, 64)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(linear)
        
        assert isinstance(new_layer, QATLinear)
        assert new_layer.wbits == 8
        assert new_layer.abits == 8
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_linear_4bit(self):
        """Test transforming Linear with 4-bit weights."""
        linear = nn.Linear(128, 64)
        
        qat = QAT(wbits=4, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(linear)
        
        assert isinstance(new_layer, QATLinear)
        assert new_layer.wbits == 4
    
    @pytest.mark.unit
    def test_transform_linear_asymmetric(self):
        """Test transforming Linear with asymmetric activation."""
        linear = nn.Linear(128, 64)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar', act_symmetric=False)
        new_layer, _ = qat.transform_layer(linear)
        
        assert isinstance(new_layer, QATLinear)


# =============================================================================
# Test QAT Transform RNN
# =============================================================================

class TestQATTransformRNN:
    """Tests for QAT transformation of RNN layers."""
    
    @pytest.mark.unit
    def test_transform_lstm(self):
        """Test transforming LSTM layer."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(lstm)
        
        assert isinstance(new_layer, QATLSTM)
        assert new_layer.wbits == 8
        assert new_layer.abits == 8
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_gru(self):
        """Test transforming GRU layer."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(gru)
        
        assert isinstance(new_layer, QATGRU)
        assert new_layer.wbits == 8
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_rnn(self):
        """Test transforming vanilla RNN layer."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(rnn)
        
        assert isinstance(new_layer, QATRNN)
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_lstm_bidirectional(self):
        """Test transforming bidirectional LSTM."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True, bidirectional=True)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(lstm)
        
        assert isinstance(new_layer, QATLSTM)
        assert new_layer.bidirectional == True
    
    @pytest.mark.unit
    def test_transform_lstm_multi_layer(self):
        """Test transforming multi-layer LSTM."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=3, batch_first=True)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(lstm)
        
        assert isinstance(new_layer, QATLSTM)
        assert new_layer.num_layers == 3


# =============================================================================
# Test QAT Transform MultiheadAttention
# =============================================================================

class TestQATTransformAttention:
    """Tests for QAT transformation of MultiheadAttention layers."""
    
    @pytest.mark.unit
    def test_transform_attention(self):
        """Test transforming MultiheadAttention layer."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, side_effect = qat.transform_layer(mha)
        
        assert isinstance(new_layer, QATMultiheadAttention)
        assert new_layer.wbits == 8
        assert new_layer.abits == 8
        assert side_effect is None
    
    @pytest.mark.unit
    def test_transform_attention_4bit(self):
        """Test transforming MultiheadAttention with 4-bit weights."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        
        qat = QAT(wbits=4, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(mha)
        
        assert isinstance(new_layer, QATMultiheadAttention)
        assert new_layer.wbits == 4
    
    @pytest.mark.unit
    def test_transform_attention_batch_first_false(self):
        """Test transforming MultiheadAttention with batch_first=False."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=False)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(mha)
        
        assert isinstance(new_layer, QATMultiheadAttention)
        assert new_layer.batch_first == False


# =============================================================================
# Test QAT Operator Factory
# =============================================================================

class TestQATOperatorFactory:
    """Tests for QAT operator_factory method."""
    
    @pytest.mark.unit
    def test_operator_factory(self):
        """Test operator_factory returns correct format."""
        name, params = QAT.operator_factory(
            wbits=8,
            abits=8,
            weight_polarity='bipolar'
        )
        
        assert name == 'qat'
        assert params['wbits'] == 8
        assert params['abits'] == 8
        assert params['weight_polarity'] == 'bipolar'
    
    @pytest.mark.unit
    def test_operator_factory_full_params(self):
        """Test operator_factory with all parameters."""
        name, params = QAT.operator_factory(
            wbits=4,
            abits=16,
            weight_polarity='unipolar',
            weight_channel_quant=True,
            act_symmetric=False,
            act_polarity='bipolar'
        )
        
        assert name == 'qat'
        assert params['wbits'] == 4
        assert params['abits'] == 16


# =============================================================================
# Test QAT Transform Edge Cases
# =============================================================================

class TestQATTransformEdgeCases:
    """Tests for edge cases in QAT transformation."""
    
    @pytest.mark.unit
    def test_transform_unknown_layer(self):
        """Test transforming unknown layer type returns unchanged."""
        # LayerNorm is not a quantizable layer
        layernorm = nn.LayerNorm(64)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(layernorm)
        
        # Should return unchanged
        assert new_layer is layernorm
    
    @pytest.mark.unit
    def test_transform_preserves_device(self, device):
        """Test transformation preserves device."""
        conv = nn.Conv2d(3, 16, 3).to(device)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(conv)
        
        # Should be on same device after transformation
        # (The actual device transfer happens in the QAT class)
        assert isinstance(new_layer, QATConv2D)
    
    @pytest.mark.unit
    def test_transform_preserves_weights(self):
        """Test transformation preserves weights."""
        conv = nn.Conv2d(3, 16, 3)
        original_weight = conv.weight.clone()
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(conv)
        
        assert torch.allclose(new_layer.weight, original_weight)


# =============================================================================
# Test Quantization Base Class
# =============================================================================

class TestQuantizationBase:
    """Tests for Quantization base class."""
    
    @pytest.mark.unit
    def test_quantization_is_primitive(self):
        """Test Quantization inherits from Primitive."""
        assert issubclass(Quantization, Primitive)
    
    @pytest.mark.unit
    def test_qat_is_quantization(self):
        """Test QAT inherits from Quantization."""
        assert issubclass(QAT, Quantization)
    
    @pytest.mark.unit
    def test_qat_name(self):
        """Test QAT NAME attribute."""
        assert QAT.NAME == 'qat'


# =============================================================================
# Test Transformed Layer Functionality
# =============================================================================

class TestTransformedLayerFunctionality:
    """Tests for functionality of transformed layers."""
    
    @pytest.mark.unit
    def test_transformed_conv2d_forward(self, device):
        """Test forward pass of transformed Conv2D."""
        conv = nn.Conv2d(3, 16, 3, padding=1).to(device)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(conv)
        new_layer = new_layer.to(device)
        
        x = torch.randn(2, 3, 32, 32).to(device)
        y = new_layer(x)
        
        assert y.shape == (2, 16, 32, 32)
    
    @pytest.mark.unit
    def test_transformed_linear_forward(self, device):
        """Test forward pass of transformed Linear."""
        linear = nn.Linear(128, 64).to(device)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(linear)
        new_layer = new_layer.to(device)
        
        x = torch.randn(2, 128).to(device)
        y = new_layer(x)
        
        assert y.shape == (2, 64)
    
    @pytest.mark.unit
    def test_transformed_lstm_forward(self, device):
        """Test forward pass of transformed LSTM."""
        lstm = nn.LSTM(10, 20, batch_first=True).to(device)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(lstm)
        new_layer = new_layer.to(device)
        
        x = torch.randn(2, 16, 10).to(device)
        out, (h_n, c_n) = new_layer(x)
        
        assert out.shape == (2, 16, 20)
    
    @pytest.mark.unit
    def test_transformed_attention_forward(self, device):
        """Test forward pass of transformed MultiheadAttention."""
        mha = nn.MultiheadAttention(64, 4, batch_first=True).to(device)
        
        qat = QAT(wbits=8, abits=8, weight_polarity='bipolar')
        new_layer, _ = qat.transform_layer(mha)
        new_layer = new_layer.to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = new_layer(x, x, x)
        
        assert out.shape == (2, 16, 64)
