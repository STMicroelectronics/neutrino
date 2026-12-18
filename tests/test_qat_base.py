###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.algorithms.qat.qat_base module.

Tests cover:
- Quantizer classes (QATQuan_w, QATQuan_a_sym, QATQuan_a_asym)
- Base quantized module classes
- Export modes
- Utility functions
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat.qat_base import (
    QATQuan_w, QATQuan_a_sym, QATQuan_a_asym,
    QuantizedModule, QuantizedConv2D, QuantizedConv1D, QuantizedConv2D_,
    QuantizedRNN, QuantizedMultiheadAttention,
    ExportMode, isquantized, grad_scale, round_pass
)
from neutrino.primitives.quantization.algorithms.qat import QATConv2D, QATLinear


# =============================================================================
# Test ExportMode Enum
# =============================================================================

class TestExportMode:
    """Tests for ExportMode enum."""
    
    @pytest.mark.unit
    def test_export_mode_values(self):
        """Test ExportMode enum values."""
        assert ExportMode.MANUAL_EXPORT.value == "manual"
        assert ExportMode.FAKE_QUANT_EXPORT.value == "fake"
    
    @pytest.mark.unit
    def test_export_mode_members(self):
        """Test ExportMode enum has expected members."""
        assert hasattr(ExportMode, 'MANUAL_EXPORT')
        assert hasattr(ExportMode, 'FAKE_QUANT_EXPORT')


# =============================================================================
# Test Utility Functions
# =============================================================================

class TestUtilityFunctions:
    """Tests for utility functions."""
    
    @pytest.mark.unit
    def test_grad_scale(self):
        """Test grad_scale function."""
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        scale = 0.5
        result = grad_scale(x, scale)
        
        # Forward should be unchanged
        assert torch.allclose(result, x)
        
        # Backward should scale gradients
        result.sum().backward()
        assert x.grad is not None
    
    @pytest.mark.unit
    def test_round_pass(self):
        """Test round_pass function (straight-through estimator)."""
        x = torch.tensor([1.2, 2.7, 3.5], requires_grad=True)
        result = round_pass(x)
        
        # Forward should round
        expected = torch.tensor([1.0, 3.0, 4.0])
        assert torch.allclose(result, expected)
        
        # Backward should pass through
        result.sum().backward()
        assert x.grad is not None
        assert torch.allclose(x.grad, torch.ones_like(x))
    
    @pytest.mark.unit
    def test_isquantized_true(self):
        """Test isquantized returns True for quantized modules."""
        # Create a simple quantized module
        conv = nn.Conv2d(3, 16, 3)
        from neutrino.primitives.quantization.algorithms.qat import QATConv2D
        qat_conv = QATConv2D(conv, wbits=8, abits=8)
        
        assert isquantized(qat_conv) == True
    
    @pytest.mark.unit
    def test_isquantized_false(self):
        """Test isquantized returns False for regular modules."""
        conv = nn.Conv2d(3, 16, 3)
        linear = nn.Linear(64, 32)
        
        assert isquantized(conv) == False
        assert isquantized(linear) == False


# =============================================================================
# Test QATQuan_w (Weight Quantizer)
# =============================================================================

class TestQATQuanW:
    """Tests for weight quantizer."""
    
    @pytest.mark.unit
    def test_init_bipolar(self):
        """Test initialization with bipolar mode."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=False)
        
        assert quan.bit == 8
        assert quan.all_positive == False
        assert quan.per_channel == False
        assert quan.thd_neg == -128
        assert quan.thd_pos == 127
    
    @pytest.mark.unit
    def test_init_unipolar(self):
        """Test initialization with unipolar mode."""
        quan = QATQuan_w(bit=8, all_positive=True, per_channel=False)
        
        assert quan.thd_neg == 0
        assert quan.thd_pos == 255
    
    @pytest.mark.unit
    def test_init_4bit(self):
        """Test initialization with 4-bit quantization."""
        quan = QATQuan_w(bit=4, all_positive=False, per_channel=False)
        
        assert quan.thd_neg == -8
        assert quan.thd_pos == 7
    
    @pytest.mark.unit
    def test_forward_initializes_scale(self):
        """Test that forward pass initializes scale parameter."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=False)
        
        assert quan.init_state == 0
        
        x = torch.randn(16, 3, 3, 3)
        _ = quan(x)
        
        assert quan.init_state == 1
    
    @pytest.mark.unit
    def test_forward_output_shape(self):
        """Test forward pass preserves shape."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(16, 3, 3, 3)
        y = quan(x)
        
        assert y.shape == x.shape
    
    @pytest.mark.unit
    def test_forward_gradient_flow(self):
        """Test gradients flow through quantizer."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(16, 3, 3, 3, requires_grad=True)
        y = quan(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
    
    @pytest.mark.unit
    def test_per_channel_quantization(self):
        """Test per-channel quantization."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=True)
        
        x = torch.randn(16, 3, 3, 3)
        y = quan(x)
        
        assert y.shape == x.shape
    
    @pytest.mark.unit
    def test_set_thresholds(self):
        """Test set_thresholds method."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=False)
        
        # Change to 4-bit for export
        quan.set_thresholds(export_bit=4)
        
        assert quan.thd_neg == -8
        assert quan.thd_pos == 7
    
    @pytest.mark.unit
    def test_extra_repr(self):
        """Test extra_repr method."""
        quan = QATQuan_w(bit=8, all_positive=False, per_channel=False)
        
        assert quan.extra_repr() == "8"


# =============================================================================
# Test QATQuan_a_sym (Symmetric Activation Quantizer)
# =============================================================================

class TestQATQuanASym:
    """Tests for symmetric activation quantizer."""
    
    @pytest.mark.unit
    def test_init(self):
        """Test initialization."""
        quan = QATQuan_a_sym(bit=8, all_positive=False, per_channel=False)
        
        assert quan.bit == 8
        assert quan.all_positive == False
        assert quan.thd_neg == -128
        assert quan.thd_pos == 127
    
    @pytest.mark.unit
    def test_forward_output_shape(self):
        """Test forward pass preserves shape."""
        quan = QATQuan_a_sym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32)
        y = quan(x)
        
        assert y.shape == x.shape
    
    @pytest.mark.unit
    def test_forward_gradient_flow(self):
        """Test gradients flow through quantizer."""
        quan = QATQuan_a_sym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32, requires_grad=True)
        y = quan(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
    
    @pytest.mark.unit
    def test_export_manual(self):
        """Test forward_export_manual method."""
        quan = QATQuan_a_sym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32)
        _ = quan(x)  # Initialize
        y = quan.forward_export_manual(x, export_bit=8)
        
        assert y.shape == x.shape
    
    @pytest.mark.unit
    def test_export_fakequant(self):
        """Test forward_export_fakequant method."""
        quan = QATQuan_a_sym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32)
        _ = quan(x)  # Initialize
        y = quan.forward_export_fakequant(x, export_bit=8)
        
        assert y.shape == x.shape


# =============================================================================
# Test QATQuan_a_asym (Asymmetric Activation Quantizer)
# =============================================================================

class TestQATQuanAAsym:
    """Tests for asymmetric activation quantizer."""
    
    @pytest.mark.unit
    def test_init(self):
        """Test initialization."""
        quan = QATQuan_a_asym(bit=8, all_positive=False, per_channel=False)
        
        assert quan.bit == 8
        assert hasattr(quan, 'z')  # zero point
    
    @pytest.mark.unit
    def test_forward_output_shape(self):
        """Test forward pass preserves shape."""
        quan = QATQuan_a_asym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32)
        y = quan(x)
        
        assert y.shape == x.shape
    
    @pytest.mark.unit
    def test_forward_gradient_flow(self):
        """Test gradients flow through quantizer."""
        quan = QATQuan_a_asym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32, requires_grad=True)
        y = quan(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
    
    @pytest.mark.unit
    def test_zero_point_learned(self):
        """Test that zero point is learnable."""
        quan = QATQuan_a_asym(bit=8, all_positive=False, per_channel=False)
        
        x = torch.randn(2, 16, 32, 32) + 5.0  # Offset data
        _ = quan(x)
        
        # Zero point should be initialized
        assert quan.init_state == 1


# =============================================================================
# Test degenerate (zero / negative) learned scales
# =============================================================================

class TestDegenerateScale:
    """A learned scale that reaches zero or goes negative must not produce NaN or a flipped grid."""

    @pytest.mark.unit
    @pytest.mark.parametrize("quan_cls", [QATQuan_w, QATQuan_a_sym])
    @pytest.mark.parametrize("per_channel", [False, True])
    def test_all_zero_first_batch_stays_finite(self, quan_cls, per_channel):
        # An all-zero first batch (dead ReLU, pruned weights) initialises s to exactly 0.
        quan = quan_cls(bit=8, all_positive=False, per_channel=per_channel)
        x = torch.zeros(4, 3, 3, 3, requires_grad=True)
        y = quan(x)
        y.sum().backward()

        assert torch.equal(quan.s.detach(), torch.zeros_like(quan.s))
        assert torch.isfinite(y).all()
        assert torch.isfinite(quan.s.grad).all()

    @pytest.mark.unit
    @pytest.mark.parametrize("quan_cls", [QATQuan_w, QATQuan_a_sym, QATQuan_a_asym])
    @pytest.mark.parametrize("bad_scale", [0.0, -0.05])
    def test_per_tensor_scale_is_clamped(self, quan_cls, bad_scale):
        quan = quan_cls(bit=8, all_positive=True, per_channel=False)
        quan.init_state = 1
        quan.s.data = torch.tensor(bad_scale)
        x = torch.rand(2, 4, 8, 8, requires_grad=True)
        y = quan(x)
        y.sum().backward()

        assert torch.isfinite(y).all()
        assert torch.isfinite(quan.s.grad).all()
        # Clamped to 1e-8, every positive input saturates at thd_pos * 1e-8 instead of sign-flipping to 0.
        assert (y >= 0).all()
        assert y.max() > 0

    @pytest.mark.unit
    @pytest.mark.parametrize("quan_cls", [QATQuan_w, QATQuan_a_sym, QATQuan_a_asym])
    @pytest.mark.parametrize("bit", [8, 16])
    @pytest.mark.parametrize("bad_scale", [0.0, -0.05])
    def test_per_tensor_export_fakequant_with_bad_scale(self, quan_cls, bit, bad_scale):
        # torch.fake_quantize_* silently zeroes the whole tensor for a non-positive scale.
        quan = quan_cls(bit=bit, all_positive=True, per_channel=False)
        quan.init_state = 1
        quan.s.data = torch.tensor(bad_scale)
        y = quan.forward_export_fakequant(torch.rand(2, 4, 8, 8))

        assert torch.isfinite(y).all()
        assert y.max() > 0


# =============================================================================
# Test QuantizedModule Base Class
# =============================================================================

class TestQuantizedModule:
    """Tests for QuantizedModule base class."""
    
    @pytest.mark.unit
    def test_init(self):
        """Test initialization."""
        class TestModule(QuantizedModule):
            @property
            def weights_nbits(self):
                return 8
            
            @property
            def activations_nbits(self):
                return 8
            
            def _prepare_for_export_manual(self):
                pass
            
            def _prepare_for_export_fakequant(self):
                pass
            
            def _forward(self, x):
                return x
        
        module = TestModule()
        
        assert module._prepared_for_export_manual == False
        assert module._prepared_for_export_fakequant == False
        assert module.export_mode == False
    
    @pytest.mark.unit
    def test_export_mode_property(self):
        """Test export_mode property."""
        class TestModule(QuantizedModule):
            @property
            def weights_nbits(self):
                return 8
            
            @property
            def activations_nbits(self):
                return 8
            
            def _prepare_for_export_manual(self):
                pass
            
            def _prepare_for_export_fakequant(self):
                pass
            
            def _forward(self, x):
                return x
        
        module = TestModule()
        
        assert module.export_mode == False
        
        module._prepared_for_export_manual = True
        assert module.export_mode == True


# =============================================================================
# Test QuantizedRNN Base Class
# =============================================================================

class TestQuantizedRNN:
    """Tests for QuantizedRNN base class."""
    
    @pytest.mark.unit
    def test_dlrt_format(self):
        """Test dlrt_format method."""
        class TestRNN(QuantizedRNN):
            rnn_type = 'lstm'
            
            def __init__(self):
                super().__init__()
                self.input_size = 10
                self.hidden_size = 20
                self.num_layers = 1
                self.bidirectional = False
            
            @property
            def weights_nbits(self):
                return 8
            
            @property
            def activations_nbits(self):
                return 8
            
            def _prepare_for_export_manual(self):
                pass
            
            def _prepare_for_export_fakequant(self):
                pass
            
            def _forward(self, x):
                return x
        
        rnn = TestRNN()
        dlrt = rnn.dlrt_format()
        
        assert dlrt['input_size'] == 10
        assert dlrt['hidden_size'] == 20
        assert dlrt['rnn_type'] == 'lstm'


# =============================================================================
# Test QuantizedMultiheadAttention Base Class
# =============================================================================

class TestQuantizedMultiheadAttention:
    """Tests for QuantizedMultiheadAttention base class."""
    
    @pytest.mark.unit
    def test_dlrt_format(self):
        """Test dlrt_format method."""
        class TestMHA(QuantizedMultiheadAttention):
            def __init__(self):
                super().__init__()
                self.embed_dim = 64
                self.num_heads = 4
                self.head_dim = 16
                self.batch_first = True
            
            @property
            def weights_nbits(self):
                return 8
            
            @property
            def activations_nbits(self):
                return 8
            
            def _prepare_for_export_manual(self):
                pass
            
            def _prepare_for_export_fakequant(self):
                pass
            
            def _forward(self, x):
                return x
        
        mha = TestMHA()
        dlrt = mha.dlrt_format()
        
        assert dlrt['embed_dim'] == 64
        assert dlrt['num_heads'] == 4
        assert dlrt['batch_first'] == True
