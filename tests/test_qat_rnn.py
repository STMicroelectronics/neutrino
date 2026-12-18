###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.algorithms.qat RNN modules.

Tests cover:
- QATLSTM creation and forward pass (wrapped and unrolled modes)
- QATGRU creation and forward pass (wrapped and unrolled modes)
- QATRNN creation and forward pass (wrapped and unrolled modes)
- Weight quantizer creation in wrapped mode
- Per-layer output quantizers (quan_a_out_fns) in wrapped mode
- Bidirectional and multi-layer variants
- Gradient flow through weight quantizers
- Export modes (manual and fakequant)
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat import QATLSTM, QATGRU, QATRNN


# =============================================================================
# Test QATLSTM Creation
# =============================================================================

class TestQATLSTMCreation:
    """Tests for QATLSTM creation and initialization."""

    @pytest.mark.unit
    def test_create_from_lstm_wrapped(self):
        """Test QATLSTM default (wrapped) mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert qat_lstm is not None
        assert qat_lstm.input_size == 10
        assert qat_lstm.hidden_size == 20
        assert qat_lstm.num_layers == 1
        assert qat_lstm.unroll is False
        assert hasattr(qat_lstm, 'rnn_module')
        assert hasattr(qat_lstm, 'quan_a_out_fns')

    @pytest.mark.unit
    def test_create_from_lstm_unrolled(self):
        """Test QATLSTM unrolled mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8, unroll=True)

        assert qat_lstm.unroll is True
        assert hasattr(qat_lstm, 'weight_quantizers')
        assert hasattr(qat_lstm, 'weights')

    @pytest.mark.unit
    def test_create_multi_layer(self):
        """Test QATLSTM with multiple layers."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=3, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert qat_lstm.num_layers == 3

    @pytest.mark.unit
    def test_create_bidirectional(self):
        """Test bidirectional QATLSTM."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=1,
                       batch_first=True, bidirectional=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert qat_lstm.bidirectional == True

    @pytest.mark.unit
    def test_rnn_type(self):
        """Test rnn_type attribute."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert qat_lstm.rnn_type == 'lstm'

    @pytest.mark.unit
    def test_wrapped_has_weight_quantizers(self):
        """Test that wrapped mode creates weight quantizers for all weight params."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert hasattr(qat_lstm, 'weight_quantizers')
        # 2 layers × 1 direction × 2 weights (ih, hh) = 4
        assert len(qat_lstm.weight_quantizers) == 4

    @pytest.mark.unit
    def test_wrapped_biases_stay_fp32(self):
        """Test that wrapped mode keeps biases in FP32 (no bias quantizers)."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=1, batch_first=True, bias=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        # Biases stay FP32 in wrapped mode — no bias_quantizers attribute
        assert not hasattr(qat_lstm, 'bias_quantizers')
        # But biases are still accessible via the rnn_module
        assert qat_lstm.rnn_module.bias is True

    @pytest.mark.unit
    def test_wrapped_has_per_layer_output_quantizers(self):
        """Test that wrapped mode has per-layer output quantizers (ModuleList)."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=3, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert hasattr(qat_lstm, 'quan_a_out_fns')
        assert isinstance(qat_lstm.quan_a_out_fns, nn.ModuleList)
        # One output quantizer per layer
        assert len(qat_lstm.quan_a_out_fns) == 3

    @pytest.mark.unit
    def test_wrapped_per_layer_quantizers_are_independent(self):
        """Test that per-layer output quantizers are independent instances."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        assert qat_lstm.quan_a_out_fns[0] is not qat_lstm.quan_a_out_fns[1]

    @pytest.mark.unit
    def test_wrapped_bidirectional_quantizer_count(self):
        """Test weight quantizer count for bidirectional LSTM."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2,
                       batch_first=True, bidirectional=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        # 2 layers × 2 directions × 2 weights = 8
        assert len(qat_lstm.weight_quantizers) == 8
        # Per-layer output quantizers: one per layer
        assert len(qat_lstm.quan_a_out_fns) == 2


# =============================================================================
# Test QATLSTM Forward Pass
# =============================================================================

class TestQATLSTMForward:
    """Tests for QATLSTM forward pass."""

    @pytest.mark.unit
    def test_forward_wrapped(self, device):
        """Test forward pass in wrapped (default) mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)
        assert c_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_unrolled(self, device):
        """Test forward pass in unrolled mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8, unroll=True).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)
        assert c_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_seq_first(self, device):
        """Test forward pass with batch_first=False."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=False).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(16, 2, 10).to(device)  # (seq, batch, features)
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (16, 2, 20)
        assert h_n.shape == (1, 2, 20)
        assert c_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_bidirectional(self, device):
        """Test forward pass with bidirectional."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True,
                       bidirectional=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 40)  # hidden * 2 for bidirectional
        assert h_n.shape == (2, 2, 20)   # num_directions * num_layers
        assert c_n.shape == (2, 2, 20)

    @pytest.mark.unit
    def test_forward_multi_layer(self, device):
        """Test forward pass with multiple layers."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=3,
                       batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (3, 2, 20)  # num_layers
        assert c_n.shape == (3, 2, 20)

    @pytest.mark.unit
    def test_forward_no_bias(self, device):
        """Test forward pass with bias=False."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True, bias=False).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)


# =============================================================================
# Test QATGRU Creation
# =============================================================================

class TestQATGRUCreation:
    """Tests for QATGRU creation and initialization."""

    @pytest.mark.unit
    def test_create_from_gru_wrapped(self):
        """Test QATGRU default (wrapped) mode."""
        gru = nn.GRU(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8)

        assert qat_gru is not None
        assert qat_gru.input_size == 10
        assert qat_gru.hidden_size == 20
        assert qat_gru.unroll is False
        assert hasattr(qat_gru, 'rnn_module')

    @pytest.mark.unit
    def test_create_from_gru_unrolled(self):
        """Test QATGRU unrolled mode."""
        gru = nn.GRU(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8, unroll=True)

        assert qat_gru.unroll is True
        assert hasattr(qat_gru, 'weight_quantizers')

    @pytest.mark.unit
    def test_create_multi_layer(self):
        """Test QATGRU with multiple layers."""
        gru = nn.GRU(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8)

        assert qat_gru.num_layers == 2

    @pytest.mark.unit
    def test_rnn_type(self):
        """Test rnn_type attribute."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8)

        assert qat_gru.rnn_type == 'gru'

    @pytest.mark.unit
    def test_wrapped_has_weight_quantizers(self):
        """Test that wrapped GRU has weight quantizers."""
        gru = nn.GRU(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8)

        assert hasattr(qat_gru, 'weight_quantizers')
        assert len(qat_gru.weight_quantizers) == 2  # weight_ih_l0, weight_hh_l0

    @pytest.mark.unit
    def test_wrapped_has_per_layer_output_quantizers(self):
        """Test that wrapped GRU has per-layer output quantizers."""
        gru = nn.GRU(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8)

        assert hasattr(qat_gru, 'quan_a_out_fns')
        assert isinstance(qat_gru.quan_a_out_fns, nn.ModuleList)
        assert len(qat_gru.quan_a_out_fns) == 2


# =============================================================================
# Test QATGRU Forward Pass
# =============================================================================

class TestQATGRUForward:
    """Tests for QATGRU forward pass."""

    @pytest.mark.unit
    def test_forward_wrapped(self, device):
        """Test forward pass in wrapped mode."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_gru = QATGRU(gru, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_gru(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_unrolled(self, device):
        """Test forward pass in unrolled mode."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_gru = QATGRU(gru, wbits=8, abits=8, unroll=True).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_gru(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_bidirectional(self, device):
        """Test forward pass with bidirectional."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True,
                     bidirectional=True).to(device)
        qat_gru = QATGRU(gru, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_gru(x)

        assert out.shape == (2, 16, 40)  # hidden * 2
        assert h_n.shape == (2, 2, 20)

    @pytest.mark.unit
    def test_forward_no_bias(self, device):
        """Test forward pass with bias=False."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True, bias=False).to(device)
        qat_gru = QATGRU(gru, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_gru(x)

        assert out.shape == (2, 16, 20)


# =============================================================================
# Test QATRNN Creation
# =============================================================================

class TestQATRNNCreation:
    """Tests for QATRNN creation and initialization."""

    @pytest.mark.unit
    def test_create_from_rnn_wrapped(self):
        """Test QATRNN default (wrapped) mode."""
        rnn = nn.RNN(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8)

        assert qat_rnn is not None
        assert qat_rnn.input_size == 10
        assert qat_rnn.hidden_size == 20
        assert qat_rnn.unroll is False
        assert hasattr(qat_rnn, 'rnn_module')

    @pytest.mark.unit
    def test_create_from_rnn_unrolled(self):
        """Test QATRNN unrolled mode."""
        rnn = nn.RNN(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8, unroll=True)

        assert qat_rnn.unroll is True
        assert hasattr(qat_rnn, 'weight_quantizers')

    @pytest.mark.unit
    def test_rnn_type(self):
        """Test rnn_type attribute."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8)

        assert qat_rnn.rnn_type == 'rnn'

    @pytest.mark.unit
    def test_wrapped_has_weight_quantizers(self):
        """Test that wrapped RNN has weight quantizers."""
        rnn = nn.RNN(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8)

        assert hasattr(qat_rnn, 'weight_quantizers')
        assert len(qat_rnn.weight_quantizers) == 2

    @pytest.mark.unit
    def test_wrapped_has_per_layer_output_quantizers(self):
        """Test that wrapped RNN has per-layer output quantizers."""
        rnn = nn.RNN(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8)

        assert hasattr(qat_rnn, 'quan_a_out_fns')
        assert isinstance(qat_rnn.quan_a_out_fns, nn.ModuleList)
        assert len(qat_rnn.quan_a_out_fns) == 2


# =============================================================================
# Test QATRNN Forward Pass
# =============================================================================

class TestQATRNNForward:
    """Tests for QATRNN forward pass."""

    @pytest.mark.unit
    def test_forward_wrapped(self, device):
        """Test forward pass in wrapped mode."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_rnn(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_unrolled(self, device):
        """Test forward pass in unrolled mode."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8, unroll=True).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_rnn(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_forward_tanh(self, device):
        """Test forward pass with tanh nonlinearity."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True,
                     nonlinearity='tanh').to(device)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_rnn(x)

        assert out.shape == (2, 16, 20)

    @pytest.mark.unit
    def test_forward_relu(self, device):
        """Test forward pass with relu nonlinearity."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True,
                     nonlinearity='relu').to(device)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, h_n = qat_rnn(x)

        assert out.shape == (2, 16, 20)


# =============================================================================
# Test RNN Bit Widths
# =============================================================================

class TestRNNBitWidths:
    """Tests for different bit width configurations."""

    @pytest.mark.unit
    def test_lstm_4bit_weights(self, device):
        """Test LSTM with 4-bit weights."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=4, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, _ = qat_lstm(x)

        assert out.shape == (2, 16, 20)
        assert qat_lstm.wbits == 4

    @pytest.mark.unit
    def test_gru_4bit_weights(self, device):
        """Test GRU with 4-bit weights."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_gru = QATGRU(gru, wbits=4, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, _ = qat_gru(x)

        assert out.shape == (2, 16, 20)
        assert qat_gru.wbits == 4


# =============================================================================
# Test RNN Gradient Flow
# =============================================================================

class TestRNNGradients:
    """Tests for gradient flow through RNN modules."""

    @pytest.mark.unit
    def test_lstm_gradient_flow_wrapped(self, device):
        """Test gradients flow through LSTM (wrapped mode) including weight quantizers."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10, device=device, requires_grad=True)
        out, (h_n, c_n) = qat_lstm(x)
        loss = out.sum() + h_n.sum() + c_n.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

        # Weight quantizer step sizes should get gradients
        for name, quantizer in qat_lstm.weight_quantizers.items():
            assert quantizer.s.grad is not None, f"No gradient for weight quantizer {name}"

    @pytest.mark.unit
    def test_lstm_gradient_flow_unrolled(self, device):
        """Test gradients flow through LSTM (unrolled mode)."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8, unroll=True).to(device)

        x = torch.randn(2, 16, 10, device=device, requires_grad=True)
        out, _ = qat_lstm(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    @pytest.mark.unit
    def test_gru_gradient_flow(self, device):
        """Test gradients flow through GRU including weight quantizers."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_gru = QATGRU(gru, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10, device=device, requires_grad=True)
        out, h_n = qat_gru(x)
        loss = out.sum() + h_n.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

        # Weight quantizer step sizes should get gradients
        for name, quantizer in qat_gru.weight_quantizers.items():
            assert quantizer.s.grad is not None, f"No gradient for weight quantizer {name}"

    @pytest.mark.unit
    def test_rnn_gradient_flow(self, device):
        """Test gradients flow through RNN including weight quantizers."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10, device=device, requires_grad=True)
        out, h_n = qat_rnn(x)
        loss = out.sum() + h_n.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

        for name, quantizer in qat_rnn.weight_quantizers.items():
            assert quantizer.s.grad is not None, f"No gradient for weight quantizer {name}"

    @pytest.mark.unit
    def test_lstm_output_quantizer_gradient(self, device):
        """Test gradients flow through per-layer output quantizers in wrapped LSTM."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        out, _ = qat_lstm(x)
        loss = out.sum()
        loss.backward()

        for i, q in enumerate(qat_lstm.quan_a_out_fns):
            assert q.s.grad is not None, f"No gradient for output quantizer layer {i}"


# =============================================================================
# Test unrolled cells against PyTorch
# =============================================================================

class TestUnrolledMatchesTorch:
    """At 16 bits the fully quantized unrolled cells must compute what nn.LSTM/GRU/RNN compute."""

    @pytest.mark.unit
    @pytest.mark.parametrize("kind", ["lstm", "gru", "rnn"])
    @pytest.mark.parametrize("layers,bidirectional,bias,with_state", [
        (1, False, True, False), (2, True, True, True), (2, False, False, True), (1, True, False, False),
    ])
    def test_unrolled_matches_torch(self, kind, layers, bidirectional, bias, with_state):
        torch.manual_seed(0)
        cls, qcls = {"lstm": (nn.LSTM, QATLSTM), "gru": (nn.GRU, QATGRU), "rnn": (nn.RNN, QATRNN)}[kind]
        ref = cls(3, 5, num_layers=layers, bidirectional=bidirectional, bias=bias, batch_first=True)
        qat = qcls(ref, wbits=16, abits=16, act_bipolar=True, unroll=True).eval()
        x = torch.randn(2, 7, 3)
        n = layers * (2 if bidirectional else 1)
        state = None
        if with_state:
            state = (torch.randn(n, 2, 5) * .5, torch.randn(n, 2, 5) * .5) if kind == "lstm" else torch.randn(n, 2, 5) * .5
        with torch.no_grad():
            qat(x, state)  # initializes the activation scales
            out, qat_state = qat(x, state)
            ref_out, ref_state = ref(x, state)
        torch.testing.assert_close(out, ref_out, atol=3e-2, rtol=0)
        for a, b in zip(*(s if kind == "lstm" else (s,) for s in (qat_state, ref_state))):
            torch.testing.assert_close(a, b, atol=3e-2, rtol=0)


# =============================================================================
# Test RNN Export Modes
# =============================================================================

class TestRNNExport:
    """Tests for export modes (manual and fakequant)."""

    @pytest.mark.unit
    def test_lstm_export_manual_wrapped(self, device):
        """Test LSTM wrapped mode export with manual mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        # Run a training forward to initialize quantizers
        x = torch.randn(2, 16, 10).to(device)
        _ = qat_lstm(x)

        # Prepare and run export
        qat_lstm.prepare_for_export_manual()
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_lstm_export_fakequant_wrapped(self, device):
        """Test LSTM wrapped mode export with fakequant mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        _ = qat_lstm(x)

        qat_lstm.prepare_for_export_fakequant()
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)

    @pytest.mark.unit
    def test_lstm_export_manual_unrolled(self, device):
        """Test LSTM unrolled mode export with manual mode."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8, unroll=True).to(device)

        x = torch.randn(2, 16, 10).to(device)
        _ = qat_lstm(x)

        qat_lstm.prepare_for_export_manual()
        out, (h_n, c_n) = qat_lstm(x)

        assert out.shape == (2, 16, 20)

    @pytest.mark.unit
    def test_gru_export_manual_wrapped(self, device):
        """Test GRU wrapped mode export with manual mode."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_gru = QATGRU(gru, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        _ = qat_gru(x)

        qat_gru.prepare_for_export_manual()
        out, h_n = qat_gru(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_rnn_export_manual_wrapped(self, device):
        """Test RNN wrapped mode export with manual mode."""
        rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_rnn = QATRNN(rnn, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        _ = qat_rnn(x)

        qat_rnn.prepare_for_export_manual()
        out, h_n = qat_rnn(x)

        assert out.shape == (2, 16, 20)
        assert h_n.shape == (1, 2, 20)

    @pytest.mark.unit
    def test_export_idempotent(self, device):
        """Test that calling prepare_for_export twice doesn't break anything."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True).to(device)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8).to(device)

        x = torch.randn(2, 16, 10).to(device)
        _ = qat_lstm(x)

        qat_lstm.prepare_for_export_manual()
        qat_lstm.prepare_for_export_manual()  # second call should be safe
        out, _ = qat_lstm(x)

        assert out.shape == (2, 16, 20)


# =============================================================================
# Test RNN dlrt_format
# =============================================================================

class TestRNNDlrtFormat:
    """Tests for dlrt_format method."""

    @pytest.mark.unit
    def test_lstm_dlrt_format(self):
        """Test LSTM dlrt_format."""
        lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
        qat_lstm = QATLSTM(lstm, wbits=8, abits=8)

        dlrt = qat_lstm.dlrt_format()

        assert dlrt['input_size'] == 10
        assert dlrt['hidden_size'] == 20
        assert dlrt['num_layers'] == 2
        assert dlrt['rnn_type'] == 'lstm'

    @pytest.mark.unit
    def test_gru_dlrt_format(self):
        """Test GRU dlrt_format."""
        gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True)
        qat_gru = QATGRU(gru, wbits=8, abits=8)

        dlrt = qat_gru.dlrt_format()

        assert dlrt['input_size'] == 10
        assert dlrt['hidden_size'] == 20
        assert dlrt['rnn_type'] == 'gru'


# =============================================================================
# Test RNN in Model Context
# =============================================================================

class TestRNNInModel:
    """Tests for RNN in model context."""

    @pytest.mark.unit
    def test_lstm_in_classifier_wrapped(self, device):
        """Test LSTM in a classifier model (wrapped mode)."""
        class LSTMClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(10, 20, batch_first=True)
                self.fc = nn.Linear(20, 5)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        model = LSTMClassifier().to(device)

        # Manually quantize LSTM (wrapped mode)
        qat_lstm = QATLSTM(model.lstm, wbits=8, abits=8).to(device)
        model.lstm = qat_lstm

        x = torch.randn(2, 16, 10).to(device)
        y = model(x)

        assert y.shape == (2, 5)

    @pytest.mark.unit
    def test_lstm_in_classifier_unrolled(self, device):
        """Test LSTM in a classifier model (unrolled mode)."""
        class LSTMClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(10, 20, batch_first=True)
                self.fc = nn.Linear(20, 5)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        model = LSTMClassifier().to(device)

        # Manually quantize LSTM (unrolled mode)
        qat_lstm = QATLSTM(model.lstm, wbits=8, abits=8, unroll=True).to(device)
        model.lstm = qat_lstm

        x = torch.randn(2, 16, 10).to(device)
        y = model(x)

        assert y.shape == (2, 5)

    @pytest.mark.unit
    def test_gru_in_classifier(self, device):
        """Test GRU in a classifier model."""
        class GRUClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(10, 20, batch_first=True)
                self.fc = nn.Linear(20, 5)

            def forward(self, x):
                out, _ = self.gru(x)
                return self.fc(out[:, -1, :])

        model = GRUClassifier().to(device)

        # Manually quantize GRU
        qat_gru = QATGRU(model.gru, wbits=8, abits=8).to(device)
        model.gru = qat_gru

        x = torch.randn(2, 16, 10).to(device)
        y = model(x)

        assert y.shape == (2, 5)
