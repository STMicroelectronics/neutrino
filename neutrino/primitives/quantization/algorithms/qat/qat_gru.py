###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Quantization-Aware Training support for GRU layers.

Two modes:
  - unroll=False (default): Wraps nn.GRU but injects quantized weights via
    torch._VF.gru (the same C++ dispatch nn.GRU uses internally). Quantizes
    input activations, weight_ih and weight_hh per layer/direction, and output
    activations per layer. Biases and hidden states remain FP32. Retains cuDNN
    acceleration.
  - unroll=True: Cell-by-cell unrolling, exported as plain ONNX ops. Fully integer: weights and
    every activation of the cell (projections, products and hidden state) have a learned scale,
    matching what ONNX Runtime quantizes (see qat_rnn_unrolled.py). Slower.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional

from .qat_base import QuantizedRNN, QATQuan_w, QATQuan_a_sym, QATQuan_a_asym
from .qat_rnn_unrolled import UnrolledRNNMixin


class QATGRU(UnrolledRNNMixin, QuantizedRNN):
    """
    Quantization-Aware Training GRU layer.

    When unroll=False (default):
        Uses torch._VF.gru directly so quantized weight tensors can be injected
        explicitly — the same pattern as F.conv2d(..., weight=quantized_weight).
        Quantizes: input activations, weight_ih and weight_hh (all layers /
        directions), and output activations per layer. Biases and hidden
        states stay FP32.

    When unroll=True:
        Replaces nn.GRU with manual cell-by-cell unrolling. Quantizes weight_ih and weight_hh
        and every activation of the cell, including the hidden state. Biases stay FP32 (they
        become int32 Gemm biases in the export).
    """

    rnn_type = 'gru'
    _gates = 3
    _cell_quantizer_names = ('gx', 'gh', 'ar', 'az', 'r', 'z', 'rhn', 'an', 'n', 'omz', 'a', 'b', 'h')

    def __init__(self, m: nn.GRU, wbits: int, abits: int,
                 act_symmetric: bool = True, polarity: str = 'bipolar',
                 channel_quant: bool = False, act_bipolar: bool = False,
                 unroll: bool = False):
        super().__init__()

        assert isinstance(m, nn.GRU), f"Expected nn.GRU, got {type(m)}"

        self.unroll = unroll

        # Copy GRU configuration
        self.input_size = m.input_size
        self.hidden_size = m.hidden_size
        self.num_layers = m.num_layers
        self.bias = m.bias
        self.batch_first = m.batch_first
        self.dropout = m.dropout
        self.bidirectional = m.bidirectional
        self.num_directions = 2 if m.bidirectional else 1

        # Quantization config
        self.wbits = wbits
        self.abits = abits
        self.polarity = polarity
        self.channel_quant = channel_quant
        self.act_bipolar = act_bipolar
        act_all_positive = not act_bipolar

        def _make_act_quantizer(all_positive=act_all_positive):
            if act_symmetric:
                return QATQuan_a_sym(bit=abits, all_positive=all_positive, per_channel=False)
            return QATQuan_a_asym(bit=abits, all_positive=all_positive, per_channel=False)

        # Input activation quantizer (shared by both modes)
        self.quan_a_fn = _make_act_quantizer()

        if self.unroll:
            self._init_unrolled(m, _make_act_quantizer)
            # Select the r, z part / the n part of a bias (see _split_biases).
            rz = torch.cat([torch.ones(2 * self.hidden_size), torch.zeros(self.hidden_size)])
            self.register_buffer('bias_mask_rz', rz, persistent=False)
            self.register_buffer('bias_mask_n', 1 - rz, persistent=False)
        else:
            # Wrapped mode: keep nn.GRU as the weight store; inject quantized
            # weights at forward time via torch._VF.gru (mirrors F.conv2d pattern).
            # torch._VF.gru is called once per layer so a per-layer output
            # activation quantizer can be applied between layers.
            self.rnn_module = m

            # Weight quantizers — one per weight_ih / weight_hh per layer / direction
            self.weight_quantizers = nn.ModuleDict()
            for layer in range(self.num_layers):
                for direction in range(self.num_directions):
                    suffix = '_reverse' if direction == 1 else ''
                    for wtype in ['weight_ih', 'weight_hh']:
                        name = f'{wtype}_l{layer}{suffix}'
                        w = getattr(m, name).detach()
                        self.weight_quantizers[name] = self._create_weight_quantizer(w)

            # Per-layer output activation quantizers
            self.quan_a_out_fns = nn.ModuleList([_make_act_quantizer() for _ in range(self.num_layers)])

    def _create_weight_quantizer(self, weight: Tensor) -> QATQuan_w:
        all_positive = (self.polarity != 'bipolar')
        quantizer = QATQuan_w(bit=self.wbits, all_positive=all_positive,
                              per_channel=self.channel_quant)
        quantizer.init_from(weight)
        return quantizer

    def _split_biases(self, layer: int, suffix: str):
        """b_hr and b_hz go to the input projection; b_hn stays in the recurrent one because the
        reset gate multiplies it: n = tanh(W_in x + b_in + r * (W_hn h + b_hn))."""
        if not self.bias:
            return None, None
        b_ih = self.biases[f'bias_ih_l{layer}{suffix}']
        b_hh = self.biases[f'bias_hh_l{layer}{suffix}']
        # Constant masks (buffers, so they follow .to(device)) fold into plain initializers in ONNX.
        return b_ih + b_hh * self.bias_mask_rz, b_hh * self.bias_mask_n

    def _initial_state(self, hx, idx: int, q, mode):
        if hx is None:
            return None  # zeros: the first step skips the recurrent terms
        return self._act(q['h'], hx[idx], mode)

    def _cell_step(self, gx_t: Tensor, h: Optional[Tensor], w_hh: Tensor, b_h: Optional[Tensor], q, mode):
        """One GRU step; every new tensor is fake-quantized with its own learned scale."""
        def A(name, value):
            return self._act(q[name], value, mode)

        x_r, x_z, x_n = self._gate_slices(gx_t)
        if h is None:
            r = A('r', torch.sigmoid(x_r))
            z = A('z', torch.sigmoid(x_z))
            if self.bias:
                x_n = A('an', x_n + A('rhn', r * b_h[2 * self.hidden_size:]))
            n = A('n', torch.tanh(x_n))
            return A('h', A('omz', 1 - z) * n)
        h_r, h_z, h_n = self._gate_slices(A('gh', F.linear(h, w_hh, b_h)))
        r = A('r', torch.sigmoid(A('ar', x_r + h_r)))
        z = A('z', torch.sigmoid(A('az', x_z + h_z)))
        n = A('n', torch.tanh(A('an', x_n + A('rhn', r * h_n))))
        return A('h', A('a', A('omz', 1 - z) * n) + A('b', z * h))

    @staticmethod
    def _state_output(state):
        return state

    @staticmethod
    def _final_states(states):
        return torch.stack(states)

    def _forward_unrolled(self, x: Tensor,
                          hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        return self._run_unrolled(x, hx)

    def _build_layer_params(self, layer: int, suffix: str = '') -> list:
        """Assemble the flat params list for a single layer/direction pair."""
        q_w_ih = self.weight_quantizers[f'weight_ih_l{layer}{suffix}'](
            getattr(self.rnn_module, f'weight_ih_l{layer}{suffix}')
        )
        q_w_hh = self.weight_quantizers[f'weight_hh_l{layer}{suffix}'](
            getattr(self.rnn_module, f'weight_hh_l{layer}{suffix}')
        )
        params = [q_w_ih, q_w_hh]
        if self.bias:
            params.append(getattr(self.rnn_module, f'bias_ih_l{layer}{suffix}'))
            params.append(getattr(self.rnn_module, f'bias_hh_l{layer}{suffix}'))
        return params

    def _forward_wrapped(self, x: Tensor,
                         hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """
        Forward pass mirroring the F.conv2d pattern:
            quantized_weight = quantizer(weight)
            output = F.conv2d(quantized_input, quantized_weight, ...)

        torch._VF.gru is called once per layer so that a per-layer output
        activation quantizer can be applied between layers (and after the last).
        FP32 master weights remain on self.rnn_module for the optimizer.

        torch._VF.gru signature (num_layers=1 per call):
            (input, hx, params, has_biases, num_layers, dropout, train,
             bidirectional, batch_first) -> (output, h_n)

        params flat list order per direction:
            [weight_ih, weight_hh, bias_ih, bias_hh]  (bias pair omitted if has_biases=False)
        """
        x = self.quan_a_fn(x)

        if hx is None:
            max_batch = x.size(0) if self.batch_first else x.size(1)
            hx = torch.zeros(self.num_layers * self.num_directions, max_batch,
                             self.hidden_size, dtype=x.dtype, device=x.device)

        h_n_list: list = []
        layer_input = x

        for layer in range(self.num_layers):
            # Slice the hidden state for this layer: shape (num_directions, B, H)
            h_layer = hx[layer * self.num_directions:(layer + 1) * self.num_directions]

            # Build params for all directions of this layer
            params: list = []
            if self.bidirectional:
                # _VF.gru with bidirectional=True expects params interleaved:
                # [fwd_w_ih, fwd_w_hh, (fwd biases), rev_w_ih, rev_w_hh, (rev biases)]
                params.extend(self._build_layer_params(layer, ''))
                params.extend(self._build_layer_params(layer, '_reverse'))
            else:
                params.extend(self._build_layer_params(layer, ''))

            # Run a single-layer _VF.gru call; dropout only between layers
            layer_output, h_out = torch._VF.gru(
                layer_input, h_layer, params,
                self.bias,
                1,                                              # num_layers = 1
                self.dropout if (self.training and layer < self.num_layers - 1) else 0.0,
                self.training,
                self.bidirectional,
                self.batch_first,
            )

            # Quantize the output of this layer
            layer_output = self.quan_a_out_fns[layer](layer_output)

            h_n_list.append(h_out)
            layer_input = layer_output

        # Reassemble full h_n: each element is (num_directions, B, H)
        h_n = torch.cat(h_n_list, dim=0)

        return layer_output, h_n

    def _forward(self, x: Tensor,
                 hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if self.unroll:
            return self._forward_unrolled(x, hx)
        return self._forward_wrapped(x, hx)

    def _prepare_for_export_manual(self):
        if not self._prepared_for_export_manual:
            self._set_export_thresholds()
            self._prepared_for_export_manual = True

    def _prepare_for_export_fakequant(self):
        if not self._prepared_for_export_fakequant:
            self._set_export_thresholds()
            self._prepared_for_export_fakequant = True

    def _forward_export_manual(self, x: Tensor,
                               hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if self.unroll:
            return self._run_unrolled(x, hx, mode='manual')
        return self._forward_wrapped_export(x, hx, mode='manual')

    def _forward_export_fakequant(self, x: Tensor,
                                  hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if self.unroll:
            return self._run_unrolled(x, hx, mode='fakequant')
        return self._forward_wrapped_export(x, hx, mode='fakequant')

    def _build_layer_params_export(self, layer: int, suffix: str, mode: str) -> list:
        """Assemble quantized params for a single layer/direction pair (export path)."""
        q_w_ih = getattr(self.weight_quantizers[f'weight_ih_l{layer}{suffix}'],
                         f'forward_export_{mode}')(
            getattr(self.rnn_module, f'weight_ih_l{layer}{suffix}')
        )
        q_w_hh = getattr(self.weight_quantizers[f'weight_hh_l{layer}{suffix}'],
                         f'forward_export_{mode}')(
            getattr(self.rnn_module, f'weight_hh_l{layer}{suffix}')
        )
        params = [q_w_ih, q_w_hh]
        if self.bias:
            params.append(getattr(self.rnn_module, f'bias_ih_l{layer}{suffix}'))
            params.append(getattr(self.rnn_module, f'bias_hh_l{layer}{suffix}'))
        return params

    def _forward_wrapped_export(self, x: Tensor,
                                hx: Optional[Tensor] = None,
                                mode: str = 'manual') -> Tuple[Tensor, Tensor]:
        """Export forward for wrapped mode — per-layer output quantization via
        forward_export_* on each quan_a_out_fns entry."""
        x = getattr(self.quan_a_fn, f'forward_export_{mode}')(x)

        if hx is None:
            max_batch = x.size(0) if self.batch_first else x.size(1)
            hx = torch.zeros(self.num_layers * self.num_directions, max_batch,
                             self.hidden_size, dtype=x.dtype, device=x.device)

        h_n_list: list = []
        layer_input = x

        for layer in range(self.num_layers):
            h_layer = hx[layer * self.num_directions:(layer + 1) * self.num_directions]

            params: list = []
            if self.bidirectional:
                params.extend(self._build_layer_params_export(layer, '', mode))
                params.extend(self._build_layer_params_export(layer, '_reverse', mode))
            else:
                params.extend(self._build_layer_params_export(layer, '', mode))

            layer_output, h_out = torch._VF.gru(
                layer_input, h_layer, params,
                self.bias,
                1,
                self.dropout if (self.training and layer < self.num_layers - 1) else 0.0,
                self.training,
                self.bidirectional,
                self.batch_first,
            )

            layer_output = getattr(self.quan_a_out_fns[layer], f'forward_export_{mode}')(layer_output)

            h_n_list.append(h_out)
            layer_input = layer_output

        h_n = torch.cat(h_n_list, dim=0)

        return layer_output, h_n

    @property
    def weights_nbits(self):
        return self.wbits

    @property
    def activations_nbits(self):
        return self.abits

    def extra_repr(self) -> str:
        return (f'input_size={self.input_size}, hidden_size={self.hidden_size}, '
                f'num_layers={self.num_layers}, bias={self.bias}, '
                f'batch_first={self.batch_first}, dropout={self.dropout}, '
                f'bidirectional={self.bidirectional}, wbits={self.wbits}, abits={self.abits}, '
                f'unroll={self.unroll}')
