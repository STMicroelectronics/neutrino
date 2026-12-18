###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Quantization-Aware Training support for vanilla RNN layers.

Two modes:
  - unroll=False (default): Wraps nn.RNN but injects quantized weights via
    torch._VF.rnn_tanh / torch._VF.rnn_relu (the same C++ dispatch nn.RNN uses
    internally). Quantizes input activations, weight_ih and weight_hh per
    layer/direction, and output activations per layer. Biases and hidden states
    remain FP32. Retains cuDNN acceleration.
  - unroll=True: Cell-by-cell unrolling, exported as plain ONNX ops. Fully integer: weights and
    every activation of the cell (projections, pre-activation and hidden state) have a learned scale,
    matching what ONNX Runtime quantizes (see qat_rnn_unrolled.py). Slower.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional

from .qat_base import QuantizedRNN, QATQuan_w, QATQuan_a_sym, QATQuan_a_asym
from .qat_rnn_unrolled import UnrolledRNNMixin


class QATRNN(UnrolledRNNMixin, QuantizedRNN):
    """
    Quantization-Aware Training vanilla RNN layer.

    When unroll=False (default):
        Uses torch._VF.rnn_tanh / torch._VF.rnn_relu directly so quantized
        weight tensors can be injected explicitly — the same pattern as
        F.conv2d(..., weight=quantized_weight).
        Quantizes: input activations, weight_ih and weight_hh (all layers /
        directions), and output activations per layer. Biases and hidden
        states stay FP32.

    When unroll=True:
        Replaces nn.RNN with manual cell-by-cell unrolling. Quantizes weight_ih and weight_hh
        and every activation of the cell, including the hidden state. Biases stay FP32 (they
        become int32 Gemm biases in the export).
    """

    rnn_type = 'rnn'
    _cell_quantizer_names = ('gx', 'gh', 'pre', 'h')

    def __init__(self, m: nn.RNN, wbits: int, abits: int,
                 act_symmetric: bool = True, polarity: str = 'bipolar',
                 channel_quant: bool = False, act_bipolar: bool = False,
                 unroll: bool = False):
        super().__init__()

        assert isinstance(m, nn.RNN), f"Expected nn.RNN, got {type(m)}"

        self.unroll = unroll

        # Copy RNN configuration
        self.input_size = m.input_size
        self.hidden_size = m.hidden_size
        self.num_layers = m.num_layers
        self.bias = m.bias
        self.batch_first = m.batch_first
        self.dropout = m.dropout
        self.bidirectional = m.bidirectional
        self.nonlinearity = m.nonlinearity
        self.num_directions = 2 if m.bidirectional else 1

        # Resolve the _VF dispatch function once — avoids a string comparison
        # on every forward call.  torch._VF.rnn_tanh / rnn_relu share the same
        # signature as torch._VF.gru so the wrapped forward works identically.
        if self.nonlinearity == 'tanh':
            self._vf_rnn_fn = torch._VF.rnn_tanh
        elif self.nonlinearity == 'relu':
            self._vf_rnn_fn = torch._VF.rnn_relu
        else:
            raise ValueError(f"Unknown nonlinearity: {self.nonlinearity}")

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
            # Activation function for unrolled cell
            if self.nonlinearity == 'tanh':
                self.activation = torch.tanh
            else:
                self.activation = torch.relu
        else:
            # Wrapped mode: keep nn.RNN as the weight store; inject quantized
            # weights at forward time via torch._VF.rnn_tanh / rnn_relu
            # (mirrors F.conv2d pattern).  Called once per layer so a per-layer
            # output activation quantizer can be applied between layers.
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

    def _initial_state(self, hx, idx: int, q, mode):
        if hx is None:
            return None  # zeros: the first step skips the recurrent term
        return self._act(q['h'], hx[idx], mode)

    def _cell_step(self, gx_t: Tensor, h: Optional[Tensor], w_hh: Tensor, b_h: Optional[Tensor], q, mode):
        """One RNN step; every new tensor is fake-quantized with its own learned scale."""
        pre = gx_t
        if h is not None:
            pre = self._act(q['pre'], gx_t + self._act(q['gh'], F.linear(h, w_hh, b_h), mode), mode)
        return self._act(q['h'], self.activation(pre), mode)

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

        torch._VF.rnn_tanh / rnn_relu is called once per layer so that a
        per-layer output activation quantizer can be applied between layers
        (and after the last).  FP32 master weights remain on self.rnn_module
        for the optimizer.

        torch._VF.rnn_tanh / rnn_relu signature (num_layers=1 per call):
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
                # _VF.rnn_* with bidirectional=True expects params interleaved:
                # [fwd_w_ih, fwd_w_hh, (fwd biases), rev_w_ih, rev_w_hh, (rev biases)]
                params.extend(self._build_layer_params(layer, ''))
                params.extend(self._build_layer_params(layer, '_reverse'))
            else:
                params.extend(self._build_layer_params(layer, ''))

            # Run a single-layer _VF call; dropout only between layers
            layer_output, h_out = self._vf_rnn_fn(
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

            layer_output, h_out = self._vf_rnn_fn(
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
                f'num_layers={self.num_layers}, nonlinearity={self.nonlinearity}, '
                f'bias={self.bias}, batch_first={self.batch_first}, '
                f'dropout={self.dropout}, bidirectional={self.bidirectional}, '
                f'wbits={self.wbits}, abits={self.abits}, unroll={self.unroll}')
