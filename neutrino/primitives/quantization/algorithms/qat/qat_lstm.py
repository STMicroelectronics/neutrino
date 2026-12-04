###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Quantization-Aware Training support for LSTM layers.

Two modes:
  - unroll=False (default): Wraps nn.LSTM but injects quantized weights via
    torch._VF.lstm (the same C++ dispatch nn.LSTM uses internally). Quantizes
    input activations, weight_ih and weight_hh per layer/direction, and output
    activations. Biases and hidden/cell states remain FP32. Retains cuDNN
    acceleration.
  - unroll=True: Cell-by-cell unrolling with quantized weights (LSQ) and FP32
    hidden/cell states. Slower but gives full control over the forward pass.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple, Optional

from .qat_base import QuantizedRNN, QATQuan_w, QATQuan_a_sym, QATQuan_a_asym


class QATLSTM(QuantizedRNN):
    """
    Quantization-Aware Training LSTM layer.

    When unroll=False (default):
        Uses torch._VF.lstm directly so quantized weight tensors can be injected
        explicitly — the same pattern as F.conv2d(..., weight=quantized_weight).
        Quantizes: input activations, weight_ih and weight_hh (all layers /
        directions), and output activations per layer. Biases and hidden/cell
        states stay FP32.

    When unroll=True:
        Replaces nn.LSTM with manual cell-by-cell unrolling.
        Quantizes weight_ih and weight_hh using LSQ.
        Hidden and cell states remain in FP32.
    """

    rnn_type = 'lstm'

    def __init__(self, m: nn.LSTM, wbits: int, abits: int,
                 act_symmetric: bool = True, polarity: str = 'bipolar',
                 channel_quant: bool = False, act_bipolar: bool = False,
                 unroll: bool = False):
        super().__init__()

        assert isinstance(m, nn.LSTM), f"Expected nn.LSTM, got {type(m)}"

        self.unroll = unroll

        # Copy LSTM configuration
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

        # Input activation quantizer (shared by both modes)
        if act_symmetric:
            self.quan_a_fn = QATQuan_a_sym(bit=abits, all_positive=act_all_positive, per_channel=False)
        else:
            self.quan_a_fn = QATQuan_a_asym(bit=abits, all_positive=act_all_positive, per_channel=False)

        if self.unroll:
            # Unrolled mode: extract weights into ParameterDict and create per-weight quantizers
            self.weight_quantizers = nn.ModuleDict()
            self.weights = nn.ParameterDict()
            self.biases = nn.ParameterDict() if self.bias else None

            for layer in range(self.num_layers):
                for direction in range(self.num_directions):
                    suffix = '_reverse' if direction == 1 else ''

                    for wtype in ['weight_ih', 'weight_hh']:
                        name = f'{wtype}_l{layer}{suffix}'
                        w = getattr(m, name).detach().clone()
                        self.weights[name] = nn.Parameter(w)
                        self.weight_quantizers[name] = self._create_weight_quantizer(w)

                    if self.bias:
                        for btype in ['bias_ih', 'bias_hh']:
                            name = f'{btype}_l{layer}{suffix}'
                            self.biases[name] = nn.Parameter(getattr(m, name).detach().clone())
        else:
            # Wrapped mode: keep nn.LSTM as the weight store; inject quantized
            # weights at forward time via torch._VF.lstm (mirrors F.conv2d pattern).
            # torch._VF.lstm is called once per layer so a per-layer output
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
            def _make_out_quantizer():
                if act_symmetric:
                    return QATQuan_a_sym(bit=abits, all_positive=act_all_positive, per_channel=False)
                return QATQuan_a_asym(bit=abits, all_positive=act_all_positive, per_channel=False)

            self.quan_a_out_fns = nn.ModuleList([_make_out_quantizer() for _ in range(self.num_layers)])

    def _create_weight_quantizer(self, weight: Tensor) -> QATQuan_w:
        all_positive = (self.polarity != 'bipolar')
        quantizer = QATQuan_w(bit=self.wbits, all_positive=all_positive,
                              per_channel=self.channel_quant)
        quantizer.init_from(weight)
        return quantizer

    def _quantize_weight(self, name: str) -> Tensor:
        """Used by unrolled mode: quantize from ParameterDict."""
        return self.weight_quantizers[name](self.weights[name])

    def _lstm_cell(self, x: Tensor, hx: Tuple[Tensor, Tensor],
                   w_ih: Tensor, w_hh: Tensor,
                   b_ih: Optional[Tensor], b_hh: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """Single LSTM cell step with quantized weights."""
        h_prev, c_prev = hx
        H = self.hidden_size

        gates = torch.mm(x, w_ih.t())
        if b_ih is not None:
            gates = gates + b_ih
        gates = gates + torch.mm(h_prev, w_hh.t())
        if b_hh is not None:
            gates = gates + b_hh

        i_gate = torch.sigmoid(gates[:, 0:H])
        f_gate = torch.sigmoid(gates[:, H:2*H])
        g_gate = torch.tanh(gates[:, 2*H:3*H])
        o_gate = torch.sigmoid(gates[:, 3*H:4*H])

        c_next = f_gate * c_prev + i_gate * g_gate
        h_next = o_gate * torch.tanh(c_next)

        return h_next, c_next

    def _forward_unrolled(self, x: Tensor,
                          hx: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """Forward pass with cell-by-cell unrolling and quantized weights."""
        if self.batch_first:
            x = x.transpose(0, 1)

        seq_len, batch_size, _ = x.shape
        x = self.quan_a_fn(x)

        if hx is None:
            h_0 = torch.zeros(self.num_layers * self.num_directions, batch_size,
                              self.hidden_size, device=x.device, dtype=x.dtype)
            c_0 = torch.zeros_like(h_0)
            hx = (h_0, c_0)

        h_n_list, c_n_list = [], []
        layer_input = x

        for layer in range(self.num_layers):
            w_ih = self._quantize_weight(f'weight_ih_l{layer}')
            w_hh = self._quantize_weight(f'weight_hh_l{layer}')
            b_ih = self.biases[f'bias_ih_l{layer}'] if self.bias else None
            b_hh = self.biases[f'bias_hh_l{layer}'] if self.bias else None

            h_fwd = hx[0][layer * self.num_directions]
            c_fwd = hx[1][layer * self.num_directions]

            outputs_fwd = []
            for t in range(seq_len):
                h_fwd, c_fwd = self._lstm_cell(layer_input[t], (h_fwd, c_fwd),
                                               w_ih, w_hh, b_ih, b_hh)
                outputs_fwd.append(h_fwd)

            h_n_list.append(h_fwd)
            c_n_list.append(c_fwd)

            if self.bidirectional:
                w_ih_r = self._quantize_weight(f'weight_ih_l{layer}_reverse')
                w_hh_r = self._quantize_weight(f'weight_hh_l{layer}_reverse')
                b_ih_r = self.biases[f'bias_ih_l{layer}_reverse'] if self.bias else None
                b_hh_r = self.biases[f'bias_hh_l{layer}_reverse'] if self.bias else None

                h_rev = hx[0][layer * self.num_directions + 1]
                c_rev = hx[1][layer * self.num_directions + 1]

                outputs_rev = []
                for t in range(seq_len - 1, -1, -1):
                    h_rev, c_rev = self._lstm_cell(layer_input[t], (h_rev, c_rev),
                                                   w_ih_r, w_hh_r, b_ih_r, b_hh_r)
                    outputs_rev.append(h_rev)

                outputs_rev = outputs_rev[::-1]
                h_n_list.append(h_rev)
                c_n_list.append(c_rev)

                layer_output = torch.stack([
                    torch.cat([outputs_fwd[t], outputs_rev[t]], dim=-1)
                    for t in range(seq_len)
                ])
            else:
                layer_output = torch.stack(outputs_fwd)

            if self.dropout > 0 and layer < self.num_layers - 1:
                layer_output = nn.functional.dropout(layer_output, p=self.dropout, training=self.training)

            layer_input = layer_output

        h_n = torch.stack(h_n_list)
        c_n = torch.stack(c_n_list)
        output = layer_output

        if self.batch_first:
            output = output.transpose(0, 1)

        return output, (h_n, c_n)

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
                         hx: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass mirroring the F.conv2d pattern:
            quantized_weight = quantizer(weight)
            output = F.conv2d(quantized_input, quantized_weight, ...)

        torch._VF.lstm is called once per layer so that a per-layer output
        activation quantizer can be applied between layers (and after the last).
        FP32 master weights remain on self.rnn_module for the optimizer.

        torch._VF.lstm signature (num_layers=1 per call):
            (input, hx, params, has_biases, num_layers, dropout, train,
             bidirectional, batch_first) -> (output, h_n, c_n)

        params flat list order per direction:
            [weight_ih, weight_hh, bias_ih, bias_hh]  (bias pair omitted if has_biases=False)
        """
        x = self.quan_a_fn(x)

        if hx is None:
            max_batch = x.size(0) if self.batch_first else x.size(1)
            h_zeros = torch.zeros(self.num_layers * self.num_directions, max_batch,
                                  self.hidden_size, dtype=x.dtype, device=x.device)
            hx = (h_zeros, h_zeros.clone())

        h_n_list: list = []
        c_n_list: list = []
        layer_input = x

        for layer in range(self.num_layers):
            # Slice the hidden/cell state for this layer: shape (num_directions, B, H)
            h_layer = hx[0][layer * self.num_directions:(layer + 1) * self.num_directions]
            c_layer = hx[1][layer * self.num_directions:(layer + 1) * self.num_directions]

            # Build params for all directions of this layer
            params: list = []
            if self.bidirectional:
                # _VF.lstm with bidirectional=True expects params interleaved:
                # [fwd_w_ih, fwd_w_hh, (fwd biases), rev_w_ih, rev_w_hh, (rev biases)]
                params.extend(self._build_layer_params(layer, ''))
                params.extend(self._build_layer_params(layer, '_reverse'))
            else:
                params.extend(self._build_layer_params(layer, ''))

            # Run a single-layer _VF.lstm call; dropout only between layers
            layer_output, h_out, c_out = torch._VF.lstm(
                layer_input, (h_layer, c_layer), params,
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
            c_n_list.append(c_out)
            layer_input = layer_output

        # Reassemble full h_n / c_n: each element is (num_directions, B, H)
        h_n = torch.cat(h_n_list, dim=0)
        c_n = torch.cat(c_n_list, dim=0)

        return layer_output, (h_n, c_n)

    def _forward(self, x: Tensor,
                 hx: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        if self.unroll:
            return self._forward_unrolled(x, hx)
        return self._forward_wrapped(x, hx)

    def _prepare_for_export_manual(self):
            if not self._prepared_for_export_manual:
                for name, quantizer in self.weight_quantizers.items():
                    quantizer.set_thresholds(export_bit=8)
                self.quan_a_fn.set_thresholds(export_bit=8)
                if not self.unroll:
                    for q in self.quan_a_out_fns:
                        q.set_thresholds(export_bit=8)
                self._prepared_for_export_manual = True

    def _forward_export_manual(self, x: Tensor,
                               hx: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        if self.unroll:
            return self._forward_unrolled_export(x, hx, mode='manual')
        return self._forward_wrapped_export(x, hx, mode='manual')

    def _prepare_for_export_fakequant(self):
        if not self._prepared_for_export_fakequant:
            for name, quantizer in self.weight_quantizers.items():
                quantizer.set_thresholds(export_bit=8)
            self.quan_a_fn.set_thresholds(export_bit=8)
            if not self.unroll:
                for q in self.quan_a_out_fns:
                    q.set_thresholds(export_bit=8)
            self._prepared_for_export_fakequant = True

    def _forward_export_fakequant(self, x: Tensor,
                                  hx: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        if self.unroll:
            return self._forward_unrolled_export(x, hx, mode='fakequant')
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
                                hx: Optional[Tuple[Tensor, Tensor]] = None,
                                mode: str = 'manual') -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """Export forward for wrapped mode — per-layer output quantization via
        forward_export_* on each quan_a_out_fns entry."""
        x = getattr(self.quan_a_fn, f'forward_export_{mode}')(x)

        if hx is None:
            max_batch = x.size(0) if self.batch_first else x.size(1)
            h_zeros = torch.zeros(self.num_layers * self.num_directions, max_batch,
                                  self.hidden_size, dtype=x.dtype, device=x.device)
            hx = (h_zeros, h_zeros.clone())

        h_n_list: list = []
        c_n_list: list = []
        layer_input = x

        for layer in range(self.num_layers):
            h_layer = hx[0][layer * self.num_directions:(layer + 1) * self.num_directions]
            c_layer = hx[1][layer * self.num_directions:(layer + 1) * self.num_directions]

            params: list = []
            if self.bidirectional:
                params.extend(self._build_layer_params_export(layer, '', mode))
                params.extend(self._build_layer_params_export(layer, '_reverse', mode))
            else:
                params.extend(self._build_layer_params_export(layer, '', mode))

            layer_output, h_out, c_out = torch._VF.lstm(
                layer_input, (h_layer, c_layer), params,
                self.bias,
                1,
                self.dropout if (self.training and layer < self.num_layers - 1) else 0.0,
                self.training,
                self.bidirectional,
                self.batch_first,
            )

            layer_output = getattr(self.quan_a_out_fns[layer], f'forward_export_{mode}')(layer_output)

            h_n_list.append(h_out)
            c_n_list.append(c_out)
            layer_input = layer_output

        h_n = torch.cat(h_n_list, dim=0)
        c_n = torch.cat(c_n_list, dim=0)

        return layer_output, (h_n, c_n)

    def _forward_unrolled_export(self, x: Tensor,
                                 hx: Optional[Tuple[Tensor, Tensor]] = None,
                                 mode: str = 'manual') -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """Export forward for unrolled mode — uses forward_export_* on each quantizer."""
        if self.batch_first:
            x = x.transpose(0, 1)

        seq_len, batch_size, _ = x.shape
        x = getattr(self.quan_a_fn, f'forward_export_{mode}')(x)

        if hx is None:
            h_0 = torch.zeros(self.num_layers * self.num_directions, batch_size,
                              self.hidden_size, device=x.device, dtype=x.dtype)
            hx = (h_0, torch.zeros_like(h_0))

        h_n_list, c_n_list = [], []
        layer_input = x

        for layer in range(self.num_layers):
            w_ih = getattr(self.weight_quantizers[f'weight_ih_l{layer}'],
                           f'forward_export_{mode}')(self.weights[f'weight_ih_l{layer}'])
            w_hh = getattr(self.weight_quantizers[f'weight_hh_l{layer}'],
                           f'forward_export_{mode}')(self.weights[f'weight_hh_l{layer}'])
            b_ih = self.biases[f'bias_ih_l{layer}'] if self.bias else None
            b_hh = self.biases[f'bias_hh_l{layer}'] if self.bias else None

            h_fwd = hx[0][layer * self.num_directions]
            c_fwd = hx[1][layer * self.num_directions]

            outputs_fwd = []
            for t in range(seq_len):
                h_fwd, c_fwd = self._lstm_cell(layer_input[t], (h_fwd, c_fwd), w_ih, w_hh, b_ih, b_hh)
                outputs_fwd.append(h_fwd)

            h_n_list.append(h_fwd)
            c_n_list.append(c_fwd)

            if self.bidirectional:
                w_ih_r = getattr(self.weight_quantizers[f'weight_ih_l{layer}_reverse'],
                                 f'forward_export_{mode}')(self.weights[f'weight_ih_l{layer}_reverse'])
                w_hh_r = getattr(self.weight_quantizers[f'weight_hh_l{layer}_reverse'],
                                 f'forward_export_{mode}')(self.weights[f'weight_hh_l{layer}_reverse'])
                b_ih_r = self.biases[f'bias_ih_l{layer}_reverse'] if self.bias else None
                b_hh_r = self.biases[f'bias_hh_l{layer}_reverse'] if self.bias else None

                h_rev = hx[0][layer * self.num_directions + 1]
                c_rev = hx[1][layer * self.num_directions + 1]

                outputs_rev = []
                for t in range(seq_len - 1, -1, -1):
                    h_rev, c_rev = self._lstm_cell(layer_input[t], (h_rev, c_rev), w_ih_r, w_hh_r, b_ih_r, b_hh_r)
                    outputs_rev.append(h_rev)

                outputs_rev = outputs_rev[::-1]
                h_n_list.append(h_rev)
                c_n_list.append(c_rev)

                layer_output = torch.stack([
                    torch.cat([outputs_fwd[t], outputs_rev[t]], dim=-1) for t in range(seq_len)
                ])
            else:
                layer_output = torch.stack(outputs_fwd)

            if self.dropout > 0 and layer < self.num_layers - 1:
                layer_output = nn.functional.dropout(layer_output, p=self.dropout, training=self.training)

            layer_input = layer_output

        h_n = torch.stack(h_n_list)
        c_n = torch.stack(c_n_list)

        if self.batch_first:
            layer_output = layer_output.transpose(0, 1)

        return layer_output, (h_n, c_n)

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
