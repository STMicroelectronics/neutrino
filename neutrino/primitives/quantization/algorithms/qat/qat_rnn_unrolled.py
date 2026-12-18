###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unrolled (cell-by-cell) forward shared by QATLSTM, QATGRU and QATRNN with ``unroll=True``.

The unrolled graph is exported as plain ONNX ops (Gemm, Add, Mul, Sigmoid, Tanh, ...), and ONNX
Runtime quantizes every one of their activations to integer. To train for exactly that graph, every
tensor ONNX Runtime quantizes gets its own QAT activation quantizer here, shared over the time steps:

  * the layer input, the input projection and the recurrent projection (Gemm outputs);
  * every gate pre-activation and non-linearity, the products and the cell / hidden states.

The input projection ``x @ W_ih^T + b`` is computed once for the whole sequence; both biases go into
it when the recurrent term has none of its own (LSTM, RNN). When no initial state is given, the first
step skips the all-zero recurrent terms, so no zero constants have to be quantized.

All matmuls use ``F.linear`` (exported as Gemm with the module's name scope, e.g. ``/rnn/Gemm_3``),
so the float and fake-quant ONNX graphs name every node the same and the export can transfer the
learned scales node by node.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .qat_base import QATQuan_w, QATQuan_a_sym, QATQuan_a_asym


class UnrolledRNNMixin:
    """
    Shared unrolled forward. Subclasses define ``_cell_quantizer_names``, ``_split_biases``,
    ``_initial_state``, ``_cell_step``, ``_state_output`` and ``_final_states``.
    """

    _cell_quantizer_names = ()
    _gates = 1  # gate blocks in weight_ih: LSTM 4, GRU 3, RNN 1

    def _init_unrolled(self, m: nn.Module, make_act_quantizer) -> None:
        """``make_act_quantizer(all_positive)`` builds one activation quantizer. The cell's own
        tensors (gates, cell and hidden state) are signed, so their quantizers always are, whatever
        the layer's activation polarity (which only applies to the layer input ``quan_a_fn``)."""
        self.weight_quantizers = nn.ModuleDict()
        self.weights = nn.ParameterDict()
        self.biases = nn.ParameterDict() if self.bias else None
        # One set of activation quantizers per layer / direction, shared over the time steps.
        self.cell_quantizers = nn.ModuleDict()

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

                self.cell_quantizers[f'l{layer}{suffix}'] = nn.ModuleDict(
                    {name: make_act_quantizer(False) for name in self._cell_quantizer_names})
                # Zero biases for projections without one (F.linear needs a bias to export as Gemm).
                # Buffers follow .to(device); tensors created in forward were traced onto the CPU.
                self.register_buffer(f'zero_bias_ih_l{layer}{suffix}', torch.zeros(self._gates * self.hidden_size),
                                     persistent=False)
                self.register_buffer(f'zero_bias_hh_l{layer}{suffix}', torch.zeros(self._gates * self.hidden_size),
                                     persistent=False)

        # Bidirectional layers concatenate both directions into a new tensor that needs its own scale.
        self.quan_a_out_fns = (nn.ModuleList([make_act_quantizer(False) for _ in range(self.num_layers)])
                               if self.bidirectional else None)

    @staticmethod
    def _act(quantizer, x: Tensor, mode) -> Tensor:
        return quantizer(x) if mode is None else UnrolledRNNMixin._call_export(quantizer, x, mode)

    def _weight(self, name: str, mode) -> Tensor:
        quantizer, w = self.weight_quantizers[name], self.weights[name]
        return quantizer(w) if mode is None else self._call_export(quantizer, w, mode)

    @staticmethod
    def _call_export(quantizer, x: Tensor, mode) -> Tensor:
        """
        Run ``forward_export_<mode>`` as a module call, so the ONNX ops the quantizer adds (e.g. its
        scale arithmetic in the fake-quant graph) get the quantizer's own name scope. Otherwise they
        would shift the numbering of the cell's ops (/rnn/Mul_4 -> /rnn/Mul_18) and the float and
        fake-quant graphs would no longer name the same tensors the same.
        """
        quantizer.forward = getattr(quantizer, f'forward_export_{mode}')
        try:
            return quantizer(x)
        finally:
            del quantizer.forward

    def _set_export_thresholds(self) -> None:
        for module in self.modules():
            if isinstance(module, (QATQuan_w, QATQuan_a_sym, QATQuan_a_asym)):
                module.set_thresholds(export_bit=8)

    def _run_unrolled(self, x: Tensor, hx=None, mode=None):
        """
        Forward over the whole sequence. ``mode`` is None for training / evaluation, or 'manual' /
        'fakequant' for the two ONNX exports, which then use each quantizer's ``forward_export_*``.
        """
        if self.batch_first:
            x = x.transpose(0, 1)
        # Plain Python ints: sizes read from traced tensors would export as Shape/Gather ops in a
        # dynamic-batch export, renumbering the cell's ops there (the unrolled length is fixed anyway).
        seq_len = int(x.shape[0])
        x = self._act(self.quan_a_fn, x, mode)

        final_states = []
        layer_input = x
        for layer in range(self.num_layers):
            in_features = self.input_size if layer == 0 else self.hidden_size * self.num_directions
            direction_outputs = []
            for direction in range(self.num_directions):
                suffix = '_reverse' if direction == 1 else ''
                q = self.cell_quantizers[f'l{layer}{suffix}']
                w_ih = self._weight(f'weight_ih_l{layer}{suffix}', mode)
                w_hh = self._weight(f'weight_hh_l{layer}{suffix}', mode)
                b_x, b_h = self._split_biases(layer, suffix)
                # Always pass a bias: without one, F.linear exports as Transpose + MatMul, and the
                # weight's QuantizeLinear no longer feeds the matmul directly.
                b_x = b_x if b_x is not None else getattr(self, f'zero_bias_ih_l{layer}{suffix}')
                b_h = b_h if b_h is not None else getattr(self, f'zero_bias_hh_l{layer}{suffix}')

                # Input projection for all time steps at once: one Gemm per layer and direction.
                flat = layer_input.reshape(-1, in_features)
                gx = self._act(q['gx'], F.linear(flat, w_ih, b_x), mode)
                gx = gx.reshape(seq_len, -1, self._gates * self.hidden_size)

                state = self._initial_state(hx, layer * self.num_directions + direction, q, mode)
                steps = range(seq_len) if direction == 0 else range(seq_len - 1, -1, -1)
                outputs = [None] * seq_len
                for t in steps:
                    state = self._cell_step(gx[t], state, w_hh, b_h, q, mode)
                    outputs[t] = self._state_output(state)
                final_states.append(state)
                # Every step is already on the 'h' grid; quantizing the stacked sequence with the
                # same quantizer changes nothing but gives the new tensor that same learned scale.
                direction_outputs.append(self._act(q['h'], torch.stack(outputs), mode))

            if self.bidirectional:
                layer_output = self._act(self.quan_a_out_fns[layer], torch.cat(direction_outputs, dim=-1), mode)
            else:
                layer_output = direction_outputs[0]

            if self.dropout > 0 and layer < self.num_layers - 1:
                layer_output = F.dropout(layer_output, p=self.dropout, training=self.training)
            layer_input = layer_output

        output = layer_output.transpose(0, 1) if self.batch_first else layer_output
        return output, self._final_states(final_states)

    def _split_biases(self, layer: int, suffix: str):
        """(bias of the input projection, bias of the recurrent projection); both biases go to the
        input projection unless the cell needs the recurrent bias separately (GRU)."""
        if not self.bias:
            return None, None
        return self.biases[f'bias_ih_l{layer}{suffix}'] + self.biases[f'bias_hh_l{layer}{suffix}'], None

    def _gate_slices(self, value: Tensor):
        """Split the gate blocks with constant offsets; ``chunk`` would compute them from the
        tensor's runtime shape in a dynamic-batch export and add ops there."""
        H = self.hidden_size
        return [value[:, k * H:(k + 1) * H] for k in range(self._gates)]
