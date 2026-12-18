###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .qat_base import QuantizedModule, QATQuan_w, QATQuan_a_sym, QATQuan_a_asym


class QuantizedMultiheadAttention(QuantizedModule):
    """Base class for quantized multi-head attention."""
    pass


class QATMultiheadAttention(QuantizedMultiheadAttention):
    """
    QAT Quantized Multi-Head Attention.

    Replaces nn.MultiheadAttention with quantized version.
    Internally uses quantized linear projections for Q, K, V, and output.
    """

    def __init__(self, m, wbits, abits, act_symmetric=True, polarity='bipolar',
                 channel_quant=False, act_bipolar=False):
        """
        Args:
            m: Original nn.MultiheadAttention layer
            wbits: Number of bits for weights
            abits: Number of bits for activations
        """
        assert isinstance(m, nn.MultiheadAttention), f"Expected nn.MultiheadAttention, got {type(m)}"
        super().__init__()

        # Copy architecture params
        self.embed_dim = m.embed_dim
        self.num_heads = m.num_heads
        self.head_dim = m.head_dim
        self.kdim = m.kdim
        self.vdim = m.vdim
        self.dropout = m.dropout
        self.batch_first = m.batch_first
        self.add_zero_attn = m.add_zero_attn
        self._qkv_same_embed_dim = m._qkv_same_embed_dim

        # Quantization params
        self.wbits = wbits
        self.abits = abits
        self.polarity = polarity
        self.channel_quant = channel_quant

        # Determine if weights are bipolar
        all_positive = (polarity != 'bipolar')
        act_all_positive = not act_bipolar

        # ============ Weight Parameters ============
        if self._qkv_same_embed_dim:
            # Combined QKV projection
            self.in_proj_weight = nn.Parameter(m.in_proj_weight.detach().clone())
            self.register_parameter('q_proj_weight', None)
            self.register_parameter('k_proj_weight', None)
            self.register_parameter('v_proj_weight', None)
        else:
            # Separate Q, K, V projections
            self.register_parameter('in_proj_weight', None)
            self.q_proj_weight = nn.Parameter(m.q_proj_weight.detach().clone())
            self.k_proj_weight = nn.Parameter(m.k_proj_weight.detach().clone())
            self.v_proj_weight = nn.Parameter(m.v_proj_weight.detach().clone())

        # Bias
        if m.in_proj_bias is not None:
            self.in_proj_bias = nn.Parameter(m.in_proj_bias.detach().clone())
        else:
            self.register_parameter('in_proj_bias', None)

        # Output projection
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=m.out_proj.bias is not None)
        self.out_proj.weight = nn.Parameter(m.out_proj.weight.detach().clone())
        if m.out_proj.bias is not None:
            self.out_proj.bias = nn.Parameter(m.out_proj.bias.detach().clone())

        # Bias K/V (rare)
        if m.bias_k is not None:
            self.bias_k = nn.Parameter(m.bias_k.detach().clone())
            self.bias_v = nn.Parameter(m.bias_v.detach().clone())
        else:
            self.register_parameter('bias_k', None)
            self.register_parameter('bias_v', None)

        # ============ Weight Quantizers ============
        if self._qkv_same_embed_dim:
            self.quan_w_in_proj = QATQuan_w(bit=wbits, all_positive=all_positive, per_channel=channel_quant)
            self.quan_w_in_proj.init_from(self.in_proj_weight)
        else:
            self.quan_w_q = QATQuan_w(bit=wbits, all_positive=all_positive, per_channel=channel_quant)
            self.quan_w_k = QATQuan_w(bit=wbits, all_positive=all_positive, per_channel=channel_quant)
            self.quan_w_v = QATQuan_w(bit=wbits, all_positive=all_positive, per_channel=channel_quant)
            self.quan_w_q.init_from(self.q_proj_weight)
            self.quan_w_k.init_from(self.k_proj_weight)
            self.quan_w_v.init_from(self.v_proj_weight)

        self.quan_w_out = QATQuan_w(bit=wbits, all_positive=all_positive, per_channel=channel_quant)
        self.quan_w_out.init_from(self.out_proj.weight)

        # ============ Activation Quantizers ============
        if act_symmetric:
            self.quan_a_input = QATQuan_a_sym(bit=abits, all_positive=act_all_positive, per_channel=False)
            self.quan_a_attn = QATQuan_a_sym(bit=abits, all_positive=True, per_channel=False)  # Post-softmax is [0,1]
            self.quan_a_out = QATQuan_a_sym(bit=abits, all_positive=act_all_positive, per_channel=False)
        else:
            self.quan_a_input = QATQuan_a_asym(bit=abits, all_positive=act_all_positive, per_channel=False)
            self.quan_a_attn = QATQuan_a_asym(bit=abits, all_positive=True, per_channel=False)
            self.quan_a_out = QATQuan_a_asym(bit=abits, all_positive=act_all_positive, per_channel=False)

    @property
    def weights_nbits(self):
        return self.wbits

    @property
    def activations_nbits(self):
        return self.abits

    def compute_module_complexity(self, inputs, outputs):
        """Compute FLOPs for attention."""
        if isinstance(inputs, tuple):
            query = inputs[0]
        else:
            query = inputs

        if self.batch_first:
            batch_size, seq_len, _ = query.shape
        else:
            seq_len, batch_size, _ = query.shape

        # QKV projections + output projection
        proj_flops = 4 * batch_size * seq_len * self.embed_dim * self.embed_dim

        # Attention: Q @ K^T and attn @ V
        attn_flops = 2 * batch_size * self.num_heads * seq_len * seq_len * self.head_dim

        return dict(
            flops=proj_flops + attn_flops,
            param_size={'weight': self.wbits / 8},
            activation_size=self.abits / 8
        )

    def _forward(self, query, key, value, key_padding_mask=None, need_weights=True,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        """Forward with quantization."""

        # Quantize input
        query = self.quan_a_input(query)
        key = self.quan_a_input(key)
        value = self.quan_a_input(value)

        # Get quantized weights
        if self._qkv_same_embed_dim:
            in_proj_weight = self.quan_w_in_proj(self.in_proj_weight)
        else:
            q_weight = self.quan_w_q(self.q_proj_weight)
            k_weight = self.quan_w_k(self.k_proj_weight)
            v_weight = self.quan_w_v(self.v_proj_weight)
            in_proj_weight = None

        out_proj_weight = self.quan_w_out(self.out_proj.weight)

        # Manual implementation for full control over quantization
        if self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        tgt_len, bsz, embed_dim = query.shape
        src_len = key.shape[0]

        # Project Q, K, V
        if self._qkv_same_embed_dim:
            w_q, w_k, w_v = in_proj_weight.chunk(3)
            if self.in_proj_bias is not None:
                b_q, b_k, b_v = self.in_proj_bias.chunk(3)
            else:
                b_q = b_k = b_v = None
        else:
            w_q, w_k, w_v = q_weight, k_weight, v_weight
            if self.in_proj_bias is not None:
                b_q, b_k, b_v = self.in_proj_bias.chunk(3)
            else:
                b_q = b_k = b_v = None

        q = F.linear(query, w_q, b_q)
        k = F.linear(key, w_k, b_k)
        v = F.linear(value, w_v, b_v)

        def _split_heads(tensor, seq_len, batch_size, num_heads, head_dim):
            return (
                tensor.contiguous()
                    .view(seq_len, batch_size * num_heads, head_dim)
                    .transpose(0, 1)
            )

        queries = _split_heads(q, tgt_len, bsz, self.num_heads, self.head_dim)
        keys    = _split_heads(k, src_len, bsz, self.num_heads, self.head_dim)
        values  = _split_heads(v, src_len, bsz, self.num_heads, self.head_dim)

        # Scaled dot-product scores via baddbmm (fused scale + matmul)
        inv_sqrt_dim = self.head_dim ** -0.5
        scores = torch.baddbmm(
            torch.zeros(bsz * self.num_heads, tgt_len, src_len,
                        device=q.device, dtype=q.dtype),
            queries,
            keys.transpose(1, 2),
            alpha=inv_sqrt_dim,
            beta=0.0,
        )

        # Apply optional attention mask
        if attn_mask is not None:
            expanded_mask = attn_mask if attn_mask.dim() == 3 else attn_mask.unsqueeze(0)
            scores = scores + expanded_mask

        # Apply key padding mask
        if key_padding_mask is not None:
            scores_4d = scores.view(bsz, self.num_heads, tgt_len, src_len)
            pad_mask  = key_padding_mask[:, None, None, :]      # (B, 1, 1, S)
            scores_4d = scores_4d.masked_fill(pad_mask, float('-inf'))
            scores    = scores_4d.view(bsz * self.num_heads, tgt_len, src_len)

        # Normalise and regularise
        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = F.dropout(attn_probs, p=self.dropout, training=self.training)

        # Post-softmax quantisation (values already in [0, 1])
        attn_probs = self.quan_a_attn(attn_probs)

        # Weighted sum over values and merge heads
        context    = torch.bmm(attn_probs, values)
        attn_output = (
            context.transpose(0, 1)
                .contiguous()
                .view(tgt_len, bsz, embed_dim)
        )

        # Quantize before output projection
        attn_output = self.quan_a_out(attn_output)

        # Output projection
        attn_output = F.linear(attn_output, out_proj_weight, self.out_proj.bias)

        if self.batch_first:
            attn_output = attn_output.transpose(0, 1)

        if need_weights:
            attn_weights_out = attn_probs.view(bsz, self.num_heads, tgt_len, src_len)
            if average_attn_weights:
                attn_weights_out = attn_weights_out.mean(dim=1)
            return attn_output, attn_weights_out

        return attn_output, None

    def _prepare_for_export_manual(self):
        if not self._prepared_for_export_manual:
            if self._qkv_same_embed_dim:
                self.quan_w_in_proj.set_thresholds(export_bit=8)
            else:
                self.quan_w_q.set_thresholds(export_bit=8)
                self.quan_w_k.set_thresholds(export_bit=8)
                self.quan_w_v.set_thresholds(export_bit=8)
            self.quan_w_out.set_thresholds(export_bit=8)
            self.quan_a_input.set_thresholds(export_bit=8)
            self.quan_a_attn.set_thresholds(export_bit=8)
            self.quan_a_out.set_thresholds(export_bit=8)
            self._prepared_for_export_manual = True

    def _forward_export_manual(self, query, key, value, **kwargs):
        # Similar to _forward but use forward_export_manual for quantizers
        pass

    def _prepare_for_export_fakequant(self):
        if not self._prepared_for_export_fakequant:
            if self._qkv_same_embed_dim:
                self.quan_w_in_proj.set_thresholds(export_bit=8)
            else:
                self.quan_w_q.set_thresholds(export_bit=8)
                self.quan_w_k.set_thresholds(export_bit=8)
                self.quan_w_v.set_thresholds(export_bit=8)
            self.quan_w_out.set_thresholds(export_bit=8)
            self.quan_a_input.set_thresholds(export_bit=8)
            self.quan_a_attn.set_thresholds(export_bit=8)
            self.quan_a_out.set_thresholds(export_bit=8)
            self._prepared_for_export_fakequant = True

    def _forward_export_fakequant(self, query, key, value, **kwargs):
        # Similar to _forward but use forward_export_fakequant for quantizers
        pass
