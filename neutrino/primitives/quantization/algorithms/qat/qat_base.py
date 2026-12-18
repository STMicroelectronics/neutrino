###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from enum import Enum

import torch
from torch import nn
from neutrino.utils import get_logger

logger = get_logger(__name__)


class ExportMode(Enum):
    MANUAL_EXPORT = "manual"
    FAKE_QUANT_EXPORT = "fake"


class QuantizedModule(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prepared_for_export_manual = False
        self._prepared_for_export_fakequant = False
        self.onnx_annotation = None

    @property
    def export_mode(self):
        return self._prepared_for_export_manual or self._prepared_for_export_fakequant

    @property
    def weights_nbits(self):
        raise NotImplementedError

    @property
    def activations_nbits(self):
        raise NotImplementedError

    def prepare_for_export_manual(self):
        self.onnx_annotation = None
        self._prepare_for_export_manual()
        self._prepared_for_export_manual = True

    def prepare_for_export_fakequant(self):
        self.onnx_annotation = None
        self._prepare_for_export_fakequant()
        self._prepared_for_export_fakequant = True

    def _prepare_for_export_manual(self):
        raise NotImplementedError

    def _prepare_for_export_fakequant(self):
        raise NotImplementedError

    def compute_module_complexity(self, inputs, outputs):
        _, __ = inputs, outputs
        return dict(param_size=None, activation_size=None, flops=None, params=None)

    def dlrt_format(self):
        return {
            'layer_type': type(self).__name__,
            'quant_a_bits': self.activations_nbits,
            'quant_w_bits': self.weights_nbits,
            'quant_type': NotImplemented,
        }

    def _forward_export_manual(self, *args, **kwargs):
        _, __ = args, kwargs
        raise NotImplementedError

    def _forward_export_fakequant(self, *args, **kwargs):
        _, __ = args, kwargs
        raise NotImplementedError

    def _forward(self, *args, **kwargs):
        _, __ = args, kwargs
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        if self._prepared_for_export_manual:
            return self._forward_export_manual(*args, **kwargs)
        if self._prepared_for_export_fakequant:
            return self._forward_export_fakequant(*args, **kwargs)
        return self._forward(*args, **kwargs)

class QuantizedConv2D(QuantizedModule, nn.Conv2d):
    def dlrt_format(self):
        dlrt_f = super().dlrt_format()
        dlrt_f['in_channels'] = self.in_channels
        dlrt_f['out_channels'] = self.out_channels
        dlrt_f['kernels'] = self.kernel_size
        return dlrt_f


class QuantizedConv1D(QuantizedModule, nn.Conv1d):
    def dlrt_format(self):
        dlrt_f = super().dlrt_format()
        dlrt_f['in_channels'] = self.in_channels
        dlrt_f['out_channels'] = self.out_channels
        dlrt_f['kernels'] = self.kernel_size
        return dlrt_f


class QuantizedConv2D_(QuantizedModule, nn.Linear):
    def dlrt_format(self):
        dlrt_f = super().dlrt_format()
        dlrt_f['in_channels'] = self.in_channels
        dlrt_f['out_channels'] = self.out_channels
        dlrt_f['kernels'] = self.kernel_size
        return dlrt_f


class QuantizedRNN(QuantizedModule):
    """
    Base class for quantized RNN modules (LSTM, GRU, RNN).

    Supports two modes controlled by `unroll` parameter:
      - unroll=False (default): Wraps the original nn.LSTM/GRU/RNN as a black box.
        Only input and output activations are quantized. All internal computations
        (weights, gates, states) remain in FP32. Uses native cuDNN acceleration.
      - unroll=True: Manual cell-by-cell unrolling, fully integer: quantized weights and a learned
        scale for every activation of the cell, hidden and cell states included (see
        qat_rnn_unrolled.py). Slower; exported as plain ONNX ops.
    """

    rnn_type = 'base'  # Override in subclasses: 'lstm', 'gru', 'rnn'

    def dlrt_format(self):
        dlrt_f = super().dlrt_format()
        dlrt_f['input_size'] = getattr(self, 'input_size', None)
        dlrt_f['hidden_size'] = getattr(self, 'hidden_size', None)
        dlrt_f['num_layers'] = getattr(self, 'num_layers', None)
        dlrt_f['bidirectional'] = getattr(self, 'bidirectional', None)
        dlrt_f['rnn_type'] = self.rnn_type
        return dlrt_f

class QuantizedMultiheadAttention(QuantizedModule):
    """
    Base class for quantized Multi-Head Attention modules.

    Unlike Conv/Linear, MHA doesn't inherit from nn.MultiheadAttention
    because we need custom forward logic with quantized Q, K, V projections.

    Quantization strategy:
    - Q, K, V projection weights: Quantized
    - Output projection weights: Quantized
    - Attention scores (Q @ K^T): Can be kept in higher precision
    - Softmax output: Quantized (values in [0, 1], use all_positive=True)
    - LayerNorm: Typically kept in FP32 for stability
    """

    def dlrt_format(self):
        dlrt_f = super().dlrt_format()
        dlrt_f['embed_dim'] = getattr(self, 'embed_dim', None)
        dlrt_f['num_heads'] = getattr(self, 'num_heads', None)
        dlrt_f['head_dim'] = getattr(self, 'head_dim', None)
        dlrt_f['kdim'] = getattr(self, 'kdim', None)
        dlrt_f['vdim'] = getattr(self, 'vdim', None)
        dlrt_f['batch_first'] = getattr(self, 'batch_first', None)
        dlrt_f['dropout'] = getattr(self, 'dropout', None)
        return dlrt_f


def isquantized(m):
    """Check if a module is a quantized module."""
    return isinstance(m, (QuantizedConv1D, QuantizedConv2D, QuantizedRNN, QuantizedMultiheadAttention))


def grad_scale(x, scale):
    """Scale gradient in backward pass."""
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def round_pass(x):
    """Round with straight-through estimator for gradients."""
    y = x.round()
    y_grad = x
    return (y - y_grad).detach() + y_grad


def _scale_floor(dtype):
    """Smallest scale used by the quantizers: 1e-8, or the smallest fp16 value when running in half."""
    return 2.0 ** -24 if dtype == torch.float16 else 1e-8


def pow2_pass(scale):
    """
    Nearest power of two of a positive scale, with a straight-through gradient.

    The exponent is rounded like QMN ``nearest`` rounding (``floor(log2 s + 0.5)``), so a model
    trained with it and then rounded by ``apply_qmn`` ends up with exactly the trained scales.
    The gradient is that of ``2 ** log2(s)`` with the rounding ignored, i.e. ``s_pow2 / s``.
    The scale is kept above a floor that its dtype can represent (a zero would give ``log2 = -inf``
    and a NaN scale in half precision).
    """
    exponent = torch.log2(torch.clamp_min(scale, _scale_floor(scale.dtype)).double())
    rounded = torch.floor(exponent + 0.5)
    # pow(2, x) rather than exp2: the latter has no ONNX export.
    return torch.pow(2.0, exponent + (rounded - exponent).detach()).to(scale.dtype)


def twos_comp(vals, nbits):
    mask = (1 << nbits) - 1
    newvals = (vals.int() ^ mask) + 1
    newvals *= -1
    vals += (newvals - vals) * (vals < 0)
    return vals


def _clamp_to_trained_range(x, scale, zero_point, bit, all_positive, export_neg, export_pos, channel_axis=None):
    """
    Clamp ``x`` to the range a ``bit``-bit quantizer with this scale and zero point represents.

    ``torch.onnx`` exports fake quantization only with 8-bit ranges, so a quantizer trained with fewer
    bits is exported with the 8-bit range, which no longer clips what the trained range clips.
    Clamping first, then fake-quantizing with the 8-bit range, gives the same result as the
    narrower fake quantization. Nothing is done when the trained range is not narrower.
    """
    if all_positive:
        trained_neg, trained_pos = 0, (2 ** bit) - 1
    else:
        trained_neg, trained_pos = -(2 ** (bit - 1)), (2 ** (bit - 1)) - 1
    if trained_neg <= export_neg and trained_pos >= export_pos:
        return x
    zero_point = zero_point.to(scale.dtype)
    low = (trained_neg - zero_point) * scale
    high = (trained_pos - zero_point) * scale
    if low.numel() == 1:
        return torch.clamp(x, min=float(low.reshape(-1)[0]), max=float(high.reshape(-1)[0]))
    shape = [1] * x.dim()
    shape[channel_axis] = -1
    return torch.minimum(torch.maximum(x, low.reshape(shape)), high.reshape(shape))


class _FakeQuant16(torch.autograd.Function):
    """Keep the trained 16-bit grid in the reference ONNX graph."""

    @staticmethod
    def forward(ctx, x, scale, zero_point, unsigned, axis):
        if axis is not None:
            shape = [1] * x.dim()
            shape[axis] = -1
            scale, zero_point = scale.reshape(shape), zero_point.reshape(shape)
        lo, hi = (0, 65535) if unsigned else (-32768, 32767)
        return (torch.clamp(torch.round(x / scale) + zero_point, lo, hi) - zero_point) * scale

    @staticmethod
    def symbolic(g, x, scale, zero_point, unsigned, axis):
        from onnx import TensorProto

        # Torch's legacy ONNX tracer cannot represent uint16. Translating both
        # the unsigned codes and their zero point by -32768 preserves the grid.
        if unsigned:
            offset = g.op("Constant", value_t=torch.tensor(32768, dtype=torch.int32))
            zero_point = g.op("Sub", zero_point, offset)
        zp = g.op("Cast", zero_point, to_i=TensorProto.INT16)
        attrs = {} if axis is None else {"axis_i": axis}
        # Torch only infers Conv kernel shapes through the standard symbols.
        # ModelExporter moves these pairs to the contrib domain before saving.
        quantized = g.op("QuantizeLinear", x, scale, zp, **attrs)
        return g.op("DequantizeLinear", quantized, scale, zp, **attrs).setType(x.type())


def _fake_quant16(x, scale, zero_point, unsigned, axis=None):
    scale = scale.detach().float()
    scale = scale.reshape(()) if axis is None else scale.flatten()
    if zero_point is None:
        zero_point = torch.zeros_like(scale, dtype=torch.int32)
    else:
        lo, hi = (0, 65535) if unsigned else (-32768, 32767)
        zero_point = zero_point.detach().round().reshape(scale.shape).clamp(lo, hi).to(torch.int32)
    return _FakeQuant16.apply(x, scale, zero_point, unsigned, axis)


class QATQuan_w(torch.nn.Module):
    """
    Weight quantizer using LSQ (Learned Step Size Quantization).

    With ``pow2`` set (QMN-aware training) the forward pass uses the learned scale rounded to a
    power of two, with a straight-through gradient to the learned scale.
    """
    pow2 = False

    def __init__(self, bit, all_positive, per_channel):
        super().__init__()
        self.bit = bit
        self.all_positive = all_positive
        self.per_channel = per_channel
        self.s = nn.Parameter(torch.tensor(1.0))
        self.init_state = 0
        self.export_mode = None
        self.thd_neg = None
        self.thd_pos = None
        self.set_thresholds()

    def set_thresholds(self, export_bit=None):
        bit = export_bit if export_bit is not None else self.bit
        if self.all_positive:
            self.thd_neg = 0
            self.thd_pos = (2 ** bit) - 1
        else:
            self.thd_neg = - (2 ** (bit - 1))
            self.thd_pos = (2 ** (bit - 1)) - 1

    def init_from(self, x, *args, **kwargs):
        _, __ = args, kwargs
        if self.per_channel:
            self.s = torch.nn.Parameter(
                x.detach().abs().mean(dim=list(range(1, x.dim())), keepdim=True) * 2 / (self.thd_pos ** 0.5))
        else:
            self.s = torch.nn.Parameter(x.detach().abs().mean() * 2 / (self.thd_pos ** 0.5))

    def learned_scale(self):
        """
        The scale the quantizer uses: the learned ``s``, as a power of two when ``pow2`` is set.

        With ``pow2`` the scale is ``|s|``: a learned value that is pushed through zero by an
        optimizer step (steps are absolute, per-channel weight scales are ~1e-3) bounces back
        and keeps its gradient, instead of ending up clamped, dead and without gradient.
        """
        if self.pow2:
            return pow2_pass(self.s.abs())
        return torch.clamp_min(self.s, 1e-8)

    def forward(self, x):
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1

        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = self.learned_scale()
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = self.learned_scale()
        s_scale = grad_scale(s, s_grad_scale)

        x = x / s_scale
        x = torch.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        return x

    def forward_export_manual(self, x, export_bit: int = 8):
        self.set_thresholds(16 if self.bit == 16 else export_bit)
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = self.learned_scale()
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = self.learned_scale()
        _ = grad_scale(s, s_grad_scale)
        return x

    def forward_export_fakequant(self, x, export_bit: int = 8):
        self.set_thresholds(16 if self.bit == 16 else export_bit)
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1

        if self.bit == 16:
            scale = self.learned_scale()
            return _fake_quant16(x, scale, None, self.all_positive, 0 if self.per_channel else None)

        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = self.learned_scale()
            s_scale = grad_scale(s, s_grad_scale)
            s_scale = torch.tensor(s_scale, dtype=torch.float32, device=x.device, requires_grad=False)
            s_scale = s_scale.flatten()
            zp = torch.zeros(s_scale.shape, dtype=torch.int32, device=s_scale.device)
            x = _clamp_to_trained_range(x, s_scale, zp, self.bit, self.all_positive,
                                        self.thd_neg, self.thd_pos, channel_axis=0)
            x = torch.fake_quantize_per_channel_affine(x, s_scale, zp, 0, self.thd_neg, self.thd_pos)
            return x
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = self.learned_scale()
            s_scale = grad_scale(s, s_grad_scale)
            s_scale = torch.tensor(s_scale, dtype=torch.float32, device=x.device, requires_grad=False)
            zp = torch.tensor(0, dtype=torch.int32, device=x.device)
            x = _clamp_to_trained_range(x, s_scale, zp, self.bit, self.all_positive, self.thd_neg, self.thd_pos)
            x = torch.fake_quantize_per_tensor_affine(x, s_scale, zp, self.thd_neg, self.thd_pos)
            return x

    def extra_repr(self):
        return str(self.bit)


class QATQuan_a_sym(torch.nn.Module):
    """
    Symmetric activation quantizer using LSQ; ``pow2`` works as for the weight quantizer.
    """
    pow2 = False

    def __init__(self, bit, all_positive, per_channel):
        super().__init__()
        self.bit = bit
        self.all_positive = all_positive
        self.per_channel = per_channel
        self.s = nn.Parameter(torch.tensor(1.0))
        self.init_state = 0
        self.export_mode = None
        self.thd_neg = None
        self.thd_pos = None
        self.set_thresholds()

    def set_thresholds(self, export_bit=None):
        bit = export_bit if export_bit is not None else self.bit
        if self.all_positive:
            self.thd_neg = 0
            self.thd_pos = (2 ** bit) - 1
        else:
            self.thd_neg = - (2 ** (bit - 1))
            self.thd_pos = (2 ** (bit - 1)) - 1

    def init_from(self, x, *args, **kwargs):
        _, __ = args, kwargs
        if self.per_channel:
            self.s = torch.nn.Parameter(
                x.detach().abs().mean(dim=list(range(1, x.dim())), keepdim=True) * 2 / (self.thd_pos ** 0.5))
        else:
            self.s = torch.nn.Parameter(x.detach().abs().mean() * 2 / (self.thd_pos ** 0.5))

    def learned_scale(self):
        """
        The scale the quantizer uses: the learned ``s``, as a power of two when ``pow2`` is set.

        The scale is ``|s|``: a learned value that is pushed through zero by an optimizer step
        (steps are absolute) bounces back and keeps its gradient, instead of ending up clamped,
        dead and without gradient. 16-bit activation scales (~1e-4) cross zero under Adam; for a
        positive ``s`` nothing changes.
        """
        if self.pow2:
            return pow2_pass(self.s.abs())
        return torch.clamp_min(self.s.abs(), 1e-8)

    def forward(self, x):
        # Under fp16 AMP the 16-bit grid (values up to 32767) overflows the half-precision gradient
        # sums of the scale and makes the loss scaler skip and shrink steps; compute in fp32.
        if self.bit > 8 and x.dtype in (torch.float16, torch.bfloat16):
            return self._forward_lsq(x.float()).to(x.dtype)
        return self._forward_lsq(x)

    def _forward_lsq(self, x):
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1

        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = self.learned_scale()
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = self.learned_scale()
        s_scale = grad_scale(s, s_grad_scale)

        x = x / s_scale
        x = torch.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        return x

    def forward_export_manual(self, x, export_bit: int = 8):
        self.set_thresholds(16 if self.bit == 16 else export_bit)
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = self.learned_scale()
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = self.learned_scale()
        _ = grad_scale(s, s_grad_scale)
        return x

    def forward_export_fakequant(self, x, export_bit: int = 8):
        self.set_thresholds(16 if self.bit == 16 else export_bit)
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1

        if self.bit == 16:
            scale = self.learned_scale()
            return _fake_quant16(x, scale, None, self.all_positive, 0 if self.per_channel else None)

        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = self.learned_scale()
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = self.learned_scale()
        s_scale = grad_scale(s, s_grad_scale)

        s_scale = torch.tensor(s_scale, dtype=torch.float32, device=x.device, requires_grad=False)
        zp = torch.tensor(0, dtype=torch.int32, device=x.device)
        x = _clamp_to_trained_range(x, s_scale, zp, self.bit, self.all_positive, self.thd_neg, self.thd_pos)
        x = torch.fake_quantize_per_tensor_affine(x, s_scale, zp, self.thd_neg, self.thd_pos)
        return x

    def extra_repr(self):
        return str(self.bit)


class QATQuan_a_asym(torch.nn.Module):
    """
    Asymmetric activation quantizer using LSQ.
    """
    def __init__(self, bit, all_positive, per_channel):
        super().__init__()
        self.bit = bit
        self.all_positive = all_positive
        self.per_channel = per_channel
        self.s = nn.Parameter(torch.tensor(1.0))
        self.z = torch.nn.Parameter(torch.zeros(1))
        self.init_state = 0
        self.export_mode = None
        self.thd_neg = None
        self.thd_pos = None
        self.set_thresholds()

    def set_thresholds(self, export_bit=None):
        bit = export_bit if export_bit is not None else self.bit
        if self.all_positive:
            self.thd_neg = 0
            self.thd_pos = (2 ** bit) - 1
        else:
            self.thd_neg = - (2 ** (bit - 1))
            self.thd_pos = (2 ** (bit - 1)) - 1

    def init_from(self, x, *args, **kwargs):
        with torch.no_grad():
            x_min = x.detach().min()
            x_max = x.detach().max()
            qmin = self.thd_neg
            qmax = self.thd_pos
            qrange = float(qmax - qmin)
            s = (x_max - x_min).clamp(min=1e-8) / qrange
            z = x_min - self.thd_neg * s
            self.s.data = s
            self.z.data = z

    def forward(self, x):
        # Under fp16 AMP the 16-bit grid (values up to 32767) overflows the half-precision gradient
        # sums of the scale and makes the loss scaler skip and shrink steps; compute in fp32.
        if self.bit > 8 and x.dtype in (torch.float16, torch.bfloat16):
            return self._forward_lsq(x.float()).to(x.dtype)
        return self._forward_lsq(x)

    def _forward_lsq(self, x):
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1

        s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s = torch.clamp_min(self.s, 1e-8)
        z = self.z
        s_scale = grad_scale(s, s_grad_scale)
        z_scale = grad_scale(z, s_grad_scale)
        z_scale = round_pass(z_scale)
        if self.bit == 16:
            z_scale = z_scale.clamp(self.thd_neg, self.thd_pos)

        q = (x / s_scale) + z_scale
        q = torch.clamp(q, self.thd_neg, self.thd_pos)
        # ONNX rounds before adding the zero point. This matters at exact ties with odd z.
        q = round_pass(q - z_scale) + z_scale if self.bit in (2, 16) else round_pass(q)
        x_hat = (q - z_scale) * s_scale
        return x_hat

    def forward_export_manual(self, x, export_bit: int = 8):
        self.set_thresholds(16 if self.bit == 16 else export_bit)
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel() / x.shape[0]) ** 0.5)
            s = torch.clamp_min(self.s, 1e-8)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s = torch.clamp_min(self.s, 1e-8)
        _ = grad_scale(s, s_grad_scale)
        return x

    def forward_export_fakequant(self, x, export_bit: int = 8):
        self.set_thresholds(16 if self.bit == 16 else export_bit)
        if self.init_state == 0:
            self.init_from(x)
            self.init_state = 1

        if self.bit == 16:
            return _fake_quant16(x, self.s.clamp_min(1e-8), self.z, self.all_positive)

        s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s = torch.clamp_min(self.s, 1e-8)
        z = self.z
        s_scale = grad_scale(s, s_grad_scale)
        z_scale = grad_scale(z, s_grad_scale)

        s_scale = torch.tensor(s_scale, dtype=torch.float32, device=x.device, requires_grad=False)
        if self.bit == 2:
            z_scale = torch.round(z_scale)
        zp = torch.tensor(z_scale, dtype=torch.int32, device=x.device)
        x = _clamp_to_trained_range(x, s_scale, zp, self.bit, self.all_positive, self.thd_neg, self.thd_pos)
        x = torch.fake_quantize_per_tensor_affine(x, s_scale, zp, self.thd_neg, self.thd_pos)
        return x

    def extra_repr(self):
        return str(self.bit)
