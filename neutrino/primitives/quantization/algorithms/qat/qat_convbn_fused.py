###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from typing import Optional
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import init
from torch.nn.modules.utils import _pair

from typing_extensions import Self

# Assuming these imports from your modules
from .qat_base import QATQuan_w, QATQuan_a_sym, QATQuan_a_asym, QuantizedConv2D

_BN_CLASS_MAP = {
    2: nn.BatchNorm2d,
    3: nn.BatchNorm3d,
}

class QATConv2DBN(QuantizedConv2D):
    """
    Combined QAT Quantized Conv2D + BatchNorm layer
    This class combines the functionality of QATConv2D and _ConvBnNd to create
    a fused quantized convolution with batch normalization layer.
    """
    # pylint: disable=too-many-statements
    def __init__(self, conv_m, bn_m, wbits, abits, act_symmetric=True, polarity='bipolar',
                 channel_quant=False, act_bipolar=False, freeze_bn_stats=False):
        """
        Initialize QATConv2DBN layer
        Args:
            conv_m: Original Conv2d layer (torch.nn.Conv2d)
            bn_m: Original BatchNorm2d layer (torch.nn.BatchNorm2d)
            wbits: Number of bits for weight quantization
            abits: Number of bits for activation quantization
            polarity: 'bipolar' or 'unipolar' for weight quantization
            channel_quant: Whether to use per-channel quantization for weights
            act_bipolar: Whether to use bipolar quantization for activations
            freeze_bn_stats: Whether to freeze batch norm statistics
        """
        assert isinstance(conv_m, torch.nn.Conv2d)
        assert isinstance(bn_m, torch.nn.BatchNorm2d)

        # Initialize the Conv2d part
        super().__init__(conv_m.in_channels, conv_m.out_channels, conv_m.kernel_size,
                         stride=conv_m.stride,
                         padding=conv_m.padding,
                         dilation=conv_m.dilation,
                         groups=conv_m.groups,
                         bias=conv_m.bias is not None,
                         padding_mode=conv_m.padding_mode)

        # Store quantization parameters
        self.wbits = wbits
        self.abits = abits
        self.polarity = polarity
        self.channel_quant = channel_quant
        self.act_bipolar = act_bipolar
        self.dim = 2

        # Initialize quantization functions
        if polarity == 'bipolar':
            self.quan_w_fn = QATQuan_w(bit=self.wbits, all_positive=False, per_channel=self.channel_quant)
        elif polarity == 'unipolar':
            self.quan_w_fn = QATQuan_w(bit=self.wbits, all_positive=True, per_channel=self.channel_quant)
        else:
            self.quan_w_fn = QATQuan_w(bit=self.wbits, all_positive=True, per_channel=self.channel_quant)

        act_all_positive = not act_bipolar
        if act_symmetric:
            self.quan_a_fn = QATQuan_a_sym(bit=self.abits, all_positive=act_all_positive, per_channel=False)
            self.quan_a_out_fn = QATQuan_a_sym(bit=self.abits, all_positive=act_all_positive, per_channel=False)
        else:
            self.quan_a_fn = QATQuan_a_asym(bit=self.abits, all_positive=act_all_positive, per_channel=False)
            self.quan_a_out_fn = QATQuan_a_asym(bit=self.abits, all_positive=act_all_positive, per_channel=False)


        # Copy weights from original conv layer
        self.weight = torch.nn.Parameter(conv_m.weight.detach())

        # Initialize weight quantizer from weights
        self.quan_w_fn.init_from(conv_m.weight)

        # Initialize activation quantizers with reasonable defaults
        # self._init_activation_quantizers()

        if conv_m.bias is not None:
            self.bias = torch.nn.Parameter(conv_m.bias.detach())

        # Initialize BatchNorm
        self.bn = _BN_CLASS_MAP[self.dim](self.out_channels, bn_m.eps, bn_m.momentum, True, True)

        # Copy BatchNorm parameters
        self.bn.weight = torch.nn.Parameter(bn_m.weight.detach())
        self.bn.bias = torch.nn.Parameter(bn_m.bias.detach())
        if bn_m.running_mean is not None:
            self.bn.running_mean = bn_m.running_mean.clone()
        if bn_m.running_var is not None:
            self.bn.running_var = bn_m.running_var.clone()
        if bn_m.num_batches_tracked is not None:
            self.bn.num_batches_tracked = bn_m.num_batches_tracked.clone()
        else:
            self.bn.num_batches_tracked = torch.tensor(0)

        self.weight = conv_m.weight
        self.bias = conv_m.bias

        self.bn.weight = bn_m.weight
        self.bn.bias = bn_m.bias
        self.bn.running_mean = bn_m.running_mean
        self.bn.running_var = bn_m.running_var
        self.bn.num_batches_tracked = torch.tensor(0)
        self.bn.momentum = bn_m.momentum
        self.bn.eps = bn_m.eps

        # BatchNorm control
        self.bn_frozen = freeze_bn_stats if self.training else True
        self.conv_bn_fused = False

        # Set BN mode based on training state and freeze_bn_stats
        if self.training:
            if freeze_bn_stats:
                self.freeze_bn_stats()
            else:
                self.update_bn_stats()
        else:
            self.freeze_bn_stats()

    def _init_activation_quantizers(self):
        """
        Initialize activation quantizers with reasonable default scales.
        This prevents NaN issues when training starts before scales are learned from data.

        For activations after BatchNorm, typical range is approximately [-3, 3].
        For symmetric 8-bit quantization: scale = max_abs_val / (2^(bits-1) - 1)
        """
        # Typical activation range after BatchNorm
        typical_range = 3.0

        # Calculate default scale based on quantization mode
        if self.quan_a_fn.symmetric:
            # Symmetric: scale = range / (2^(bits-1) - 1)
            default_scale = typical_range / (2 ** (self.abits - 1) - 1)
        else:
            # Asymmetric: scale = (2 * range) / (2^bits - 1)
            default_scale = (2 * typical_range) / (2 ** self.abits - 1)

        # Ensure scale is not too small
        default_scale = max(default_scale, 1e-8)

        # Initialize input activation quantizer
        with torch.no_grad():
            self.quan_a_fn.s.data.fill_(default_scale)
        self.quan_a_fn.init_state = 1  # Mark as initialized

        # Initialize output activation quantizer
        with torch.no_grad():
            self.quan_a_out_fn.s.data.fill_(default_scale)
        self.quan_a_out_fn.init_state = 1  # Mark as initialized

    @property
    def weights_nbits(self):
        return self.wbits

    @property
    def activations_nbits(self):
        return self.abits

    def reset_bn_parameters(self) -> None:
        """Reset BatchNorm parameters"""
        self.bn.reset_running_stats()
        init.uniform_(self.bn.weight)
        init.zeros_(self.bn.bias)
        # Conv bias initialization
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(float(fan_in))
            init.uniform_(self.bias, -bound, bound)

    def update_bn_stats(self) -> None:
        """Enable BatchNorm statistics updates"""
        self.bn_frozen = False

    def freeze_bn_stats(self) -> None:
        """Freeze BatchNorm statistics"""
        self.bn_frozen = True

    # pylint: disable=W0622
    def _conv_forward(self, input: torch.Tensor, weight: torch.Tensor,
                      bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Perform convolution forward pass"""
        if self.padding_mode != 'zeros':
            # pylint: disable=not-callable
            return F.conv2d(F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode),
                            weight, bias, self.stride, _pair(0), self.dilation, self.groups)
        # pylint: disable=not-callable
        return F.conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    # pylint: disable=W0221, W0622
    def _forward(self, input: torch.Tensor):
        """
        Forward pass implementing fused Conv+BN behavior with LSQ quantization.
        This approach follows the formulation described in https://arxiv.org/pdf/1806.08342.pdf
        and provides numerically accurate fusion for both training and inference.
        """
        assert self.bn.running_var is not None
        assert self.bn.running_mean is not None

        # Quantize input activation
        input = self.quan_a_fn(input)

        # Placeholder zero bias for convolution
        bias_zero = torch.zeros(self.out_channels, dtype=input.dtype, device=self.weight.device)

        # Build shape expanders for broadcasting
        w_shape = [1] * self.weight.ndim
        w_shape[0] = -1
        b_shape = [1] * self.weight.ndim
        b_shape[1] = -1

        if self.training and not self.bn_frozen:
            # ---- Training mode: use batch stats for dynamic fusion ----
            raw_out = self._conv_forward(input, self.weight, bias_zero)

            # Update BN running stats (in-place, no gradient)
            with torch.no_grad():
                self.bn(raw_out + (self.bias.reshape(b_shape) if self.bias is not None else 0))

            # Fuse Conv+BN using running stats
            run_std = (self.bn.running_var + self.bn.eps).sqrt()
            w_scale = (self.bn.weight / run_std).reshape(w_shape)
            fused_w = self.quan_w_fn(self.weight * w_scale)
            fused_out = self._conv_forward(input, fused_w, bias_zero)

            # Compute batch-level normalization adjustment
            avg_axes = [0] + list(range(2, self.weight.ndim))
            mean = raw_out.mean(avg_axes)
            var = (raw_out - mean.reshape(b_shape)).pow(2).mean(avg_axes)
            std = (var + self.bn.eps).sqrt()

            # Apply correction using batch statistics
            fused_out *= (run_std / std).reshape(b_shape)

            active_mean, active_std = mean, std

        else:
            # ---- Inference mode: use stored running stats ----
            run_std = (self.bn.running_var + self.bn.eps).sqrt()
            w_scale = (self.bn.weight / run_std).reshape(w_shape)
            fused_w = self.quan_w_fn(self.weight * w_scale)
            fused_out = self._conv_forward(input, fused_w, bias_zero)

            active_mean = self.bn.running_mean - (self.bias if self.bias is not None else 0)
            active_std = run_std

        # ---- Compute fused bias ----
        fused_bias = self.bn.bias - self.bn.weight * active_mean / active_std
        fused_out += fused_bias.reshape(b_shape)

        # ---- Ensure bias contributes to loss (for DDP sync) ----
        if self.bias is not None:
            fused_out += (self.bias - self.bias).reshape(b_shape)

        # Quantize output activation
        fused_out = self.quan_a_out_fn(fused_out)

        return fused_out

    def _prepare_for_export_manual(self):
        """Prepare layer for manual export mode"""
        if not self._prepared_for_export_manual:
            self.quan_w_fn.set_thresholds(export_bit=8)
            self.quan_a_fn.set_thresholds(export_bit=8)
            self._prepared_for_export_manual = True

    # pylint: disable=W0221, W0622
    def _forward_export_manual(self, input: torch.Tensor):
        """Forward pass for manual export mode"""
        assert self.bn.running_var is not None
        assert self.bn.running_mean is not None

        input = self.quan_a_fn.forward_export_manual(input)

        zero_bias = torch.zeros(self.out_channels, device=self.weight.device, dtype=input.dtype)
        weight_shape = [1] * len(self.weight.shape)
        weight_shape[0] = -1
        bias_shape = [1] * len(self.weight.shape)
        bias_shape[1] = -1

        # Fused conv + bn using running statistics
        running_std = torch.sqrt(self.bn.running_var + self.bn.eps)
        scale_factor = self.bn.weight / running_std
        scaled_weight = self.quan_w_fn.forward_export_manual(
            self.weight * scale_factor.reshape(weight_shape)
        )
        conv_bn = self._conv_forward(input, scaled_weight, zero_bias)

        fused_mean = self.bn.running_mean - (self.bias if self.bias is not None else 0)
        fused_std = running_std

        # Compute and add fused bias
        fused_bias = self.bn.bias - self.bn.weight * fused_mean / fused_std
        conv_bn += fused_bias.reshape(bias_shape)

        # HACK: ensure conv bias participates in computation
        if self.bias is not None:
            conv_bn += (self.bias - self.bias).reshape(bias_shape)

        return conv_bn

    def _prepare_for_export_fakequant(self):
        """Prepare layer for fake quantization export mode"""
        if not self._prepared_for_export_fakequant:
            self.quan_w_fn.set_thresholds(export_bit=8)
            self.quan_a_fn.set_thresholds(export_bit=8)
            self.quan_a_out_fn.set_thresholds(export_bit=8)
            self._prepared_for_export_fakequant = True

    # pylint: disable=W0221, W0622
    def _forward_export_fakequant(self, input: torch.Tensor):
        """Forward pass for fake quantization export mode"""
        assert self.bn.running_var is not None
        assert self.bn.running_mean is not None

        input = self.quan_a_fn.forward_export_fakequant(input)

        zero_bias = torch.zeros(self.out_channels, device=self.weight.device, dtype=input.dtype)
        weight_shape = [1] * len(self.weight.shape)
        weight_shape[0] = -1
        bias_shape = [1] * len(self.weight.shape)
        bias_shape[1] = -1

        # Fused conv + bn using running statistics
        running_std = torch.sqrt(self.bn.running_var + self.bn.eps)
        scale_factor = self.bn.weight / running_std
        scaled_weight = self.quan_w_fn.forward_export_fakequant(
            self.weight * scale_factor.reshape(weight_shape)
        )
        conv_bn = self._conv_forward(input, scaled_weight, zero_bias)

        fused_mean = self.bn.running_mean - (self.bias if self.bias is not None else 0)
        fused_std = running_std

        # Compute and add fused bias
        fused_bias = self.bn.bias - self.bn.weight * fused_mean / fused_std
        conv_bn += fused_bias.reshape(bias_shape)

        # HACK: ensure conv bias participates in computation
        # if self.bias is not None:
        #     conv_bn += (self.bias - self.bias).reshape(bias_shape)

        conv_bn = self.quan_a_out_fn.forward_export_fakequant(conv_bn)

        return conv_bn

    def train(self, mode: bool = True) -> Self:
        """Set training mode"""
        # pylint: disable=W0201
        self.training = mode
        if not self.bn_frozen:
            for module in self.children():
                module.train(mode)
        return self

    @property
    def is_quantized(self) -> bool:
        return True
