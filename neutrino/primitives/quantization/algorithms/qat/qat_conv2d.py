###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

import torch
import numpy as np
from .qat_base import QuantizedConv2D, QATQuan_w, QATQuan_a_sym, QATQuan_a_asym

class QATConv2D(QuantizedConv2D):
    def __init__(self, m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False):
        """
        Returns an QAT quantization Conv2d layer
            -  m: Original Conv2d layer. Must be a torch Conv2d layer.
            - 'wbits': Number of bits used for representing weights
            - 'abits': Number of bits used for representing activations
            - 'polarity': can be 'bipolar' or nothing:
                - 'bipolar': Quantizes the input tensor with the requested number of bits
                             in a symmetric range around 0 (both positive and negative integers
                             can be used for quantization). This option is particularly good for
                             weight quantization.
                - 'unipolar': If no option is provided, or unipolar option is used, input tensor is
                              quantized with the requested number of bits in positive integer domain.
            - 'channel_quant': True, False:
                - True: Per channel quantization is used. This Option will increase the number
                        of scaling factors. It will force the model to learns a dedicated
                        scaling factor for each weight channel (not applicable to activaitons).
                - False: Per channel quantization is disabled. A single scaling factor is learned
                         for the entire input tensor (weight or actviation).
            - 'act_bipolar': True, False:
                - True: Use bipolar values for quantizing activations.
                - False: Use all positive values for quantizing activations.
        """
        assert isinstance(m, torch.nn.Conv2d)
        super().__init__(m.in_channels, m.out_channels, m.kernel_size,
                         stride=m.stride,
                         padding=m.padding,
                         dilation=m.dilation,
                         groups=m.groups,
                         bias=m.bias is not None,
                         padding_mode=m.padding_mode)
        self.wbits = wbits
        self.abits = abits
        self.polarity = polarity
        self.channel_quant = channel_quant
        self.act_bipolar = act_bipolar

        # Initialize weight quantizer
        if polarity == 'bipolar':
            self.quan_w_fn = QATQuan_w(bit=self.wbits, all_positive=False, per_channel=self.channel_quant)
        elif polarity == 'unipolar':
            self.quan_w_fn = QATQuan_w(bit=self.wbits, all_positive=True, per_channel=self.channel_quant)
        else:
            self.quan_w_fn = QATQuan_w(bit=self.wbits, all_positive=True, per_channel=self.channel_quant)

        # Initialize activation quantizer
        act_all_positive = not act_bipolar
        if act_symmetric:
            self.quan_a_fn = QATQuan_a_sym(bit=self.abits, all_positive=act_all_positive, per_channel=False)
        else:
            self.quan_a_fn = QATQuan_a_asym(bit=self.abits, all_positive=act_all_positive, per_channel=False)
        # note: act set to bipolar and N6 doesn't support unsigned input


        # Copy weights from original layer
        self.weight = torch.nn.Parameter(m.weight.detach())

        # Initialize weight quantizer from weights
        self.quan_w_fn.init_from(m.weight)

        # Initialize activation quantizer with reasonable defaults
        # self._init_activation_quantizers()

        if m.bias is not None:
            self.bias = torch.nn.Parameter(m.bias.detach())

    def _init_activation_quantizers(self):
        """
        Initialize activation quantizers with reasonable default scales.
        This prevents NaN issues when training starts before scales are learned from data.

        For activations, typical range is approximately [-3, 3] after normalization.
        For symmetric 8-bit quantization: scale = max_abs_val / (2^(bits-1) - 1)
        """
        # Typical activation range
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

    @property
    def weights_nbits(self):
        return self.wbits

    @property
    def activations_nbits(self):
        return self.abits

    def compute_module_complexity(self, inputs, outputs):
        output = outputs
        if isinstance(outputs, tuple):
            output = outputs[0]
        batch_size = output.shape[0]
        output_dims = list(output.shape[2:])
        kernel_dims = list(self.kernel_size)
        in_channels = self.in_channels
        out_channels = self.out_channels
        groups = self.groups

        filters_per_channel = out_channels // groups
        conv_per_position_flops = int(np.prod(kernel_dims)) * \
                                  in_channels * filters_per_channel

        active_elements_count = batch_size * int(np.prod(output_dims))
        overall_conv_flops = conv_per_position_flops * active_elements_count

        bias_flops = 0
        if self.bias is not None:
            bias_flops = out_channels * active_elements_count
        out = {}
        out = dict(flops=overall_conv_flops + bias_flops,  # module wide
                   param_size={'weight': self.wbits / 8},  # bytes per param, defaut is 4 bytes per param
                   activation_size=self.abits / 8)  # module wide
        return out

    # pylint: disable=W0221
    def _forward(self, x):
        quantized_weight = self.quan_w_fn(self.weight)
        quantized_act = self.quan_a_fn(x)
        x = torch.nn.functional.conv2d(quantized_act, quantized_weight, bias=self.bias, stride=self.stride,
                                          padding=self.padding, groups=self.groups, dilation=self.dilation)
        return x

    def _prepare_for_export_manual(self):
        if not self._prepared_for_export_manual:  # can only call once
            self.quan_w_fn.set_thresholds(export_bit=8)
            self.quan_a_fn.set_thresholds(export_bit=8)
            self._prepared_for_export_manual = True

    # pylint: disable=W0221
    def _forward_export_manual(self, x):
        quantized_weight = self.quan_w_fn.forward_export_manual(self.weight)
        quantized_act = self.quan_a_fn.forward_export_manual(x)
        x = torch.nn.functional.conv2d(quantized_act, quantized_weight, bias=self.bias, stride=self.stride,
                                          padding=self.padding, groups=self.groups, dilation=self.dilation)
        return x

    def _prepare_for_export_fakequant(self):
        if not self._prepared_for_export_fakequant:  # can only call once
            self.quan_w_fn.set_thresholds(export_bit=8)
            self.quan_a_fn.set_thresholds(export_bit=8)
            self._prepared_for_export_fakequant = True

    # pylint: disable=W0221
    def _forward_export_fakequant(self, x):
        quantized_weight = self.quan_w_fn.forward_export_fakequant(self.weight)
        quantized_act = self.quan_a_fn.forward_export_fakequant(x)
        x = torch.nn.functional.conv2d(quantized_act, quantized_weight, bias=self.bias, stride=self.stride,
                                          padding=self.padding, groups=self.groups, dilation=self.dilation)
        return x
