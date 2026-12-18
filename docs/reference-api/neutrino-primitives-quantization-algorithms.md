---
myst:
  html_meta:
    description: "Reference of neutrino.primitives.quantization.algorithms: the QAT layers that replace Conv1d, Conv2d, Linear, Conv+BatchNorm, RNN, LSTM, GRU, and MultiheadAttention, the learned-scale fake quantizers, the export base classes, and ExportMode."
---

# neutrino.primitives.quantization.algorithms

This package contains the layers that `ModelAdapter.quantize()` puts in place of float PyTorch layers
for quantization-aware training (QAT), the learned-scale fake quantizers inside these layers, and the base
classes that switch a layer between QAT and ONNX export behavior. Use it to inspect a quantized
model (learned scales, bit widths), to identify QAT layers with `isinstance`, or to build a QAT layer
by hand. The classes are defined in `neutrino/primitives/quantization/algorithms/qat/`.

> **Note:** Advanced API. Most programs use these classes indirectly through
> [ModelAdapter](neutrino.md#modeladapter); use them directly only to inspect or extend a quantized
> model. Names and signatures can change between releases.

```python
from neutrino.primitives.quantization.algorithms import (
    QATConv2D, QATLinear, QATLSTM, QATQuan_w, QATQuan_a_sym, QATQuan_a_asym, ExportMode,
)
# Exported only by the qat subpackage:
from neutrino.primitives.quantization.algorithms.qat import QuantizedConv2D, QuantizedConv2D_
```

> **Note:** Every name on this page is importable from `neutrino.primitives.quantization.algorithms`
> and from `neutrino.primitives.quantization.algorithms.qat`, except `QuantizedConv2D` and
> `QuantizedConv2D_` (only `...algorithms.qat`) and `QuantizedModule` (not exported; import it from
> `...algorithms.qat.qat_base`).

## Summary

**QAT layers**

| API | Replaces | Description |
|-----|----------|-------------|
| [`QATConv1D`](#qatconv1d) | `torch.nn.Conv1d` | 1D convolution with fake-quantized weight and input. |
| [`QATConv2D`](#qatconv2d) | `torch.nn.Conv2d` | 2D convolution with fake-quantized weight and input. |
| [`QATLinear`](#qatlinear) | `torch.nn.Linear` | Linear layer with fake-quantized weight and input. |
| [`QATConv1DBN`](#qatconv1dbn) | `torch.nn.Conv1d` + `torch.nn.BatchNorm1d` | 1D convolution with BatchNorm folded into the quantized weight. |
| [`QATConv2DBN`](#qatconv2dbn) | `torch.nn.Conv2d` + `torch.nn.BatchNorm2d` | 2D convolution with BatchNorm folded into the quantized weight. |
| [`QATRNN`](#qatrnn) | `torch.nn.RNN` | Vanilla RNN (tanh or relu) with quantized weights, wrapped or unrolled. |
| [`QATLSTM`](#qatlstm) | `torch.nn.LSTM` | LSTM with quantized weights, wrapped or unrolled. |
| [`QATGRU`](#qatgru) | `torch.nn.GRU` | GRU with quantized weights, wrapped or unrolled. |
| [`QATMultiheadAttention`](#qatmultiheadattention) | `torch.nn.MultiheadAttention` | Multi-head attention with quantized projections and three activation quantizers. |

**Fake quantizers**

| API | Description |
|-----|-------------|
| [`QATQuan_w`](#qatquan_w) | Learned-scale weight quantizer, per-tensor or per-channel, zero point 0. |
| [`QATQuan_a_sym`](#qatquan_a_sym) | Learned-scale symmetric activation quantizer, zero point 0. |
| [`QATQuan_a_asym`](#qatquan_a_asym) | Learned-scale asymmetric activation quantizer with a learned zero point. |

**Export wrappers (base classes)**

| API | Import path | Description |
|-----|-------------|-------------|
| [`QuantizedModule`](#quantizedmodule) | `...algorithms.qat.qat_base` only | Common base: QAT / manual export / fake-quant export dispatch. |
| [`QuantizedConv2D`](#quantizedconv2d) | `...algorithms.qat` only | Base of `QATConv2D` and `QATConv2DBN` (subclass of `torch.nn.Conv2d`). |
| [`QuantizedConv2D_`](#quantizedconv2d_) | `...algorithms.qat` only | Base of `QATLinear` (subclass of `torch.nn.Linear`). |
| [`QuantizedConv1D`](#quantizedconv1d) | `...algorithms` and `...algorithms.qat` | Base of `QATConv1D` and `QATConv1DBN` (subclass of `torch.nn.Conv1d`). |
| [`QuantizedRNN`](#quantizedrnn) | `...algorithms` and `...algorithms.qat` | Base of `QATRNN`, `QATLSTM`, and `QATGRU`. |
| [`QuantizedMultiheadAttention`](#quantizedmultiheadattention) | `...algorithms` and `...algorithms.qat` | Base class for attention; **not** a base of `QATMultiheadAttention` (see its section). |

**Enums**

| API | Description |
|-----|-------------|
| [`ExportMode`](#exportmode) | Selects the manual (float) or fake-quant ONNX export of QAT layers. |

## QATConv1D

```python
class neutrino.primitives.quantization.algorithms.QATConv1D(m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False)
```

Replaces a `torch.nn.Conv1d`. The weight goes through a [`QATQuan_w`](#qatquan_w) and the input
through an activation quantizer; the convolution runs in FP32 on the fake-quantized tensors. The bias
and the output are not quantized. Subclass of [`QuantizedConv1D`](#quantizedconv1d). Defined in
`qat/qat_conv1d.py`.

The configuration of `m` (`in_channels`, `out_channels`, `kernel_size`, `stride`, `padding`,
`dilation`, `groups`, bias presence, `padding_mode`) is copied. The weight and bias become new
parameters created with `detach()`, so they share storage with the tensors of `m`. The weight
quantizer scale is initialized from `m.weight`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `torch.nn.Conv1d` | required | Float layer to replace. |
| `wbits` | `int` | required | Weight bit width (configuration key `wbits`). |
| `abits` | `int` | required | Input activation bit width (`abits`). |
| `act_symmetric` | `bool` | `True` | `True`: [`QATQuan_a_sym`](#qatquan_a_sym); `False`: [`QATQuan_a_asym`](#qatquan_a_asym) (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | Weight range: `'bipolar'` is signed; any other value is unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One weight scale per output channel (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | `True`: signed activation range; `False`: unsigned. `ModelAdapter` passes `act_polarity == 'bipolar'`. |

> **Note:** The class default `act_bipolar=False` (unsigned activations) differs from the
> configuration default `act_polarity: bipolar`. See [QAT quantizer keys](../configuration.md#qat-quantizer-keys).

**Raises:** `AssertionError` — when `m` is not a `torch.nn.Conv1d`.

**Attributes** (in addition to those of `torch.nn.Conv1d`)

| Name | Type | Description |
|------|------|-------------|
| `wbits`, `abits` | `int` | Bit widths given to the constructor. |
| `polarity`, `channel_quant`, `act_bipolar` | `str`, `bool`, `bool` | Constructor arguments. |
| `quan_w_fn` | `QATQuan_w` | Weight quantizer. |
| `quan_a_fn` | `QATQuan_a_sym` or `QATQuan_a_asym` | Input activation quantizer (always per-tensor). |
| `weights_nbits`, `activations_nbits` | `int` (property) | Return `wbits` and `abits`. |

**Modes:** the computation is the same in `train()` and `eval()`: fake quantization stays active. After
[`prepare_for_export_manual()`](#quantizedmoduleprepare_for_export_manual), `forward` runs the plain
FP32 convolution; after [`prepare_for_export_fakequant()`](#quantizedmoduleprepare_for_export_fakequant),
it uses `torch.fake_quantize_*` operators with an 8-bit integer range.

### QATConv1D.forward

```python
QATConv1D.forward(x)
```

Returns `torch.nn.functional.conv1d(quan_a_fn(x), quan_w_fn(weight), bias=bias, stride=stride, padding=padding, groups=groups, dilation=dilation)`.

> **Note:** `forward` passes `padding` directly to `conv1d`, so a `padding_mode` other than `'zeros'`
> is copied from `m` but not applied.

**Returns:** `torch.Tensor` — FP32 output, not quantized.

## QATConv2D

```python
class neutrino.primitives.quantization.algorithms.QATConv2D(m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False)
```

Replaces a `torch.nn.Conv2d`. Same behavior as [`QATConv1D`](#qatconv1d) with a 2D convolution.
Subclass of [`QuantizedConv2D`](#quantizedconv2d). Defined in `qat/qat_conv2d.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `torch.nn.Conv2d` | required | Float layer to replace. Its configuration is copied; weight and bias share storage with `m`. |
| `wbits` | `int` | required | Weight bit width (`wbits`). |
| `abits` | `int` | required | Input activation bit width (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric (`QATQuan_a_sym`) or asymmetric (`QATQuan_a_asym`) input quantizer (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One weight scale per output channel (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |

**Raises:** `AssertionError` — when `m` is not a `torch.nn.Conv2d`.

**Attributes:** `wbits`, `abits`, `polarity`, `channel_quant`, `act_bipolar`, `quan_w_fn`, `quan_a_fn`,
`weights_nbits`, `activations_nbits`, as in [`QATConv1D`](#qatconv1d), plus the attributes of
`torch.nn.Conv2d`.

**Modes:** as in [`QATConv1D`](#qatconv1d).

**Example**

```python
import torch
from torch import nn
from neutrino.primitives.quantization.algorithms import QATConv2D

conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
qconv = QATConv2D(conv, wbits=4, abits=8, channel_quant=True, act_bipolar=True)

y = qconv(torch.randn(2, 3, 32, 32))              # FP32 output from fake-quantized tensors
print(qconv.quan_w_fn.s.shape)                    # torch.Size([16, 1, 1, 1]): one scale per channel
print(qconv.weights_nbits, qconv.activations_nbits)  # 4 8
```

### QATConv2D.forward

```python
QATConv2D.forward(x)
```

Returns `torch.nn.functional.conv2d(quan_a_fn(x), quan_w_fn(weight), bias=bias, stride=stride, padding=padding, groups=groups, dilation=dilation)`.
As in `QATConv1D`, a `padding_mode` other than `'zeros'` is not applied.

**Returns:** `torch.Tensor` — FP32 output, not quantized.

## QATLinear

```python
class neutrino.primitives.quantization.algorithms.QATLinear(m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False)
```

Replaces a `torch.nn.Linear`. The weight and the input are fake-quantized; the bias and the output stay
FP32. With `channel_quant=True`, there is one weight scale per output feature. Subclass of
[`QuantizedConv2D_`](#quantizedconv2d_), which derives from `torch.nn.Linear`. Defined in
`qat/qat_linear.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `torch.nn.Linear` | required | Float layer to replace. `in_features`, `out_features`, `weight`, and `bias` are read. The type is not checked. |
| `wbits` | `int` | required | Weight bit width (`wbits`). |
| `abits` | `int` | required | Input activation bit width (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric input quantizer (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One weight scale per output feature (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |

> **Warning:** The layer is created as `torch.nn.Linear(m.in_features, m.out_features)`, which always
> has a bias. When `m.bias` is `None`, `QATLinear` keeps this randomly initialized bias and adds it in
> `forward`.

**Attributes:** `wbits`, `abits`, `polarity`, `channel_quant`, `act_bipolar`, `quan_w_fn`, `quan_a_fn`,
`weights_nbits`, `activations_nbits`, as in [`QATConv1D`](#qatconv1d), plus the attributes of
`torch.nn.Linear`.

**Modes:** as in [`QATConv1D`](#qatconv1d).

> **Note:** `compute_module_complexity()` and `dlrt_format()` read `kernel_size` or `in_channels`,
> which `torch.nn.Linear` does not have; both raise `AttributeError` on a `QATLinear`.

### QATLinear.forward

```python
QATLinear.forward(x)
```

Returns `torch.nn.functional.linear(quan_a_fn(x), quan_w_fn(weight), bias=bias)`.

**Returns:** `torch.Tensor` — FP32 output, not quantized.

## QATConv1DBN

```python
class neutrino.primitives.quantization.algorithms.QATConv1DBN(conv_m, bn_m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False, freeze_bn_stats=False)
```

Replaces a `torch.nn.Conv1d` followed by a `torch.nn.BatchNorm1d` (configuration key `bn_fuse: true`).
The BatchNorm is folded into the convolution weight before weight quantization, following
[Jacob et al., arXiv:1806.08342](https://arxiv.org/abs/1806.08342). The input and the output are
fake-quantized. Subclass of [`QuantizedConv1D`](#quantizedconv1d). Defined in
`qat/qat_convbn1d_fused.py`. See [Fused convolution and BatchNorm](../supported-layers.md#fused-convolution-and-batchnorm).

`QATConv1DBN` reuses the tensors of the original layers: `weight` and `bias` are the
`conv_m.weight` and `conv_m.bias` objects, and `bn.weight`, `bn.bias`, `bn.running_mean`, and
`bn.running_var` are those of `bn_m`. Training therefore updates the original modules in place.
`bn.num_batches_tracked` is reset to 0.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `conv_m` | `torch.nn.Conv1d` | required | Convolution to replace. |
| `bn_m` | `torch.nn.BatchNorm1d` | required | BatchNorm that follows `conv_m`. Must be affine and track running statistics. |
| `wbits` | `int` | required | Bit width of the folded weight (`wbits`). |
| `abits` | `int` | required | Bit width of the input and output activations (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric input and output quantizers (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One folded-weight scale per output channel (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |
| `freeze_bn_stats` | `bool` | `False` | Start with frozen BatchNorm statistics. `ModelAdapter` does not set it. |

**Raises:** `AssertionError` — when `conv_m` is not a `torch.nn.Conv1d` or `bn_m` is not a
`torch.nn.BatchNorm1d`.

**Attributes** (in addition to those of `torch.nn.Conv1d`)

| Name | Type | Description |
|------|------|-------------|
| `wbits`, `abits`, `polarity`, `channel_quant`, `act_bipolar` | | Constructor arguments. |
| `quan_w_fn` | `QATQuan_w` | Quantizer of the folded weight. |
| `quan_a_fn` | `QATQuan_a_sym` or `QATQuan_a_asym` | Input activation quantizer. |
| `quan_a_out_fn` | `QATQuan_a_sym` or `QATQuan_a_asym` | Output activation quantizer. |
| `bn` | `torch.nn.BatchNorm1d` | BatchNorm holding the parameters and statistics of `bn_m`. |
| `bn_frozen` | `bool` | `True` when the BatchNorm statistics are frozen. |
| `is_quantized` | `bool` (property) | Always `True`. |
| `weights_nbits`, `activations_nbits` | `int` (property) | Return `wbits` and `abits`. |

**Modes**

| Mode | Behavior |
|------|----------|
| `train()` and `bn_frozen` is `False` | Batch statistics; BatchNorm running statistics are updated. |
| `eval()`, or `bn_frozen` is `True` | Running statistics; no statistics update. |
| Manual export | Folded FP32 convolution with running statistics; no quantizer applied (input, weight, and output stay FP32). |
| Fake-quant export | Running statistics; input, folded weight, and output use `torch.fake_quantize_*` with an 8-bit range. |

### QATConv1DBN.forward

```python
QATConv1DBN.forward(input: torch.Tensor)
```

Computes the folded convolution. `x_q = quan_a_fn(input)`, `W` is the convolution weight, `b` the
convolution bias (0 when absent), `gamma`, `beta`, `eps` are the BatchNorm parameters:

```text
sigma_run = sqrt(running_var + eps)

# training mode and bn_frozen is False
y_raw = conv(x_q, W)                          # no bias
bn(y_raw + b)                                 # no_grad: only updates running_mean / running_var
y = conv(x_q, quan_w_fn(W * gamma / sigma_run))
y = y * sigma_run / sigma_batch               # sigma_batch = sqrt(batch_var(y_raw) + eps)
y = y + beta - gamma * batch_mean(y_raw) / sigma_batch

# eval mode, or bn_frozen is True
y = conv(x_q, quan_w_fn(W * gamma / sigma_run))
y = y + beta - gamma * (running_mean - b) / sigma_run

output = quan_a_out_fn(y)
```

Batch mean and (biased) variance are computed over every axis except the channel axis.

**Returns:** `torch.Tensor` — fake-quantized output.

**Raises:** `AssertionError` — when `bn.running_mean` or `bn.running_var` is `None`.

### QATConv1DBN.freeze_bn_stats

```python
QATConv1DBN.freeze_bn_stats() -> None
```

Sets `bn_frozen = True`. `forward` then uses the running statistics, also in training mode, and
stops updating them.

### QATConv1DBN.update_bn_stats

```python
QATConv1DBN.update_bn_stats() -> None
```

Sets `bn_frozen = False`. In training mode, `forward` uses batch statistics and updates the running
statistics again.

### QATConv1DBN.reset_bn_parameters

```python
QATConv1DBN.reset_bn_parameters() -> None
```

Resets the BatchNorm running statistics, fills `bn.weight` with uniform values in `[0, 1)`, sets
`bn.bias` to 0, and re-initializes the convolution bias (if any) uniformly in
`[-1/sqrt(fan_in), 1/sqrt(fan_in)]`. Because the tensors are shared, the original `conv_m` and `bn_m`
are modified too.

### QATConv1DBN.train

```python
QATConv1DBN.train(mode: bool = True) -> Self
```

Sets `training = mode`. When `bn_frozen` is `False`, it also calls `train(mode)` on the direct child
modules (`bn` and the quantizers); when `bn_frozen` is `True`, the child modules keep their mode.

**Returns:** `QATConv1DBN` — the layer itself.

## QATConv2DBN

```python
class neutrino.primitives.quantization.algorithms.QATConv2DBN(conv_m, bn_m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False, freeze_bn_stats=False)
```

Replaces a `torch.nn.Conv2d` followed by a `torch.nn.BatchNorm2d`. Same behavior, attributes, and
modes as [`QATConv1DBN`](#qatconv1dbn) with a 2D convolution and `bn` of type
`torch.nn.BatchNorm2d`. Subclass of [`QuantizedConv2D`](#quantizedconv2d). Defined in
`qat/qat_convbn_fused.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `conv_m` | `torch.nn.Conv2d` | required | Convolution to replace. |
| `bn_m` | `torch.nn.BatchNorm2d` | required | BatchNorm that follows `conv_m`. Must be affine and track running statistics. |
| `wbits` | `int` | required | Bit width of the folded weight (`wbits`). |
| `abits` | `int` | required | Bit width of the input and output activations (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric input and output quantizers (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One folded-weight scale per output channel (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |
| `freeze_bn_stats` | `bool` | `False` | Start with frozen BatchNorm statistics. `ModelAdapter` does not set it. |

**Raises:** `AssertionError` — when `conv_m` is not a `torch.nn.Conv2d` or `bn_m` is not a
`torch.nn.BatchNorm2d`; `AttributeError` — when `bn_m` has no affine parameters.

### QATConv2DBN.forward

```python
QATConv2DBN.forward(input: torch.Tensor)
```

Same computation as [`QATConv1DBN.forward`](#qatconv1dbnforward) with `conv2d`. Unlike
`QATConv2D`, the convolution applies `padding_mode` when it is not `'zeros'`.

**Returns:** `torch.Tensor` — fake-quantized output.

### QATConv2DBN.freeze_bn_stats

```python
QATConv2DBN.freeze_bn_stats() -> None
```

Sets `bn_frozen = True`. See [`QATConv1DBN.freeze_bn_stats`](#qatconv1dbnfreeze_bn_stats).

### QATConv2DBN.update_bn_stats

```python
QATConv2DBN.update_bn_stats() -> None
```

Sets `bn_frozen = False`. See [`QATConv1DBN.update_bn_stats`](#qatconv1dbnupdate_bn_stats).

### QATConv2DBN.reset_bn_parameters

```python
QATConv2DBN.reset_bn_parameters() -> None
```

Same as [`QATConv1DBN.reset_bn_parameters`](#qatconv1dbnreset_bn_parameters).

### QATConv2DBN.train

```python
QATConv2DBN.train(mode: bool = True) -> Self
```

Same as [`QATConv1DBN.train`](#qatconv1dbntrain).

## QATRNN

```python
class neutrino.primitives.quantization.algorithms.QATRNN(m: nn.RNN, wbits: int, abits: int, act_symmetric: bool = True, polarity: str = 'bipolar', channel_quant: bool = False, act_bipolar: bool = False, unroll: bool = False)
```

Replaces a `torch.nn.RNN` (`nonlinearity` `'tanh'` or `'relu'`). Subclass of
[`QuantizedRNN`](#quantizedrnn). Defined in `qat/qat_rnn.py`. Two modes, selected by `unroll`
(configuration key `rnn_unroll`); see
[LSTM, GRU, and RNN layers](../supported-layers.md#lstm-gru-and-rnn-layers):

| | Wrapped mode (`unroll=False`) | Unrolled mode (`unroll=True`) |
|---|---|---|
| Weight storage | The original `m`, kept as `rnn_module` (not copied) | Copies in `weights` and `biases` |
| Kernel | `torch._VF.rnn_tanh` / `torch._VF.rnn_relu`, called once per layer | Python loop over layers, time steps, and directions (shared in `qat/qat_rnn_unrolled.py`) |
| Quantized | Input, `weight_ih` and `weight_hh` of every layer and direction, output of every layer | Input, `weight_ih` and `weight_hh`, and every activation of the cell (projections, pre-activation, hidden state), each with its own learned scale shared over the time steps |
| FP32 | Biases, hidden state | Biases (int32 Gemm biases in the ONNX export) |

In both modes, each weight quantizer is initialized from its weight at construction, and dropout is
applied between layers only in training mode.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `nn.RNN` | required | Float layer to replace. `input_size`, `hidden_size`, `num_layers`, `bias`, `batch_first`, `dropout`, `bidirectional`, and `nonlinearity` are copied. |
| `wbits` | `int` | required | Bit width of `weight_ih` and `weight_hh` (`wbits`). |
| `abits` | `int` | required | Activation bit width (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric activation quantizers (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One scale per row (dimension 0) of each weight matrix (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |
| `unroll` | `bool` | `False` | `False`: wrapped mode; `True`: unrolled mode (`rnn_unroll`). |

**Raises:** `AssertionError` — when `m` is not a `torch.nn.RNN`; `ValueError` — when
`m.nonlinearity` is neither `'tanh'` nor `'relu'`.

**Attributes**

| Name | Type | Description |
|------|------|-------------|
| `unroll` | `bool` | Selected mode. |
| `input_size`, `hidden_size`, `num_layers`, `bias`, `batch_first`, `dropout`, `bidirectional`, `nonlinearity` | | Copied from `m`. `bias` is a `bool`. |
| `num_directions` | `int` | 2 when bidirectional, otherwise 1. |
| `wbits`, `abits`, `polarity`, `channel_quant`, `act_bipolar` | | Constructor arguments. |
| `rnn_type` | `str` | `'rnn'` (class attribute). |
| `quan_a_fn` | `QATQuan_a_sym` or `QATQuan_a_asym` | Input quantizer (both modes). |
| `weight_quantizers` | `torch.nn.ModuleDict` | One `QATQuan_w` per weight, keyed `weight_ih_l<k>`, `weight_hh_l<k>`, and `..._reverse` (both modes). |
| `rnn_module` | `torch.nn.RNN` | Wrapped mode only: the original layer, which holds the trainable FP32 weights and biases. |
| `quan_a_out_fns` | `torch.nn.ModuleList` | Wrapped mode: one output quantizer per layer. Unrolled mode: one quantizer per layer for the concatenated directions when bidirectional, otherwise `None`. |
| `cell_quantizers` | `torch.nn.ModuleDict` | Unrolled mode only: keyed `l<k>` / `l<k>_reverse`, a `ModuleDict` of signed activation quantizers for the cell's tensors (QATRNN: `gx`, `gh`, `pre`, `h`; QATLSTM and QATGRU: see their cells). |
| `weights`, `biases` | `torch.nn.ParameterDict` | Unrolled mode only: weight copies, and bias copies (`biases` is `None` when `bias` is `False`). |
| `weights_nbits`, `activations_nbits` | `int` (property) | Return `wbits` and `abits`. |

**Modes:** manual export uses `forward_export_manual` on every quantizer (no quantization ops); fake-quant
export uses `forward_export_fakequant` (8-bit `torch.fake_quantize_*`). The recurrence and the mode
(wrapped or unrolled) stay the same. In unrolled mode both exports name every op of the cell the same
(module scope plus op type, e.g. `/rnn/Mul_3`), which lets the QAT export give each tensor its learned
scale; the unrolled length is fixed at export time.

### QATRNN.forward

```python
QATRNN.forward(x: Tensor, hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `x` | `Tensor` | required | Batched input sequence, `(L, N, input_size)`, or `(N, L, input_size)` when `batch_first`. `PackedSequence` is not supported. |
| `hx` | `Optional[Tensor]` | `None` | Initial hidden state, `(num_layers * num_directions, N, hidden_size)`. Zeros when `None`. |

**Returns:** `Tuple[Tensor, Tensor]` — `(output, h_n)`, with the same shapes as `torch.nn.RNN`. In
wrapped mode, `output` is the quantized output of the last layer and `h_n` is not quantized; in
unrolled mode both are quantized (the hidden-state quantizer).

## QATLSTM

```python
class neutrino.primitives.quantization.algorithms.QATLSTM(m: nn.LSTM, wbits: int, abits: int, act_symmetric: bool = True, polarity: str = 'bipolar', channel_quant: bool = False, act_bipolar: bool = False, unroll: bool = False)
```

Replaces a `torch.nn.LSTM`. Same modes, attributes, and quantization points as [`QATRNN`](#qatrnn);
the wrapped mode calls `torch._VF.lstm` once per layer, and the cell and hidden states stay FP32.
`rnn_type` is `'lstm'`; there is no `nonlinearity` attribute. Subclass of
[`QuantizedRNN`](#quantizedrnn). Defined in `qat/qat_lstm.py`.

Unrolled LSTM cell; `q_<name>` is the quantizer `cell_quantizers[...][<name>]` (`gx`, `gh`, `gates`,
`i`, `f`, `g`, `o`, `fc`, `ig`, `c`, `tc`, `h`):

```text
gx     = q_gx(x @ W_ih_q.T + b_ih + b_hh)          # all time steps at once
gates  = q_gates(gx[t] + q_gh(h_prev @ W_hh_q.T))  # = gx[t] at the first step without hx
i, f, g, o = q_i(sigmoid), q_f(sigmoid), q_g(tanh), q_o(sigmoid) of the four gate slices
c_next = q_c(q_fc(f * c_prev) + q_ig(i * g))
h_next = q_h(o * q_tc(tanh(c_next)))
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `nn.LSTM` | required | Float layer to replace. `input_size`, `hidden_size`, `num_layers`, `bias`, `batch_first`, `dropout`, and `bidirectional` are copied; `proj_size` is not read. |
| `wbits` | `int` | required | Bit width of `weight_ih` and `weight_hh` (`wbits`). |
| `abits` | `int` | required | Activation bit width (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric activation quantizers (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One scale per row of each weight matrix (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |
| `unroll` | `bool` | `False` | `False`: wrapped mode; `True`: unrolled mode (`rnn_unroll`). |

**Raises:** `AssertionError` — when `m` is not a `torch.nn.LSTM`.

### QATLSTM.forward

```python
QATLSTM.forward(x: Tensor, hx: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `x` | `Tensor` | required | Batched input sequence, `(L, N, input_size)`, or `(N, L, input_size)` when `batch_first`. |
| `hx` | `Optional[Tuple[Tensor, Tensor]]` | `None` | `(h_0, c_0)`, each `(num_layers * num_directions, N, hidden_size)`. Zeros when `None`. |

**Returns:** `Tuple[Tensor, Tuple[Tensor, Tensor]]` — `(output, (h_n, c_n))`, as `torch.nn.LSTM`.
In wrapped mode `h_n` and `c_n` are never quantized; in unrolled mode they are the quantized final states.

## QATGRU

```python
class neutrino.primitives.quantization.algorithms.QATGRU(m: nn.GRU, wbits: int, abits: int, act_symmetric: bool = True, polarity: str = 'bipolar', channel_quant: bool = False, act_bipolar: bool = False, unroll: bool = False)
```

Replaces a `torch.nn.GRU`. Same modes, attributes, and quantization points as [`QATRNN`](#qatrnn);
the wrapped mode calls `torch._VF.gru` once per layer. `rnn_type` is `'gru'`; there is no
`nonlinearity` attribute. Subclass of [`QuantizedRNN`](#quantizedrnn). Defined in `qat/qat_gru.py`.

Unrolled GRU cell (gate order `r`, `z`, `n` as in PyTorch); every intermediate has its own quantizer in
`cell_quantizers` (`gx`, `gh`, `ar`, `az`, `r`, `z`, `rhn`, `an`, `n`, `omz`, `a`, `b`, `h`):

```text
r = q_r(sigmoid(q_ar(x W_ir_q + b_ir + b_hr + q_gh(h W_hr_q))))
z = q_z(sigmoid(q_az(x W_iz_q + b_iz + b_hz + q_gh(h W_hz_q))))
n = q_n(tanh(q_an(x W_in_q + b_in + q_rhn(r * q_gh(h W_hn_q + b_hn)))))
h_next = q_h(q_a(q_omz(1 - z) * n) + q_b(z * h))
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `nn.GRU` | required | Float layer to replace. `input_size`, `hidden_size`, `num_layers`, `bias`, `batch_first`, `dropout`, and `bidirectional` are copied. |
| `wbits` | `int` | required | Bit width of `weight_ih` and `weight_hh` (`wbits`). |
| `abits` | `int` | required | Activation bit width (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric activation quantizers (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One scale per row of each weight matrix (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) activation range. |
| `unroll` | `bool` | `False` | `False`: wrapped mode; `True`: unrolled mode (`rnn_unroll`). |

**Raises:** `AssertionError` — when `m` is not a `torch.nn.GRU`.

### QATGRU.forward

```python
QATGRU.forward(x: Tensor, hx: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `x` | `Tensor` | required | Batched input sequence, `(L, N, input_size)`, or `(N, L, input_size)` when `batch_first`. |
| `hx` | `Optional[Tensor]` | `None` | Initial hidden state, `(num_layers * num_directions, N, hidden_size)`. Zeros when `None`. |

**Returns:** `Tuple[Tensor, Tensor]` — `(output, h_n)`, as `torch.nn.GRU`. `h_n` is quantized only in unrolled mode.

## QATMultiheadAttention

```python
class neutrino.primitives.quantization.algorithms.QATMultiheadAttention(m, wbits, abits, act_symmetric=True, polarity='bipolar', channel_quant=False, act_bipolar=False)
```

Replaces a `torch.nn.MultiheadAttention` with a manual attention implementation (no
`scaled_dot_product_attention`). The Q, K, V, and output projection weights are fake-quantized, and
three activation quantizers sit on the inputs, on the softmax output, and before the output
projection. Scores, masks, softmax, dropout, and biases stay FP32. Defined in `qat/qat_attention.py`.
See [MultiheadAttention](../supported-layers.md#multiheadattention).

The weights and biases of `m` are copied (`detach().clone()`): combined `in_proj_weight` when the
query, key, and value dimensions are equal, otherwise `q_proj_weight`, `k_proj_weight`,
`v_proj_weight`. `out_proj` is a new `torch.nn.Linear` holding a copy of the output projection.

> **Warning:** `QATMultiheadAttention` derives from a class named `QuantizedMultiheadAttention` that
> is defined in `qat_attention.py`, not from the exported
> [`QuantizedMultiheadAttention`](#quantizedmultiheadattention) of `qat_base.py`.
> `isinstance(layer, QuantizedMultiheadAttention)` is therefore `False` for a `QATMultiheadAttention`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `m` | `torch.nn.MultiheadAttention` | required | Float layer to replace. |
| `wbits` | `int` | required | Bit width of the projection weights (`wbits`). |
| `abits` | `int` | required | Activation bit width of the three activation quantizers (`abits`). |
| `act_symmetric` | `bool` | `True` | Symmetric or asymmetric activation quantizers (`act_symmetric`). |
| `polarity` | `str` | `'bipolar'` | `'bipolar'`: signed weights; any other value: unsigned (`weight_polarity`). |
| `channel_quant` | `bool` | `False` | One scale per output row of each projection weight (`weight_channel_quant`). |
| `act_bipolar` | `bool` | `False` | Signed (`True`) or unsigned (`False`) range of `quan_a_input` and `quan_a_out`. `quan_a_attn` is always unsigned. |

**Raises:** `AssertionError` — when `m` is not a `torch.nn.MultiheadAttention`.

**Attributes**

| Name | Type | Description |
|------|------|-------------|
| `embed_dim`, `num_heads`, `head_dim`, `kdim`, `vdim`, `dropout`, `batch_first` | | Copied from `m`. |
| `add_zero_attn`, `bias_k`, `bias_v` | | Copied from `m` but not used by `forward`. |
| `wbits`, `abits`, `polarity`, `channel_quant` | | Constructor arguments. |
| `in_proj_weight` or `q_proj_weight`, `k_proj_weight`, `v_proj_weight` | `torch.nn.Parameter` | Projection weights (the unused ones are `None`). |
| `in_proj_bias` | `torch.nn.Parameter` or `None` | Q, K, V biases, split in three. |
| `out_proj` | `torch.nn.Linear` | Output projection. |
| `quan_w_in_proj` or `quan_w_q`, `quan_w_k`, `quan_w_v` | `QATQuan_w` | Input projection weight quantizers. |
| `quan_w_out` | `QATQuan_w` | Output projection weight quantizer. |
| `quan_a_input` | `QATQuan_a_sym` or `QATQuan_a_asym` | Shared by `query`, `key`, and `value` (one scale). |
| `quan_a_attn` | `QATQuan_a_sym` or `QATQuan_a_asym` | Softmax output, unsigned (`all_positive=True`). |
| `quan_a_out` | `QATQuan_a_sym` or `QATQuan_a_asym` | Attention output before the output projection. |
| `weights_nbits`, `activations_nbits` | `int` (property) | Return `wbits` and `abits`. |

**Modes:** QAT fake quantization is active in `train()` and `eval()`; dropout on the attention
weights applies only in training mode.

> **Warning:** The manual and fake-quant export forwards of this class are not implemented (their
> body is `pass`). After `prepare_for_export_manual()` or `prepare_for_export_fakequant()`, `forward`
> returns `None`.

### QATMultiheadAttention.forward

```python
QATMultiheadAttention.forward(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)
```

Computes:

```text
q, k, v = linear(quan_a_input(query|key|value), W_q|W_k|W_v quantized, b_q|b_k|b_v)
scores  = (q @ k^T) / sqrt(head_dim)            # per head
scores  = scores + attn_mask                    # if attn_mask is given
scores  = -inf where key_padding_mask is True   # if key_padding_mask is given
p       = quan_a_attn(dropout(softmax(scores)))
out     = linear(quan_a_out(merge_heads(p @ v)), quan_w_out(out_proj.weight), out_proj.bias)
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `query` | `torch.Tensor` | required | `(L, N, E)`, or `(N, L, E)` when `batch_first`. Unbatched inputs are not supported. |
| `key` | `torch.Tensor` | required | `(S, N, kdim)`, or `(N, S, kdim)` when `batch_first`. |
| `value` | `torch.Tensor` | required | `(S, N, vdim)`, or `(N, S, vdim)` when `batch_first`. |
| `key_padding_mask` | `torch.Tensor` or `None` | `None` | Boolean `(N, S)`; `True` positions get a score of `-inf`. |
| `need_weights` | `bool` | `True` | Return the attention weights. |
| `attn_mask` | `torch.Tensor` or `None` | `None` | `(L, S)` or `(N * num_heads, L, S)`, **added** to the scores. Use a float mask (for example `0` and `-inf`); boolean masks are not converted. |
| `average_attn_weights` | `bool` | `True` | Average the returned weights over the heads. |
| `is_causal` | `bool` | `False` | Accepted for compatibility; not used. |

**Returns:** `tuple` — `(attn_output, attn_weights)`. `attn_output` has the layout of `query`.
`attn_weights` is the quantized softmax output after dropout, `(N, num_heads, L, S)` or
`(N, L, S)` when averaged, or `None` when `need_weights=False`.

## QATQuan_w

```python
class neutrino.primitives.quantization.algorithms.QATQuan_w(bit, all_positive, per_channel)
```

Weight fake quantizer with a learnable scale `s` and zero point
0. Every QAT layer uses it for its weights. Defined in `qat/qat_base.py`. See
[Fake quantization with learned scales](../concepts.md#fake-quantization-with-learned-scales).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `bit` | `int` | required | Bit width `b`. |
| `all_positive` | `bool` | required | `True`: unsigned range; `False`: signed range. |
| `per_channel` | `bool` | required | `True`: one scale per index of dimension 0 (output channel). |

Integer range, set by [`set_thresholds`](#qatquan_wset_thresholds):

```text
all_positive=False:  thd_neg = -2^(b-1),  thd_pos = 2^(b-1) - 1     # 8 bits: [-128, 127]
all_positive=True:   thd_neg = 0,         thd_pos = 2^b - 1         # 8 bits: [0, 255]
```

**Attributes**

| Name | Type | Description |
|------|------|-------------|
| `bit`, `all_positive`, `per_channel` | | Constructor arguments. |
| `s` | `torch.nn.Parameter` | Learned scale. `tensor(1.0)` until initialized; shape `(C, 1, ..., 1)` when per-channel. |
| `thd_neg`, `thd_pos` | `int` | Current integer range. |
| `init_state` | `int` | `0` until the first `forward`, then `1`. Plain attribute, not saved in the `state_dict`. |

> **Note:** Because `init_state` is not saved, `ModelAdapter` sets it to 1 when it loads a QAT
> checkpoint, so the loaded scales are not overwritten by the next `forward`.

Fake quantizers behave the same in `train()` and `eval()`; the scale only changes through the
optimizer.

**Example**

```python
from neutrino import ModelAdapter
from neutrino.primitives.quantization.algorithms import QATQuan_w, QATQuan_a_sym, QATQuan_a_asym

adapter = ModelAdapter(model, config_dict="<path/to/qat.yaml>")
qat_model = adapter.quantize()
for name, q in qat_model.named_modules():
    if isinstance(q, (QATQuan_w, QATQuan_a_sym, QATQuan_a_asym)):
        print(name, type(q).__name__, q.bit, (q.thd_neg, q.thd_pos), q.s.detach().flatten()[:4])
```

### QATQuan_w.forward

```python
QATQuan_w.forward(x)
```

Fake-quantizes `x`. On the first call (`init_state == 0`), calls `init_from(x)` first. Then:

```text
N      = x.numel()                     # per-channel: N = x.numel() / x.shape[0]
s      = self.s                        # per-channel: clamp_min(self.s, 1e-8)
x_hat  = round(clamp(x / s, thd_neg, thd_pos)) * s
```

In the backward pass, `round` uses a straight-through estimator (identity gradient), and the gradient
of `s` is multiplied by `1 / sqrt(thd_pos * N)`.

**Returns:** `torch.Tensor` — FP32 tensor on the integer grid, same shape as `x`.

### QATQuan_w.init_from

```python
QATQuan_w.init_from(x, *args, **kwargs)
```

Replaces `s` with a new `torch.nn.Parameter` computed from `x`. Extra arguments are ignored. Does not
change `init_state`.

```text
per-tensor:   s    = 2 * mean(|x|)    / sqrt(thd_pos)
per-channel:  s[c] = 2 * mean(|x[c]|) / sqrt(thd_pos)    # mean over all dimensions except 0
```

> **Note:** QAT layers call `init_from` on their weight in the constructor, but `init_state` stays 0,
> so the first `forward` initializes the scale again from the tensor it receives. For fused
> Conv+BatchNorm layers, this tensor is the BatchNorm-folded weight.

### QATQuan_w.set_thresholds

```python
QATQuan_w.set_thresholds(export_bit=None)
```

Sets `thd_neg` and `thd_pos` for `export_bit` bits, or for `bit` bits when `export_bit` is `None`.

### QATQuan_w.forward_export_manual

```python
QATQuan_w.forward_export_manual(x, export_bit: int = 8)
```

Used in manual export mode. Calls `set_thresholds(export_bit)`, initializes `s` if `init_state` is 0,
and returns `x` **unchanged**, so the exported graph stays FP32 at this point.

**Returns:** `torch.Tensor` — `x`.

### QATQuan_w.forward_export_fakequant

```python
QATQuan_w.forward_export_fakequant(x, export_bit: int = 8)
```

Used in fake-quant export mode. Calls `set_thresholds(export_bit)`, initializes `s` if needed, and
returns `torch.fake_quantize_per_tensor_affine(x, s, 0, thd_neg, thd_pos)`, or
`torch.fake_quantize_per_channel_affine(x, s, 0, axis=0, thd_neg, thd_pos)` when per-channel. The
scale is copied into a constant tensor. `torch.onnx.export` exports these operators as
`QuantizeLinear` / `DequantizeLinear` pairs.

**Returns:** `torch.Tensor` — fake-quantized `x`.

> **Warning:** Both export methods change `thd_neg` and `thd_pos` permanently. Call
> `set_thresholds()` without argument to restore the `bit`-bit range before training again.

## QATQuan_a_sym

```python
class neutrino.primitives.quantization.algorithms.QATQuan_a_sym(bit, all_positive, per_channel)
```

Symmetric activation fake quantizer (zero point 0), selected with `act_symmetric: true`. The
code of `__init__`, `forward`, `init_from`, `set_thresholds`, and `forward_export_manual` is the same
as in [`QATQuan_w`](#qatquan_w), including the integer range and the scale initialization
`s = 2 * mean(|x|) / sqrt(thd_pos)` from the first input batch. Defined in `qat/qat_base.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `bit` | `int` | required | Bit width (`abits`). |
| `all_positive` | `bool` | required | `True`: unsigned range; `False`: signed range. Layers pass `not act_bipolar`. |
| `per_channel` | `bool` | required | QAT layers always pass `False` (per-tensor activations). |

**Attributes:** `bit`, `all_positive`, `per_channel`, `s`, `thd_neg`, `thd_pos`, `init_state`, as in
[`QATQuan_w`](#qatquan_w).

### QATQuan_a_sym.forward

```python
QATQuan_a_sym.forward(x)
```

Same as [`QATQuan_w.forward`](#qatquan_wforward): `x_hat = round(clamp(x / s, thd_neg, thd_pos)) * s`,
with lazy initialization on the first call.

**Returns:** `torch.Tensor` — fake-quantized `x`.

### QATQuan_a_sym.init_from

```python
QATQuan_a_sym.init_from(x, *args, **kwargs)
```

Same as [`QATQuan_w.init_from`](#qatquan_winit_from).

### QATQuan_a_sym.set_thresholds

```python
QATQuan_a_sym.set_thresholds(export_bit=None)
```

Same as [`QATQuan_w.set_thresholds`](#qatquan_wset_thresholds).

### QATQuan_a_sym.forward_export_manual

```python
QATQuan_a_sym.forward_export_manual(x, export_bit: int = 8)
```

Same as [`QATQuan_w.forward_export_manual`](#qatquan_wforward_export_manual): returns `x` unchanged.

### QATQuan_a_sym.forward_export_fakequant

```python
QATQuan_a_sym.forward_export_fakequant(x, export_bit: int = 8)
```

Calls `set_thresholds(export_bit)` and returns
`torch.fake_quantize_per_tensor_affine(x, s, 0, thd_neg, thd_pos)`. Always per-tensor.

**Returns:** `torch.Tensor` — fake-quantized `x`.

## QATQuan_a_asym

```python
class neutrino.primitives.quantization.algorithms.QATQuan_a_asym(bit, all_positive, per_channel)
```

Asymmetric activation fake quantizer with a learnable scale `s` and a learnable zero point `z`,
selected with `act_symmetric: false`. Always per-tensor in `forward` and
`forward_export_fakequant`; `per_channel` is stored but not used there. Defined in
`qat/qat_base.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `bit` | `int` | required | Bit width (`abits`). |
| `all_positive` | `bool` | required | `True`: unsigned range; `False`: signed range. Layers pass `not act_bipolar`. |
| `per_channel` | `bool` | required | Stored; QAT layers always pass `False`. |

**Attributes:** as [`QATQuan_w`](#qatquan_w), plus `z` (`torch.nn.Parameter`, initially
`zeros(1)`): the zero point. `s` and `z` are both learned.

### QATQuan_a_asym.forward

```python
QATQuan_a_asym.forward(x)
```

Initializes `s` and `z` from `x` on the first call, then:

```text
N     = x.numel()
z_r   = round(z)                                   # straight-through estimator
q     = round(clamp(x / s + z_r, thd_neg, thd_pos))  # straight-through estimator
x_hat = (q - z_r) * s
```

The gradients of `s` and `z` are multiplied by `1 / sqrt(thd_pos * N)`.

**Returns:** `torch.Tensor` — fake-quantized `x`.

### QATQuan_a_asym.init_from

```python
QATQuan_a_asym.init_from(x, *args, **kwargs)
```

Sets `s` and `z` in place (no gradient) from the range of `x`:

```text
s = max(max(x) - min(x), 1e-8) / (thd_pos - thd_neg)
z = min(x) - thd_neg * s
```

### QATQuan_a_asym.set_thresholds

```python
QATQuan_a_asym.set_thresholds(export_bit=None)
```

Same as [`QATQuan_w.set_thresholds`](#qatquan_wset_thresholds).

### QATQuan_a_asym.forward_export_manual

```python
QATQuan_a_asym.forward_export_manual(x, export_bit: int = 8)
```

Calls `set_thresholds(export_bit)`, initializes `s` and `z` if needed, and returns `x` unchanged.

### QATQuan_a_asym.forward_export_fakequant

```python
QATQuan_a_asym.forward_export_fakequant(x, export_bit: int = 8)
```

Calls `set_thresholds(export_bit)` and returns
`torch.fake_quantize_per_tensor_affine(x, s, zp, thd_neg, thd_pos)`, where `zp` is `z` converted to
`int32`. The conversion truncates; it does not apply the `round` used by `forward`.

**Returns:** `torch.Tensor` — fake-quantized `x`.

## QuantizedModule

```python
class neutrino.primitives.quantization.algorithms.qat.qat_base.QuantizedModule(*args, **kwargs)
```

Common base class of every QAT layer (not exported by the `algorithms` packages). It is a
`torch.nn.Module` mix-in: arguments are forwarded to the next class in the method resolution order,
for example `torch.nn.Conv2d` for [`QuantizedConv2D`](#quantizedconv2d). It holds two private
flags that select what `forward` runs, and the export interface used by
[`ModelExporter`](neutrino-export.md#modelexporter).

**Attributes**

| Name | Type | Description |
|------|------|-------------|
| `onnx_annotation` | `None` | Set to `None` by the constructor and by both `prepare_for_export_*` methods. |

### QuantizedModule.forward

```python
QuantizedModule.forward(*args, **kwargs)
```

Dispatches to the implementation of the current mode. Subclasses define the three implementations;
the arguments are those of each layer's `forward` on this page.

| State | Implementation | Quantizer method | Use |
|-------|----------------|------------------|-----|
| Default (QAT) | `_forward` | `forward` (learned scale, straight-through estimator) | Training and evaluation in PyTorch |
| After `prepare_for_export_manual()` | `_forward_export_manual` | `forward_export_manual` (identity) | Float ONNX graph (`model_manual.onnx`) |
| After `prepare_for_export_fakequant()` | `_forward_export_fakequant` | `forward_export_fakequant` (`torch.fake_quantize_*`, 8-bit) | Fake-quant ONNX graph (`model_fakequant.onnx`) from which the learned scales are read |

When both flags are set, the manual export implementation wins. See
[How learned scales reach the ONNX model](../onnx-export.md#how-learned-scales-reach-the-onnx-model).

### QuantizedModule.prepare_for_export_manual

```python
QuantizedModule.prepare_for_export_manual()
```

Resets `onnx_annotation`, calls the layer-specific preparation, and switches `forward` to the manual
export implementation. In every QAT layer, the preparation calls `set_thresholds(export_bit=8)` on the
layer quantizers.

> **Warning:** No public method switches a layer back to QAT mode. `ModelExporter` restores the private
> mode flags after an export, but not the quantizer thresholds: after an export, layers with `wbits` or
> `abits` other than 8 use an 8-bit range until `set_thresholds()` is called on their quantizers.

### QuantizedModule.prepare_for_export_fakequant

```python
QuantizedModule.prepare_for_export_fakequant()
```

Same as `prepare_for_export_manual()` for the fake-quant export implementation.

### QuantizedModule.export_mode

```python
QuantizedModule.export_mode  # property
```

**Returns:** `bool` — `True` after either `prepare_for_export_*` method, until the flags are reset.

### QuantizedModule.weights_nbits

```python
QuantizedModule.weights_nbits  # property
```

Raises `NotImplementedError` in the base class. Every QAT layer returns `wbits`.

### QuantizedModule.activations_nbits

```python
QuantizedModule.activations_nbits  # property
```

Raises `NotImplementedError` in the base class. Every QAT layer returns `abits`.

### QuantizedModule.compute_module_complexity

```python
QuantizedModule.compute_module_complexity(inputs, outputs)
```

**Returns:** `dict` — `{'param_size': None, 'activation_size': None, 'flops': None, 'params': None}`
in the base class, which `QATConv1DBN`, `QATConv2DBN`, and the recurrent layers inherit. Overrides:

| Layer | Returned dictionary |
|-------|---------------------|
| `QATConv1D`, `QATConv2D` | `flops` (`prod(kernel_size) * in_channels * (out_channels // groups)` per output position, plus one bias addition per output element when there is a bias), `param_size={'weight': wbits / 8}`, `activation_size=abits / 8` |
| `QATMultiheadAttention` | `flops = 4*N*L*E^2 + 2*N*num_heads*L^2*head_dim` (from `query`, the first element of `inputs`), `param_size`, `activation_size` |
| `QATLinear` | Raises `AttributeError` |

### QuantizedModule.dlrt_format

```python
QuantizedModule.dlrt_format()
```

**Returns:** `dict` — `layer_type` (class name), `quant_a_bits`, `quant_w_bits`, and `quant_type`
(`NotImplemented`). Subclasses add keys: see each wrapper below.

## QuantizedConv2D

```python
class neutrino.primitives.quantization.algorithms.qat.QuantizedConv2D(*args, **kwargs)
```

Subclass of `QuantizedModule` and `torch.nn.Conv2d`; the arguments are those of
`torch.nn.Conv2d`. Base of [`QATConv2D`](#qatconv2d) and [`QATConv2DBN`](#qatconv2dbn). Exported only
by `neutrino.primitives.quantization.algorithms.qat`.

### QuantizedConv2D.dlrt_format

```python
QuantizedConv2D.dlrt_format()
```

**Returns:** `dict` — the [`QuantizedModule.dlrt_format`](#quantizedmoduledlrt_format) keys plus
`in_channels`, `out_channels`, and `kernels` (`kernel_size`).

## QuantizedConv2D_

```python
class neutrino.primitives.quantization.algorithms.qat.QuantizedConv2D_(*args, **kwargs)
```

Subclass of `QuantizedModule` and **`torch.nn.Linear`** despite its name; the arguments are those of
`torch.nn.Linear`. Base of [`QATLinear`](#qatlinear). Exported only by
`neutrino.primitives.quantization.algorithms.qat`.

### QuantizedConv2D_.dlrt_format

```python
QuantizedConv2D_.dlrt_format()
```

Reads `in_channels`, `out_channels`, and `kernel_size`, which `torch.nn.Linear` does not define.

**Raises:** `AttributeError` — unless a subclass defines these attributes (`QATLinear` does not).

## QuantizedConv1D

```python
class neutrino.primitives.quantization.algorithms.QuantizedConv1D(*args, **kwargs)
```

Subclass of `QuantizedModule` and `torch.nn.Conv1d`; the arguments are those of `torch.nn.Conv1d`.
Base of [`QATConv1D`](#qatconv1d) and [`QATConv1DBN`](#qatconv1dbn).

### QuantizedConv1D.dlrt_format

```python
QuantizedConv1D.dlrt_format()
```

**Returns:** `dict` — the [`QuantizedModule.dlrt_format`](#quantizedmoduledlrt_format) keys plus
`in_channels`, `out_channels`, and `kernels`.

## QuantizedRNN

```python
class neutrino.primitives.quantization.algorithms.QuantizedRNN(*args, **kwargs)
```

Subclass of `QuantizedModule`. Base of [`QATRNN`](#qatrnn), [`QATLSTM`](#qatlstm), and
[`QATGRU`](#qatgru). Class attribute `rnn_type` is `'base'`; subclasses set `'rnn'`, `'lstm'`, or
`'gru'`. `ModelAdapter` uses `isinstance(module, QuantizedRNN)` to find recurrent QAT layers whose
settings are written as `scope:<module>` entries of the layer map.

> **Note:** The class docstring states that wrapped mode keeps the weights in FP32. In the current
> subclasses, both wrapped and unrolled modes quantize `weight_ih` and `weight_hh`.

### QuantizedRNN.dlrt_format

```python
QuantizedRNN.dlrt_format()
```

**Returns:** `dict` — the [`QuantizedModule.dlrt_format`](#quantizedmoduledlrt_format) keys plus
`input_size`, `hidden_size`, `num_layers`, `bidirectional` (`None` when the attribute is missing), and
`rnn_type`.

## QuantizedMultiheadAttention

```python
class neutrino.primitives.quantization.algorithms.QuantizedMultiheadAttention(*args, **kwargs)
```

Subclass of `QuantizedModule` for attention layers; it does not derive from
`torch.nn.MultiheadAttention`. Defined in `qat/qat_base.py`. `ModelAdapter` uses it in `isinstance`
checks, like [`QuantizedRNN`](#quantizedrnn).

> **Warning:** [`QATMultiheadAttention`](#qatmultiheadattention) is **not** a subclass of this class:
> it derives from a second class with the same name defined in `qat_attention.py`. `isinstance`
> checks against this class do not match `QATMultiheadAttention` layers, and their `dlrt_format()`
> returns only the base keys.

### QuantizedMultiheadAttention.dlrt_format

```python
QuantizedMultiheadAttention.dlrt_format()
```

**Returns:** `dict` — the [`QuantizedModule.dlrt_format`](#quantizedmoduledlrt_format) keys plus
`embed_dim`, `num_heads`, `head_dim`, `kdim`, `vdim`, `batch_first`, and `dropout` (`None` when the
attribute is missing).

## ExportMode

```python
class neutrino.primitives.quantization.algorithms.ExportMode(Enum)
```

Selects which export implementation of the QAT layers runs when a model is exported to ONNX. Defined
in `qat/qat_base.py`.

| Member | Value | Effect |
|--------|-------|--------|
| `MANUAL_EXPORT` | `"manual"` | Calls [`prepare_for_export_manual()`](#quantizedmoduleprepare_for_export_manual) on every QAT layer: float graph. |
| `FAKE_QUANT_EXPORT` | `"fake"` | Calls [`prepare_for_export_fakequant()`](#quantizedmoduleprepare_for_export_fakequant): graph with learned scales as Q/DQ pairs. |

`ModelAdapter.export()` exports the fake-quant graph with `FAKE_QUANT_EXPORT` and, unless pre-exported
graphs are passed with `onnx_model`, the float graph with `MANUAL_EXPORT`. `neutrino/export/model_exporter.py`
defines a second `ExportMode` enum with the same members; `ModelExporter` and
[`export_with_validation`](neutrino-export.md#export_with_validation) compare `export_mode.value`, so
both enums are accepted.

```python
from neutrino.export import export_with_validation
from neutrino.primitives.quantization.algorithms import ExportMode

ok, _ = export_with_validation(qat_model, dummy_input, "<path/to/model_fakequant.onnx>",
                               export_mode=ExportMode.FAKE_QUANT_EXPORT, validate=False)
```

## Related pages

- [Reference API overview](index.md)
- [Supported layers](../supported-layers.md)
- [Core concepts](../concepts.md)
- [ONNX export and calibration](../onnx-export.md)
- [QMN quantization](../qmn-quantization.md)
- [neutrino.primitives.quantization](neutrino-primitives-quantization.md)
