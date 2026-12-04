---
myst:
  html_meta:
    description: "Reference of the layer types supported by Neutrino quantization-aware training: what each QAT layer quantizes, what stays in floating point, the RNN wrapped and unrolled modes, and limitations."
---

# Supported layers

This page lists the PyTorch layers that Neutrino quantizes during quantization-aware training (QAT).
For each QAT layer, the page shows which tensors are quantized and which stay in floating point
(FP32). Layer selection is explained in [Layer selection and mixed precision](layer-selection.md).

## Summary of supported layers

| PyTorch layer | QAT layer | Quantized weights | Quantized activations | Source |
|---------------|-----------|-------------------|-----------------------|--------|
| `nn.Conv2d` | `QATConv2D` | Weight | Input | `qat_conv2d.py` |
| `nn.Conv1d` | `QATConv1D` | Weight | Input | `qat_conv1d.py` |
| `nn.Conv2d` + `nn.BatchNorm2d` | `QATConv2DBN` | BatchNorm-folded weight | Input and output | `qat_convbn_fused.py` |
| `nn.Conv1d` + `nn.BatchNorm1d` | `QATConv1DBN` | BatchNorm-folded weight | Input and output | `qat_convbn1d_fused.py` |
| `nn.Linear` | `QATLinear` | Weight | Input | `qat_linear.py` |
| `nn.LSTM` | `QATLSTM` | `weight_ih`, `weight_hh` per layer and direction | Input, output of each layer | `qat_lstm.py` |
| `nn.GRU` | `QATGRU` | `weight_ih`, `weight_hh` per layer and direction | Input, output of each layer | `qat_gru.py` |
| `nn.RNN` (tanh or relu) | `QATRNN` | `weight_ih`, `weight_hh` per layer and direction | Input, output of each layer | `qat_rnn.py` |
| `nn.MultiheadAttention` | `QATMultiheadAttention` | Q, K, V, and output projections | Input, post-softmax attention weights, pre-output projection | `qat_attention.py` |

Sources are in `neutrino/primitives/quantization/algorithms/qat/`.

## Quantizers used by every QAT layer

| Quantizer | Role | Method |
|-----------|------|--------|
| `QATQuan_w` | Weights | Learned scale, per-tensor or per-channel (`weight_channel_quant`) |
| `QATQuan_a_sym` | Activations, symmetric (`act_symmetric: true`) | Learned scale, per-tensor |
| `QATQuan_a_asym` | Activations, asymmetric (`act_symmetric: false`) | Learned scale and zero point, per-tensor |

All quantizers use a straight-through estimator for the rounding gradient. See
[Core concepts](concepts.md#fake-quantization-with-learned-scales).

## Convolution and Linear layers

`QATConv2D`, `QATConv1D`, and `QATLinear` quantize the weight and the input activation. The
operation itself runs in FP32 on the fake-quantized tensors.

| Tensor | QAT treatment |
|--------|---------------|
| Weight | Quantized (`QATQuan_w`), per-tensor or per-channel |
| Input activation | Quantized, per-tensor |
| Bias | FP32 |
| Output | FP32 (quantized by the next layer or at export) |

## Fused convolution and BatchNorm

With `bn_fuse: true`, a convolution immediately followed by a BatchNorm becomes `QATConv2DBN` or
`QATConv1DBN`, following the folding method of
[Jacob et al., arXiv:1806.08342](https://arxiv.org/abs/1806.08342).

```mermaid
flowchart TD
    X[Input] --> QA[Input quantizer] --> CONV["Conv with folded weight<br/>w * gamma / sqrt(var + eps)"]
    W[Conv weight] --> FOLD[Fold BatchNorm] --> QW[Weight quantizer] --> CONV
    BN["BatchNorm statistics<br/>(FP32, still updated)"] --> FOLD
    CONV --> CORR[BatchNorm bias correction] --> QO[Output quantizer] --> Y[Output]
```

The diagram shows that the weight quantizer sees the BatchNorm-folded weight, which is the weight
deployed after export. BatchNorm statistics keep updating during training.

| Tensor | QAT treatment |
|--------|---------------|
| Folded weight | Quantized |
| Input activation | Quantized |
| Output activation | Quantized |
| BatchNorm gamma, beta, running mean and variance | FP32, used for folding |
| Bias | Folded into the BatchNorm correction term |

Limitations:

- Requires `bn_fuse: true` and `conv` (or `groups`) in `pattern`.
- Applies only when the BatchNorm directly follows the convolution in the module tree.

## LSTM, GRU, and RNN layers

Recurrent layers support two modes selected by `rnn_unroll` (global or per layer).

### Wrapped mode (default, rnn_unroll: false)

The original `nn.LSTM` / `nn.GRU` / `nn.RNN` keeps the weights. At each forward pass, Neutrino
quantizes the weights and injects them into the native PyTorch kernel (`torch._VF.lstm`,
`torch._VF.gru`, `torch._VF.rnn_tanh`, `torch._VF.rnn_relu`), one layer at a time, so cuDNN
acceleration is kept.

```mermaid
flowchart TD
    X[Input sequence] --> QI[Input quantizer] --> L1["Layer 1<br/>native kernel with<br/>quantized weight_ih, weight_hh"] --> QO1[Output quantizer 1] --> L2["Layer 2<br/>native kernel"] --> QO2[Output quantizer 2] --> Y[Output sequence]
```

The diagram shows a two-layer recurrent network in wrapped mode: the input, the weights of every
layer, and the output of every layer are quantized; the recurrence itself runs in the native kernel.

### Unrolled mode (rnn_unroll: true)

Neutrino replaces the layer with a Python cell-by-cell loop that uses quantized `weight_ih` and
`weight_hh`. The input sequence is quantized once. Unrolled mode has no per-layer output quantizer;
use unrolled mode only when you need full control of the recurrence in Python.

> **Limitation:** the ONNX export of the unrolled version of LSTM, GRU, RNN, and
> MultiheadAttention layers is limited. Use wrapped mode (`rnn_unroll: false`) for models that you
> export.

LSTM cell in unrolled mode (GRU and RNN follow the same principle with their own gates):

```text
gates  = x_q[t] @ W_ih_q.T + b_ih + h_prev @ W_hh_q.T + b_hh   # quantized weights, FP32 biases
i, f, g, o = sigmoid, sigmoid, tanh, sigmoid of the gate slices  # FP32
c_next = f * c_prev + i * g                                     # FP32 cell state
h_next = o * tanh(c_next)                                       # FP32 hidden state
```

### Recurrent layers: quantized versus FP32

| Tensor | Wrapped mode (default) | Unrolled mode |
|--------|------------------------|---------------|
| `weight_ih`, `weight_hh` (each layer and direction) | Quantized | Quantized |
| Input activation | Quantized | Quantized |
| Output activation of each layer | Quantized | FP32 |
| Biases | FP32 | FP32 |
| Hidden state `h`, cell state `c` | FP32 | FP32 |
| Gate nonlinearities (sigmoid, tanh, relu) | FP32 | FP32 |
| Speed | Native kernel (cuDNN) | Python loop |
| ONNX export | Supported | Limited |

Hidden and cell states stay in FP32 because quantization error accumulates across time steps.
Bidirectional and multi-layer recurrent networks are supported in both modes.

## MultiheadAttention

`QATMultiheadAttention` re-implements `nn.MultiheadAttention` with three activation quantizers and
quantized projection weights.

```mermaid
flowchart TD
    IN["Q, K, V inputs"] --> QIN["quan_a_input"]
    QIN --> PROJ["Q, K, V projections<br/>(quantized weights)"]
    PROJ --> SC["scores = Q K^T / sqrt(d_k)<br/>FP32"]
    SC --> MASK["masks (FP32)"] --> SM["softmax (FP32)"]
    SM --> QATT["quan_a_attn<br/>unsigned, values in [0, 1]"]
    QATT --> AV["attention x V (FP32)"]
    AV --> QOUT["quan_a_out"] --> OUTP["output projection<br/>(quantized weight)"] --> Y[Output]
```

The diagram shows where the three activation quantizers sit: on the inputs, on the softmax output,
and before the output projection. The softmax itself stays in FP32.

| Tensor | QAT treatment |
|--------|---------------|
| Q, K, V projection weights (combined `in_proj_weight` or separate `q/k/v_proj_weight`) | Quantized |
| Output projection weight | Quantized |
| Input activations | Quantized (`quan_a_input`) |
| Post-softmax attention weights | Quantized (`quan_a_attn`, unsigned) |
| Attention output before the output projection | Quantized (`quan_a_out`) |
| Scores, scaling, masks, softmax, dropout, biases | FP32 |

Limitations:

- The manual attention does not use `torch.nn.functional.scaled_dot_product_attention`
  optimizations such as Flash Attention.
- Three activation quantizers add learnable scales; training can need more epochs.
- `key_padding_mask`, `attn_mask`, and `add_zero_attn` are supported.
- The ONNX export of the unrolled (manual) attention implementation is limited.

## What Neutrino never quantizes during QAT

| Component | Layers | Reason |
|-----------|--------|--------|
| Biases | All | Few parameters, high accuracy impact |
| BatchNorm parameters | Fused Conv+BatchNorm | Folded into the convolution weight |
| Nonlinear activations (ReLU, sigmoid, tanh, softmax) | All | Sensitive to range changes |
| Recurrent hidden and cell states | LSTM, GRU, RNN | Error accumulates across time steps |
| Dropout | All | No parameters |

The ONNX export can still quantize tensors around these operators according to the export settings.
See [ONNX export and calibration](onnx-export.md).

## Tips for choosing quantizer settings

- **Bit widths**: start with W8A8. 4-bit weights usually need more epochs and a lower learning rate.
- **Per-channel weights** (`weight_channel_quant: true`): improves accuracy for convolutions with
  very different filter ranges.
- **Symmetric or asymmetric activations**: symmetric is simpler; asymmetric fits activations that
  are not centered on zero, for example after ReLU. QMN activations require symmetric quantizers.
- **Polarity**: keep `bipolar` for weights. Activations default to `bipolar` for generality.

## Related pages

- [Layer selection and mixed precision](layer-selection.md)
- [Configuration reference](configuration.md)
- [QMN quantization](qmn-quantization.md)
