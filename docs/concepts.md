---
myst:
  html_meta:
    description: "Core quantization concepts used by Neutrino: integer quantization, scale and zero point, QAT versus PTQ, fake quantization with learned scales, calibration, ONNX QDQ format, and mixed precision."
---

# Core concepts of Neutrino quantization

This page defines the concepts used across the Neutrino documentation: how a tensor is quantized,
how quantization-aware training (QAT) differs from post-training quantization (PTQ), how Neutrino
learns quantization scales, and how the result is stored in an ONNX QDQ model.

## Integer quantization: scale, zero point, and bit width

Quantization maps a real value `x` to an integer `q` with `b` bits, using a **scale** `s` and a
**zero point** `z`:

```text
q     = clamp(round(x / s) + z, q_min, q_max)
x_hat = s * (q - z)                  # dequantized value used by the next operation
```

| Setting | Integer range `[q_min, q_max]` | Neutrino key |
|---------|--------------------------------|--------------|
| Signed (**bipolar**), `b` bits | `[-2^(b-1), 2^(b-1) - 1]`, for example `[-128, 127]` at 8 bits | `weight_polarity: bipolar`, `act_polarity: bipolar` |
| Unsigned (**unipolar**), `b` bits | `[0, 2^b - 1]`, for example `[0, 255]` at 8 bits | `weight_polarity: unipolar`, `act_polarity: unipolar` |

- **Symmetric quantization**: the zero point is 0; the range is centered on zero. Weights are
  symmetric in Neutrino QAT.
- **Asymmetric quantization**: a learned or calibrated zero point shifts the range. Use it for
  activations that are not centered on zero (`act_symmetric: false`).
- **Per-tensor quantization**: one scale for the whole tensor.
- **Per-channel quantization**: one scale per output channel of a weight tensor
  (`weight_channel_quant: true` in QAT, `per_channel: true` in export). Activations are always
  per-tensor.
- **Bit width**: `wbits` (weights) and `abits` (activations). W8A8 means 8-bit weights and 8-bit
  activations; W4A8 means 4-bit weights and 8-bit activations.

## Quantization-aware training versus post-training quantization

| Aspect | QAT (`quantize()` + `export()`) | PTQ (`ptq_export()`) |
|--------|---------------------------------|----------------------|
| Training | Fine-tuning with fake quantization | None |
| Data needed | Training data and calibration data | Calibration data only |
| Scales | Learned for quantized layers; calibrated for the other tensors | Calibrated for every tensor |
| Typical use | 4-bit weights, accuracy-critical models | Fast W8A8 baseline |
| QMN power-of-two scales | Supported | Not supported |

```mermaid
flowchart TD
    subgraph QAT["Quantization-aware training"]
    direction TD
        F1[Float model] --> Q1["quantize(): insert<br/>fake quantizers"] --> T1[Fine-tune] --> E1["export(): learned scales<br/>+ calibration"]
    end
    subgraph PTQ["Post-training quantization"]
    direction TD
        F2[Float model] --> E2["ptq_export(): calibration<br/>only"]
    end
    E1 --> O[ONNX QDQ model]
    E2 --> O
```

The diagram shows that both paths produce the same artifact, an ONNX QDQ model. QAT adds a
fine-tuning stage during which the network adapts to quantization noise.

## Fake quantization with learned scales

During QAT, Neutrino keeps float tensors but rounds them as if they were integers. This
**fake quantization** exposes the network to quantization error while training stays in float.

Neutrino quantizers learn the quantization step size (the scale) during training:

1. The scale `s` is an `nn.Parameter`, initialized from the first tensor that reaches the quantizer
   (`s = 2 * mean(|x|) / sqrt(q_max)`).
2. The forward pass computes `x_hat = round(clamp(x / s, q_min, q_max)) * s`.
3. The backward pass uses a **straight-through estimator (STE)**: the gradient flows through
   `round()` as if it were the identity.
4. The gradient of `s` is scaled by `1 / sqrt(q_max * N)` (`N` = number of elements) to keep scale
   updates stable.

```mermaid
flowchart TD
    X["x (float)"] --> D["divide by learned scale s"] --> C["clamp to [q_min, q_max]"] --> R["round (STE in backward)"] --> M["multiply by s"] --> Y["x_hat (float, on the integer grid)"]
```

The weight quantizer is `QATQuan_w`. The activation quantizers are `QATQuan_a_sym` (symmetric) and
`QATQuan_a_asym` (asymmetric, with a learned zero point).

## Calibration

**Calibration** runs representative inputs through the float ONNX graph and records the range of
each tensor that has no learned scale. Neutrino uses the ONNX Runtime calibrators:

- `MinMax` (default): observed minimum and maximum.
- `Entropy`: KL-divergence-based range.
- `Percentile`: clips outliers.
- `Distribution`: experimental.

In QAT export, learned scales override calibration for the quantized layers. Calibration still sets
the scales of the remaining tensors, for example `Add`, `Concat`, model outputs, or detection-head
operations. With `fakequant_calibration: true`, those remaining tensors are calibrated on a graph
where the learned layers are already fake-quantized. See [ONNX export and calibration](onnx-export.md).

## ONNX QDQ format

Neutrino exports models in the **QDQ** (quantize-dequantize) representation: each quantized tensor
is followed by a `QuantizeLinear` node and a `DequantizeLinear` node that carry the scale and zero
point. Runtimes and compilers fuse the QDQ pairs with the surrounding operator into an integer
kernel.

```mermaid
flowchart TD
    A[Activation] --> QA[QuantizeLinear] --> DA[DequantizeLinear] --> CONV[Conv]
    W[Weight initializer] --> QW[QuantizeLinear] --> DW[DequantizeLinear] --> CONV
    B["Bias (int32 or float)"] --> CONV
    CONV --> QO[QuantizeLinear] --> DO[DequantizeLinear] --> NEXT[Next operator]
```

The diagram shows one convolution in a QDQ graph: the input activation and the weight each go
through a `QuantizeLinear` / `DequantizeLinear` pair; the output is quantized again before the next
operator.

## Mixed precision and per-layer settings

Neutrino resolves the quantization settings of each layer independently:

- **Global settings** (`wbits`, `abits`, polarity, symmetry, `quantization_type`) apply to every
  quantized layer.
- **Input and output layer bit widths** (`input_layer_wbits`, `output_layer_abits`, and so on) apply to
  the layers at the model inputs and outputs.
- **Per-layer overrides** (`layer_quant_config`) set any of these values for one PyTorch module.

See [Layer selection and mixed precision](layer-selection.md) for the precedence rules.

## Power-of-two scales (QMN)

With `quantization_type: qmn`, Neutrino rounds learned scales to powers of two (`2^-n`, zero point
0). The stored integers are then **Qm.n fixed-point** numbers, and every rescaling becomes a bit
shift. See [QMN quantization](qmn-quantization.md).

## What stays in floating point

Biases, BatchNorm parameters (folded into the convolution weights when `bn_fuse: true`), nonlinear
activations such as softmax, and recurrent hidden states stay in floating point during QAT. The ONNX
export quantizes the remaining operators according to the export settings. See
[Supported layers](supported-layers.md).

## Related pages

- [Architecture](architecture.md): how these concepts map to Neutrino modules.
- [Configuration reference](configuration.md): every key mentioned on this page.
- [Glossary](glossary.md): short definitions.
