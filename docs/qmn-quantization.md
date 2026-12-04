---
myst:
  html_meta:
    description: "QMN power-of-two quantization in Neutrino: Qm.n fixed-point weights and activations, rounding modes (mse, nearest, ceil, floor), apply_qmn, ONNX export checks, the QMN report, and requirements."
---

# QMN quantization: power-of-two scales

**QMN** quantization stores weights or activations in **Qm.n fixed point**: every scale is a power of
two (`2^-n`) and every zero point is 0. Rescaling between layers then becomes a bit shift instead of
an integer multiplication. This page explains how to enable QMN in Neutrino, how scales are rounded,
and what the ONNX export checks.

## When to use QMN

- Your target or kernel library expects power-of-two scales or shift-only requantization.
- You want to compare accuracy between free scales (`scale_offset`) and power-of-two scales.

QMN requires quantization-aware training: `ptq_export()` rejects any `qmn` setting.

## Enable QMN

QMN is set with `quantization_type`, globally or per layer:

```yaml
act_symmetric: true            # required for QMN activations
WeightSymmetric: true          # required for QMN weights
reduce_range: false            # required for QMN weights
calib_path: calib_images/      # required for QMN activations

quantization_type:
  weights: qmn                 # qmn or scale_offset (default)
  activations: qmn             # qmn or scale_offset (default)
  qmn_rounding: mse            # mse (default), nearest, ceil, floor

layer_quant_config:
  model.0.conv:
    quantization_type:
      weights: scale_offset    # keep free-scale weights for this layer
      qmn_rounding: nearest
```

Fields missing in a per-layer `quantization_type` inherit the global value.

## QMN workflow

```mermaid
flowchart TD
    A["quantize()"] --> B[QAT fine-tuning<br/>free learned scales]
    B --> C["apply_qmn() (called by export())"]
    C --> C1["1. Round weight scales<br/>(one forward pass)"]
    C1 --> C2["2. Round activation scales<br/>(one pass over calib_path)"]
    C2 --> D["export()"]
    D --> D1[Round calibrated ONNX scales,<br/>tie shared-scale tensors]
    D1 --> D2[Check every QMN tensor<br/>in the final ONNX model]
    D2 --> E["model.onnx + model_qmn_report.json"]
```

1. QAT trains as usual with free scales.
2. `apply_qmn()` rounds the learned scales to powers of two, in place, and freezes them. Weights are
   rounded first, then activations. `export()` calls `apply_qmn()` automatically; call it yourself to
   evaluate or fine-tune the rounded PyTorch model before export.
3. `apply_qmn()` runs once per model; later calls return the same records without changing the model.
4. The export rounds the calibrated scales of the remaining ONNX tensors, verifies the result, and
   writes a report.

```python
adapter = ModelAdapter(model, config_dict="qat_qmn.yaml")
qat_model = adapter.quantize()
# ... QAT fine-tuning ...
records = adapter.apply_qmn(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # optional
adapter.export(output_path="exports/model_qmn.onnx",
               mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

Pass the same `mean` and `std` to `apply_qmn()` and `export()`: activation rounding uses the same
preprocessing as ONNX calibration.

## Rounding modes

`qmn_rounding` chooses the power of two from a trained scale `s`:

| Mode | Exponent chosen |
|------|-----------------|
| `floor` | `floor(log2(s))` (smaller scale, finer resolution, more clipping) |
| `ceil` | `ceil(log2(s))` (larger scale, less clipping) |
| `nearest` | `log2(s)` rounded to the nearest integer |
| `mse` (default) | Tries exponents from `floor(log2(s)) - 1` to `ceil(log2(s)) + 1` and keeps the one with the smallest quantization error; ties keep the larger scale |

- For weights, `mse` measures the error on the weight the quantizer sees, for example the
  BatchNorm-folded weight with `bn_fuse: true`.
- For activations, `mse` measures the error over one pass on the calibration data.

## QMN weights

- Every weight quantizer of a layer with `weights: qmn` gets a power-of-two scale.
- Weights that ONNX Runtime quantizes without a QAT scale (layers left in float in PyTorch) follow
  their layer entry, otherwise the global setting, and get a power-of-two scale computed from the
  weight.
- When a weight is QMN for one consumer and `scale_offset` for another, QMN wins.
- The export disables the ONNX Runtime int32-bias weight-scale adjustment for QMN weights.

## QMN activations

### Activation scales in PyTorch

Every activation quantizer of a QMN layer is rounded with the `qmn_rounding` of that layer: inputs of
Conv and Linear layers, outputs of fused Conv+BatchNorm layers, and the LSTM, GRU, RNN, and attention
quantizers. `mse` is measured in one pass over `calib_path`, preprocessed like ONNX calibration
(`data_source`, `mean` / `std`, images resized to `export_img_size`).

### Activation scales in ONNX

```mermaid
flowchart TD
    T[ONNX tensor] --> O{"Owned by a layer<br/>(its input or output)?"}
    O -->|yes| L[Layer setting decides]
    O -->|no| G["Global setting decides<br/>(SiLU, Add, Concat, model input/output)"]
    L --> W{"Owners disagree?"}
    W -->|yes| Q[QMN wins]
    W -->|no| R[Use the owner setting]
```

- **Ownership**: a layer owns its input and output tensors. Every other tensor follows the global
  setting. When owners disagree, QMN wins.
- **Calibration**: tensors without a learned scale are calibrated with fake-quant-aware calibration,
  which is forced on for QMN activations (`fakequant_calibration`).
- **Shared-scale chains**: ONNX Runtime gives the outputs of `Split`, `Slice`, `Reshape`,
  `Transpose`, `Squeeze`, `Unsqueeze`, `AveragePool`, `Gather`, `Resize`, `MaxPool`, and zero-padding
  `Pad` the scale of their input. When several layers propose different powers of two for one chain
  (for example a YOLO C2f `Split`, or a feature map read by two convolutions), each proposal is
  measured on the calibration data and the lowest error wins. The PyTorch model is not changed; the
  report lists the differences.
- **Constants** that ONNX Runtime quantizes for element-wise operators (for example `Add`, `Mul`,
  `Sub` constants of the YOLO Detect head) follow the global activations setting.
- **Relu and Clip** nodes are kept (`QDQKeepRemovableActivations`): with zero point 0, the quantizer
  clipping cannot replace them.
- LSTM, GRU, RNN, and attention layers receive their per-layer settings through `scope:<module>`
  entries of the layer map, matched by ONNX node-name prefix.

## Export checks and the QMN report

The export verifies every QMN weight, activation, and constant in the final ONNX model (power-of-two
scale, zero point 0) and raises `RuntimeError: QMN check failed for <model> ...` otherwise. It also
warns about int32 bias overflow.

Next to the static model, the export writes `<model name>_qmn_report.json`:

| Report field | Content |
|--------------|---------|
| `pytorch_weights` | Old and new scale and Qm.n format of each rounded weight quantizer |
| `pytorch_activations` | Old and new scale of each rounded activation quantizer |
| `onnx_static` | QMN weights of the static ONNX model |
| `onnx_static_activations` | QMN activations of the static model: shared-scale group decisions, constants, PyTorch/ONNX scale differences, nodes whose requantization is a pure bit shift |
| `onnx_dynamic`, `onnx_dynamic_activations` | Same for the dynamic model |
| `static_dynamic_mismatches` | Activation scales that differ between the static and dynamic models (warning only) |

## Requirements and incompatibilities

| Requirement | Error when violated |
|-------------|---------------------|
| QMN activations need `act_symmetric: true` (globally and per layer) | `ValueError: ... quantization_type.activations = qmn requires act_symmetric = true (QMN has no zero point)` |
| QMN activations need calibration data in `calib_path` | `ValueError: quantization_type.activations = qmn needs calibration data, but calib_path ... is not a folder` |
| QMN weights need `WeightSymmetric: true` | `ValueError: quantization_type.weights = qmn requires WeightSymmetric = true` |
| QMN weights need `reduce_range: false` | `ValueError: quantization_type.weights = qmn requires reduce_range = false` |
| No SmoothQuant | `ValueError: quantization_type = qmn cannot be combined with smooth_quant = true` |
| No PTQ | `NotImplementedError: PTQ export does not support quantization_type = qmn; use QAT and export() instead` |
| `apply_qmn()` needs a quantized model | `RuntimeError: apply_qmn needs a quantized model; call quantize() first` |

## 4-bit activations with QMN

QMN activations keep `Clip` and `Relu` nodes in front of quantizers. With 4-bit activations, the
default ONNX Runtime graph optimizations fail on such models (`Clip`) or silently drop the `Relu`.
Load these models with `neutrino.export.ort_session_kwargs()`. See
[ONNX export and calibration](onnx-export.md#load-4-bit-models-in-onnx-runtime).

## 2-bit and 16-bit with QMN

If the ONNX export default `ActivationSymmetric` is `false`, export warns and still applies
zero-point-0 overrides to QMN activations (including shared tensors claimed by QMN). The
default remains unchanged for non-QMN activations. This does not change the QAT
`act_symmetric` requirement.

QMN scale selection and Qm.n reporting use the logical width, not the ONNX
storage width. Signed 2-bit with scale `2^-n` stores codes `-2..1` in `INT8`
and clips float activations to `[-2 * 2^-n, 2^-n]` before quantizing. The
clamp uses the final rounded scale and does not replace an existing `Relu`
or `Clip`. A shared-scale group that requires different logical grids is
rejected. The report includes both `bits` and `storage` for 2- and 16-bit
tensors.

16-bit weights and activations use `com.microsoft` Q/DQ without changing the
opset or IR. CPU execution dequantizes for Conv and Linear; if a 16-bit
export's bias cannot fit in INT32 at the chosen power-of-two scales, export
fails rather than changing the scales or writing a clipped bias. QMN
remains QAT-only.

## Validate a QMN model

The examples repository provides `validate_qat_config.py` scripts (image classification and time
series) that check a QAT checkpoint and its ONNX export against the YAML configuration, including
the QMN scales.

## Related pages

- [Configuration reference](configuration.md#quantization_type)
- [ONNX export and calibration](onnx-export.md)
- [Core concepts](concepts.md)
