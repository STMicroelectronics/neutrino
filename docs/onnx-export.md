---
myst:
  html_meta:
    description: "Export Neutrino QAT and PTQ models to ONNX QDQ: required configuration, output files, calibration with images or .npy time-series data, calibration methods, node exclusion, and loading 4-bit models in ONNX Runtime."
---

# ONNX export and calibration

Neutrino exports quantized models as ONNX QDQ graphs. `export()` exports a QAT model and keeps the
learned scales; `ptq_export()` quantizes a float model with calibration only. This page describes the
required settings, the output files, the calibration data formats, and the ONNX Runtime options.

## Export methods

| Method | Input model | Scales of quantized layers | Scales of other tensors | QMN |
|--------|-------------|----------------------------|-------------------------|-----|
| `export()` | QAT model returned by `quantize()` | Learned during QAT | Calibration | Supported |
| `ptq_export()` | Float model | Calibration | Calibration | Not supported |

Both methods return the path of the static ONNX QDQ model.

## Required configuration

| Key | Used for |
|-----|----------|
| `export_img_size` | Dummy input of the exported graph (image side or sequence length) |
| `w_quant_bits`, `a_quant_bits` | Default bits; output file name |
| `calib_path` | Calibration data folder |
| `data_source` | Image preprocessing (no default: always set it) |
| `per_channel`, `ActivationSymmetric`, `WeightSymmetric` | ONNX Runtime quantization format |

`ptq_export()` raises `ValueError: Missing required config keys: [...]` when one of these keys is
missing. All keys are described in the [Configuration reference](configuration.md#export-keys).

## How learned scales reach the ONNX model

```mermaid
flowchart TD
    QAT[QAT model] --> FL["Float graph<br/>model_manual.onnx"]
    QAT --> FQ["Fake-quant graph<br/>model_fakequant.onnx"]
    FQ --> OV["Learned scales<br/>as overrides"]
    BW["Bit-width map<br/>per-layer settings"] --> QS
    FL --> QS["ONNX Runtime quantize_static"]
    OV --> QS
    CD["Calibration data"] --> QS
    QS --> OUT["ONNX QDQ model"]
```

The diagram shows the three inputs of the final quantization step: the float graph, the learned
scales read from the fake-quant graph, and the calibration data for every tensor without a learned
scale. The bit-width map provides the per-layer bit widths and quantizer settings. The full pipeline
is described in [Architecture](architecture.md#what-export-does).

## Output files

Without `output_path`, each call creates a new numbered folder `out_dir/experiment_N/`:

| File | Method | Description |
|------|--------|-------------|
| `model_qat_<W>W_<A>A.onnx` | `export()` | Static-batch QDQ model |
| `dynamic_model_qat_<W>W_<A>A.onnx` | `export()` | Dynamic-batch QDQ model |
| `model_ptq_<W>W_<A>A.onnx` | `ptq_export()` | Static-batch QDQ model |
| `dynamic_model_ptq_<W>W_<A>A.onnx` | `ptq_export()` | Dynamic-batch QDQ model |
| `layer_bitwidths.json` | Both | Per-layer settings used for the export (written when the adapter holds a bit-width map) |
| `<model>_qmn_report.json` | `export()` with QMN | See [QMN quantization](qmn-quantization.md#export-checks-and-the-qmn-report) |

`<W>` and `<A>` are `w_quant_bits` and `a_quant_bits`. Default `out_dir` values are
`export_outputs/` for `export()` and `ptq_outputs/` for `ptq_export()`.

With `output_path="dir/name.onnx"`, the static model is written exactly to that path and the dynamic
model to `dir/dynamic_name.onnx`; the experiment folder still holds the intermediate files.

- Intermediate ONNX files (`model_manual.onnx`, `model_fakequant.onnx`, preprocessed copies) are
  deleted after the export. Pass `keep_intermediates=True` to keep the float graph that was
  quantized and the fake-quant graph; `adapter.export_artifacts` gives their paths. The per-layer
  [analysis](debugging-tool.md) uses them.
- The ONNX graphs use the input name `input` and the output name `output`. The dynamic model has a
  dynamic batch dimension.
- The dynamic model is written only when the dynamic-batch PyTorch export succeeds; the export logs
  the failure otherwise.

## Calibration data

The export detects the data format from the content of `calib_path`: if the folder contains any
`.npy` file, NumPy calibration is used; otherwise image calibration is used.

### Image calibration

Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp` (upper or lower case). Each image is:

1. converted to RGB and resized to `export_img_size` x `export_img_size` (bilinear),
2. scaled to `[0, 1]`,
3. normalized with mean and standard deviation, unless `data_source` is `coco`,
4. transposed to NCHW with a batch dimension of 1.

| `data_source` | Normalization after scaling to `[0, 1]` |
|---------------|------------------------------------------|
| `coco` | None (typical for YOLO models) |
| Any other value, for example `imagenet` | `(x - mean) / std`: the `mean` and `std` passed to `export()`, or the ImageNet values by default |

Pass the same `mean` and `std` to `export()` as in your training preprocessing:

```python
adapter.export(model=qat_model, output_path="exports/model.onnx",
               mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

### NumPy calibration for time-series and other tensors

Use `.npy` files for non-image inputs. Two layouts are supported:

- one file `calib_data.npy` with shape `(N, c_in, seq_len)`: Neutrino uses `N` samples of shape
  `(1, c_in, seq_len)`;
- several `.npy` files, one sample each, read in file-name order.

`data_source` is ignored for `.npy` data, but the key must still be set, for example
`data_source: ECG5000`. Set `img_size` and `export_img_size` to the sequence length.

```python
import numpy as np

X_calib = X_train[:256].astype(np.float32)            # shape (256, c_in, seq_len)
np.save("calib_ts/calib_data.npy", X_calib)

adapter.update_config(calib_path="calib_ts/", data_source="ECG5000",
                      img_size=140, export_img_size=140)
adapter.export(model=qat_model, output_path="exports/ts_model.onnx")
```

## Calibration methods and tuning

| Key | Effect |
|-----|--------|
| `calibrate_method` | `MinMax` (default), `Entropy`, `Percentile`, or `Distribution` |
| `calib_moving_average`, `calib_moving_average_constant` | Moving-average min/max (`MinMax` only) |
| `smooth_quant`, `smooth_quant_alpha`, `smooth_quant_folding` | SmoothQuant for activation outliers (not with QMN) |
| `reduce_range` | 7-bit weights for CPUs without VNNI, PTQ only |
| `fakequant_calibration` | QAT only: calibrate remaining tensors on a graph where learned layers are already fake-quantized |

**Fake-quant-aware calibration**: with `fakequant_calibration: true`, the tensors without a learned
scale (for example `Add`, `Concat`, and graph outputs) are calibrated on a graph where the learned
layers already apply their QAT scales. The ranges then match what the quantized model really
produces. The final model is still built from the float graph. Neutrino falls back to standard
calibration when there are no learned overrides or when SmoothQuant is enabled.

## Exclude nodes from quantization

- `nodes_to_exclude`: ONNX node names kept in floating point, for example sensitive detection-head
  nodes or attention MatMuls without learned QAT scales. Excluded nodes do not require learned
  scales for 2/16-bit export. A tensor shared with a quantized neighbor may still have Q/DQ.
  Open the float ONNX model in a viewer such as Netron to find node names.
- `skip_modules`: PyTorch module paths skipped during QAT; also appended to `nodes_to_exclude`.
- `op_types_to_quantize`: restrict quantization to a list of ONNX operator types, for example
  `["Conv", "Gemm", "MatMul"]`.

If export reports `No learned 2-bit QAT parameters` or `No learned 16-bit QAT parameters`, the
message identifies the tensor and its ONNX node. To keep the operation in float, add the **node name**,
not the tensor name, to `nodes_to_exclude`. If it should use learned parameters, check that the
checkpoint and fake-quant ONNX graph contain a quantizer at the requested width. If the tensor was
never quantized in QAT, add a quantizer and fine-tune or retrain before exporting.

```yaml
nodes_to_exclude:
  - /model.22/dfl/conv/Conv
  - /model.22/dfl/Softmax
```

## 2-bit and 16-bit export errors

Export raises `ExportPrecisionError` (a `ValueError` subclass) when a requested precision cannot be
represented. The bit-width check applies to every export. All other checks run only when some width
is 2 or 16: the global `wbits`/`abits`, `w_quant_bits`/`a_quant_bits`, or a layer entry. The
messages name the tensor, and where relevant the ONNX node, that failed.

| Message | Cause | Fix |
|---------|-------|-----|
| `Invalid bit width X for <owner>` / `Unsupported bit width X for <owner>` | A global or per-layer width is not an integer, or not 2, 4, 8, or 16. | Use 2, 4, 8, or 16. |
| `QMN export requires a QAT model` | 2/16-bit combined with `quantization_type: qmn` in a PTQ export. | Use QAT and `export()`. |
| `2/16-bit QMN export requires WeightSymmetric = true and symmetric layer activation quantizers` | 2/16-bit QMN with `WeightSymmetric: false` or a layer with `act_symmetric: false`. | Set both to `true`. |
| `2/16-bit export does not support SmoothQuant or reduce_range` | `smooth_quant: true` or `reduce_range: true`. | Set both to `false`. |
| `Tensor X has incompatible widths: A-bit for L1 and B-bit for L2` | Layers sharing a tensor (often a `Split` or `Concat` output) request different widths, one of them 2 or 16. | Give the consumers the same `abits`, or exclude the shared node. |
| `N-bit tensor X has incompatible signedness for L1 and L2` | Layers sharing a 2/16-bit tensor use different `act_polarity`. | Give the consumers the same polarity. |
| `Expected a 16-bit QAT reference quantizer for X, but found <dtype>` | The fake-quant graph's quantizer for X is not 16-bit: the checkpoint was trained with a different configuration than the one used for export. | Export with the training configuration, or retrain at 16 bits. |
| `No learned N-bit QAT parameters for X (node)` | The fake-quant graph has no quantizer for a 2/16-bit layer input or weight. | See [Exclude nodes from quantization](#exclude-nodes-from-quantization). |
| `Invalid N-bit scale for X` | The learned scale is empty, NaN, infinite, or not positive. Possible causes: a QAT scale (`quan_*_fn.s`) in the checkpoint that is zero, negative, or NaN (for example after diverged training), or a tiny scale rounded to 0 in an FP16 checkpoint. | Check the scales in the checkpoint `state_dict`; retrain or fine-tune that layer. |
| `Invalid N-bit zero point for X` | The learned zero point is empty, not finite, not an integer, or outside the storage range. | Check the zero point in the checkpoint; retrain that layer. |
| `Could not build N-bit tensor overrides: <cause>` | Another error while reading the QAT scales (for example `quant_pre_process` failing on the fake-quant graph, or an unreadable layer map). | Fix the error shown after the colon. |
| `Cannot calibrate 2-bit tensor X: ...` | A 2-bit tensor without a learned scale got a non-finite calibration range. | Check the calibration data and the float model for NaN or infinite values. |
| `Expected 16-bit contrib Q/DQ for X, found <type>` | ONNX Runtime stored a 16-bit tensor in another type, usually because an 8-bit consumer of a shared tensor won. | Give all consumers 16 bits, or exclude the shared node (for example `/model.2/Split`). |
| `No 2-bit parameters were resolved for X` | A tensor marked 2-bit ended up with no scale or zero point. | Check the layer map and `nodes_to_exclude`. |
| `ORT changed the requested N-bit parameters for X` | ONNX Runtime wrote a different scale, zero point, or storage type than requested, usually on a shared tensor. | Align the settings of the tensor's consumers, or exclude the node. |
| `Per-channel activation quantization is unsupported for X` | A 2-bit activation got a per-channel scale. | Use per-tensor activation quantization. |
| `Non-finite 2-bit clamp bound for X` | `scale * (qmin/qmax - zero_point)` overflows. | Check the tensor's learned or calibrated scale. |
| `Quantized bias X exceeds the INT32 range` | 16-bit only: `bias / (input scale * weight scale)` is not finite or does not fit in INT32, typically with very small scales. | Use 8-bit activations for the layer's input, or retrain so the scales are larger. |
| `N-bit export produced no N-bit tensors; check the layer map and exclusions` | 2 or 16 bits was requested, but no tensor in the final model uses that width. | Check the layer map, `nodes_to_exclude`, and `skip_modules`. |
| `Quantized export would change the ONNX opset or IR version` | Quantization changed the ONNX opset or IR version (only the `com.microsoft` opset may be added). | Report the problem with the float ONNX model. |
| `CPU optimization selected <op> for X with 16-bit operands; integer accumulator safety is not supported` | ONNX Runtime CPU optimization turns 16-bit operands into an integer kernel (`QLinearConv`, `ConvInteger`, `QGemm`, `QLinearMatMul`, `MatMulInteger`). | Exclude the node, or use 8 bits for that layer. |

## Reuse pre-exported ONNX graphs

When the PyTorch-to-ONNX export of your model needs custom code, export the float graphs yourself
and pass them as `onnx_model=[static_path, dynamic_path]`:

```python
adapter.export(model=qat_model, onnx_model=["my_model.onnx", "dynamic_my_model.onnx"],
               output_path="exports/model.onnx")
```

Neutrino never deletes graphs passed with `onnx_model`.

## 4-bit weights with ONNX Runtime 1.20 and onnx 1.22

ONNX Runtime 1.20 reads the numpy types of 4-bit values from `onnx.reference.custom_element_types`,
which onnx 1.22 no longer has, so quantizing weights to INT4 stops with "Quantized weights ... must be
8-bit before packing as 4-bit values". Importing `neutrino.export` registers the missing INT4 and UINT4
types and ranges (including the symmetric ones that symmetric weights need) when ONNX Runtime did not
find its own. Nothing is needed from you; the weights of QAT and PTQ exports (`w_quant_bits: 4`) are
stored as INT4.

LSTM, GRU, and RNN nodes have no QDQ handler in ONNX Runtime, which stores their `W` and `R` like
activations. Neutrino therefore requests the layer's weight type for them in PTQ as well (the scale is
still calibrated); before, PTQ stored them with the activation width (for example 16-bit weights for
`w_quant_bits: 8` and `a_quant_bits: 16`).

## Load 4-bit models in ONNX Runtime

When a `Clip` or `Relu` sits in front of a 4-bit `QuantizeLinear` (always the case with QMN
activations, and possible with `ActivationSymmetric: true`), two ONNX Runtime graph rewrites
(`ClipQuantRewrite`, `ReluQuantRewrite`) either fail to load the model or silently remove the
`Relu`. The model itself is valid. The export logs a warning; load such models with
`ort_session_kwargs()`, which disables only those two rewrites when needed:

```python
import onnxruntime as ort
from neutrino.export import ort_session_kwargs

session = ort.InferenceSession(path, providers=["CPUExecutionProvider"], **ort_session_kwargs(path))
```

`ort_session_kwargs()` returns an empty dictionary for models that do not need it, so you can always
call it.

## Evaluate the exported model

```python
import numpy as np
import onnxruntime as ort
from neutrino.export import ort_session_kwargs

def onnx_accuracy(onnx_path, data_loader):
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"],
                                   **ort_session_kwargs(onnx_path))
    input_name = session.get_inputs()[0].name
    correct = total = 0
    for images, labels in data_loader:
        logits = session.run(None, {input_name: images.numpy().astype(np.float32)})[0]
        correct += int((logits.argmax(axis=1) == labels.numpy()).sum())
        total += labels.size(0)
    return 100.0 * correct / total
```

Use the dynamic model for batch sizes larger than 1.

## Related pages

- [Debug and analyze quantized models](debugging-tool.md)
- [QMN quantization](qmn-quantization.md)
- [Checkpoints and ONNX mappings](checkpoints-and-mappings.md)
- [Troubleshooting and FAQ](troubleshooting.md)
