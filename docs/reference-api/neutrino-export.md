---
myst:
  html_meta:
    description: "API reference of neutrino.export: ONNX QDQ quantization with ONNX Runtime (export_quantized_onnx), ONNX Runtime session options for 4-bit models, QAT scale overrides, PyTorch-to-ONNX export of QAT models, calibration data readers, and QMN activation helpers."
---

# neutrino.export

`neutrino.export` turns a QAT or float model into a static ONNX QDQ model. It exports the PyTorch
model to ONNX graphs, reads the learned scales of the fake-quant graph, calibrates the remaining
tensors, and runs ONNX Runtime quantization. Most programs call
[`ModelAdapter.export()`](neutrino.md#export) or [`ModelAdapter.ptq_export()`](neutrino.md#ptq_export),
which wrap these functions. Use `neutrino.export` directly to load 4-bit models in ONNX Runtime or
to quantize ONNX graphs you exported yourself.

> **Note:** This module is part of the public API.

```python
from neutrino.export import (
    export_quantized_onnx, ort_session_kwargs, ORT_INT4_UNSAFE_REWRITES,
    get_override_config_dict, ModelExporter, export_with_validation,
)
```

## Summary

**Functions**

| API | Description |
|-----|-------------|
| [`export_quantized_onnx`](#export_quantized_onnx) | Quantize a float ONNX graph to an ONNX QDQ model with ONNX Runtime, using QAT scales, per-layer settings, and calibration data. |
| [`ort_session_kwargs`](#ort_session_kwargs) | Extra `onnxruntime.InferenceSession` keyword arguments needed to load a model correctly. |
| [`get_override_config_dict`](#get_override_config_dict) | Build ONNX Runtime `TensorQuantOverrides` from a fake-quant graph and a bit-width map. |
| [`export_with_validation`](#export_with_validation) | Export a QAT model to ONNX and optionally compare ONNX Runtime and PyTorch outputs. |

**Classes**

| API | Description |
|-----|-------------|
| [`ModelExporter`](#modelexporter) | Prepare the quantized modules of a model for ONNX export and run `torch.onnx.export`. |

**Constants**

| API | Description |
|-----|-------------|
| [`ORT_INT4_UNSAFE_REWRITES`](#ort_int4_unsafe_rewrites) | Names of the two ONNX Runtime graph rewrites that mishandle 4-bit `QuantizeLinear` nodes. |

**Advanced submodule APIs**

These names are not exported by `neutrino.export`; import them from their submodule.

| Submodule | Names |
|-----------|-------|
| [`neutrino.export.export_onnx`](#neutrinoexportexport_onnx-other-helpers) | `NumpyDataReader`, `save_timeseries_calibration_data`, `int4_activation_rewrite_hazards`, `benchmark`, `validate_scale_value`, `verify_qmn_weights` |
| [`neutrino.export.data_reader`](#neutrinoexportdata_reader) | `DataReader`, `load_calibration_samples`, `load_numpy_samples`, `MEAN`, `STD` |
| [`neutrino.export.qmn_activations`](#neutrinoexportqmn_activations) | `apply_qmn_activations_onnx`, `verify_qmn_activations`, `collect_error_totals` |
| [`neutrino.export.get_override_config`](#neutrinoexportget_override_config-other-helpers) | `load_layer_configs`, `load_layer_map`, `load_layer_abits`, `bits_to_quant_str`, `get_qparams`, `get_initializer_tensor`, `build_output_to_node`, `build_tensor_consumers` |
| [`neutrino.export.model_exporter`](#neutrinoexportmodel_exporter-other-helpers) | `ExportMode`, `export_quantized_model_simple` |

## export_quantized_onnx

```python
neutrino.export.export_quantized_onnx(original_model, model_with_qdq=None,
                                      output_path="model_quantized.onnx", w_quant_bits=8,
                                      a_quant_bits=8, input_shape=None, img_size=320,
                                      calib_dataset_path="./calib_images/", per_channel=False,
                                      data_source="coco", activation_symmetric=True,
                                      weight_symmetric=True, mean=None, std=None,
                                      layer_map_path=None, nodes_to_exclude=None,
                                      op_types_to_quantize=None, calibrate_method="MinMax",
                                      calib_moving_average=False,
                                      calib_moving_average_constant=0.01, smooth_quant=False,
                                      smooth_quant_alpha=0.5, smooth_quant_folding=True,
                                      reduce_range=False, fakequant_calibration=False,
                                      quantization_type=None) -> dict
```

Quantizes the float ONNX graph `original_model` with ONNX Runtime and writes a static QDQ model to
`output_path`. Learned scales come from the fake-quant graph `model_with_qdq` (`None` for PTQ);
every other tensor is calibrated on the data in `calib_dataset_path`. `ModelAdapter.export()` and
`ModelAdapter.ptq_export()` call this function once for the static graph and once for the
dynamic-batch graph (when it exists). Prefer them unless you build the ONNX graphs yourself. Defined in
`neutrino/export/export_onnx.py`.

The function runs these steps:

1. Detects QMN: `quantization_type` (global) or any entry of the layer map with
   `weights: qmn` or `activations: qmn`. QMN activations force `fakequant_calibration` to `True`
   (a warning is printed).
2. Checks that `original_model` and `calib_dataset_path` exist and detects the calibration format:
   any `.npy` file selects [`NumpyDataReader`](#numpydatareader), otherwise image files
   (`.jpg`, `.jpeg`, `.png`, `.bmp`) select [`DataReader`](#datareader).
3. Builds `TensorQuantOverrides` with [`get_override_config_dict`](#get_override_config_dict) when
   `model_with_qdq`, `layer_map_path`, or QMN is given. Invalid scales are repaired with
   [`validate_scale_value`](#validate_scale_value).
4. Preprocesses `original_model` with `onnxruntime.quantization.quant_pre_process` into
   `<name>_preprocessed.onnx` next to it. A preprocessing failure is printed and ignored.
5. Quantizes with `QuantFormat.QDQ`, either in one `quantize_static` call (standard path) or with
   fake-quant-aware calibration (see below).
6. Checks QMN weights ([`verify_qmn_weights`](#verify_qmn_weights)) and QMN activations
   ([`verify_qmn_activations`](#verify_qmn_activations)), and prints a warning when the model needs
   [`ort_session_kwargs`](#ort_session_kwargs) to load correctly.
7. Benchmarks the float and the quantized model on CPU (zero input, 10 runs) and prints the
   average inference time.

**Fake-quant-aware calibration** is used when `fakequant_calibration` is `True`, overrides exist (or
QMN activations are requested), and `smooth_quant` is `False`; otherwise the standard path is used
and a message is printed. It builds a copy of the preprocessed graph (`..._fqcalib.onnx`) where `Conv`,
`ConvTranspose`, `Gemm`, and `MatMul` nodes are already quantized with the learned scales,
calibrates every tensor on that copy (adding the ranges of graph inputs and outputs that ONNX Runtime
does not report), decides the QMN activation scales (QMN activations only) with
[`apply_qmn_activations_onnx`](#apply_qmn_activations_onnx), and quantizes the clean graph with
those ranges. When the graph has none of these operators, the clean graph is calibrated instead.

ONNX Runtime `extra_options` always contain `ActivationSymmetric`, `WeightSymmetric`,
`ForceQuantizeNoInputCheck: True`, and `UseQDQContribOps: True`. The function adds
`TensorQuantOverrides` when overrides exist, `QDQDisableWeightAdjustForInt32Bias: True` for QMN
weights (keeps power-of-two weight scales), and `QDQKeepRemovableActivations: True` for QMN
activations (keeps `Relu` and `Clip` nodes, which a zero point of 0 cannot replace).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `original_model` | `str` | required | Path of the float ONNX graph to quantize (`model_manual.onnx` in `ModelAdapter.export()`). |
| `model_with_qdq` | `str` or `None` | `None` | Path of the fake-quant ONNX graph whose QDQ scales become overrides. `None` for PTQ. A path that does not exist prints a warning and is treated as `None`. |
| `output_path` | `str` | `"model_quantized.onnx"` | Path of the quantized QDQ model. |
| `w_quant_bits` | `int` | `8` | Default weight bits: `8` selects `QInt8`, any other value selects `QInt4`. Per-layer `wbits` of the layer map take precedence. |
| `a_quant_bits` | `int` | `8` | Default activation bits: `8` selects `QInt8`, any other value selects `QInt4`. Applies to tensors without an override. |
| `input_shape` | `tuple` or `None` | `None` | Input shape of the benchmark only, for example `(1, 1, 140)`. `None`: the static shape of the first input of `original_model`, or `(1, 3, img_size, img_size)` when that shape has dynamic dimensions. |
| `img_size` | `int` | `320` | Fallback image side of the benchmark input. Not used for calibration: images are resized to the input size of the ONNX model. |
| `calib_dataset_path` | `str` | `"./calib_images/"` | Calibration folder with `.npy` files or images. See [Calibration data](../onnx-export.md#calibration-data). |
| `per_channel` | `bool` | `False` | Per-channel weight quantization in ONNX Runtime. Also the default `weight_channel_quant` of layer map entries. |
| `data_source` | `str` | `"coco"` | Image preprocessing: `"coco"` scales pixels to `[0, 1]`; any other value also applies `(x - mean) / std`. Ignored for `.npy` data. |
| `activation_symmetric` | `bool` | `True` | ONNX Runtime `ActivationSymmetric` option. |
| `weight_symmetric` | `bool` | `True` | ONNX Runtime `WeightSymmetric` option. |
| `mean` | list of `float`, array, or `None` | `None` | Image normalization mean; `None` uses the ImageNet values ([`MEAN`](#mean-and-std)). Image data only. |
| `std` | list of `float`, array, or `None` | `None` | Image normalization standard deviation; `None` uses the ImageNet values ([`STD`](#mean-and-std)). Image data only. |
| `layer_map_path` | `str` or `None` | `None` | Bit-width map JSON (ONNX node or weight name, or `scope:<module path>`, to per-layer settings). See [The two mapping files](../checkpoints-and-mappings.md#the-two-mapping-files). |
| `nodes_to_exclude` | `list[str]` or `None` | `None` | ONNX node names kept in floating point. `None` means `[]`. |
| `op_types_to_quantize` | `list[str]` or `None` | `None` | ONNX operator types to quantize. `None` quantizes every operator type of the preprocessed graph. Types absent from the graph print a warning. |
| `calibrate_method` | `str`, `onnxruntime.quantization.CalibrationMethod`, or `None` | `"MinMax"` | `"MinMax"`, `"Entropy"`, `"Percentile"`, or `"Distribution"` (case-insensitive), or a `CalibrationMethod` value. `None` means `MinMax`. |
| `calib_moving_average` | `bool` | `False` | Sets `CalibMovingAverage`: moving average of min/max instead of the global min/max. Prints a warning when `calibrate_method` is not `MinMax`. |
| `calib_moving_average_constant` | `float` | `0.01` | `CalibMovingAverageConstant`. Used only when `calib_moving_average` is `True`. |
| `smooth_quant` | `bool` | `False` | Sets `SmoothQuant`. Disables fake-quant-aware calibration. Cannot be combined with QMN. |
| `smooth_quant_alpha` | `float` | `0.5` | `SmoothQuantAlpha` (migration strength). Used only when `smooth_quant` is `True`. |
| `smooth_quant_folding` | `bool` | `True` | `SmoothQuantFolding`. Used only when `smooth_quant` is `True`. |
| `reduce_range` | `bool` | `False` | Passed to ONNX Runtime: 7-bit weights for CPUs that saturate at the full 8-bit range. |
| `fakequant_calibration` | `bool` | `False` | Fake-quant-aware calibration (see above). Forced to `True` for QMN activations. |
| `quantization_type` | `dict` or `None` | `None` | Global `quantization_type` with keys `weights`, `activations`, `qmn_rounding` (defaults `scale_offset`, `scale_offset`, `mse`). Per-layer `quantization_type` entries of the layer map take precedence. See [QMN quantization](../qmn-quantization.md). |

> **Note:** The defaults of this function differ from the `ModelAdapter` configuration defaults
> (for example `per_channel` and `activation_symmetric`). `ModelAdapter` always passes its
> configuration values; see [Export keys](../configuration.md#export-keys) and
> [Calibration tuning keys](../configuration.md#calibration-tuning-keys).

**Returns:** `dict` with two keys:

| Key | Content |
|-----|---------|
| `qmn_tensors` | `{}` without QMN weights. Otherwise one record per QMN weight tensor: `status` (`"ok"`, or `"float"` when the weight is not quantized), `quant_type`, `bits`, `signed`, `per_channel`, `rounding`, `source` (`"qat"` or `"onnx_weight"`), `scale`, `frac_bits`, `int_bits`, `tensor`, `node`, `input_index`. |
| `qmn_activations` | `None` without QMN activations. Otherwise a dictionary with `tensors` (scale and status of every QMN activation tensor), `groups` (shared-scale group decisions), `constants`, `pytorch_onnx_differences`, `pure_shift_nodes`, and `warnings`. |

`ModelAdapter.export()` writes these values to the QMN report; see
[Export checks and the QMN report](../qmn-quantization.md#export-checks-and-the-qmn-report).

**Raises:**

- `ValueError` — `smooth_quant` is combined with QMN (`smooth_quant cannot be combined with
  quantization_type = qmn`), `calibrate_method` is unknown, or the calibration folder has no image
  or `.npy` file.
- `FileNotFoundError` — `original_model` or `calib_dataset_path` does not exist, or
  `layer_map_path` cannot be opened (it is read first to detect QMN entries).
- `RuntimeError` — ONNX Runtime quantization fails (`Quantization failed: ...`), the QMN overrides
  cannot be built, a QMN check fails (`QMN check failed for ...`,
  `QMN activation check failed for ...`), or no calibration data reaches a QMN activation tensor.

> **Warning:** Without QMN, an error while building the overrides is printed
> (`ERROR building tensor overrides`) and the export continues with the global settings only, so the
> learned scales and per-layer bit widths are lost. Check the console output.

> **Note:** The function does not delete the intermediate files `<name>_preprocessed.onnx` and
> `<name>_preprocessed_fqcalib.onnx` (`<name>_fqcalib.onnx` when preprocessing failed). It prints
> its progress with `print()`.

**Example**

```python
import onnxruntime as ort
from neutrino.export import export_quantized_onnx, ort_session_kwargs

out = "exports/model_qdq.onnx"
info = export_quantized_onnx(
    "<path/to/model_manual.onnx>",
    model_with_qdq="<path/to/model_fakequant.onnx>",   # None for PTQ
    output_path=out,
    w_quant_bits=8,
    a_quant_bits=8,
    calib_dataset_path="<path/to/calib_images>",
    per_channel=True,
    data_source="imagenet",
    activation_symmetric=False,
    layer_map_path="onnx_mappings/onnx_bitwidths.json",
)
session = ort.InferenceSession(out, providers=["CPUExecutionProvider"], **ort_session_kwargs(out))
```

## ort_session_kwargs

```python
neutrino.export.ort_session_kwargs(model_path) -> dict
```

Returns the extra `onnxruntime.InferenceSession` keyword arguments needed to load `model_path`
correctly. When a `Clip` or `Relu` node feeds a 4-bit `QuantizeLinear` (found with
[`int4_activation_rewrite_hazards`](#int4_activation_rewrite_hazards)), the result is
`{"disabled_optimizers": ["ClipQuantRewrite", "ReluQuantRewrite"]}`; otherwise `{}`. Only those two
rewrites ([`ORT_INT4_UNSAFE_REWRITES`](#ort_int4_unsafe_rewrites)) are disabled; every other
optimization stays on. Defined in `neutrino/export/export_onnx.py`.

The result is always safe to pass, so you can call it for every model. See
[Load 4-bit models in ONNX Runtime](../onnx-export.md#load-4-bit-models-in-onnx-runtime).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model_path` | `str` | required | Path of the ONNX model to load. |

**Returns:** `dict` — `{"disabled_optimizers": [...]}` or `{}`. Also `{}` when the model cannot be
read, so that `InferenceSession` reports the real error.

**Example**

```python
import onnxruntime as ort
from neutrino.export import ort_session_kwargs

path = "<path/to/model_qdq.onnx>"
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"], **ort_session_kwargs(path))
```

## get_override_config_dict

```python
neutrino.export.get_override_config_dict(model1_path, model2_path, w_quant_bits,
                                         layer_map_path=None,
                                         default_weight_channel_quant=False,
                                         default_quantization_type=None, qmn_tensors=None,
                                         activation_claims=None) -> dict
```

Builds the ONNX Runtime `TensorQuantOverrides` for the float graph `model1_path` from the QAT scales
of the fake-quant graph `model2_path` and the per-layer settings of `layer_map_path`.
[`export_quantized_onnx`](#export_quantized_onnx) calls it and converts the result to ONNX Runtime
types. Defined in `neutrino/export/get_override_config.py`.

- **Scales**: read from the `QuantizeLinear` / `DequantizeLinear` nodes around `Conv`, `Gemm`,
  `MatMul`, `LSTM`, `GRU`, and `RNN` nodes of `model2_path`.
- **Overrides**: written for the input (`X`), weight (`W`, and `R` for recurrent layers), and
  outputs (`Y`, `Y_h`, `Y_c`) of those nodes in `model1_path`. A tensor without a learned scale gets
  an entry with `quant_type` only (plus `axis` and `symmetric` when set), so ONNX Runtime calibrates
  its scale. `Conv`, `Gemm`, and `MatMul` tensors always get an entry; recurrent layers only when
  they have learned scales or QMN weights.
- **Settings lookup**: the exact key (weight tensor name or ONNX node name), otherwise the longest
  `scope:<module path>` entry whose module contains the node (matched by node-name prefix). Keys
  read: `wbits` (default `w_quant_bits`), `abits` (default `8`), `weight_polarity`,
  `act_polarity` (`bipolar` gives `QInt*`, other values `QUInt*`), `weight_channel_quant`,
  `act_symmetric`, `quantization_type`.
- **Bit widths**: ONNX Runtime has 4, 8, and 16-bit types; other values log a warning and use 4 bits.
- **Layer outputs**: the output of a layer uses the layer activation type only when the layer
  produces a model output (directly or through non-layer operators); other layer outputs use
  `QInt8`.
- **Activation `MatMul` inputs**: a second `MatMul` input that is not a stored constant (for
  example `Q @ K^T` in attention) uses the activation type and is never per-channel.
- **QMN weights**: weights of layers that resolve to `weights: qmn` get power-of-two scales with zero
  point 0 (the learned scale, rounded if needed, or a symmetric scale computed from the weight).
- **Conflicts**: when two layers set different overrides on one tensor, a warning is logged and the
  last layer wins, except that QMN always wins over `scale_offset`.

> **Note:** Activation bits come from the per-layer `abits` (default `8`), not from
> `a_quant_bits`: this function has no `a_quant_bits` parameter.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model1_path` | `str` | required | Float ONNX graph that ONNX Runtime will quantize. Override keys are its tensor names. |
| `model2_path` | `str` or `None` | required | Fake-quant ONNX graph with the learned scales. `None`: no learned scales (PTQ with a layer map, or QMN only). |
| `w_quant_bits` | `int` | required | Weight bits of layers without `wbits` in the layer map. |
| `layer_map_path` | `str` or `None` | `None` | Bit-width map JSON. Values are a dictionary of settings or an integer (`wbits` only). |
| `default_weight_channel_quant` | `bool` | `False` | Per-channel weights for layers without `weight_channel_quant`. |
| `default_quantization_type` | `dict` or `None` | `None` | Global `quantization_type`; missing keys default to `weights: scale_offset`, `activations: scale_offset`, `qmn_rounding: mse`. |
| `qmn_tensors` | `dict` or `None` | `None` | When a dictionary, filled with one record per QMN weight tensor (owner node, input index, scale, Qm.n format). |
| `activation_claims` | `dict` or `None` | `None` | When a dictionary, filled with `{tensor name: [claim, ...]}`: one claim per layer that reads (`X`) or produces (`Y`) the tensor, with keys `node`, `role`, `activations`, `rounding`, `quant_type`, `qat_scale`, `qat_zero_point`. Used by [`apply_qmn_activations_onnx`](#apply_qmn_activations_onnx). |

**Returns:** `dict` — `{tensor name: [entry, ...]}`. Each entry has `quant_type` (a string such as
`"QInt8"` or `"QUInt4"`) and, when a learned scale exists, `scale` (`float`) and `zero_point`
(`int`). Per-channel overrides have one entry per channel and an `axis` key (`0` for weights).

**Raises:** `ValueError` — a QMN weight has a non-zero learned zero point, or the value of a QMN
weight cannot be found in `model1_path`.

**Example**

```python
from neutrino.export import get_override_config_dict

overrides = get_override_config_dict(
    "<path/to/model_manual.onnx>", "<path/to/model_fakequant.onnx>", w_quant_bits=8,
    layer_map_path="onnx_mappings/onnx_bitwidths.json", default_weight_channel_quant=True,
)
for tensor, entries in list(overrides.items())[:3]:
    print(tensor, entries[0])
```

## export_with_validation

```python
neutrino.export.export_with_validation(model: torch.nn.Module, dummy_input: torch.Tensor,
                                       export_path: str, input_names: Optional[list] = None,
                                       export_mode: ExportMode = ExportMode.MANUAL_EXPORT,
                                       opset_version: int = 19, validate: bool = True,
                                       device: Optional[Union[str, torch.device]] = None
                                       ) -> Tuple[bool, bool]
```

Exports a model with quantized modules to ONNX with [`ModelExporter`](#modelexporter) and, when
`validate` is `True`, compares the ONNX Runtime output with the PyTorch output
([`validate_export`](#validate_export)). `ModelAdapter.export()` uses it to write
`model_manual.onnx` (`MANUAL_EXPORT`) and `model_fakequant.onnx` (`FAKE_QUANT_EXPORT`) with
`validate=False`. Defined in `neutrino/export/model_exporter.py`.

The function moves `model` to `device` (or to CPU when `device` is `None`), exports with
`restore_after_export=False` so that validation runs on the prepared model, then restores the
original export state of every quantized module.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model containing quantized modules. Moved in place to `device` or CPU. |
| `dummy_input` | `torch.Tensor` | required | Example input used for tracing and validation. |
| `export_path` | `str` | required | Path of the ONNX file. Use `/` separators (see [`export_to_onnx`](#export_to_onnx)). |
| `input_names` | `list` or `None` | `None` | Forwarded to `export_to_onnx`, which ignores it. |
| `export_mode` | [`ExportMode`](#exportmode) | `ExportMode.MANUAL_EXPORT` | `MANUAL_EXPORT` (float graph, plus a dynamic-batch copy) or `FAKE_QUANT_EXPORT` (fake-quant graph). |
| `opset_version` | `int` | `19` | ONNX opset. |
| `validate` | `bool` | `True` | Compare ONNX Runtime and PyTorch outputs after a successful export. |
| `device` | `str`, `torch.device`, or `None` | `None` | Export device. `None` uses CPU. |

**Returns:** `Tuple[bool, bool]` — `(export_success, validation_success)`. `validation_success` is
`True` when validation is skipped (`validate=False` or a failed export).

> **Note:** Errors are printed, not raised. Check the returned flags or the existence of the ONNX
> files.

**Example**

```python
import torch
from neutrino.export import export_with_validation
from neutrino.export.model_exporter import ExportMode

exported, valid = export_with_validation(
    qat_model, torch.randn(1, 3, 224, 224), "exports/model_fakequant.onnx",
    export_mode=ExportMode.FAKE_QUANT_EXPORT, validate=False,
)
```

## ModelExporter

```python
class neutrino.export.ModelExporter(model: torch.nn.Module)
```

Exports models that contain quantized modules (modules with `prepare_for_export_manual()` and
`prepare_for_export_fakequant()`, such as the QAT layers of
[neutrino.primitives.quantization.algorithms](neutrino-primitives-quantization-algorithms.md)) to
ONNX. It switches every quantized module to an export mode, runs `torch.onnx.export`, and restores
the previous state. Defined in `neutrino/export/model_exporter.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model to export. |

**Attributes**

| Name | Type | Description |
|------|------|-------------|
| `model` | `torch.nn.Module` | The model to export. `export_to_onnx()` moves it to CPU when exporting on CPU. |

### prepare_model_for_export

```python
ModelExporter.prepare_model_for_export(export_mode: ExportMode)
```

Stores the export state of every quantized module (for
[`restore_original_states`](#restore_original_states)), then calls
`prepare_for_export_manual()` (mode value `"manual"`) or `prepare_for_export_fakequant()` (mode
value `"fake"`) on each of them. Modules without these methods are skipped.

**Raises:** `ValueError` — `export_mode.value` is neither `"manual"` nor `"fake"` and the model has a
quantized module.

### restore_original_states

```python
ModelExporter.restore_original_states()
```

Restores the export flags and `onnx_annotation` of every quantized module to the values stored by
the last `prepare_model_for_export()` call. The modules then run their training forward pass again.

### export_to_onnx

```python
ModelExporter.export_to_onnx(dummy_input: torch.Tensor, export_path: str,
                             export_mode: ExportMode, input_names: Optional[list] = None,
                             output_names: Optional[list] = None,
                             dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
                             opset_version: int = 19, export_params: bool = True,
                             do_constant_folding: bool = True, verbose: bool = False,
                             restore_after_export: bool = True,
                             device: Optional[Union[str, torch.device]] = None) -> bool
```

Prepares the model for `export_mode`, sets it to evaluation mode, and calls `torch.onnx.export` with
the input name `input` and the output name `output`.

- `FAKE_QUANT_EXPORT`: writes `export_path`.
- `MANUAL_EXPORT`: writes `export_path`, then a dynamic-batch copy `<dir>/dynamic_<name>` with the
  axis `0` of `input` and `output` named `batch_size`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `dummy_input` | `torch.Tensor` | required | Example input for tracing. |
| `export_path` | `str` | required | Path of the ONNX file. |
| `export_mode` | [`ExportMode`](#exportmode) | required | Export mode; only `export_mode.value` is read. |
| `input_names` | `list` or `None` | `None` | Ignored: the graph input is always named `input`. |
| `output_names` | `list` or `None` | `None` | Ignored: the graph output is always named `output`. |
| `dynamic_axes` | `dict` or `None` | `None` | Ignored. |
| `opset_version` | `int` | `19` | ONNX opset passed to `torch.onnx.export`. |
| `export_params` | `bool` | `True` | Ignored. |
| `do_constant_folding` | `bool` | `True` | Ignored. |
| `verbose` | `bool` | `False` | Ignored. |
| `restore_after_export` | `bool` | `True` | Call `restore_original_states()` after the export, also after a failure. |
| `device` | `str`, `torch.device`, or `None` | `None` | `None`: device of the first model parameter, or CPU. A CUDA device moves `dummy_input` to it; any other value moves the model and `dummy_input` to CPU. |

**Returns:** `bool` — `True` on success. Any exception is printed (`Error during ONNX export: ...`)
and `False` is returned.

> **Warning:** The dynamic-batch path is built by splitting `export_path` at the last `/`. With a
> path that contains no `/` (for example a Windows path with `\` only), the static file is written
> but the dynamic export fails and the method returns `False`. See
> [Dynamic-batch model is missing](../troubleshooting.md#dynamic-batch-model-is-missing).

### validate_export

```python
ModelExporter.validate_export(onnx_path: str, dummy_input: torch.Tensor,
                              tolerance: float = 1e-5) -> bool
```

Runs the model (evaluation mode, no gradient) and the ONNX model (`onnxruntime.InferenceSession`
with default options) on `dummy_input`, and compares the PyTorch output with the first ONNX output
with `numpy.allclose(..., atol=tolerance)`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `onnx_path` | `str` | required | ONNX model to check. |
| `dummy_input` | `torch.Tensor` | required | Input; moved to the device of the model. |
| `tolerance` | `float` | `1e-5` | Absolute tolerance. |

**Returns:** `bool` — `True` when the outputs match. `False` on a mismatch (the maximum difference is
printed) or on any error. `True` with a warning when `onnxruntime` cannot be imported.

> **Note:** The session does not use [`ort_session_kwargs`](#ort_session_kwargs), and the
> comparison supports models with a single tensor output.

## ORT_INT4_UNSAFE_REWRITES

```python
neutrino.export.ORT_INT4_UNSAFE_REWRITES = ("ClipQuantRewrite", "ReluQuantRewrite")
```

`tuple[str, str]` of ONNX Runtime graph rewrites that mishandle 4-bit (`INT4` / `UINT4`)
`QuantizeLinear` nodes. Defined in `neutrino/export/export_onnx.py`.

| Rewrite | Problem when a node feeds a 4-bit `QuantizeLinear` |
|---------|------------------------------------------------------|
| `ClipQuantRewrite` | `Clip`: session creation fails with `Unexpected data type for QuantizeLinear input y_zero_point of 22/21`. |
| `ReluQuantRewrite` | `Relu`: the node is silently removed, so negative values are no longer clipped. |

Disabling only these two rewrites keeps every other optimization and gives the same results as
running the model without optimization. [`ort_session_kwargs`](#ort_session_kwargs) returns them
when a model needs it.

```python
import onnxruntime as ort
from neutrino.export import ORT_INT4_UNSAFE_REWRITES

session = ort.InferenceSession("<path/to/model_qdq.onnx>", providers=["CPUExecutionProvider"],
                               disabled_optimizers=list(ORT_INT4_UNSAFE_REWRITES))
```

## neutrino.export.export_onnx (other helpers)

> **Note:** Advanced API. Most programs use these helpers indirectly through
> [ModelAdapter.export()](neutrino.md#export); import them from `neutrino.export.export_onnx` only to
> inspect or extend the export. Names and signatures can change between releases.

### NumpyDataReader

```python
class neutrino.export.export_onnx.NumpyDataReader(calib_dir: str, model_path: str)
```

ONNX Runtime calibration data reader for `.npy` data. Loads every sample of `calib_dir` with
[`load_numpy_samples`](#load_numpy_samples) and feeds them to the first input of `model_path`.
`get_next()` returns `{input_name: sample}` or `None` after the last sample; `rewind()` restarts.
Attributes: `input_name`, `samples`.

### save_timeseries_calibration_data

```python
neutrino.export.export_onnx.save_timeseries_calibration_data(X: np.ndarray, calib_dir: str,
                                                             num_samples: int = 128)
```

Saves `min(num_samples, len(X))` randomly chosen samples of `X` (shape `(N, c_in, seq_len)`) as
`calib_dir/calib_0000.npy`, `calib_0001.npy`, and so on, one sample of shape `(c_in, seq_len)` per
file. Creates `calib_dir`. The selection uses `numpy.random` without a fixed seed.

### int4_activation_rewrite_hazards

```python
neutrino.export.export_onnx.int4_activation_rewrite_hazards(model_path) -> list
```

Returns `[(op_type, node name), ...]` for every `Clip` or `Relu` whose only consumer is a
`QuantizeLinear` with an `INT4` or `UINT4` zero point. A model with any of them needs
[`ORT_INT4_UNSAFE_REWRITES`](#ort_int4_unsafe_rewrites) disabled. The output tensor name replaces an
empty node name.

### benchmark

```python
neutrino.export.export_onnx.benchmark(model_path, input_shape)
```

Prints the average CPU inference time of `model_path` over 10 runs on a zero input of shape
`input_shape`, after one warm-up run. An `int` or `float` `input_shape` is replaced by the static
input shape of the model; a model with dynamic dimensions is skipped. Errors are printed, not
raised. Returns `None`.

### validate_scale_value

```python
neutrino.export.export_onnx.validate_scale_value(scale_val, tensor_name)
```

Converts a scale (scalar, list, or array) to a `float32` array and repairs invalid values: `NaN`
and infinite values become finite, non-positive values become their absolute value (values below
`1e-10` become `1e-7`). Prints a warning for every repaired tensor. Returns `(array, None)`, or
`(None, message)` when `scale_val` is `None`.

### verify_qmn_weights

```python
neutrino.export.export_onnx.verify_qmn_weights(model_path, qmn_tensors)
```

Checks that every QMN weight of `qmn_tensors` (records from
[`get_override_config_dict`](#get_override_config_dict)) has a power-of-two scale and zero point 0
in the quantized model. Returns the records with `status` (`"ok"`, or `"float"` for weights that are
not quantized) and the exported `scale`, `frac_bits`, and `int_bits`.

**Raises:** `RuntimeError` — `QMN check failed for <model_path>`, listing every violation.

## neutrino.export.data_reader

> **Note:** Advanced API. Most programs use these readers indirectly through
> [ModelAdapter.export()](neutrino.md#export); import them from `neutrino.export.data_reader` only to
> inspect or extend calibration. Names and signatures can change between releases.

The preprocessing is described in [Calibration data](../onnx-export.md#calibration-data).

### DataReader

```python
class neutrino.export.data_reader.DataReader(calibration_image_folder: str, model_path: str,
                                             data_source="coco", mean=None, std=None)
```

ONNX Runtime calibration data reader (subclass of
`onnxruntime.quantization.CalibrationDataReader`) for image folders. Loads and preprocesses every
image at construction: RGB, bilinear resize to the height and width of the 4D model input (320 for
dynamic dimensions or non-4D inputs), scale to `[0, 1]`, `(x - mean) / std` unless `data_source` is
`"coco"`, NCHW with a batch dimension of 1. Accepted extensions are `.jpg`, `.jpeg`, `.png`, `.bmp`
in all lower case or all upper case (`.Jpg` is skipped); files starting with `.` are skipped, and unreadable images are skipped with
a warning.

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `calibration_image_folder` | `str` | required | Image folder. |
| `model_path` | `str` | required | ONNX model; gives the input name and image size. |
| `data_source` | `str` | `"coco"` | `"coco"`: `[0, 1]` only; other values: also mean/std normalization. |
| `mean`, `std` | list, tuple, array, or `None` | `None` | Normalization values; `None` uses [`MEAN` and `STD`](#mean-and-std). |

`get_next()` returns `{input_name: array}` or `None` after the last sample; `rewind()` restarts.
Attributes: `input_name`, `data_list`, `datasize`, `current_idx`.

**Raises:** `FileNotFoundError` — folder or model not found; `ValueError` — no valid image, no image
processed, or a sample containing `NaN` or `Inf`.

### load_calibration_samples

```python
neutrino.export.data_reader.load_calibration_samples(calib_dir: str, height: int, width: int,
                                                     data_source="coco", mean=None, std=None,
                                                     max_samples=None, seed: int = 0)
```

Returns the calibration samples of `calib_dir` as a list of `float32` arrays with a batch dimension
of 1, with the same detection rule and preprocessing as the ONNX calibration readers. `height` and
`width` are the image size (ignored for `.npy` data). With `max_samples`, only that many samples,
picked at random with `seed` and kept in folder order, are read; the other files are not opened.
`ModelAdapter` uses it to round QMN activation scales in PyTorch on the same data as ONNX
calibration, and `ModelAdapter.analyze()` uses it with `max_samples=num_samples`.

**Raises:** `FileNotFoundError` — `calib_dir` is not a folder; `ValueError` — no valid image.

### load_numpy_samples

```python
neutrino.export.data_reader.load_numpy_samples(calib_dir: str, max_samples=None, seed: int = 0)
```

Loads `.npy` calibration samples as a list of `float32` arrays, each with a batch dimension of 1:

- `calib_data.npy` present: shape `(N, c_in, seq_len)` gives `N` samples of shape
  `(1, c_in, seq_len)`; a 2D array is one sample. Other `.npy` files are then ignored.
- Otherwise every `*.npy` file, sorted by name, is one sample: a 2D array gets a batch dimension, a
  1D array gets batch and channel dimensions.

With `max_samples`, only that many samples are read, picked as in `load_calibration_samples`
(`calib_data.npy` is memory-mapped, so only the picked rows are loaded).

**Raises:** `FileNotFoundError` — no `.npy` file in `calib_dir`.

### MEAN and STD

```python
neutrino.export.data_reader.MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
neutrino.export.data_reader.STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
```

ImageNet normalization values used when `mean` or `std` is `None` and `data_source` is not
`"coco"`.

## neutrino.export.qmn_activations

> **Note:** Advanced API. Most programs use these functions indirectly through
> [ModelAdapter.export()](neutrino.md#export); import them from `neutrino.export.qmn_activations`
> only to inspect or extend the QMN export. Names and signatures can change between releases.

This module decides the power-of-two scales of QMN activation tensors in the ONNX export: ownership
of tensors, shared-scale groups, proposals, ties, and constants. The rules are described in
[Activation scales in ONNX](../qmn-quantization.md#activation-scales-in-onnx).

### apply_qmn_activations_onnx

```python
neutrino.export.qmn_activations.apply_qmn_activations_onnx(clean_model_path, calib_model_path,
                                                           tensors_range, tensor_overrides,
                                                           activation_claims, global_qtype,
                                                           default_quant_type,
                                                           op_types_to_quantize,
                                                           nodes_to_exclude, make_reader)
```

Decides every QMN activation scale and writes it into `tensor_overrides` (in place) as one entry
with a power-of-two `scale` and `zero_point` 0. Every member of a shared-scale group gets the same
override. Constants quantized by ONNX Runtime for element-wise operators get power-of-two overrides
when the global `activations` setting is `qmn`. Called by
[`export_quantized_onnx`](#export_quantized_onnx) after calibration.

| Name | Description |
|------|-------------|
| `clean_model_path` | Preprocessed float graph that ONNX Runtime quantizes. |
| `calib_model_path` | Fake-quant calibration graph; may equal `clean_model_path`. |
| `tensors_range` | Calibrated ranges (ONNX Runtime `TensorsData`). |
| `tensor_overrides` | Processed `TensorQuantOverrides`; updated in place. |
| `activation_claims` | Ownership claims from [`get_override_config_dict`](#get_override_config_dict). |
| `global_qtype` | Global `quantization_type` (`activations`, `qmn_rounding`). |
| `default_quant_type` | ONNX Runtime activation type of tensors that no layer owns, for example `QuantType.QInt8`. |
| `op_types_to_quantize`, `nodes_to_exclude` | Same values as passed to ONNX Runtime. |
| `make_reader` | Function returning a new calibration data reader. |

**Returns:** `dict` with `groups` (`{root tensor: record}`), `constants` (`{name: record}`),
`qmn_tensors` (`set` of every QMN activation tensor), and `differences` (learned PyTorch scales that
the ONNX model does not use).

**Raises:** `RuntimeError` — no calibration data reaches a tensor whose scale must be measured;
`ValueError` — an activation type that is not `QInt*` or `QUInt*`.

### verify_qmn_activations

```python
neutrino.export.qmn_activations.verify_qmn_activations(model_path, result,
                                                       clean_model_path=None)
```

Checks the quantized model against `result` of
[`apply_qmn_activations_onnx`](#apply_qmn_activations_onnx): every `QuantizeLinear` of a QMN
activation and every quantized QMN constant must have a power-of-two scale and zero point 0. With
`clean_model_path`, int32 biases that overflow are reported as warnings.

**Returns:** `(statuses, warnings, pure_shift_nodes)` — status per tensor (`"ok"` or
`"not quantized"`), warning messages, and the `Conv` / `Gemm` / `MatMul` nodes whose input, weight,
and output scales are all powers of two (pure bit-shift requantization).

**Raises:** `RuntimeError` — `QMN activation check failed for <model_path>`, listing every violation.

### collect_error_totals

```python
neutrino.export.qmn_activations.collect_error_totals(totals, model_paths, make_reader)
```

Runs one pass over the calibration data and updates `totals` (`{tensor name: Pow2ErrorTotals}`, see
[neutrino.primitives.quantization](neutrino-primitives-quantization.md)) in place. Each tensor is
read from the first graph of `model_paths` that contains it (fake-quant graph first); graph inputs
are read from the reader feed. Tensors found in no graph log a warning. Returns `None`.

## neutrino.export.get_override_config (other helpers)

> **Note:** Advanced API. Most programs use these helpers indirectly through
> [ModelAdapter.export()](neutrino.md#export); import them from
> `neutrino.export.get_override_config` only to inspect or extend the export. Names and signatures
> can change between releases.

### load_layer_configs

```python
neutrino.export.get_override_config.load_layer_configs(path)
```

Reads a bit-width map JSON and returns `{key: settings dict}`. Integer values (legacy format) become
`{"wbits": value}`. Returns `{}` when `path` is `None`.

### load_layer_map

```python
neutrino.export.get_override_config.load_layer_map(path)
```

Returns `{key: wbits}` (`int`) for every entry of the bit-width map. Raises `KeyError` for a
dictionary entry without `wbits`.

### load_layer_abits

```python
neutrino.export.get_override_config.load_layer_abits(path)
```

Returns `{key: abits}` (`int`) for the entries that have an `abits` value.

### bits_to_quant_str

```python
neutrino.export.get_override_config.bits_to_quant_str(bits, polarity="bipolar")
```

Returns the ONNX Runtime quantization type name: `"QInt"` for `polarity="bipolar"`, `"QUInt"`
otherwise, followed by `8`, `16`, or `4`. Bit widths other than 4, 8, and 16 use `4` and log a
warning once per bit width.

### get_qparams

```python
neutrino.export.get_override_config.get_qparams(model, qdq_node)
```

Returns `(scale, zero_point)` arrays of a `QuantizeLinear` or `DequantizeLinear` node of the
`onnx.ModelProto` `model`. The zero point is `int32`, and zeros when absent. Returns
`(None, None)` for `None` or any other node type. A scale that is not an initializer is returned as
`None`.

### get_initializer_tensor

```python
neutrino.export.get_override_config.get_initializer_tensor(model, name)
```

Returns the initializer `name` of `model` as a NumPy array, or `None`.

### build_output_to_node

```python
neutrino.export.get_override_config.build_output_to_node(model)
```

Returns `{tensor name: producing node}` for every node output of `model`.

### build_tensor_consumers

```python
neutrino.export.get_override_config.build_tensor_consumers(model)
```

Returns `{tensor name: [consuming nodes]}` for every node input of `model`.

## neutrino.export.model_exporter (other helpers)

> **Note:** Advanced API. Most programs use these names indirectly through
> [ModelAdapter.export()](neutrino.md#export); import them from `neutrino.export.model_exporter` only
> to export a QAT model yourself. Names and signatures can change between releases.

### ExportMode

```python
class neutrino.export.model_exporter.ExportMode(Enum):
    MANUAL_EXPORT = "manual"
    FAKE_QUANT_EXPORT = "fake"
```

Export mode of [`ModelExporter`](#modelexporter) and
[`export_with_validation`](#export_with_validation). `MANUAL_EXPORT` produces the float graph that
ONNX Runtime quantizes (`model_manual.onnx`, plus a dynamic-batch copy); `FAKE_QUANT_EXPORT`
produces the fake-quant graph that holds the learned scales (`model_fakequant.onnx`).

`neutrino.primitives.quantization.algorithms` defines a separate `ExportMode` (in
`neutrino/primitives/quantization/algorithms/qat/qat_base.py`) with the same members and values;
`ModelAdapter` uses that one. `ModelExporter` reads only `export_mode.value`, so members of both
enums work. They are different classes: do not compare members of one with members of the other
(`==` returns `False`).

### export_quantized_model_simple

```python
neutrino.export.model_exporter.export_quantized_model_simple(
    model: torch.nn.Module, dummy_input: torch.Tensor, export_path: str,
    input_names: Optional[list] = None, export_mode: ExportMode = ExportMode.MANUAL_EXPORT,
    device: Optional[Union[str, torch.device]] = None) -> bool
```

Creates a [`ModelExporter`](#modelexporter) and calls [`export_to_onnx`](#export_to_onnx) with
opset 19 and `restore_after_export=True`, without validation. Returns the result of
`export_to_onnx`.

## Related pages

- [Reference API overview](index.md)
- [neutrino](neutrino.md#modeladapter)
- [ONNX export and calibration](../onnx-export.md)
- [QMN quantization](../qmn-quantization.md)
- [Configuration reference](../configuration.md#export-keys)
- [Troubleshooting and FAQ](../troubleshooting.md#export-and-calibration-errors)
