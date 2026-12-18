---
myst:
  html_meta:
    description: "Reference of the top-level neutrino package: the ModelAdapter class (constructor, quantize, export, ptq_export, apply_qmn, configuration and ONNX mapping methods) and neutrino.__version__."
---

# neutrino

The top-level `neutrino` package provides `ModelAdapter`, the main entry point of Neutrino.
`ModelAdapter` wraps a float PyTorch model, replaces the selected layers with QAT layers, exports the
trained model to an ONNX QDQ graph, and manages the ONNX mapping files. Most programs only use this
class; the configuration keys it reads are described in the [Configuration reference](../configuration.md).

> **Note:** This module is part of the public API.

```python
import neutrino
from neutrino import ModelAdapter
```

## Summary

**Classes**

| API | Description |
|-----|-------------|
| [`ModelAdapter`](#modeladapter) | Quantize a PyTorch model (QAT), export it to ONNX QDQ (QAT or PTQ), apply QMN, and manage the configuration and ONNX mappings. |

**Attributes**

| API | Description |
|-----|-------------|
| [`__version__`](#__version__) | Version string defined in the package. |

**Re-exported:** `BaseQuantizer`, `ModelQuantize`, and `QAT` can be imported from `neutrino`; they are
documented in [neutrino.primitives.quantization](neutrino-primitives-quantization.md). See
[Re-exported names](#re-exported-names).

## ModelAdapter

```python
class neutrino.ModelAdapter(model: nn.Module, config_dict: Optional[Any] = None, **overrides)
```

Model adapter for quantization and ONNX export. `ModelAdapter` is a `torch.nn.Module` that holds the
model to quantize and the resolved configuration. Defined in `neutrino/model_adapter.py`.

At construction, the adapter:

1. Merges the library defaults, `config_dict`, and `**overrides` (a later source wins). See
   [Ways to pass the configuration](../configuration.md#ways-to-pass-the-configuration).
2. Validates `quantization_type`, `calibrate_method`, `layer_quant_config` (against the modules of
   `model`), and the QMN constraints. Logs a warning when `img_size` is smaller than `export_img_size`.
3. Resolves the paths of the two ONNX mapping files from `onnx_mapping_dir` (or from both
   `mapping_json_path` and `bitwidth_json_path`), stores them in the configuration, and creates their
   parent directories. See [Checkpoints and ONNX mappings](../checkpoints-and-mappings.md#the-two-mapping-files).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `nn.Module` | required | Float model to quantize. The device of its first parameter is used for quantization (CPU when the model has no parameters). |
| `config_dict` | `dict`, `str`, `pathlib.Path`, or `None` | `None` | Configuration dictionary, or path to a `.yaml`, `.yml`, or `.json` file. An empty YAML file gives an empty configuration. |
| `**overrides` | any | none | Configuration keys that override the values of `config_dict`. |

**Raises:** `FileNotFoundError` — when `config_dict` is a path that does not exist; `ValueError` —
when `config_dict` is not a dictionary, path, or `None`, when the file extension is not `.yaml`,
`.yml`, or `.json`, or when a configuration value is invalid (unknown `layer_quant_config` module or
key, invalid `quantization_type` or `calibrate_method` value, QMN activations with
`act_symmetric: false`); `TypeError` — when `quantization_type`, `layer_quant_config`, or a
`layer_quant_config` entry is not a dictionary. The complete list is in
[Validation rules](../configuration.md#validation-rules).

**Example**

```python
from torchvision.models import resnet18
from neutrino import ModelAdapter

adapter = ModelAdapter(resnet18(), config_dict="qat.yaml", wbits=4)
print(adapter)   # ModelAdapter(model=ResNet, device=cpu)
```

**Attributes**

| Name | Type | Description |
|------|------|-------------|
| `model` | `nn.Module` | Wrapped model: the float model after construction, the QAT model after [`quantize()`](#quantize). Default model of `export()`, `apply_qmn()`, `ptq_export()` (deep copy), and `generate_onnx_bitwidth_mapping()` (deep copy). |
| `device` | `torch.device` | Device of the first model parameter, or CPU. Set once at construction. |
| [`onnx_pytorch_mapping`](#onnx_pytorch_mapping) | `dict` | In-memory PyTorch-to-ONNX mapping (read/write property). |
| [`onnx_bitwidth_mapping`](#onnx_bitwidth_mapping) | `dict` | In-memory bit-width map (read/write property). |

There is no public attribute for the configuration. Read it with [`pass_config()`](#pass_config) or
[`generate_config(path=None)`](#generate_config), and change it with [`update_config()`](#update_config).

> **Note:** `model` is registered as a submodule, so `adapter.state_dict()` keys start with `model.`.
> Save `qat_model.state_dict()` in checkpoints, as shown in
> [Save a QAT checkpoint](../checkpoints-and-mappings.md#save-a-qat-checkpoint).

### Method summary

| Purpose | Method | Returns | Description |
|---------|--------|---------|-------------|
| Model call | [`forward()`](#forward) | `torch.Tensor` | Normalize the input with `mean` / `std` from the configuration, then call the model |
| Quantization | [`quantize()`](#quantize) | `nn.Module` | Replace the selected layers with QAT layers; resume from `qat_checkpoint` |
| Export | [`export()`](#export) | `str` | Export a QAT model to ONNX QDQ with its learned scales |
| Export | [`ptq_export()`](#ptq_export) | `str` | Quantize a float model with calibration only (PTQ) and export it to ONNX QDQ |
| Export | [`export_artifacts`](#export_artifacts) | `dict` | Property: ONNX files of the last export, including the intermediates kept with `keep_intermediates` |
| Debugging | [`analyze()`](#analyze) | `AnalysisReport` | Per-layer error and SQNR of PTQ, QAT fake-quant, and QAT final QDQ models against the float model |
| QMN | [`apply_qmn()`](#apply_qmn) | `List[dict]` | Round QMN scales to powers of two, in place |
| Configuration | [`generate_config()`](#generate_config) | `dict` | Write a commented YAML configuration listing every quantizable layer |
| Configuration | [`update_config()`](#update_config) | `None` | Validate and change configuration keys |
| Configuration | [`pass_config()`](#pass_config) | `dict` | Configuration without the export-only keys, for checkpoints |
| Mappings | [`generate_onnx_bitwidth_mapping()`](#generate_onnx_bitwidth_mapping) | `Tuple[dict, list]` | Generate or reload the PyTorch-to-ONNX mapping and the bit-width map |
| Mappings | [`get_bitwidth_mapping_paths()`](#get_bitwidth_mapping_paths) | `dict` | Paths of the two mapping files |
| Mappings | [`set_bitwidth_mapping_paths()`](#set_bitwidth_mapping_paths) | `None` | Change the paths of the mapping files |
| Mappings | [`load_mappings_from_files()`](#load_mappings_from_files) | `Tuple[Dict, Dict]` | Load both mapping files |
| Mappings | [`save_mappings_to_files()`](#save_mappings_to_files) | `None` | Write the in-memory mappings |
| Mappings | [`get_mappings_for_checkpoint()`](#get_mappings_for_checkpoint) | `dict` | Mappings to store in a checkpoint |
| Mappings | [`load_mappings_from_checkpoint()`](#load_mappings_from_checkpoint) | `None` | Load mappings from a checkpoint dictionary |
| Mappings | [`has_mappings()`](#has_mappings) | `bool` | `True` when a mapping is loaded |
| Mappings | [`onnx_pytorch_mapping`](#onnx_pytorch_mapping) | `dict` | Property: in-memory PyTorch-to-ONNX mapping |
| Mappings | [`onnx_bitwidth_mapping`](#onnx_bitwidth_mapping) | `dict` | Property: in-memory bit-width map |

The mapping methods are also listed in
[Checkpoints and ONNX mappings](../checkpoints-and-mappings.md#mapping-methods).

### forward

```python
ModelAdapter.forward(x: torch.Tensor, *args, **kwargs) -> torch.Tensor
```

Called by `adapter(x)`. When the configuration contains both `mean` and `std`, `x` is normalized as
`(x - mean) / std`, with `mean` and `std` reshaped to `(1, C, 1, 1)` (NCHW image input). The result
is passed to `adapter.model` with `*args` and `**kwargs`.

The QAT model returned by [`quantize()`](#quantize) is a regular `nn.Module`: calling it directly
does not apply this normalization.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `x` | `torch.Tensor` | required | First model input. |
| `*args`, `**kwargs` | any | none | Additional inputs forwarded to the model. |

**Returns:** `torch.Tensor` — output of `adapter.model`.

### quantize

```python
ModelAdapter.quantize(fine_tuner=None, dryrun: bool = False, model_args: Optional[tuple] = None, generate_bitwidth_mapping: bool = True) -> nn.Module
```

Replaces each selected layer with its QAT counterpart and returns the QAT model. The steps are
described in [What quantize() does](../architecture.md#what-quantize-does):

1. When `qat_checkpoint` is set, loads the checkpoint on `adapter.device`, merges its `qat_config`
   into the configuration (checkpoint values win over the adapter values), and loads the stored
   mappings. Stored mappings disable mapping generation.
2. When `model_args` is `None`, builds a dummy input from the first layer of the model and `img_size`
   (see [Dummy input inference](../architecture.md#dummy-input-inference)).
3. When `generate_bitwidth_mapping` is `True`, calls
   [`generate_onnx_bitwidth_mapping()`](#generate_onnx_bitwidth_mapping) with `model_args[0]`.
4. Replaces the layers selected by `pattern`, `skip_modules`, and `layer_quant_config`, in place.
5. Overlays the bit-width file on the in-memory bit-width map.
6. When `qat_checkpoint` is set, loads the checkpoint weights with `strict=True` and keeps the
   learned scales (see [Resume training or export from a checkpoint](../checkpoints-and-mappings.md#resume-training-or-export-from-a-checkpoint)).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `fine_tuner` | any | `None` | Reserved; not used. |
| `dryrun` | `bool` | `False` | Internal dry-run mode of the transformation primitives. Keep `False`. |
| `model_args` | `Optional[tuple]` | `None` | Example inputs as a tuple, for example `(torch.randn(1, 1, 140),)`. Inferred from the first layer when `None`. |
| `generate_bitwidth_mapping` | `bool` | `True` | Generate (or reload) the ONNX mapping files before quantization. Set `False` to keep mapping files you edited yourself. |

**Returns:** `nn.Module` — the QAT model. The same object is stored as `adapter.model`.

**Raises:** `FileNotFoundError` — when `qat_checkpoint` does not exist; `RuntimeError` — when the
checkpoint weights do not match the QAT model (`load_state_dict` with `strict=True`).

> **Note:** Call `quantize()` once per adapter. A second call reuses the quantizer built by the first
> call, with the configuration and `model_args` of that call.

**Example**

```python
qat_model = adapter.quantize(model_args=(torch.randn(1, 3, 224, 224),))
# fine-tune qat_model in your training loop
```

### export

```python
ModelAdapter.export(model: Optional[nn.Module] = None, onnx_model: Optional[List[str]] = None, layer_map_path: Optional[str] = None, out_dir: str = 'export_outputs/', mean: Optional[List[float]] = None, std: Optional[List[float]] = None, output_path: Optional[str] = None, keep_intermediates: bool = False) -> str
```

Exports a QAT model to an ONNX QDQ graph that keeps the learned scales. The pipeline is described in
[What export() does](../architecture.md#what-export-does):

1. When QMN is configured, checks the QMN export constraints and, if the model contains QAT layers,
   calls [`apply_qmn(model, mean=mean, std=std)`](#apply_qmn).
2. Logs a warning when `reduce_range` is `true`.
3. Creates a new folder `out_dir/experiment_N/` and builds a dummy input from `export_img_size`.
4. Sets the model to evaluation mode (`model.eval()`), exports the float graphs (with `opset_version`,
   default 17) unless `onnx_model` is given, and exports the fake-quant graph.
5. Preprocesses the graphs by running `python -m onnxruntime.quantization.preprocess` in a
   subprocess.
6. Quantizes the static graph, and the dynamic graph when it exists, with
   [`export_quantized_onnx`](neutrino-export.md#export_quantized_onnx). The learned scales are
   overrides, calibration sets the other scales. `skip_modules` is appended to `nodes_to_exclude`; the
   calibration options of the configuration are forwarded.
7. With QMN, writes `<static model name>_qmn_report.json` next to the static model.
8. Deletes the intermediate ONNX files. Graphs passed with `onnx_model` are never deleted.

The bit-width map used for the export is, in order of priority: `layer_map_path`; the in-memory
[`onnx_bitwidth_mapping`](#onnx_bitwidth_mapping), written to `experiment_N/layer_bitwidths.json`;
the `bitwidth_json_path` file. Without any of them, a warning is logged.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `Optional[nn.Module]` | `None` | QAT model to export. `None` uses `adapter.model` (not a copy). |
| `onnx_model` | `Optional[List[str]]` | `None` | Pre-exported float graphs `[static_path, dynamic_path]` to reuse. Used only when the list has at least two paths. See [Reuse pre-exported ONNX graphs](../onnx-export.md#reuse-pre-exported-onnx-graphs). |
| `layer_map_path` | `Optional[str]` | `None` | Bit-width map JSON file. See the priority order above. |
| `out_dir` | `str` | `'export_outputs/'` | Parent of the `experiment_N/` folder. |
| `mean` | `Optional[List[float]]` | `None` | Normalization mean for image calibration and QMN activation rounding. |
| `std` | `Optional[List[float]]` | `None` | Normalization standard deviation, used with `mean`. |
| `output_path` | `Optional[str]` | `None` | Exact path of the static model. The dynamic model is written next to it with a `dynamic_` prefix. Without it, the models are written to `experiment_N/` (see [Output files](../onnx-export.md#output-files)). |
| `keep_intermediates` | `bool` | `False` | Keep the float ONNX graph that was quantized and the fake-quant graph the learned scales were read from. Their paths are in [`export_artifacts`](#export_artifacts). |

**Returns:** `str` — path of the static ONNX QDQ model.

**Raises:** `ValueError` — when QMN is combined with `smooth_quant: true`, QMN weights with
`WeightSymmetric: false` or `reduce_range: true`, or QMN activations without calibration data in
`calib_path`; `KeyError` — when `data_source` (an export key without default) is missing;
`FileNotFoundError` — when the float or fake-quant ONNX graph is not created;
`subprocess.CalledProcessError` — when ONNX Runtime preprocessing fails; `RuntimeError` — when the
QMN check of the final model fails (see [Export checks and the QMN report](../qmn-quantization.md#export-checks-and-the-qmn-report)).

> **Note:** `export()` leaves the exported model in evaluation mode and, with QMN, with rounded and
> frozen scales. Call `qat_model.train()` before you continue training.

**Example**

```python
onnx_path = adapter.export(
    model=qat_model,
    output_path="exports/model_w8a8.onnx",
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
```

For 4-bit models, load the result with
[`ort_session_kwargs()`](neutrino-export.md#ort_session_kwargs).

### ptq_export

```python
ModelAdapter.ptq_export(model: Optional[nn.Module] = None, onnx_model: Optional[List[str]] = None, out_dir: str = "ptq_outputs/", layer_map_path: Optional[str] = None, output_path: Optional[str] = None, keep_intermediates: bool = False) -> str
```

Quantizes a float model with calibration only (post-training quantization) and exports it to ONNX
QDQ. No fake-quant graph and no preprocessing are used: every scale comes from calibration.

1. Rejects any QMN setting.
2. Checks that `export_img_size`, `w_quant_bits`, `a_quant_bits`, `per_channel`, `calib_path`,
   `data_source`, `ActivationSymmetric`, and `WeightSymmetric` are set, and that `calib_path` exists.
   All have library defaults except `data_source`.
3. Creates a new folder `out_dir/experiment_N/` and, unless `onnx_model` is given, sets the model to
   evaluation mode and exports the float graphs.
4. Quantizes the static graph, and the dynamic graph when it exists, with
   [`export_quantized_onnx`](neutrino-export.md#export_quantized_onnx) (`model_with_qdq=None`).
5. Deletes the float graphs it created.

The bit-width map is chosen as in [`export()`](#export). Call
[`generate_onnx_bitwidth_mapping()`](#generate_onnx_bitwidth_mapping) first to use per-layer bit
widths. `ptq_export()` has no `mean` / `std` parameters; they are not passed to the calibration.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `Optional[nn.Module]` | `None` | Float model to export. `None` uses a deep copy of `adapter.model`. |
| `onnx_model` | `Optional[List[str]]` | `None` | Pre-exported float graphs `[static_path, dynamic_path]` to reuse. Used only when the list has at least two paths. |
| `out_dir` | `str` | `"ptq_outputs/"` | Parent of the `experiment_N/` folder. |
| `layer_map_path` | `Optional[str]` | `None` | Bit-width map JSON file. |
| `output_path` | `Optional[str]` | `None` | Exact path of the static model. The dynamic model is written next to it with a `dynamic_` prefix. |
| `keep_intermediates` | `bool` | `False` | Keep the float ONNX graph that was quantized. Its path is in [`export_artifacts`](#export_artifacts)`['fp32']`. |

> **Note:** `out_dir` and `layer_map_path` are in a different order than in `export()`. Pass them as
> keyword arguments.

**Returns:** `str` — path of the static ONNX QDQ model.

**Raises:** `NotImplementedError` — when `quantization_type` sets `qmn` globally or for a layer;
`ValueError` — when a required export key is missing (`Missing required config keys: [...]`);
`FileNotFoundError` — when `calib_path` does not exist or the float ONNX graph is not created.

**Example**

```python
adapter = ModelAdapter(float_model, config_dict="ptq.yaml")
adapter.generate_onnx_bitwidth_mapping()          # optional: per-layer bit widths
ptq_path = adapter.ptq_export(output_path="exports/model_ptq_w8a8.onnx")
```

### export_artifacts

```python
ModelAdapter.export_artifacts -> Dict[str, str]
```

Read-only property: the ONNX files of the last `export()` or `ptq_export()` call. `final` is the static
QDQ model. With `keep_intermediates=True` it also holds `fp32` (the float graph that was quantized;
the graph after ONNX Runtime preprocessing, so its tensor names match the QDQ model) and, for
`export()`, `fakequant` (the fake-quant graph the learned scales were read from). Empty before the
first export.

### analyze

```python
ModelAdapter.analyze(fp32=None, ptq=None, qat=None, qat_fakequant: Optional[str] = None, calib_data=None, out_dir: str = "debug_outputs/", layer_map_path: Optional[str] = None, comparisons: Optional[List[str]] = None, thresholds=None, num_samples: int = 64, seed: int = 0, keep_artifacts: bool = False, mean: Optional[List[float]] = None, std: Optional[List[float]] = None, max_taps_per_run: int = 64, include_op_types: Optional[List[str]] = None, exclude_op_types: Optional[List[str]] = None, verbose: bool = False) -> AnalysisReport
```

Computes per-layer error and SQNR metrics of the PTQ, QAT fake-quant, and QAT final QDQ models
against the float model, compares float and quantized activation ranges, and flags outliers. The
result is written to `out_dir/analysis_N/per_layer_metrics.json`. The comparisons, the report, and
the outlier rules are described in [Debug and analyze quantized models](../debugging-tool.md).

PyTorch models are exported on copies with `ptq_export()` and `export()`, so the adapter and the
models are not changed. ONNX files are used as they are.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `fp32` | model, path, or `True` | `None` | Float reference: a float PyTorch model or an ONNX file. `True` is the adapter's model. Without it, the float graph of the PTQ export (else of the QAT export) is used. |
| `ptq` | model, path, or `True` | `None` | A float model to PTQ-export, or a PTQ QDQ ONNX file. With a QMN configuration a model is not exported and `ptq_vs_fp32` is skipped. |
| `qat` | model, path, or `True` | `None` | A QAT model to export (this gives its fake-quant and final QDQ models), or a QAT final QDQ ONNX file. |
| `qat_fakequant` | `Optional[str]` | `None` | QAT fake-quant ONNX file, when `qat` is a path. |
| `calib_data` | folder, array, or list of arrays | `None` | Samples to run. `None` uses the `calib_path` folder of the configuration, preprocessed like the export calibration. |
| `out_dir` | `str` | `"debug_outputs/"` | Parent of the `analysis_N/` folder. |
| `layer_map_path` | `Optional[str]` | `None` | Per-layer settings file (`layer_bitwidths.json`). Defaults to the bit-width map of the adapter. Each layer's settings are copied into the report. |
| `comparisons` | `Optional[List[str]]` | `None` | Subset of `ptq_vs_fp32`, `qat_vs_fp32`, `qat_vs_fakequant`, `fakequant_vs_fp32`. `None` runs all that can run. |
| `thresholds` | `DebugThresholds` or `dict` | `None` | Overrides of the outlier thresholds. |
| `num_samples` / `seed` | `int` | `64` / `0` | Number of samples used and the seed that picks them. From a folder, only the picked files are read. |
| `keep_artifacts` | `bool` | `False` | Keep the ONNX files exported for the analysis and the exact per-model/per-chunk runtime graphs in `analysis_N/artifacts/runtime_models/`. |
| `mean` / `std` | `Optional[List[float]]` | `None` | Image normalization, as for `export()`. |
| `max_taps_per_run` | `int` | `64` | Layers read per ONNX Runtime pass; lower it to save memory. |
| `include_op_types` / `exclude_op_types` | `Optional[List[str]]` | `None` | Restrict the layers by ONNX op type. |
| `verbose` | `bool` | `False` | Show the console output of the exports. |

**Returns:** `AnalysisReport` with `path`, `data`, `summary()`, `layers()`, `layer()`,
`worst_layers()`, `flags`, `save()`, and `compare()`. See [neutrino.debug](neutrino-debug.md).

**Raises:** `ValueError` — when no comparison can run, a float model is passed as `qat` (or a QAT model
as `ptq` or `fp32`), a comparison name or threshold is unknown, or the samples do not fit the models;
`TypeError` — for an argument of the wrong type; `FileNotFoundError` — for a missing ONNX file.

**Example**

```python
report = adapter.analyze(fp32=float_model, ptq=float_model, qat=qat_model)
print(report.worst_layers("qat_vs_fp32", n=3))
```

### apply_qmn

```python
ModelAdapter.apply_qmn(model: Optional[nn.Module] = None, model_args: Optional[tuple] = None, mean: Optional[List[float]] = None, std: Optional[List[float]] = None) -> List[dict]
```

Rounds the scales of every QMN layer to powers of two, in place, and freezes them. Each layer's
`quantization_type.qmn_rounding` (default `mse`) chooses the power of two. [`export()`](#export) calls
this method automatically; call it yourself to evaluate or fine-tune the rounded PyTorch model before
export. See [QMN workflow](../qmn-quantization.md#qmn-workflow).

1. When QMN activations are configured, loads the calibration data from `calib_path` first,
   preprocessed like the ONNX calibration (`data_source`, `mean` / `std`, `export_img_size`), so a
   missing folder fails before the model changes.
2. Rounds the weight scales of layers with `weights: qmn` (one forward pass on `model_args`).
3. Rounds the activation scales of layers with `activations: qmn` (one pass over the calibration
   data), with the weights already rounded.

Each step runs once per model object; later calls return the same list without changing the model.
When no QMN is configured, the method returns an empty list.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `Optional[nn.Module]` | `None` | Quantized model. `None` uses `adapter.model`. |
| `model_args` | `Optional[tuple]` | `None` | Inputs of the weight forward pass. Inferred from the first layer and `img_size` when `None`. |
| `mean` | `Optional[List[float]]` | `None` | Image normalization mean; pass the same value as to `export()`. |
| `std` | `Optional[List[float]]` | `None` | Image normalization standard deviation; pass the same value as to `export()`. |

**Returns:** `List[dict]` — one record per rounded quantizer, with `kind` (`weight` or
`activation`), the old and new scale, and the Qm.n format. Later calls return the same list object.

**Raises:** `RuntimeError` — when the model contains no QAT layer (`apply_qmn needs a quantized model;
call quantize() first`); `ValueError` — when QMN activations are configured and `calib_path` is not a
folder or holds no readable calibration sample.

**Example**

```python
records = adapter.apply_qmn(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
print(len(records), records[0]["kind"])
```

### generate_config

```python
ModelAdapter.generate_config(path: Optional[str] = 'qat.yaml') -> dict
```

Builds the resolved configuration with every quantizable layer of `adapter.model` listed under
`layer_quant_config`, writes it as a commented YAML file, and returns it. See
[Generate a starting configuration](../configuration.md#generate-a-starting-configuration).

- Lists every `Conv1d`, `Conv2d`, `Linear`, `LSTM`, `GRU`, `RNN`, and `MultiheadAttention` module,
  except the internal projections of `MultiheadAttention`.
- Each entry gets `wbits`, `abits`, `weight_polarity`, `weight_channel_quant`, `act_polarity`,
  `act_symmetric`, and `quantization_type` from the global configuration, plus `rnn_unroll` for LSTM,
  GRU, and RNN layers. Existing per-layer overrides are kept.
- Adds `skip_modules: []`, `nodes_to_exclude: []`, `input_layer_*` / `output_layer_*: null`, and
  `share_activation_scales: false` / `qmn_aware_training: false` when they are not set.
- Groups the keys by section with explanatory comments; unknown keys go to a final
  "Additional configuration options" section.
- Does not change the configuration of the adapter.

> **Note:** Every layer listed in `layer_quant_config` is quantized, even when `pattern` would exclude
> it. Remove an entry, or add the module to `skip_modules`, to keep that layer in floating point.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `path` | `Optional[str]` | `'qat.yaml'` | Output YAML file. `None` (or an empty string) skips writing. |

**Returns:** `dict` — the resolved configuration with the generated `layer_quant_config`.

**Raises:** `ValueError`, `TypeError` — when `quantization_type` or `layer_quant_config` is invalid.

**Example**

```python
adapter = ModelAdapter(resnet18(), config_dict={"pattern": "conv|linear|output"})
cfg = adapter.generate_config("resnet18_qat.yaml")
print(len(cfg["layer_quant_config"]))
```

### update_config

```python
ModelAdapter.update_config(**kwargs)
```

Validates and merges configuration keys into the adapter configuration.

- `quantization_type` is validated; fields that are not given are filled with the library defaults,
  not with the current values. Pass the complete dictionary.
- `layer_quant_config` is validated against the modules of `adapter.model`.
- The QMN constraints are checked on the merged configuration, and `calibrate_method` is validated.
- A warning is logged when `img_size` becomes smaller than `export_img_size`.
- The mapping file paths are refreshed when `onnx_mapping_dir`, `mapping_json_path`, or
  `bitwidth_json_path` is given. Because the constructor stores both resolved paths in the
  configuration, changing only `onnx_mapping_dir` after construction keeps the previous paths: pass
  both `mapping_json_path` and `bitwidth_json_path`, or use
  [`set_bitwidth_mapping_paths()`](#set_bitwidth_mapping_paths).

Changes made after [`quantize()`](#quantize) do not modify the QAT layers already created; they apply
to later mapping generation and export.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `**kwargs` | any | none | Configuration keys and values. See the [Configuration reference](../configuration.md). |

**Returns:** `None`.

**Raises:** `ValueError`, `TypeError` — when a value is invalid (see
[Validation rules](../configuration.md#validation-rules)).

**Example**

```python
adapter.update_config(export_img_size=224, calib_path="<path/to/calib_images>", data_source="imagenet")
```

### pass_config

```python
ModelAdapter.pass_config() -> dict
```

Returns a copy of the configuration without the export-only keys: `export_img_size`, `w_quant_bits`,
`a_quant_bits`, `calib_path`, `per_channel`, `ActivationSymmetric`, `WeightSymmetric`, `data_source`,
`opset_version`, `nodes_to_exclude`, `op_types_to_quantize`, `calibrate_method`,
`calib_moving_average`, `calib_moving_average_constant`, `smooth_quant`, `smooth_quant_alpha`,
`smooth_quant_folding`, `reduce_range`, and `fakequant_calibration`.

Store this dictionary as `qat_config` in QAT checkpoints; [`quantize()`](#quantize) merges it back
when `qat_checkpoint` is set.

**Returns:** `dict` — configuration without the export-only keys.

**Example**

```python
checkpoint = {"state_dict": qat_model.state_dict(), "qat_config": adapter.pass_config(),
              **adapter.get_mappings_for_checkpoint()}
torch.save(checkpoint, "checkpoints/qat_best.pth")
```

### generate_onnx_bitwidth_mapping

```python
ModelAdapter.generate_onnx_bitwidth_mapping(model: Optional[nn.Module] = None, dummy_input: Optional[torch.Tensor] = None, default_bits: int = 8, force_regenerate: bool = False, save_to_files: bool = True, **kwargs) -> Tuple[dict, list]
```

Generates, or reloads, the PyTorch-to-ONNX mapping and the bit-width map. Called by
[`quantize()`](#quantize). See [How the mapping is generated](../checkpoints-and-mappings.md#how-the-mapping-is-generated).

1. When `force_regenerate` is `False` and the mapping file exists and is not empty, reuses the cached
   PyTorch-to-ONNX names.
2. Otherwise exports a temporary ONNX model on CPU and matches Conv modules to `Conv` nodes and Linear
   modules to `Gemm` / `MatMul` nodes by execution order. When this export fails, falls back to names
   built from the module paths (logged as possibly inaccurate).
3. Rebuilds the per-layer settings from the current configuration: the `layer_quant_config` entry
   wins, then `input_layer_*` / `output_layer_*` bits for input and output layers, then the global
   values. LSTM, GRU, RNN, and MultiheadAttention layers get a `scope:<module path>` entry.
4. When `save_to_files` is `True`, writes both files.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `Optional[nn.Module]` | `None` | Model to map. `None` uses a deep copy of `adapter.model`. |
| `dummy_input` | `Optional[torch.Tensor]` | `None` | Example input. Inferred from the first layer and `export_img_size` (else `img_size`) when `None`. |
| `default_bits` | `int` | `8` | Fallback `wbits`, used only when the configuration has no `wbits` key. `wbits` defaults to 8, so this value normally has no effect. |
| `force_regenerate` | `bool` | `False` | Ignore the cached mapping file and match the modules again. Use it after switching to a different model in the same `onnx_mapping_dir`. |
| `save_to_files` | `bool` | `True` | Write the mapping files. |
| `**kwargs` | any | none | Accepted and ignored. |

**Returns:** `Tuple[dict, list]` — `(mapping, unmapped)`. `mapping` maps PyTorch module paths to ONNX
node names (`None` for unmapped modules; `None` entries are not written to the file). `unmapped`
lists the modules without a matching ONNX node; it is empty when the mapping is loaded from the
cache or built from names.

**Example**

```python
mapping, unmapped = adapter.generate_onnx_bitwidth_mapping(force_regenerate=True)
print(f"{len(mapping)} mapped, {len(unmapped)} unmapped")
```

### get_bitwidth_mapping_paths

```python
ModelAdapter.get_bitwidth_mapping_paths() -> dict
```

**Returns:** `dict` — `{"mapping_json_path": <path>, "bitwidth_json_path": <path>}`, the paths of the
PyTorch-to-ONNX mapping file and of the bit-width map file.

### set_bitwidth_mapping_paths

```python
ModelAdapter.set_bitwidth_mapping_paths(mapping_json_path: Optional[str] = None, bitwidth_json_path: Optional[str] = None)
```

Sets the path of each mapping file that is given (non-empty), and stores it in the configuration.
The files are not read or written, and the parent directories are not created.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `mapping_json_path` | `Optional[str]` | `None` | New path of the PyTorch-to-ONNX mapping file. |
| `bitwidth_json_path` | `Optional[str]` | `None` | New path of the bit-width map file. |

**Returns:** `None`.

### load_mappings_from_files

```python
ModelAdapter.load_mappings_from_files() -> Tuple[Dict, Dict]
```

Loads both mapping files into memory. A missing file leaves the corresponding in-memory mapping
unchanged; an empty file or invalid JSON resets it to `{}` and logs the problem.

**Returns:** `Tuple[Dict, Dict]` — `(onnx_pytorch_mapping, onnx_bitwidth_mapping)`.

### save_mappings_to_files

```python
ModelAdapter.save_mappings_to_files()
```

Writes the in-memory mappings to the two files. The PyTorch-to-ONNX mapping is written without its
`None` entries. An empty mapping is not written.

**Returns:** `None`.

**Raises:** `FileNotFoundError` — when the parent directory of a file does not exist (for example
after [`set_bitwidth_mapping_paths()`](#set_bitwidth_mapping_paths) with a new directory).

### get_mappings_for_checkpoint

```python
ModelAdapter.get_mappings_for_checkpoint() -> dict
```

**Returns:** `dict` — `{"onnx_pytorch_mapping": ..., "onnx_bitwidth_mapping": ...}`, the in-memory
mappings (not copies). Merge it into the checkpoint dictionary, as in the [`pass_config()`](#pass_config)
example.

### load_mappings_from_checkpoint

```python
ModelAdapter.load_mappings_from_checkpoint(ckpt: dict)
```

Loads `onnx_pytorch_mapping` and `onnx_bitwidth_mapping` from a checkpoint dictionary, for each key
that is present. The files are not written. [`quantize()`](#quantize) does this automatically when
`qat_checkpoint` is set.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `ckpt` | `dict` | required | Checkpoint dictionary, for example the result of `torch.load()`. |

**Returns:** `None`.

### has_mappings

```python
ModelAdapter.has_mappings() -> bool
```

**Returns:** `bool` — `True` when the in-memory PyTorch-to-ONNX mapping or bit-width map is not empty.

### onnx_pytorch_mapping

```python
ModelAdapter.onnx_pytorch_mapping: dict
```

Read/write property. In-memory mapping from PyTorch module path to ONNX node name, as in
`onnx_map_from_modules.json`. Assigning a dictionary replaces the mapping; the file is not written.

### onnx_bitwidth_mapping

```python
ModelAdapter.onnx_bitwidth_mapping: dict
```

Read/write property. In-memory bit-width map from ONNX node name (or `scope:<module path>`) to
per-layer settings, as in `onnx_bitwidths.json`. When not empty, [`export()`](#export) and
[`ptq_export()`](#ptq_export) use it unless `layer_map_path` is given. Assigning a dictionary
replaces the map; the file is not written. The format is described in
[The two mapping files](../checkpoints-and-mappings.md#the-two-mapping-files).

## `__version__`

```python
neutrino.__version__: str
```

Version string set in `neutrino/__init__.py` (currently `"1.0.0"`). It is maintained by hand and can
differ from the version of the installed distribution. Read the distribution version with
`importlib.metadata.version("neutrino")`.

```python
import importlib.metadata
import neutrino

print(neutrino.__version__, importlib.metadata.version("neutrino"))
```

## Re-exported names

`neutrino/__init__.py` imports the following names, so they can be imported from `neutrino`. They are
not in `neutrino.__all__`: `from neutrino import *` imports only `__version__` and `ModelAdapter`.

| Name | Defined in | Reference |
|------|------------|-----------|
| `BaseQuantizer` | `neutrino.primitives.quantization.base.quantizer` | [neutrino.primitives.quantization](neutrino-primitives-quantization.md) |
| `ModelQuantize` | `neutrino.primitives.quantization.quantize` | [neutrino.primitives.quantization](neutrino-primitives-quantization.md) |
| `QAT` | `neutrino.primitives.quantization.transform` | [neutrino.primitives.quantization](neutrino-primitives-quantization.md) |

Most programs use these classes indirectly through [`ModelAdapter`](#modeladapter).

## Related pages

- [Reference API overview](index.md)
- [Quick start](../quickstart.md)
- [Configuration reference](../configuration.md)
- [ONNX export and calibration](../onnx-export.md)
- [neutrino.export](neutrino-export.md)
