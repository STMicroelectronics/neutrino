---
myst:
  html_meta:
    description: "Complete reference of the Neutrino configuration keys (YAML, JSON, or Python dictionary): layer selection, QAT quantizers, per-layer overrides, ONNX mapping files, export, and calibration options, with defaults and validation rules."
---

# Neutrino configuration reference

Every Neutrino run is driven by one configuration: a Python dictionary, a YAML file, or a JSON file
passed to `ModelAdapter`. This page lists every key Neutrino reads, its default value, and the
validation rules. Defaults are those of Neutrino 2.0.0.

For the meaning of each key, an example, and its impact on accuracy, size, and export, see
[Neutrino configuration keys explained](configuration-guide.md).

## Ways to pass the configuration

```python
from neutrino import ModelAdapter

adapter = ModelAdapter(model, config_dict="qat.yaml")            # YAML (.yaml or .yml)
adapter = ModelAdapter(model, config_dict="qat.json")            # JSON
adapter = ModelAdapter(model, config_dict={"wbits": 8, "abits": 8})  # dictionary
adapter = ModelAdapter(model, config_dict="qat.yaml", wbits=4)   # file + keyword overrides
adapter.update_config(export_img_size=320)                       # change keys later
```

Values are merged in this order; a later source wins:

```mermaid
flowchart TD
    D["Library defaults"] --> F["config_dict<br/>(file or dictionary)"] --> K["Keyword overrides<br/>ModelAdapter(..., key=value)"] --> U["update_config(...)"] --> R[Resolved configuration]
```

- `update_config()` validates `quantization_type`, `layer_quant_config`, and QMN constraints, and
  refreshes the mapping file paths when `onnx_mapping_dir`, `mapping_json_path`, or
  `bitwidth_json_path` changes.
- `pass_config()` returns the resolved configuration **without** the export-only keys (the keys in
  [Export keys](#export-keys) and [Calibration tuning keys](#calibration-tuning-keys)). Store this
  dictionary in QAT checkpoints.
- When `qat_checkpoint` is set, `quantize()` also merges the `qat_config` stored in the checkpoint.

## Generate a starting configuration

`generate_config()` writes a commented YAML file that lists every quantizable layer of the model
under `layer_quant_config`, with the settings inherited from the global configuration:

```python
from torchvision.models import resnet18
from neutrino import ModelAdapter

adapter = ModelAdapter(resnet18(), config_dict={"pattern": "conv|linear|output"})
adapter.generate_config("resnet18_qat.yaml")
```

Edit the generated entries to set per-layer bit widths, then load the file with
`ModelAdapter(model, config_dict="resnet18_qat.yaml")`.

> **Note:** Every layer listed in `layer_quant_config` is quantized, even when `pattern` would exclude
> it. Remove an entry, or add the module to `skip_modules`, to keep that layer in floating point.

## Layer selection keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `pattern` | string | `""` | Keywords separated by the pipe character (substring match, not a regular expression): `conv`, `groups`, `linear` / `fc`, `lstm` / `gru` / `rnn`, `attention` / `transformer` / `mha`, `input`, `output`. See [Layer selection and mixed precision](layer-selection.md). |
| `bn_fuse` | bool | `false` | Fold each BatchNorm into the preceding convolution during QAT (`QATConv2DBN`, `QATConv1DBN`). Requires `conv` or `groups` in `pattern`. |
| `skip_modules` | list of strings | `[]` | Exact PyTorch module paths (from `model.named_modules()`) never quantized during QAT. Wins over `pattern` and `layer_quant_config`. The same names are appended to `nodes_to_exclude` at export. |
| `include_rnn` | bool | from `pattern` | Overrides whether LSTM, GRU, and RNN layers are selected. |
| `include_attention` | bool | from `pattern` | Overrides whether MultiheadAttention layers are selected. |

## QAT quantizer keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `img_size` | int | `320` | Input size used to build the dummy input during quantization: image side length, or sequence length for time-series models. Must be greater than or equal to `export_img_size` for images (warning otherwise). |
| `method` | string | `qat` | Quantization method. Only `qat` is supported. |
| `qat_checkpoint` | path or `null` | `null` | QAT checkpoint (`.pth`). `quantize()` reloads its configuration, mappings, and weights. |
| `wbits` | int > 0 | `8` | Weight bit width. |
| `abits` | int > 0 | `8` | Activation bit width. |
| `weight_polarity` | `bipolar` / `unipolar` | `bipolar` | Signed or unsigned weight range. |
| `weight_channel_quant` | bool | `false` | `true`: one weight scale per output channel; `false`: one scale per tensor. |
| `act_polarity` | `bipolar` / `unipolar` | `bipolar` | Signed or unsigned activation range. |
| `act_symmetric` | bool | `true` | `false` selects the asymmetric activation quantizer (learned zero point). |
| `rnn_unroll` | bool | `false` | LSTM, GRU, and RNN only. `false`: wrapped mode (cuDNN); `true`: cell-by-cell unrolling, fully integer (weights and every cell activation, including hidden and cell states, get learned scales). See [Supported layers](supported-layers.md). |
| `quantization_type` | mapping | see below | Scale format of weights and activations. |
| `share_activation_scales` | bool | `false` | `true`: layers that read the same tensor share one input quantizer (one learned scale). See [QMN quantization](qmn-quantization.md#share-one-scale-between-layers-that-read-the-same-tensor). |
| `qmn_aware_training` | bool | `false` | `true`: QAT uses power-of-two scales for QMN quantizers in the forward pass. See [QMN quantization](qmn-quantization.md#train-with-power-of-two-scales-qmn-aware-training). |
| `qmn_reconstruction` | mapping or not set | not set | AdaRound or AdaQuant weight reconstruction after QMN rounding (`method`, `iters`, `batch_size`, ...). See [QMN quantization](qmn-quantization.md#recover-accuracy-with-adaround-or-adaquant). |
| `layer_quant_config` | mapping | `{}` | Per-layer overrides keyed by PyTorch module path. See [Per-layer overrides](#per-layer-overrides). |

### quantization_type

```yaml
quantization_type:
  weights: scale_offset      # scale_offset (default) or qmn
  activations: scale_offset  # scale_offset (default) or qmn
  qmn_rounding: mse          # mse (default), nearest, ceil, or floor
```

- `scale_offset`: any float scale (and zero point for asymmetric activations).
- `qmn`: power-of-two scale with zero point 0. See [QMN quantization](qmn-quantization.md).
- Fields omitted in a per-layer `quantization_type` inherit the global value.

### Per-layer overrides

`layer_quant_config` maps a PyTorch module path to a partial set of settings:

```yaml
layer_quant_config:
  layer1.0.conv1:
    wbits: 4
  layer1.0.conv2:
    wbits: 2
    abits: 4
  fc:
    weight_channel_quant: true
    quantization_type:
      weights: qmn
```

| Allowed per-layer key | Values |
|-----------------------|--------|
| `wbits`, `abits` | Positive integers |
| `weight_polarity`, `act_polarity` | `bipolar`, `unipolar` |
| `weight_channel_quant`, `act_symmetric` | `true`, `false` |
| `rnn_unroll` | `true`, `false` (LSTM, GRU, RNN entries) |
| `quantization_type` | Mapping with `weights`, `activations`, `qmn_rounding` |
| `method` | Must equal the global `method` |

## Input and output layer keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `input_layer_wbits` | int > 0 or `null` | `null` | Weight bits for layers at the model inputs. |
| `input_layer_abits` | int > 0 or `null` | `null` | Activation bits for layers at the model inputs. |
| `output_layer_wbits` | int > 0 or `null` | `null` | Weight bits for layers producing the model outputs (for example every final conv of a YOLO Detect head). |
| `output_layer_abits` | int > 0 or `null` | `null` | Activation bits for layers producing the model outputs. |

Input and output layers are detected by tracing the model in train mode. These keys fill only the
`wbits` / `abits` missing from the `layer_quant_config` entry of that layer; `null` falls back to the
global `wbits` / `abits`.

## ONNX mapping file keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `onnx_mapping_dir` | path | `onnx_mappings` | Directory of the two mapping files. |
| `mapping_json_path` | path | `<onnx_mapping_dir>/onnx_map_from_modules.json` | PyTorch module path to ONNX node name. |
| `bitwidth_json_path` | path | `<onnx_mapping_dir>/onnx_bitwidths.json` | ONNX node name to per-layer settings. |

`mapping_json_path` and `bitwidth_json_path` replace `onnx_mapping_dir` only when **both** are set.
See [Checkpoints and ONNX mappings](checkpoints-and-mappings.md).

## Export keys

Used by `export()` (QAT) and `ptq_export()` (PTQ).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `export_img_size` | int | `320` | Input size of the exported ONNX graph: image side length, or sequence length for time-series models. |
| `w_quant_bits` | `2`, `4`, `8`, or `16` | `8` | Default weight bits at export; per-layer settings from the bit-width map take precedence. Also used in output file names (`model_qat_8W_8A.onnx`). |
| `a_quant_bits` | `2`, `4`, `8`, or `16` | `8` | Default activation bits at export. |
| `calib_path` | path | `calib_data/` | Calibration folder: images (`.jpg`, `.jpeg`, `.png`, `.bmp`) or `.npy` files. |
| `data_source` | string | **required** | Image preprocessing for calibration: `coco` scales pixels to `[0, 1]`; any other value (for example `imagenet`) also applies mean/std normalization. Ignored for `.npy` data. |
| `per_channel` | bool | `true` | Per-channel weight quantization in the ONNX model. |
| `ActivationSymmetric` | bool | `false` | Symmetric activation quantization in the ONNX model. |
| `WeightSymmetric` | bool | `true` | Symmetric weight quantization in the ONNX model. Must be `true` for QMN weights. |
| `opset_version` | int | `17` | ONNX opset of the QAT export. |
| `nodes_to_exclude` | list of strings | `[]` | ONNX node names left unquantized (for example `/model.22/dfl/conv/Conv`). |
| `op_types_to_quantize` | list or `null` | `null` | ONNX operator types to quantize; `null` quantizes every operator type found in the graph. |

> **Warning:** `data_source` has no default. `export()` and `ptq_export()` fail when it is missing. Set
> `data_source: imagenet` for ImageNet-normalized classifiers and `data_source: coco` for YOLO models.

2-bit ONNX export uses `INT8`/`UINT8` storage with four codes per 2-bit tensor.
It does not reduce file size compared with 8-bit storage. 16-bit export uses
`INT16`/`UINT16` with `com.microsoft` Q/DQ, not FP16. On ONNX Runtime 1.20.1
CPU, supported Conv and Linear paths dequantize to float for computation; the
export rejects overflowing INT32 biases and unsupported 16-bit integer kernels.
Neither path bumps the source artifact's ONNX opset or IR.
ONNX Runtime 1.20 requires IR version 10 or lower and a supported opset; see
[ONNX model compatibility](installation.md#software-requirements).

The model's `neutrino.quant_layout` metadata records the logical widths.
Conflicting widths on a shared tensor are rejected. SmoothQuant and
`reduce_range` are not supported with either 2-bit or 16-bit export.
See [2-bit and 16-bit with QMN](qmn-quantization.md#2-bit-and-16-bit-with-qmn)
for QAT scale restrictions, and [2-bit and 16-bit export errors](onnx-export.md#2-bit-and-16-bit-export-errors)
for the errors these checks raise.

> **Warning:** fine-tune 16-bit QAT models in FP32. Disable automatic mixed precision (AMP) in your
> training loop. Some trainers enable it by default, for example Ultralytics YOLO (`amp=True`). See
> [16-bit QAT and automatic mixed precision (AMP)](troubleshooting.md#16-bit-qat-and-automatic-mixed-precision-amp).

## Calibration tuning keys

These keys are forwarded to ONNX Runtime `quantize_static`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `calibrate_method` | string | `MinMax` | `MinMax`, `Entropy`, `Percentile`, or `Distribution` (experimental), case-insensitive. |
| `calib_moving_average` | bool | `false` | Moving average of min/max across batches (`MinMax` only). |
| `calib_moving_average_constant` | float in `[0, 1]` | `0.01` | Smoothing constant of the moving average. |
| `smooth_quant` | bool | `false` | Enable SmoothQuant (moves outliers from activations to weights). Incompatible with QMN. |
| `smooth_quant_alpha` | float in `[0, 1]` | `0.5` | SmoothQuant migration strength. |
| `smooth_quant_folding` | bool | `true` | Fold SmoothQuant scales into preceding operators. |
| `reduce_range` | bool | `false` | 7-bit weights for CPUs without VNNI. PTQ only: keep `false` for QAT (a warning is logged) and for QMN weights (error). |
| `fakequant_calibration` | bool | `false` | QAT export: calibrate non-learned tensors on a graph where learned layers are already fake-quantized. Forced on for QMN activations. |

## Other keys

| Key | Behavior |
|-----|----------|
| `mean`, `std` | Optional. When both are set, `ModelAdapter.forward()` normalizes 4D image inputs before calling the model. |
| `default_bits` | Not read by Neutrino. Some example scripts read it. |
| `act_channel_quant` | Ignored. Activation quantization is always per-tensor. |

## Complete annotated example

```yaml
# ---------------- Layer selection ----------------
pattern: "conv|linear|input|output"
bn_fuse: true
skip_modules: []                 # e.g. ["model.22.dfl"]

# ---------------- QAT quantizers -----------------
img_size: 224
method: qat
qat_checkpoint: null
wbits: 8
abits: 8
weight_polarity: bipolar
weight_channel_quant: false
act_polarity: bipolar
act_symmetric: true
rnn_unroll: false
quantization_type:
  weights: scale_offset
  activations: scale_offset
  qmn_rounding: mse
layer_quant_config:
  layer1.0.conv1:
    wbits: 4

# ---------------- Input / output layers ----------
input_layer_wbits: null
input_layer_abits: null
output_layer_wbits: null
output_layer_abits: null

# ---------------- ONNX mapping files -------------
onnx_mapping_dir: onnx_mappings

# ---------------- Export -------------------------
export_img_size: 224
w_quant_bits: 8
a_quant_bits: 8
calib_path: calib_images/
data_source: imagenet
per_channel: false
ActivationSymmetric: true
WeightSymmetric: true
opset_version: 17
nodes_to_exclude: []
op_types_to_quantize: null

# ---------------- Calibration tuning -------------
calibrate_method: MinMax
calib_moving_average: false
calib_moving_average_constant: 0.01
smooth_quant: false
smooth_quant_alpha: 0.5
smooth_quant_folding: true
reduce_range: false
fakequant_calibration: false
```

## Validation rules

Neutrino validates the configuration before quantization or export starts.

| Condition | Result |
|-----------|--------|
| `layer_quant_config` key is not a module of the model | `ValueError: Unknown layer_quant_config module: '<name>'` |
| `layer_quant_config` module is not a Conv1d, Conv2d, Linear, LSTM, GRU, RNN, or MultiheadAttention | `ValueError: Layer '<name>' is not quantizable by Neutrino` |
| Unsupported per-layer key | `ValueError: Unsupported layer_quant_config keys for '<name>': [...]` |
| Invalid per-layer value (for example `wbits: 0`) | `ValueError: Invalid layer_quant_config value for '<name>.<key>': ...` |
| `quantization_type` is not a mapping | `TypeError: quantization_type must be a dictionary` |
| Unknown `quantization_type` field or value | `ValueError` naming the field and the allowed values |
| `activations: qmn` with `act_symmetric: false` | `ValueError: ... quantization_type.activations = qmn requires act_symmetric = true (QMN has no zero point)` |
| `input_layer_*` / `output_layer_*` not a positive integer | `ValueError: '<key>' must be a positive integer, got ...` |
| Unknown `calibrate_method` | `ValueError: Invalid calibrate_method ...; expected one of: MinMax, Entropy, Percentile, Distribution` |
| `bn_fuse: true` without `conv` or `groups` in `pattern` | `ValueError: bn_fuse=True requires pattern to include 'conv' or 'groups'` |
| `img_size` smaller than `export_img_size` | Warning |
| `reduce_range: true` during QAT export | Warning |
| Missing PTQ export key | `ValueError: Missing required config keys: [...]` |

QMN-specific checks are listed in [QMN quantization](qmn-quantization.md).

## Related pages

- [Layer selection and mixed precision](layer-selection.md)
- [ONNX export and calibration](onnx-export.md)
- [Reference API](reference-api/index.md)
