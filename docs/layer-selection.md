---
myst:
  html_meta:
    description: "How Neutrino selects the layers to quantize (pattern, skip_modules, layer_quant_config) and how to configure mixed precision with per-layer and input/output bit widths."
---

# Layer selection and mixed precision

This page explains which layers Neutrino quantizes and how each quantized layer gets its bit widths
and quantizer settings. Use it to keep sensitive layers in floating point or to mix 4-bit and 8-bit
layers.

## How Neutrino selects a layer

```mermaid
flowchart TD
    L[PyTorch module] --> T{"Conv1d, Conv2d, Linear, LSTM,<br/>GRU, RNN, or MultiheadAttention?"}
    T -->|no| N[Not quantized]
    T -->|yes| S{"Listed in skip_modules?"}
    S -->|yes| N
    S -->|no| C{"Listed in layer_quant_config?"}
    C -->|yes| Y[Quantized]
    C -->|no| P{"Layer type selected by pattern?"}
    P -->|no| N
    P -->|yes| E{"First conv without 'input'<br/>or last Linear without 'output'?"}
    E -->|yes| N
    E -->|no| Y
```

The decision order is:

1. Only Conv1d, Conv2d, Linear, LSTM, GRU, RNN, and MultiheadAttention modules can be quantized.
2. `skip_modules` always wins: a skipped module stays in floating point.
3. A module listed in `layer_quant_config` is always quantized, even if `pattern` does not select it.
4. Otherwise `pattern` decides, then the first and last layers are trimmed unless `input` or
   `output` is in `pattern`.

## Pattern keywords

`pattern` is a string of keywords separated by `|`. Neutrino checks each keyword with a substring
test; `pattern` is not a regular expression.

| Keyword | Effect |
|---------|--------|
| `conv` | Regular (non-grouped) Conv1d and Conv2d layers. Regular convolutions are always selected, even without the keyword; `conv` (or `groups`) is required by `bn_fuse: true`. |
| `groups` | Also selects grouped and depthwise convolutions (`groups > 1`). |
| `linear`, `fc` | `nn.Linear` layers. When attention is selected, the internal projections of `nn.MultiheadAttention` are excluded to avoid double quantization. |
| `lstm`, `gru`, `rnn` | Any of the three keywords selects **all** recurrent layers (LSTM, GRU, and RNN). Use `include_rnn` to override. |
| `attention`, `transformer`, `mha` | `nn.MultiheadAttention` layers. Use `include_attention` to override. |
| `input` | Keeps the first selected layer when the first layer is a convolution. Without `input`, a first convolution stays in floating point; a first RNN, Linear, or attention layer is always kept. |
| `output` | Keeps the last layer when the last layer is a Linear (classifier). Without `output`, the last Linear stays in floating point. |

"First" and "last" refer to the order of the selected modules in `model.named_modules()` (module
registration order), not to execution order. Check the result when a model registers its classifier
before its feature extractor.

### Pattern examples

```yaml
# Image classification: all convs and linears, including first conv and classifier
pattern: "conv|linear|input|output"

# Mobile networks with depthwise convolutions
pattern: "conv|groups|linear|input|output"

# YOLO detection (as in the examples repository)
pattern: "conv|linear|input|output|groups"

# Time series with Conv1d and recurrent layers
pattern: "conv|linear|lstm|input"

# Transformer blocks
pattern: "conv|linear|attention|input"
```

## Keep sensitive layers in floating point

List exact module paths from `model.named_modules()` in `skip_modules`:

```python
for name, module in model.named_modules():
    print(name, type(module).__name__)
```

```yaml
skip_modules:
  - conv1          # first convolution
  - fc             # classifier
```

At export, the same names are appended to `nodes_to_exclude`. To keep an ONNX operator without a
PyTorch module in floating point (for example a Softmax in a detection head), add its ONNX node name
to `nodes_to_exclude`. See [ONNX export and calibration](onnx-export.md).

## How per-layer settings are resolved

Each quantized layer gets a complete set of settings (`wbits`, `abits`, `weight_polarity`,
`weight_channel_quant`, `act_polarity`, `act_symmetric`, `quantization_type`, and `rnn_unroll` for
recurrent layers). For each setting:

```mermaid
flowchart TD
    A["1. layer_quant_config entry<br/>of the layer"] -->|not set| B["2. input_layer_* / output_layer_*<br/>(wbits and abits of input/output layers only)"]
    B -->|not set or null| C["3. Global value<br/>(wbits, abits, ...)"]
    C -->|not set| D["4. Library default"]
```

1. The value in the `layer_quant_config` entry of the layer wins.
2. For `wbits` and `abits` of an input or output layer, `input_layer_*` then `output_layer_*` apply.
3. Otherwise the global value applies.
4. Otherwise the library default applies (see [Configuration reference](configuration.md)).

With `bn_fuse: true`, the entry of the convolution applies to the fused Conv+BatchNorm module.

## Configure mixed precision

### Recommended: generate and edit a configuration

1. Generate a configuration that lists every quantizable layer:

   ```python
   adapter = ModelAdapter(model, config_dict={"pattern": "conv|linear|output", "wbits": 8, "abits": 8})
   adapter.generate_config("model_qat.yaml")
   ```

2. Edit `model_qat.yaml`. For example, set 4-bit weights in the middle of the network:

   ```yaml
   layer_quant_config:
     layer2.0.conv1:
       wbits: 4
       abits: 8
     layer2.0.conv2:
       wbits: 4
       abits: 8
   ```

3. Load the edited file and quantize:

   ```python
   adapter = ModelAdapter(model, config_dict="model_qat.yaml")
   qat_model = adapter.quantize()
   ```

Generated entries contain explicit `wbits` and `abits`. Remove them from an input or output layer
entry to let `input_layer_*` / `output_layer_*` apply.

### Input and output layers

Input and output layers are often the most sensitive to quantization. Neutrino detects them by
tracing the model (in train mode) and applies dedicated bit widths:

```yaml
wbits: 4
abits: 8
input_layer_wbits: 8
input_layer_abits: 8
output_layer_wbits: 8      # e.g. every final conv of a YOLO Detect head
output_layer_abits: 8
```

### Alternative: edit the ONNX bit-width map

The bit-width map (`onnx_bitwidths.json`) holds the per-layer settings keyed by ONNX node name. You
can edit the map in memory before quantization:

```python
adapter.generate_onnx_bitwidth_mapping()
for node_name, settings in adapter.onnx_bitwidth_mapping.items():
    if node_name.startswith("/layer3/"):
        settings["wbits"] = 4
adapter.save_mappings_to_files()
qat_model = adapter.quantize(generate_bitwidth_mapping=False)
```

Prefer `layer_quant_config`: it is keyed by PyTorch module path, validated, and saved in the
configuration. A plain integer value in the map (legacy format) is read as `wbits`.

## How per-layer settings reach the ONNX model

- Conv and Linear layers are matched to one ONNX `Conv`, `Gemm`, or `MatMul` node; their settings
  are stored under that node name in the bit-width map.
- LSTM, GRU, RNN, and MultiheadAttention layers are exported as several ONNX nodes. Their settings
  are stored as `scope:<module path>` entries and applied to every ONNX node whose name starts with
  the module path.

See [Checkpoints and ONNX mappings](checkpoints-and-mappings.md).

## Check which layers were quantized

```python
for name, module in qat_model.named_modules():
    if type(module).__name__.startswith("QAT"):
        print(f"{name}: {type(module).__name__}")
```

## Related pages

- [Configuration reference](configuration.md)
- [Supported layers](supported-layers.md)
- [QMN quantization](qmn-quantization.md)
