---
myst:
  html_meta:
    description: "Architecture of the Neutrino quantization library: package layout, ModelAdapter components, the quantize() sequence, the ONNX export pipeline, layer replacements, and dummy input inference."
---

# Neutrino architecture

This page explains how Neutrino is organized and what happens inside `ModelAdapter.quantize()` and
`ModelAdapter.export()`. Read it to debug a quantization run or to extend Neutrino.

## Package layout

```text
neutrino/
├── __init__.py                  # Public entry point: ModelAdapter, __version__
├── model_adapter.py             # ModelAdapter and its internal managers
├── core/
│   ├── optimus.py               # Applies per-layer quantization operators, writes bit-width map
│   └── transformation.py        # In-place module replacement (ModelTransformer)
├── graph/
│   ├── graph.py                 # Computation graph built from a traced model
│   └── lgetter.py               # Layer selection: pattern, skip_modules, input/output layers
├── primitives/quantization/
│   ├── quantize.py              # ModelQuantize: defaults and configuration validation
│   ├── qmn.py                   # Power-of-two (QMN) scale rounding
│   ├── base/quantizer.py        # Base quantizer
│   ├── transform/quantization.py# Layer-to-QAT-layer replacement rules
│   └── algorithms/qat/          # QAT layers and quantizers
│       ├── qat_base.py          #   QATQuan_w, QATQuan_a_sym, QATQuan_a_asym
│       ├── qat_conv1d.py, qat_conv2d.py, qat_linear.py
│       ├── qat_convbn_fused.py, qat_convbn1d_fused.py
│       ├── qat_lstm.py, qat_gru.py, qat_rnn.py
│       └── qat_attention.py
├── export/
│   ├── export_onnx.py           # export_quantized_onnx(), ort_session_kwargs()
│   ├── get_override_config.py   # Moves learned QAT scales into ONNX Runtime overrides
│   ├── model_exporter.py        # PyTorch-to-ONNX export (manual and fake-quant modes)
│   ├── data_reader.py           # Calibration readers for images and .npy files
│   └── qmn_activations.py       # QMN activation rounding in the ONNX graph
└── utils/utils.py               # Shared helpers
```

## ModelAdapter components

`ModelAdapter` is the only class most users need. `ModelAdapter` delegates the work to four
internal managers:

```mermaid
flowchart TD
    MA["ModelAdapter<br/>public API"]
    CM["_ConfigManager<br/>load YAML/JSON/dict, defaults, validation"]
    BM["_BitwidthMappingManager<br/>PyTorch-to-ONNX names, per-layer settings, JSON files"]
    QM["_QuantizationManager<br/>layer replacement, checkpoint loading"]
    EX["_ONNXExporter<br/>QAT export, PTQ export, calibration"]
    MQ["ModelQuantize + Optimus<br/>layer selection and QAT transform"]
    ORT["export_quantized_onnx<br/>ONNX Runtime quantize_static"]
    MA --> CM
    MA --> BM
    MA --> QM
    MA --> EX
    QM --> MQ
    EX --> ORT
    EX --> BM
```

| Component | Responsibility | Main inputs | Main outputs |
|-----------|----------------|-------------|--------------|
| `_ConfigManager` | Merges defaults, the configuration file or dictionary, and keyword overrides; validates values | `config_dict`, `**overrides` | Resolved configuration |
| `_BitwidthMappingManager` | Matches PyTorch modules to ONNX node names and stores per-layer settings | Model, dummy input | `onnx_map_from_modules.json`, `onnx_bitwidths.json` |
| `_QuantizationManager` | Replaces selected layers with QAT layers; loads QAT checkpoints | Model, configuration | QAT model |
| `_ONNXExporter` | Exports ONNX graphs, transfers learned scales, calibrates, and writes the QDQ model | QAT or float model, calibration data | Static and dynamic ONNX QDQ models |

## What quantize() does

```mermaid
sequenceDiagram
    participant U as User
    participant A as ModelAdapter
    participant B as Bit-width mapping
    participant Q as ModelQuantize / Optimus
    U->>A: ModelAdapter(model, config)
    Note over A: validate layer_quant_config,<br/>quantization_type, QMN constraints
    U->>A: quantize()
    opt qat_checkpoint is set
        A->>A: load checkpoint config and mappings
    end
    A->>A: infer dummy input (if model_args is None)
    A->>B: generate_onnx_bitwidth_mapping()
    B-->>A: PyTorch-to-ONNX names and per-layer settings (JSON files)
    A->>Q: select layers (pattern, skip_modules, layer_quant_config)
    Q->>Q: replace layers with QAT layers
    Q-->>A: QAT model
    opt qat_checkpoint is set
        A->>A: load QAT weights and learned scales
    end
    A-->>U: QAT model
```

1. **Validation at construction**: `ModelAdapter(...)` rejects unknown `layer_quant_config` modules
   or keys, invalid `quantization_type` values, and QMN activations with asymmetric quantizers.
2. **Checkpoint resume**: when `qat_checkpoint` is set, the stored configuration and mappings are
   reloaded before quantization.
3. **Dummy input**: when `model_args` is not given, Neutrino builds an input from the first layer
   of the model (see [Dummy input inference](#dummy-input-inference)).
4. **Mapping generation**: Neutrino exports a temporary ONNX model, matches Conv and Linear modules
   to ONNX `Conv` / `Gemm` / `MatMul` nodes by execution order, and writes the mapping files. See
   [Checkpoints and ONNX mappings](checkpoints-and-mappings.md).
5. **Layer replacement**: the layer getter applies `pattern`, `skip_modules`, and
   `layer_quant_config`; each selected layer becomes its QAT counterpart.

## Layer replacements

| Original PyTorch layers | QAT layer | Condition |
|-------------------------|-----------|-----------|
| `nn.Conv2d` | `QATConv2D` | Selected conv |
| `nn.Conv2d` + `nn.BatchNorm2d` | `QATConv2DBN` | `bn_fuse: true` |
| `nn.Conv1d` | `QATConv1D` | Selected conv |
| `nn.Conv1d` + `nn.BatchNorm1d` | `QATConv1DBN` | `bn_fuse: true` |
| `nn.Linear` | `QATLinear` | `linear` or `fc` in `pattern` |
| `nn.LSTM` | `QATLSTM` | `lstm`, `gru`, or `rnn` in `pattern` |
| `nn.GRU` | `QATGRU` | `lstm`, `gru`, or `rnn` in `pattern` |
| `nn.RNN` | `QATRNN` | `lstm`, `gru`, or `rnn` in `pattern` |
| `nn.MultiheadAttention` | `QATMultiheadAttention` | `attention`, `transformer`, or `mha` in `pattern` |

The details of each QAT layer are in [Supported layers](supported-layers.md). The selection rules are
in [Layer selection and mixed precision](layer-selection.md).

## What export() does

```mermaid
flowchart TD
    S["export(model, output_path, mean, std)"] --> QMN{"QMN configured?"}
    QMN -->|yes| AQ["apply_qmn(): round learned scales<br/>to powers of two"]
    QMN -->|no| F
    AQ --> F["Create out_dir/experiment_N/"]
    F --> M["Export float graph<br/>model_manual.onnx + dynamic_model_manual.onnx"]
    F --> FQ["Export fake-quant graph<br/>model_fakequant.onnx (learned scales as QDQ)"]
    M --> P["onnxruntime.quantization.preprocess"]
    FQ --> P
    P --> OV["Read learned scales from the fake-quant graph<br/>and build per-tensor overrides"]
    OV --> CAL["Calibrate the remaining tensors<br/>(images or .npy in calib_path)"]
    CAL --> QS["ONNX Runtime quantize_static (QDQ)"]
    QS --> OUT["Static model + dynamic model<br/>+ optional QMN report"]
    OUT --> CL["Delete intermediate ONNX files"]
```

- The **float graph** (`model_manual.onnx`) is the model with QAT layers exported as regular float
  operators.
- The **fake-quant graph** (`model_fakequant.onnx`) contains the learned scales as QDQ nodes.
  Neutrino reads these scales and passes them to ONNX Runtime as overrides, so the final model
  reproduces the QAT numerics.
- **Calibration** sets the scales of tensors without a learned scale.
- **PTQ export** (`ptq_export()`) skips the fake-quant graph: every scale comes from calibration.

See [ONNX export and calibration](onnx-export.md) for file names and options.

## Dummy input inference

`quantize()`, `generate_onnx_bitwidth_mapping()`, and the exports need an example input. When you do
not pass one, Neutrino inspects the first layer of the model:

| First layer found | Dummy input shape | Size used |
|-------------------|-------------------|-----------|
| `Conv2d` | `(1, in_channels, size, size)` | `img_size` (quantize) or `export_img_size` (export) |
| `Conv1d` | `(1, in_channels, size)` | Same as above, used as sequence length |
| `LSTM` / `GRU` / `RNN` | `(1, size, input_size)` if `batch_first`, else `(size, 1, input_size)` | Same as above |
| `MultiheadAttention` | `(1, size, embed_dim)` if `batch_first`, else `(size, 1, embed_dim)` | Same as above |
| `Linear` | First shape that runs: `(1, size, in_features)`, `(1, in_features)`, then factorizations of `in_features` | Same as above |
| None of the above | `(1, 3, size, size)` | Same as above |

Pass `model_args=(example_input,)` to `quantize()` when the inferred shape is wrong, for example for
multi-input models.

> **Note:** For time-series models, set `img_size` and `export_img_size` to the sequence length of the
> dataset.

## Related pages

- [Core concepts](concepts.md)
- [Reference API](reference-api/index.md)
- [Configuration reference](configuration.md)
