---
myst:
  html_meta:
    description: "Neutrino ONNX mapping files (onnx_map_from_modules.json, onnx_bitwidths.json), how they are generated and cached, and how to save and resume QAT checkpoints with qat_checkpoint."
---

# Checkpoints and ONNX mappings

Neutrino keeps two mapping files that connect PyTorch modules to ONNX nodes, and stores them in QAT
checkpoints so that training can resume and export can run in a separate process. This page
describes the file formats, the caching behavior, and the checkpoint workflow.

## The two mapping files

| File | Default path | Content |
|------|--------------|---------|
| PyTorch-to-ONNX mapping | `onnx_mappings/onnx_map_from_modules.json` | PyTorch module path to ONNX node name |
| Bit-width map | `onnx_mappings/onnx_bitwidths.json` | ONNX node name (or `scope:<module>`) to per-layer settings |

Example `onnx_map_from_modules.json`:

```json
{
  "conv1": "/conv1/Conv",
  "layer1.0.conv1": "/layer1/layer1.0/conv1/Conv",
  "fc": "/fc/Gemm"
}
```

Example `onnx_bitwidths.json`:

```json
{
  "/layer1/layer1.0/conv1/Conv": {
    "wbits": 4,
    "abits": 8,
    "weight_polarity": "bipolar",
    "weight_channel_quant": false,
    "act_polarity": "bipolar",
    "act_symmetric": true,
    "quantization_type": {"weights": "scale_offset", "activations": "scale_offset", "qmn_rounding": "mse"}
  },
  "scope:encoder.lstm": {
    "wbits": 8,
    "abits": 8,
    "...": "same keys as above"
  }
}
```

- Conv and Linear layers get one entry keyed by their ONNX `Conv`, `Gemm`, or `MatMul` node.
- LSTM, GRU, RNN, and MultiheadAttention layers get a `scope:<module path>` entry, applied to every
  ONNX node whose name starts with the module path.
- A plain integer value (legacy format) is read as `wbits`.

Change the location with `onnx_mapping_dir`, or with both `mapping_json_path` and
`bitwidth_json_path`. See the [Configuration reference](configuration.md#onnx-mapping-file-keys).

## How the mapping is generated

```mermaid
flowchart TD
    G["generate_onnx_bitwidth_mapping()<br/>(called by quantize())"] --> C{"mapping file exists<br/>and force_regenerate is False?"}
    C -->|yes| R[Reuse cached PyTorch-to-ONNX names]
    C -->|no| E[Export a temporary ONNX model]
    E -->|export succeeds| M["Match Conv modules to Conv nodes and<br/>Linear modules to Gemm/MatMul nodes<br/>by execution order"]
    E -->|export fails| N["Fallback: names built from module paths<br/>(may be inaccurate)"]
    R --> S[Rebuild per-layer settings from the configuration]
    M --> S
    N --> S
    S --> W[Write both JSON files]
```

- The per-layer settings are always rebuilt from the current configuration, so editing
  `layer_quant_config` takes effect without deleting the files.
- The PyTorch-to-ONNX names are cached. When you switch to a different model in the same working
  directory, use a separate `onnx_mapping_dir` or call
  `generate_onnx_bitwidth_mapping(force_regenerate=True)`; otherwise the names of the previous model
  are reused.
- `generate_onnx_bitwidth_mapping()` returns `(mapping, unmapped)`; `unmapped` lists modules without a
  matching ONNX node.

## Mapping methods

| Method or property | Purpose |
|--------------------|---------|
| `generate_onnx_bitwidth_mapping(model=None, dummy_input=None, default_bits=8, force_regenerate=False, save_to_files=True)` | Generate or reload the mapping |
| `get_bitwidth_mapping_paths()` | Return `{"mapping_json_path": ..., "bitwidth_json_path": ...}` |
| `set_bitwidth_mapping_paths(mapping_json_path=None, bitwidth_json_path=None)` | Change the file paths |
| `load_mappings_from_files()` | Load both files; returns `(pytorch_to_onnx, onnx_bitwidths)` |
| `save_mappings_to_files()` | Write the in-memory mappings |
| `get_mappings_for_checkpoint()` | Return `{"onnx_pytorch_mapping": ..., "onnx_bitwidth_mapping": ...}` |
| `load_mappings_from_checkpoint(ckpt)` | Load mappings from a checkpoint dictionary |
| `has_mappings()` | `True` when a mapping is loaded |
| `onnx_pytorch_mapping`, `onnx_bitwidth_mapping` | Read/write access to the in-memory mappings |

## Save a QAT checkpoint

Save the model weights, the configuration, and the mappings together:

```python
import torch

checkpoint = {
    "epoch": epoch,
    "state_dict": qat_model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "qat_config": adapter.pass_config(),          # configuration without export-only keys
    **adapter.get_mappings_for_checkpoint(),      # onnx_pytorch_mapping, onnx_bitwidth_mapping
}
torch.save(checkpoint, "checkpoints/qat_best.pth")
```

## Resume training or export from a checkpoint

Set `qat_checkpoint` and call `quantize()` on a fresh float model:

```python
from neutrino import ModelAdapter

model = build_float_model()                       # same architecture, float weights
adapter = ModelAdapter(model, config_dict="qat.yaml", qat_checkpoint="checkpoints/qat_best.pth")
qat_model = adapter.quantize()                    # QAT layers + trained weights and scales
adapter.export(model=qat_model, output_path="exports/model.onnx")
```

```mermaid
sequenceDiagram
    participant A as ModelAdapter
    participant C as Checkpoint file
    A->>C: load (map_location = model device)
    C-->>A: qat_config, mappings, state_dict
    A->>A: merge qat_config into the configuration
    A->>A: use stored mappings (no regeneration)
    A->>A: replace layers with QAT layers
    A->>A: load state_dict (strict) and keep learned scales
```

- `quantize()` merges `qat_config`, reuses the stored mappings, rebuilds the QAT layers, and loads the
  weights with `strict=True`.
- The weights can be stored under `state_dict` or at the top level of the checkpoint. A `module.`
  prefix (from `DataParallel` or `DistributedDataParallel`) is removed automatically.
- Learned scales are kept even if the dummy forward pass during quantization failed.
- Export-only keys are not stored in `qat_config`; provide them in the configuration used for export.

## Related pages

- [Layer selection and mixed precision](layer-selection.md)
- [ONNX export and calibration](onnx-export.md)
- [Reference API](reference-api/index.md)
