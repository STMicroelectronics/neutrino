---
myst:
  html_meta:
    description: "Neutrino is an STMicroelectronics PyTorch library for quantization-aware training (QAT) and post-training quantization (PTQ) that exports ONNX QDQ models for edge devices such as STM32."
---

# Neutrino quantization library

**Neutrino** is a PyTorch library from STMicroelectronics that turns a floating-point model into a
low-bit model ready for edge devices. Neutrino quantizes the model with **quantization-aware
training (QAT)** or **post-training quantization (PTQ)** and exports a standard **ONNX QDQ** model.

- **Input**: any PyTorch `nn.Module` (custom models, timm, Ultralytics YOLO, tsai, STM32 model zoo models).
- **Output**: a quantized ONNX model with `QuantizeLinear` / `DequantizeLinear` (QDQ) nodes, plus a
  dynamic-batch variant.
- **Integration effort**: three calls (`ModelAdapter(...)`, `quantize()`, `export()`) around your
  existing training loop.

This documentation covers Neutrino 2.0.0.

> **New to Neutrino?** Start with [Neutrino in action](neutrino-in-action.md): one page with a
> five-minute first model, a day-one checklist, and a brief of every feature.

## Why use Neutrino

| Challenge | How Neutrino addresses it |
|-----------|---------------------------|
| Quantization setup is complex | One YAML file or Python dictionary drives layer selection, bit widths, and export |
| PTQ loses too much accuracy at 4 or 8 bits | QAT with **learned quantization scales** learns the scales during fine-tuning |
| Models mix CNN, RNN, and attention layers | Conv1d, Conv2d, Conv+BatchNorm, Linear, LSTM, GRU, RNN, and MultiheadAttention are supported |
| Some layers are sensitive to quantization | Per-layer bit widths, per-layer quantizer settings, and layer exclusion |
| Integer hardware prefers bit-shift rescaling | **QMN** mode rounds scales to powers of two (Qm.n fixed point) |
| Deployment tools need a standard format | Export to ONNX QDQ, validated with ONNX Runtime |

## Where Neutrino fits

Neutrino sits between model training and deployment. Neutrino produces the quantized ONNX model;
deployment tools compile that model for the target.

```mermaid
flowchart TD
    A["Float PyTorch model<br/>(your code, timm, YOLO, tsai,<br/>STM32 model zoo)"] --> B["Neutrino<br/>QAT or PTQ"]
    B --> C["ONNX QDQ model<br/>static and dynamic batch"]
    C --> D["Accuracy check<br/>with ONNX Runtime"]
    C --> E["Deployment tools<br/>for example ST Edge AI Core"]
    E --> F["Edge device<br/>for example STM32"]
```

The diagram shows the role of Neutrino: Neutrino takes a float PyTorch model and outputs an ONNX
QDQ model. You validate the accuracy of the ONNX QDQ model with ONNX Runtime, then pass the model to
your deployment tool chain.

## Key features

- **Quantization-aware training**: fake quantization of weights and activations with learned scales, trained
  in your own training loop.
- **Post-training quantization**: calibration-only quantization with `ptq_export()`, no training.
- **Broad layer coverage**: Conv1d, Conv2d, fused Conv+BatchNorm (1D and 2D), Linear, LSTM, GRU,
  RNN, and MultiheadAttention. See [Supported layers](supported-layers.md).
- **Mixed precision**: global bit widths, per-layer overrides (`layer_quant_config`), and dedicated
  bit widths for input and output layers. See [Layer selection and mixed precision](layer-selection.md).
- **Power-of-two scales (QMN)**: optional Qm.n weights and activations for shift-based integer
  arithmetic. See [QMN quantization](qmn-quantization.md).
- **ONNX QDQ export**: QAT scales are written into the ONNX model; remaining tensors are calibrated
  with images or NumPy (`.npy`) data. See [ONNX export and calibration](onnx-export.md).
- **Reproducible configuration**: YAML or JSON files, plus `generate_config()` to list every
  quantizable layer. See [Configuration reference](configuration.md).

## Typical workflows

```mermaid
flowchart TD
    M[Float PyTorch model] --> Q{Can you fine-tune the model?}
    Q -->|"Yes: QAT"| A1["adapter = ModelAdapter(model, config)"]
    A1 --> A2["qat_model = adapter.quantize()"]
    A2 --> A3[Fine-tune qat_model in your training loop]
    A3 --> A4["adapter.export(...)"]
    Q -->|"No: PTQ"| P1["adapter = ModelAdapter(model, config)"]
    P1 --> P2["adapter.ptq_export(...)"]
    A4 --> O[ONNX QDQ model]
    P2 --> O
```

- **QAT** (recommended for 4-bit weights or accuracy-critical models): wrap, quantize, fine-tune,
  export. Start with the [Quick start](quickstart.md).
- **PTQ** (fastest path, no training data loop): wrap and export with calibration data.
- **Step-by-step tutorials** for image classification, YOLOv8 detection, time-series models, and
  PTQ are in the [Tutorials](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md).

## Requirements at a glance

- Python 3.10 or later.
- PyTorch 2.13 or later (tested with PyTorch 2.14.1), ONNX, and ONNX Runtime.
- Linux, Windows, or macOS; a CUDA GPU is optional but recommended for QAT.

See [Installation](installation.md) for exact versions.

## Scope and limitations

- Neutrino simulates quantization in PyTorch (fake quantization). Integer inference runs in the
  exported ONNX model, not in PyTorch.
- Biases, BatchNorm statistics, nonlinear activations (for example softmax), and recurrent hidden
  states stay in floating point. See [Supported layers](supported-layers.md).
- Built-in export calibration reads images (`.jpg`, `.png`, `.bmp`) or NumPy arrays (`.npy`).
  Other input types need a custom ONNX flow.
- QMN quantization requires QAT: `ptq_export()` rejects `quantization_type: qmn`.

## Documentation map

| Topic | Page |
|-------|------|
| Everything on one page: first model, checklist, feature tour | [Neutrino in action](neutrino-in-action.md) |
| Install Neutrino | [Installation](installation.md) |
| Quantize a first model | [Quick start](quickstart.md) |
| Understand QAT, PTQ, QDQ | [Core concepts](concepts.md) |
| Understand the internals | [Architecture](architecture.md) |
| Every configuration key | [Configuration reference](configuration.md) |
| What each key means and changes | [Configuration keys explained](configuration-guide.md) |
| Choose layers and bit widths | [Layer selection and mixed precision](layer-selection.md) |
| What is quantized per layer type | [Supported layers](supported-layers.md) |
| Power-of-two scales | [QMN quantization](qmn-quantization.md) |
| Export and calibration | [ONNX export and calibration](onnx-export.md) |
| Find the layers that lose accuracy | [Debug and analyze quantized models](debugging-tool.md) |
| Resume training, mapping files | [Checkpoints and ONNX mappings](checkpoints-and-mappings.md) |
| Python API, module by module | [Reference API](reference-api/index.md) |
| Errors and fixes | [Troubleshooting and FAQ](troubleshooting.md) |
| Terms | [Glossary](glossary.md) |

Parts of this documentation were created with the assistance of generative AI tools.
