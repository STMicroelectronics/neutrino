---
myst:
  html_meta:
    description: "Neutrino in action: the one-page tour of the STMicroelectronics PyTorch quantization library. Quantize a first model in five minutes, follow the day-one checklist, pick a tutorial, and get a short brief with a code example for every feature and configuration key, with links to the deep-dive pages."
---

# Neutrino in action: from float PyTorch model to edge-ready ONNX

> **Bring a float PyTorch model. Leave with a quantized ONNX QDQ model ready for STM32.**
> Three calls, your own training loop, one configuration file.

This page is the starting point for **Neutrino 2.0.0**, the STMicroelectronics PyTorch library for
**quantization-aware training (QAT)**, **post-training quantization (PTQ)**, and **ONNX QDQ export**
for edge devices. Read it from top to bottom on your first day: every section gives a short brief
and a working example, then links to the page that covers the topic in depth.

**Jump to:**
[At a glance](#neutrino-at-a-glance) ·
[First model in five minutes](#run-your-first-quantized-model-in-five-minutes) ·
[Day-one checklist](#day-one-checklist) ·
[Pick your path](#pick-your-path) ·
[Feature tour](#feature-tour) ·
[Configuration cheat sheet](#configuration-cheat-sheet) ·
[Lessons from the field](#lessons-from-the-field-with-the-yolov8-detection-head) ·
[Top gotchas](#top-gotchas-and-their-fixes) ·
[API at a glance](#api-at-a-glance) ·
[Where to go next](#where-to-go-next)

## Neutrino at a glance

```mermaid
flowchart LR
    A["Float PyTorch model<br/>custom, timm, YOLO, tsai,<br/>STM32 model zoo"] --> B["ModelAdapter<br/>one YAML or dict"]
    B -->|"QAT"| C["quantize()<br/>+ your training loop"]
    C --> D["export()"]
    B -->|"PTQ"| E["ptq_export()"]
    D --> F["ONNX QDQ model<br/>static + dynamic batch"]
    E --> F
    F --> G["analyze()<br/>per-layer SQNR"]
    F --> H["ST Edge AI Core<br/>→ STM32"]

    classDef torch fill:#fde8d8,stroke:#ee4c2c,color:#1a1a1a
    classDef neutrino fill:#d6ecfa,stroke:#03234b,color:#1a1a1a
    classDef onnx fill:#e3f4e1,stroke:#2e7d32,color:#1a1a1a
    classDef st fill:#fff4bf,stroke:#b38f00,color:#1a1a1a
    class A torch
    class B,C,D,E,G neutrino
    class F onnx
    class H st
```

The diagram shows the whole Neutrino workflow: a float PyTorch model goes into `ModelAdapter`, is
quantized with QAT (`quantize()`, fine-tuning, `export()`) or with PTQ (`ptq_export()`), and comes
out as a standard ONNX QDQ model. You check the model with `analyze()` and ONNX Runtime, then
compile it for the target with a deployment tool such as ST Edge AI Core.

| You bring | Neutrino does | You get |
|-----------|---------------|---------|
| Any PyTorch `nn.Module` | Selects the layers to quantize from one configuration | A QAT model that is a regular `nn.Module` |
| Your training loop, optimizer, and data loaders | Inserts fake quantizers whose **scales are learned** during fine-tuning | 2-, 4-, 8-, or 16-bit weights and activations, mixed per layer |
| 100 to 500 calibration samples (images or `.npy`) | Calibrates every tensor without a learned scale | An ONNX QDQ model (static and dynamic batch) that runs in ONNX Runtime |
| Optional: power-of-two scale constraint | Rounds and checks every scale (QMN, Qm.n fixed point) | Shift-only requantization for integer hardware, plus a QMN report |

**Why teams pick Neutrino:**

- **Three calls** around the code you already have: `ModelAdapter(...)`, `quantize()`, `export()`.
- **Learned quantization scales**: QAT recovers the accuracy that PTQ loses at 4 bits.
- **CNN, RNN, and attention**: Conv1d, Conv2d, fused Conv+BatchNorm, Linear, LSTM, GRU, RNN, and
  MultiheadAttention.
- **Per-layer control**: bit widths, quantizer type, and exclusions for each layer.
- **Standard output**: ONNX QDQ, no custom operators to deploy.
- **Built-in diagnosis**: `analyze()` points to the layers that lose accuracy.

Deep dive: [Introduction](introduction.md) · [Core concepts](concepts.md) ·
[Architecture](architecture.md)

### What is new in Neutrino 2.0.0

| Feature | What it gives you | Deep dive |
|---------|-------------------|-----------|
| `ModelAdapter.analyze()` and `neutrino.debug` | Per-layer SQNR, error, and outlier flags across float, PTQ, and QAT models | [Debug and analyze quantized models](debugging-tool.md) |
| `qmn_aware_training` | QAT trains directly with power-of-two scales | [QMN-aware training](qmn-quantization.md#train-with-power-of-two-scales-qmn-aware-training) |
| `qmn_reconstruction` | AdaRound or AdaQuant recovers accuracy after power-of-two rounding | [AdaRound and AdaQuant](qmn-quantization.md#recover-accuracy-with-adaround-or-adaquant) |
| `share_activation_scales` | Layers that read the same tensor share one learned scale | [Shared scales](qmn-quantization.md#share-one-scale-between-layers-that-read-the-same-tensor) |
| `keep_intermediates` and `export_artifacts` | Keep the float and fake-quant ONNX graphs of an export | [Output files](onnx-export.md#output-files) |

The full list is in the [release notes](https://github.com/STMicroelectronics/neutrino/blob/main/CHANGELOG.md).

## Run your first quantized model in five minutes

This section quantizes a pretrained torchvision ResNet-18 with PTQ (no training), checks it with
ONNX Runtime, then shows the same model with QAT. It ends with the same steps for your own model
and two optional steps, debugging and troubleshooting, that close the loop:

**Install → PTQ → check with ONNX Runtime → QAT → your own model → debug (optional) → troubleshoot (optional)**

### Install Neutrino

```bash
python3.10 -m venv venv_neutrino
source venv_neutrino/bin/activate          # Windows: venv_neutrino\Scripts\activate
pip install torch==2.13.0 torchvision==0.28.0
git clone https://github.com/STMicroelectronics/neutrino.git
cd neutrino
pip install -e ".[cpu]"
python -c "import neutrino; print(neutrino.__version__)"
```

Expected result: the last command prints `2.0.0`.

Deep dive: [Installation](installation.md) (tested versions, GPU extras, optional extras).

### Quantize with PTQ in one call

Put 100 to 500 representative RGB images (`.jpg`, `.png`, or `.bmp`) in a folder named
`calib_images/`, then run:

```python
from torchvision.models import resnet18, ResNet18_Weights
from neutrino import ModelAdapter

model = resnet18(weights=ResNet18_Weights.DEFAULT).eval()

config = {
    "pattern": "conv|linear|input|output",   # layer types to quantize, incl. first conv and classifier
    "bn_fuse": True,                          # fold BatchNorm into the preceding convolution
    "img_size": 224,                          # dummy input size used to trace the model
    "export_img_size": 224,                   # input size of the exported ONNX model
    "w_quant_bits": 8,                        # default weight bits at export (and in the file name)
    "a_quant_bits": 8,                        # default activation bits at export (and in the file name)
    "calib_path": "calib_images/",            # folder of calibration images
    "data_source": "imagenet",                # calibration preprocessing: ImageNet mean/std; required
    "per_channel": False,                     # one weight scale per tensor, not per channel
    "ActivationSymmetric": True,              # activation zero point fixed at 0
    "WeightSymmetric": True,                  # weight zero point fixed at 0
}

adapter = ModelAdapter(model, config_dict=config)
ptq_path = adapter.ptq_export(output_path="exports/resnet18_ptq_w8a8.onnx")
print(ptq_path)
```

Expected result:

- `exports/resnet18_ptq_w8a8.onnx`: static-batch ONNX QDQ model, input `input`, output `output`.
- `exports/dynamic_resnet18_ptq_w8a8.onnx`: dynamic-batch variant.

The same configuration can live in a YAML file, and Neutrino can generate it for any model. See
[Use your own model and a YAML configuration](#use-your-own-model-and-a-yaml-configuration).

Deep dive: [Neutrino configuration keys explained](configuration-guide.md) (what every key above
means and changes) · [Two families of bit widths](configuration-guide.md#two-families-of-bit-widths)
(`w_quant_bits` versus `wbits`) · [data_source](configuration-guide.md#data_source)

### Check the ONNX model with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort
from neutrino.export import ort_session_kwargs

session = ort.InferenceSession(ptq_path, providers=["CPUExecutionProvider"],
                               **ort_session_kwargs(ptq_path))
logits = session.run(None, {"input": np.random.rand(1, 3, 224, 224).astype(np.float32)})[0]
print(logits.shape)   # (1, 1000)
```

`ort_session_kwargs()` returns an empty dictionary for most models and the required options for
4-bit models, so always call it.

### Recover accuracy with QAT in three calls

QAT fine-tunes the model with fake quantization and learned scales. Neutrino does not own the
training loop: `quantize()` returns a regular `nn.Module`.

```python
import torch
from torchvision.models import resnet18, ResNet18_Weights
from neutrino import ModelAdapter

device = "cuda" if torch.cuda.is_available() else "cpu"
model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device)

adapter = ModelAdapter(model, config_dict=config,                     # 1. same config as PTQ, plus:
                       wbits=8,                                       # QAT weight bits
                       abits=8)                                       # QAT activation bits
qat_model = adapter.quantize()                                        # 2. insert fake quantizers

optimizer = torch.optim.SGD(qat_model.parameters(), lr=1e-3, momentum=0.9)
criterion = torch.nn.CrossEntropyLoss()
for epoch in range(5):                                                # your training loop, unchanged
    qat_model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        criterion(qat_model(images), labels).backward()
        optimizer.step()

qat_path = adapter.export(model=qat_model, output_path="exports/resnet18_qat_w8a8.onnx",  # 3. export
                          mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

- `train_loader` is your existing `DataLoader`.
- Use a learning rate lower than for training from scratch, for example 1e-4 to 1e-3.
- The learned scales are `nn.Parameter` objects: the optimizer updates them with the weights.

Deep dive: [Quick start](quickstart.md) · [QAT versus PTQ](concepts.md#quantization-aware-training-versus-post-training-quantization) ·
[wbits](configuration-guide.md#wbits) and [abits](configuration-guide.md#abits) explained

### Use your own model and a YAML configuration

Neutrino works with any PyTorch `nn.Module`, not only ResNet-18. Replace the model, then let
Neutrino generate a starting configuration for it:

```python
from neutrino import ModelAdapter

adapter = ModelAdapter(my_model, config_dict=config)   # any nn.Module, same keys as above
adapter.generate_config("my_model_qat.yaml")            # every key + one entry per quantizable layer
```

`generate_config()` writes a commented YAML file with all the configuration keys and, under
`layer_quant_config`, every Conv, Linear, LSTM, GRU, RNN, and MultiheadAttention layer of the model
with its bit widths and quantizer settings. Edit the file (for example set `wbits: 4` on some
layers), then pass the file instead of the dictionary:

```python
adapter = ModelAdapter(my_model, config_dict="my_model_qat.yaml")            # YAML (.yaml or .yml)
adapter = ModelAdapter(my_model, config_dict="my_model_qat.yaml", wbits=4)   # wbits: QAT weight bits; keyword overrides win
```

The configuration of the ResNet-18 example, written as a YAML file:

```yaml
pattern: "conv|linear|input|output"   # layer types to quantize, incl. first conv and classifier
bn_fuse: true                         # fold BatchNorm into the preceding convolution
img_size: 224                         # dummy input size used to trace the model
export_img_size: 224                  # input size of the exported ONNX model
w_quant_bits: 8                       # default weight bits at export (and in the file name)
a_quant_bits: 8                       # default activation bits at export (and in the file name)
calib_path: calib_images/             # folder of calibration images
data_source: imagenet                 # calibration preprocessing: ImageNet mean/std; required
per_channel: false                    # one weight scale per tensor, not per channel
ActivationSymmetric: true             # activation zero point fixed at 0
WeightSymmetric: true                 # weight zero point fixed at 0
```

- `config_dict` accepts a Python dictionary, a YAML file, or a JSON file.
- Every layer listed in `layer_quant_config` is quantized, even when `pattern` excludes it. Remove
  the entry, or add the module to `skip_modules`, to keep that layer in floating point.

Deep dive: [Configuration keys explained](configuration-guide.md) ·
[layer_quant_config explained](configuration-guide.md#layer_quant_config) ·
[Generate a starting configuration](configuration.md#generate-a-starting-configuration) ·
[Ways to pass the configuration](configuration.md#ways-to-pass-the-configuration) ·
[Configuration cheat sheet](#configuration-cheat-sheet)

### Optional: debug the quantized model layer by layer

When the quantized model is less accurate than the float model, `analyze()` shows which layers lose
the accuracy. Continue the ResNet-18 example with a fresh float model as the reference, because
`quantize()` replaces the layers of the model it receives:

```python
float_model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()   # float reference

report = adapter.analyze(fp32=float_model, ptq=float_model, qat=qat_model)
print(report.path)                                  # debug_outputs/analysis_1/per_layer_metrics.json
print(report.summary()["mean_sqnr_db"])             # mean SQNR per comparison
print(report.worst_layers("qat_vs_fp32", n=5))      # the 5 layers with the lowest SQNR
print(report.flags)                                 # outliers: heavy_clipping, low_sqnr, sqnr_drop, ...
```

`analyze()` exports PTQ and QAT copies of the models, runs up to 64 samples from `calib_path`
through each of them, and compares the output of every layer. `float_model`, `qat_model`, and the
adapter are not changed.

| What you see | What it means | What to try |
|--------------|---------------|-------------|
| Low SQNR in `fakequant_vs_fp32` at a layer | The layer loses accuracy already during QAT | More bits for that layer in `layer_quant_config`, or keep it in float |
| Low SQNR in `qat_vs_fakequant` | The export did not keep what QAT learned | Check `nodes_to_exclude` and the export settings; this is not a training problem |
| A sudden SQNR drop between a layer and its inputs (`sqnr_drop`) | The error starts at this layer; errors are cumulative | Inspect this layer first |
| `heavy_clipping` or `scale_too_small` | The quantizer range is too narrow for the values | Try another `calibrate_method`, or more QAT epochs |

Deep dive: [Debug and analyze quantized models](debugging-tool.md) ·
[Metrics](debugging-tool.md#metrics) · [Outlier rules](debugging-tool.md#outlier-rules)

### Optional: troubleshoot errors and accuracy drops

When a step fails, find the step in this table and go to the matching section of the
troubleshooting page. Each section quotes the exact error message, its cause, and the fix.

| Step | Typical message or symptom | Go to |
|------|----------------------------|-------|
| `ModelAdapter(...)` | `ValueError` on `bn_fuse`, `layer_quant_config`, or `calibrate_method` | [Configuration errors](troubleshooting.md#configuration-errors) |
| `quantize()` | Fewer layers quantized than expected | [Layer selection problems](troubleshooting.md#layer-selection-problems) |
| `export()` or `ptq_export()` | `KeyError: 'data_source'`, `Calibration path not found`, shape mismatch | [Export and calibration errors](troubleshooting.md#export-and-calibration-errors) |
| ONNX Runtime | A 4-bit model fails to load or gives wrong results | [ONNX Runtime fails to load a 4-bit model](troubleshooting.md#onnx-runtime-fails-to-load-a-4-bit-model) |
| Resume from a checkpoint | `Error(s) in loading state_dict` | [Mapping and checkpoint problems](troubleshooting.md#mapping-and-checkpoint-problems) |
| Fine-tuning or evaluation | Low accuracy after QAT, NaN loss | [Accuracy problems](troubleshooting.md#accuracy-problems) |

Check which layers were quantized before you investigate further:

```python
print([n for n, m in qat_model.named_modules() if type(m).__name__.startswith("QAT")])
```

To report a problem, open an issue with the Neutrino, PyTorch, ONNX, and ONNX Runtime versions,
your configuration file, and the full error message.

Deep dive: [Troubleshooting and FAQ](troubleshooting.md) ·
[Top gotchas and their fixes](#top-gotchas-and-their-fixes)

## Day-one checklist

Work through this list on your first day. Each item links to the page that explains it.

- [ ] Install Neutrino and check that `neutrino.__version__` prints `2.0.0`.
  See [Verify the installation](installation.md#verify-the-installation).
- [ ] Collect 100 to 500 calibration samples: images, or `.npy` arrays for time series.
  See [Calibration data](onnx-export.md#calibration-data).
- [ ] Get a **PTQ baseline** with `ptq_export()` and measure its accuracy with ONNX Runtime.
  See [Evaluate the exported model](onnx-export.md#evaluate-the-exported-model).
- [ ] List the quantizable layers of your model with `adapter.generate_config("qat.yaml")`, and
  read what each generated key means.
  See [Generate a starting configuration](configuration.md#generate-a-starting-configuration) and
  [Configuration keys explained](configuration-guide.md).
- [ ] Run a few epochs of **QAT** and export with `export()`.
  See [Quick start](quickstart.md).
- [ ] Save checkpoints with the configuration and the ONNX mappings.
  See [Save a QAT checkpoint](checkpoints-and-mappings.md#save-a-qat-checkpoint).
- [ ] Find the layers that lose accuracy with `adapter.analyze()`.
  See [Debug and analyze quantized models](debugging-tool.md).
- [ ] Try **W4A8** with 8-bit input and output layers.
  See [Layer selection and mixed precision](layer-selection.md#configure-mixed-precision).
- [ ] Read the [top gotchas](#top-gotchas-and-their-fixes) before your first long training run.

## Pick your path

```mermaid
flowchart TD
    START["Pretrained PyTorch model"] --> TRAIN{"Can you fine-tune the model?"}
    TRAIN -->|"No"| PTQ["PTQ: ptq_export()<br/>minutes, calibration only"]
    TRAIN -->|"Yes"| FAMILY{"Which model family?"}
    PTQ -->|"Accuracy too low,<br/>or 4-bit weights"| FAMILY
    FAMILY -->|"Image classifier"| CLS["timm classifier tutorial"]
    FAMILY -->|"Object detector"| DET["YOLOv8 detector tutorial"]
    FAMILY -->|"Time series"| TS["tsai time-series tutorial"]
    FAMILY -->|"Other model"| QS["Quick start + configuration reference"]
```

The diagram shows how to choose: start with PTQ when you cannot train, and move to the QAT tutorial
for your model family when PTQ accuracy is too low or when you need 4-bit weights.

| Tutorial | Model family | Technique | Time |
|----------|--------------|-----------|------|
| [Quantize a timm image classifier](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-an-image-classifier-with-qat.md) | ResNet, MobileNet, EfficientNet (timm) | QAT, PTQ, mixed precision | Hours (ImageNet QAT on GPUs) |
| [Quantize a YOLOv8 detector](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-a-yolov8-detector-with-qat.md) | Ultralytics YOLOv8 | QAT, PTQ, normalized float head | About 4 h for YOLOv8n, 50 epochs, 4x A100 |
| [Quantize a time-series model](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-a-time-series-model.md) | FCN, ResNet, LSTM, GRU, ... (tsai) | QAT, PTQ, `.npy` calibration | Under 1 h per model on ECG5000 |
| [Export a PTQ model](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-export-a-ptq-model.md) | Any PyTorch model | PTQ only | Minutes |

| | QAT: `quantize()` + `export()` | PTQ: `ptq_export()` |
|---|---|---|
| Training | Fine-tuning with fake quantization | None |
| Data | Training data and calibration data | Calibration data only |
| Scales | Learned for quantized layers, calibrated for the rest | Calibrated for every tensor |
| Best for | 4-bit weights, accuracy-critical models | Fast W8A8 baseline |
| QMN power-of-two scales | Supported | Not supported |

Deep dive: [Tutorials overview](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md)

## Feature tour

Each feature below has a one-line brief, a minimal example, and a link to the full explanation.
Each configuration key in the table links to its explanation in
[Configuration keys explained](configuration-guide.md).

| Feature | Key settings or calls |
|---------|-----------------------|
| [Choose the layers to quantize](#choose-the-layers-to-quantize) | [`pattern`](configuration-guide.md#pattern), [`skip_modules`](configuration-guide.md#skip_modules) |
| [Mix bit widths per layer](#mix-bit-widths-per-layer) | [`layer_quant_config`](configuration-guide.md#layer_quant_config), `generate_config()`, [`input_layer_*`, `output_layer_*`](configuration-guide.md#input-and-output-layer-bit-widths) |
| [Quantize CNN, RNN, and attention layers](#quantize-cnn-rnn-and-attention-layers) | [`pattern`](configuration-guide.md#pattern) keywords, [`rnn_unroll`](configuration-guide.md#rnn_unroll) |
| [Fold BatchNorm into convolutions](#fold-batchnorm-into-convolutions) | [`bn_fuse`](configuration-guide.md#bn_fuse) |
| [Learn the quantization scales](#learn-the-quantization-scales) | `quantize()`, [QAT quantizer keys](configuration-guide.md#qat-quantizer-keys) |
| [Use power-of-two scales with QMN](#use-power-of-two-scales-with-qmn) | [`quantization_type`](configuration-guide.md#quantization_type), [`qmn_aware_training`](configuration-guide.md#qmn_aware_training), [`qmn_reconstruction`](configuration-guide.md#qmn_reconstruction) |
| [Share one scale between readers of a tensor](#share-one-scale-between-readers-of-a-tensor) | [`share_activation_scales`](configuration-guide.md#share_activation_scales) |
| [Export to ONNX QDQ and calibrate](#export-to-onnx-qdq-and-calibrate) | `export()`, `ptq_export()`, [`calibrate_method`](configuration-guide.md#calibrate_method), [`fakequant_calibration`](configuration-guide.md#fakequant_calibration) |
| [Calibrate time-series models with NumPy data](#calibrate-time-series-models-with-numpy-data) | `.npy` in [`calib_path`](configuration-guide.md#calib_path) |
| [Keep sensitive operators in floating point](#keep-sensitive-operators-in-floating-point) | [`nodes_to_exclude`](configuration-guide.md#nodes_to_exclude), [`op_types_to_quantize`](configuration-guide.md#op_types_to_quantize) |
| [Save, resume, and export from checkpoints](#save-resume-and-export-from-checkpoints) | [`qat_checkpoint`](configuration-guide.md#qat_checkpoint), `pass_config()` |
| [Find the layers that lose accuracy](#find-the-layers-that-lose-accuracy) | `analyze()`, `analyze_onnx()` |

### Choose the layers to quantize

`pattern` selects layer types with keywords separated by `|`; `skip_modules` keeps exact module
paths in floating point. The first convolution and the last Linear stay in float unless `input` and
`output` are in `pattern`.

```yaml
pattern: "conv|groups|linear|input|output"   # convs, depthwise convs, linears, first and last layer
skip_modules: ["classifier"]                 # modules kept in float; exact names from model.named_modules()
```

Deep dive: [Layer selection and mixed precision](layer-selection.md#how-neutrino-selects-a-layer) ·
[pattern](configuration-guide.md#pattern), [skip_modules](configuration-guide.md#skip_modules), and
[include_rnn, include_attention](configuration-guide.md#include_rnn-and-include_attention) explained

### Mix bit widths per layer

Generate a configuration that lists every quantizable layer, then edit the bit widths of each
layer. Input and output layers often need more bits.

```python
adapter = ModelAdapter(model, config_dict={
    "pattern": "conv|linear|output",   # layer types to quantize, incl. the classifier
    "wbits": 4,                        # QAT weight bits for every quantized layer
    "abits": 8,                        # QAT activation bits for every quantized layer
})
adapter.generate_config("model_qat.yaml")    # edit layer_quant_config, then reload the file
```

```yaml
wbits: 4                  # global QAT weight bits
abits: 8                  # global QAT activation bits
input_layer_wbits: 8      # weight bits of the first layers of the model
output_layer_wbits: 8     # weight bits of the layers that produce the model outputs
layer_quant_config:       # per-layer overrides, keyed by PyTorch module path
  layer2.0.conv1:
    wbits: 2              # this layer only: 2-bit weights
```

Per-layer settings win over input/output settings, which win over global settings. Export supports
2, 4, 8, and 16 bits.

Deep dive: [Configure mixed precision](layer-selection.md#configure-mixed-precision) ·
[Per-layer overrides](configuration.md#per-layer-overrides) ·
[layer_quant_config](configuration-guide.md#layer_quant_config) and
[input and output layer bit widths](configuration-guide.md#input-and-output-layer-bit-widths) explained

### Quantize CNN, RNN, and attention layers

| PyTorch layer | Neutrino QAT layer | `pattern` keyword |
|---------------|--------------------|-------------------|
| `nn.Conv1d`, `nn.Conv2d` | `QATConv1D`, `QATConv2D` | `conv` (`groups` for grouped and depthwise) |
| Conv + BatchNorm | `QATConv1DBN`, `QATConv2DBN` | `conv` with `bn_fuse: true` |
| `nn.Linear` | `QATLinear` | `linear` or `fc` |
| `nn.LSTM`, `nn.GRU`, `nn.RNN` | `QATLSTM`, `QATGRU`, `QATRNN` | `lstm`, `gru`, or `rnn` |
| `nn.MultiheadAttention` | `QATMultiheadAttention` | `attention`, `transformer`, or `mha` |

Biases, nonlinear activations, and recurrent hidden states stay in floating point. Keep
`rnn_unroll: false` (default, cuDNN kernel) for models that you export.

Deep dive: [Supported layers](supported-layers.md) ·
[rnn_unroll explained](configuration-guide.md#rnn_unroll)

### Fold BatchNorm into convolutions

With `bn_fuse: true`, each convolution followed by a BatchNorm becomes one fused QAT layer. The
weight quantizer sees the folded weight, which is the weight deployed after export.

```yaml
pattern: "conv|linear|input|output"   # layer types to quantize; bn_fuse requires conv or groups
bn_fuse: true                         # fold each BatchNorm into the convolution before it
```

Deep dive: [Fused convolution and BatchNorm](supported-layers.md#fused-convolution-and-batchnorm) ·
[bn_fuse explained](configuration-guide.md#bn_fuse)

### Learn the quantization scales

During QAT, each quantizer learns its scale `s` as an `nn.Parameter`. The forward pass rounds to the
integer grid; the backward pass uses a straight-through estimator (STE).

```text
x_hat = round(clamp(x / s, q_min, q_max)) * s      # forward
d round(v) / dv = 1                                 # backward (STE)
```

The network adapts to the quantization noise during fine-tuning, which is why QAT recovers the
accuracy that PTQ loses at low bit widths.

Deep dive: [Fake quantization with learned scales](concepts.md#fake-quantization-with-learned-scales) ·
[QAT quantizer keys explained](configuration-guide.md#qat-quantizer-keys) (bits, polarity,
per-channel, symmetry)

### Use power-of-two scales with QMN

QMN stores tensors in **Qm.n fixed point**: every scale is `2^-n` and every zero point is 0, so
requantization becomes a bit shift. QMN requires QAT.

```yaml
act_symmetric: true               # QAT activation zero point fixed at 0; required by QMN activations
WeightSymmetric: true             # export weight zero point fixed at 0; required by QMN weights
quantization_type:                # scale format of weights and activations
  weights: qmn                    # power-of-two weight scales
  activations: qmn                # power-of-two activation scales
  qmn_rounding: mse               # how scales are rounded: mse, nearest, ceil, or floor
qmn_aware_training: true          # train with power-of-two scales in the forward pass
# or, instead of qmn_aware_training, recover accuracy after rounding:
# qmn_reconstruction:             # layer-wise weight reconstruction after rounding
#   method: adaquant              # adaround or adaquant
#   iters: 1000                   # optimization steps per layer
```

`export()` rounds and verifies every scale and writes `<model>_qmn_report.json` next to the model.

Deep dive: [QMN quantization](qmn-quantization.md) ·
[quantization_type](configuration-guide.md#quantization_type),
[qmn_aware_training](configuration-guide.md#qmn_aware_training), and
[qmn_reconstruction](configuration-guide.md#qmn_reconstruction) explained

### Share one scale between readers of a tensor

When several layers read the same tensor (for example the box and class branches of a detection
head), each layer learns its own input scale, but the ONNX graph quantizes the tensor once.
`share_activation_scales: true` ties those quantizers during QAT so that training and export agree.

```yaml
share_activation_scales: true     # one learned scale for layers reading the same tensor; set for training and export
```

Deep dive: [Share one scale between layers that read the same tensor](qmn-quantization.md#share-one-scale-between-layers-that-read-the-same-tensor) ·
[share_activation_scales explained](configuration-guide.md#share_activation_scales)

### Export to ONNX QDQ and calibrate

`export()` writes the learned QAT scales into the ONNX model and calibrates every other tensor;
`ptq_export()` calibrates every tensor. Both write a static and a dynamic-batch model.

```yaml
calib_path: calib_images/        # folder of calibration images or .npy files
data_source: imagenet            # coco: [0, 1] scaling only; other values: mean/std normalization
calibrate_method: MinMax         # how each tensor range is chosen: MinMax, Entropy, Percentile, or Distribution
fakequant_calibration: true      # QAT: calibrate the rest on the already fake-quantized graph
```

```python
adapter.export(model=qat_model, output_path="exports/model.onnx",
               mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
               keep_intermediates=True)       # keep the float and fake-quant graphs
print(adapter.export_artifacts)               # {"final": ..., "fp32": ..., "fakequant": ...}
```

Deep dive: [ONNX export and calibration](onnx-export.md) ·
[Calibration methods and tuning](onnx-export.md#calibration-methods-and-tuning) ·
[ONNX QDQ format](concepts.md#onnx-qdq-format) ·
[Export keys explained](configuration-guide.md#export-keys) ·
[Calibration tuning keys explained](configuration-guide.md#calibration-tuning-keys)

### Calibrate time-series models with NumPy data

Put `.npy` files in `calib_path`: Neutrino detects them and skips image preprocessing. Set
`img_size` and `export_img_size` to the sequence length.

```python
import numpy as np

np.save("calib_ts/calib_data.npy", X_train[:256].astype(np.float32))   # shape (N, c_in, seq_len)
adapter.update_config(calib_path="calib_ts/",     # folder holding calib_data.npy
                      data_source="ECG5000",      # required key; ignored for .npy data
                      img_size=140,               # tracing input = sequence length
                      export_img_size=140)        # ONNX input = sequence length
adapter.export(model=qat_model, output_path="exports/ts_model.onnx")
```

Deep dive: [NumPy calibration](onnx-export.md#numpy-calibration-for-time-series-and-other-tensors) ·
[Time-series tutorial](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-a-time-series-model.md) ·
[calib_path](configuration-guide.md#calib_path), [img_size](configuration-guide.md#img_size), and
[export_img_size](configuration-guide.md#export_img_size) explained

### Keep sensitive operators in floating point

`nodes_to_exclude` keeps ONNX nodes without a PyTorch module (for example operators of a detection
head) in floating point at export. Find the node names in a viewer such as Netron.

```yaml
nodes_to_exclude:                                  # ONNX nodes kept in floating point at export
  - /model.22/dfl/conv/Conv                        # DFL convolution of the YOLOv8 head
  - /model.22/dfl/Softmax                          # DFL softmax of the YOLOv8 head
op_types_to_quantize: ["Conv", "Gemm", "MatMul"]   # optional: quantize only these operator types
```

Deep dive: [Exclude nodes from quantization](onnx-export.md#exclude-nodes-from-quantization) ·
[nodes_to_exclude](configuration-guide.md#nodes_to_exclude) and
[op_types_to_quantize](configuration-guide.md#op_types_to_quantize) explained

### Save, resume, and export from checkpoints

Save the weights, the configuration, and the PyTorch-to-ONNX mappings together. Resume training or
export in another process with `qat_checkpoint`.

```python
torch.save({
    "state_dict": qat_model.state_dict(),
    "qat_config": adapter.pass_config(),          # configuration without export-only keys
    **adapter.get_mappings_for_checkpoint(),      # PyTorch-to-ONNX and bit-width maps
}, "checkpoints/qat_best.pth")

adapter = ModelAdapter(build_float_model(), config_dict="qat.yaml",
                       qat_checkpoint="checkpoints/qat_best.pth")   # reload weights, scales, config, mappings
qat_model = adapter.quantize()                    # QAT layers + trained weights and scales
```

Deep dive: [Checkpoints and ONNX mappings](checkpoints-and-mappings.md) ·
[qat_checkpoint](configuration-guide.md#qat_checkpoint) and
[ONNX mapping file paths](configuration-guide.md#onnx-mapping-file-paths) explained

### Find the layers that lose accuracy

`analyze()` runs the same samples through the float, PTQ, and QAT models and compares every layer.
The report names the worst layers and flags outliers such as heavy clipping or a sudden SQNR drop.

```python
report = adapter.analyze(fp32=float_model, ptq=float_model, qat=qat_model)
print(report.worst_layers("qat_vs_fp32", n=5))   # layers with the lowest SQNR
print(report.flags)                              # heavy_clipping, low_sqnr, export_mismatch, ...
```

| Comparison | Question it answers |
|------------|---------------------|
| `ptq_vs_fp32` | How much error does the PTQ model add? |
| `qat_vs_fp32` | How much error does the deployable QAT model have? |
| `fakequant_vs_fp32` | How much error did the QAT model have during training? |
| `qat_vs_fakequant` | Did the export keep what QAT learned? |

Deep dive: [Debug and analyze quantized models](debugging-tool.md) ·
[`neutrino.debug` reference](reference-api/neutrino-debug.md)

## Configuration cheat sheet

One configuration (Python dictionary, YAML, or JSON) drives layer selection, QAT, and export.
Values are merged in this order, a later source wins: library defaults, `config_dict`, keyword
arguments of `ModelAdapter(...)`, then `update_config(...)`.

### Keys you use on day one

Each key links to its meaning, example, and impact in
[Configuration keys explained](configuration-guide.md).

| Key | Stage | What it controls | Typical value |
|-----|-------|------------------|---------------|
| [`pattern`](configuration-guide.md#pattern) | Selection | Layer types to quantize | Keywords `conv`, `linear`, `input`, `output` joined with the pipe character |
| [`bn_fuse`](configuration-guide.md#bn_fuse) | Selection | Fold BatchNorm into convolutions | `true` |
| [`skip_modules`](configuration-guide.md#skip_modules) | Selection | Module paths kept in float | `[]` |
| [`wbits`](configuration-guide.md#wbits), [`abits`](configuration-guide.md#abits) | QAT | Global weight and activation bits | `8`, `8` |
| [`weight_channel_quant`](configuration-guide.md#weight_channel_quant) | QAT | Per-channel weight scales | `false` |
| [`act_symmetric`](configuration-guide.md#act_symmetric) | QAT | Symmetric (`true`) or asymmetric activations | `true` |
| [`input_layer_wbits`, `output_layer_wbits`](configuration-guide.md#input-and-output-layer-bit-widths) | QAT | Bits of the first and last layers | `8` |
| [`layer_quant_config`](configuration-guide.md#layer_quant_config) | QAT | Per-layer overrides | Generated by `generate_config()` |
| [`quantization_type`](configuration-guide.md#quantization_type) | QAT | `scale_offset` or power-of-two `qmn` scales | `scale_offset` |
| [`img_size`](configuration-guide.md#img_size), [`export_img_size`](configuration-guide.md#export_img_size) | QAT, export | Image side or sequence length | `224` |
| [`calib_path`](configuration-guide.md#calib_path) | Export | Calibration images or `.npy` files | `calib_images/` |
| [`data_source`](configuration-guide.md#data_source) | Export | Calibration preprocessing; **no default** | `imagenet` or `coco` |
| [`w_quant_bits`, `a_quant_bits`](configuration-guide.md#w_quant_bits-and-a_quant_bits) | Export | Default export bits, used in file names | `8`, `8` |
| [`per_channel`](configuration-guide.md#per_channel), [`ActivationSymmetric`](configuration-guide.md#activationsymmetric), [`WeightSymmetric`](configuration-guide.md#weightsymmetric) | Export | ONNX quantization format | `false`, `true`, `true` |
| [`nodes_to_exclude`](configuration-guide.md#nodes_to_exclude) | Export | ONNX nodes kept in float | `[]` |
| [`fakequant_calibration`](configuration-guide.md#fakequant_calibration) | Export | Calibrate on the fake-quantized graph | `false` |

`wbits` and `abits` set the QAT quantizers. `w_quant_bits` and `a_quant_bits` are the export
defaults for nodes without per-layer settings. See
[Two families of bit widths](configuration-guide.md#two-families-of-bit-widths).

Deep dive: [Configuration keys explained](configuration-guide.md) (meaning, example, and impact of
every key) · [Configuration reference](configuration.md) (types, defaults, and validation rules)

### Ready-to-use recipes

Copy a recipe, then adapt it. Every key is explained in
[Configuration keys explained](configuration-guide.md); to choose what to change for your goal,
see [Which keys to change for your goal](configuration-guide.md#which-keys-to-change-for-your-goal).

<details>
<summary><b>W8A8 image classifier (ImageNet preprocessing)</b></summary>

```yaml
pattern: "conv|linear|input|output"   # layer types to quantize, incl. first conv and classifier
bn_fuse: true                         # fold BatchNorm into the preceding convolution
img_size: 224                         # dummy input size used to trace the model
wbits: 8                              # QAT weight bits
abits: 8                              # QAT activation bits
export_img_size: 224                  # input size of the exported ONNX model
w_quant_bits: 8                       # default weight bits at export (and in the file name)
a_quant_bits: 8                       # default activation bits at export (and in the file name)
calib_path: calib_images/             # folder of calibration images
data_source: imagenet                 # calibration preprocessing: ImageNet mean/std; required
per_channel: false                    # one weight scale per tensor at export
ActivationSymmetric: true             # activation zero point fixed at 0 at export
WeightSymmetric: true                 # weight zero point fixed at 0 at export
```

</details>

<details>
<summary><b>W4A8 mixed precision with 8-bit input and output layers</b></summary>

```yaml
pattern: "conv|groups|linear|input|output"   # all convs incl. depthwise, linears, first and last layer
bn_fuse: true                         # fold BatchNorm into the preceding convolution
wbits: 4                              # QAT weight bits for the body of the network
abits: 8                              # QAT activation bits
weight_channel_quant: true            # one weight scale per output channel; helps at 4 bits
input_layer_wbits: 8                  # weight bits of the first layers
input_layer_abits: 8                  # activation bits of the first layers
output_layer_wbits: 8                 # weight bits of the layers producing the outputs
output_layer_abits: 8                 # activation bits of the layers producing the outputs
img_size: 224                         # dummy input size used to trace the model
export_img_size: 224                  # input size of the exported ONNX model
w_quant_bits: 4                       # default weight bits at export; matches wbits
a_quant_bits: 8                       # default activation bits at export; matches abits
calib_path: calib_images/             # folder of calibration images
data_source: imagenet                 # calibration preprocessing: ImageNet mean/std; required
```

</details>

<details>
<summary><b>YOLOv8 detector (COCO preprocessing)</b></summary>

```yaml
pattern: "conv|linear|input"          # convs, linears, and the first conv
bn_fuse: true                         # fold BatchNorm into the preceding convolution
skip_modules: ["model.22.dfl.conv"]   # DFL convolution stays in float
img_size: 320                         # dummy input size used to trace the model
wbits: 8                              # QAT weight bits
abits: 8                              # QAT activation bits
export_img_size: 320                  # input size of the exported ONNX model
w_quant_bits: 8                       # default weight bits at export (and in the file name)
a_quant_bits: 8                       # default activation bits at export (and in the file name)
calib_path: calib_images/             # folder of calibration images
data_source: coco                     # calibration preprocessing: [0, 1] scaling, no mean/std
per_channel: true                     # one weight scale per output channel at export
```

The examples repository ships a W8A16 QMN variant of this configuration with AdaQuant
reconstruction. Train with `amp=False` in Ultralytics when any layer uses 16 bits. See the
[YOLOv8 tutorial](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-a-yolov8-detector-with-qat.md).

</details>

<details>
<summary><b>Time-series model with Conv1d, LSTM, GRU, and attention</b></summary>

```yaml
pattern: "conv|linear|lstm|gru|rnn|attention|input|output"   # CNN, recurrent, attention, first and last layer
bn_fuse: true                 # fold BatchNorm1d into the preceding Conv1d
rnn_unroll: false             # native cuDNN kernel; required for a reliable ONNX export
img_size: 140                 # tracing input = sequence length
wbits: 8                      # QAT weight bits
abits: 8                      # QAT activation bits
export_img_size: 140          # ONNX input = sequence length
w_quant_bits: 8               # default weight bits at export (and in the file name)
a_quant_bits: 8               # default activation bits at export (and in the file name)
calib_path: calib_data/       # contains calib_data.npy, shape (N, c_in, seq_len)
data_source: ECG5000          # ignored for .npy data, but the key is required
```

</details>

<details>
<summary><b>QMN power-of-two scales</b></summary>

```yaml
pattern: "conv|linear|input|output"   # layer types to quantize, incl. first conv and classifier
bn_fuse: true                 # fold BatchNorm into the preceding convolution
wbits: 8                      # QAT weight bits
abits: 8                      # QAT activation bits
act_symmetric: true           # activation zero point 0; required for QMN activations
WeightSymmetric: true         # weight zero point 0 at export; required for QMN weights
reduce_range: false           # no 7-bit weights; required for QMN weights
calib_path: calib_images/     # calibration images; required for QMN activations
data_source: imagenet         # calibration preprocessing: ImageNet mean/std; required
quantization_type:            # scale format of weights and activations
  weights: qmn                # power-of-two weight scales
  activations: qmn            # power-of-two activation scales
  qmn_rounding: mse           # round each scale to the power of two with the lowest error
qmn_aware_training: true      # train with power-of-two scales in the forward pass
share_activation_scales: true # one learned scale for layers reading the same tensor
```

</details>

## Lessons from the field with the YOLOv8 detection head

Detection heads are the hardest part of a detector to quantize. The YOLOv8 example shows two
problems and how the examples repository solves them.

### Problem 1: one scale for class scores and pixel coordinates

<img src="images/yolov8-head-output-ranges.png" alt="YOLOv8 head output: class scores after Sigmoid, in the range 0 to 1, are concatenated with bounding-box values in pixels, in the range 0 to the image size" width="480">

The standard YOLOv8 output concatenates **class scores** in `[0, 1]` with **box coordinates** in
pixels (`0` to `640` or more). One INT8 scale covers the whole tensor and follows the largest
values, so the class scores fall below one quantization step and round to zero. Post-processing
then drops every box: the quantized model appears to detect nothing.

**Fix**: the example divides the box coordinates by the image size in the export forward pass, so
boxes and scores both lie in `[0, 1]`. Multiply the boxes by the image width and height after
inference.

### Problem 2: concatenated branches with different ranges

<img src="images/detection-head-concat-branches.png" alt="Detection head at three scales: class-score, objectness, and box-regression branches with different value ranges are concatenated, reshaped, and concatenated again" width="760">

At each detection scale, a head concatenates branches with very different ranges: Sigmoid class
scores, Sigmoid objectness, and raw box regression. PTQ gives the concatenated tensor **one** scale,
so the small-range branches keep only a few INT8 levels. The head has no learnable weights, so QAT
never trains it to absorb this noise.

| Configuration | Head precision | COCO mAP50-95 of the exported model (FP32: 28.5) |
|---------------|----------------|---------------------------------------------------|
| W4A8 | Float (FP32) | 23.7 |
| W4A8 | INT8 (PTQ on the head) | 19.3 |
| W8A8 | Float (FP32) | 27.1 |
| W8A8 | INT8 (PTQ on the head) | 24.6 |

YOLOv8n, 320x320 input. **Strategy**: keep the head in floating point for W4A8, and allow an INT8
head for W8A8 when the smaller drop is acceptable.

### Neutrino features that help with detection heads

- [`nodes_to_exclude`](configuration-guide.md#nodes_to_exclude) and
  [`skip_modules`](configuration-guide.md#skip_modules) keep head operators in float.
- [`output_layer_wbits` and `output_layer_abits`](configuration-guide.md#input-and-output-layer-bit-widths)
  give the final convolutions of the head more bits.
- [`share_activation_scales`](configuration-guide.md#share_activation_scales) gives the box and
  class branches one input scale.
- `analyze()` measures the SQNR of every head operator, including `Concat`: look for `sqnr_drop`
  and `low_sqnr` flags to find where the error starts.

Deep dive: [Why the detection head is normalized and kept in float](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-a-yolov8-detector-with-qat.md#why-the-detection-head-is-normalized-and-kept-in-float)

## Top gotchas and their fixes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `export()` fails with `KeyError: 'data_source'` | `data_source` has no default | Set `data_source: imagenet`, `coco`, or any name for `.npy` data. [Details](troubleshooting.md#data_source-is-missing) · [Key explained](configuration-guide.md#data_source) |
| 16-bit layers lose accuracy or the loss becomes NaN | Automatic mixed precision (AMP) runs the quantizers in FP16 or BF16 | Fine-tune in FP32; pass `amp=False` to Ultralytics. [Details](troubleshooting.md#16-bit-qat-and-automatic-mixed-precision-amp) |
| A 4-bit model fails to load or gives wrong results in ONNX Runtime | ONNX Runtime rewrites around `Clip` and `Relu` | Create the session with `**ort_session_kwargs(path)`. [Details](onnx-export.md#load-4-bit-models-in-onnx-runtime) |
| `NotImplementedError` with QMN in `ptq_export()` | QMN scales come from QAT | Use `quantize()` and `export()`. [Details](qmn-quantization.md#requirements-and-incompatibilities) |
| Wrong per-layer bit widths after switching models | `onnx_mappings/` of the previous model is reused | Use one `onnx_mapping_dir` per model, or `generate_onnx_bitwidth_mapping(force_regenerate=True)`. [Details](troubleshooting.md#wrong-per-layer-bit-widths-after-changing-the-model) · [Key explained](configuration-guide.md#onnx-mapping-file-paths) |
| First convolution or classifier not quantized | `input` or `output` is missing from `pattern` | Add `input` and `output` to `pattern`. [Details](troubleshooting.md#fewer-layers-quantized-than-expected) · [Key explained](configuration-guide.md#pattern) |
| A layer is quantized although `pattern` excludes it | Every layer in `layer_quant_config` is quantized | Remove the entry, or add the module to `skip_modules`. [Details](troubleshooting.md#a-layer-is-quantized-although-pattern-excludes-it) · [Key explained](configuration-guide.md#layer_quant_config) |
| ONNX accuracy lower than PyTorch QAT accuracy | Different preprocessing, or tensors calibrated on the float graph | Pass the training `mean` and `std`; try `fakequant_calibration: true`. [Details](troubleshooting.md#accuracy-problems) · [Key explained](configuration-guide.md#fakequant_calibration) |
| No dynamic-batch model on Windows | The dynamic export path uses `/` separators | Use the static model, export on Linux or macOS, or pass `onnx_model`. [Details](troubleshooting.md#dynamic-batch-model-is-missing) |
| LSTM, GRU, or attention export fails | Unrolled mode has limited ONNX export | Keep `rnn_unroll: false`. [Details](supported-layers.md#lstm-gru-and-rnn-layers) · [Key explained](configuration-guide.md#rnn_unroll) |

Deep dive: [Troubleshooting and FAQ](troubleshooting.md)

## API at a glance

Most programs only use `neutrino.ModelAdapter`.

| Call | What it does | Reference |
|------|--------------|-----------|
| `ModelAdapter(model, config_dict, **overrides)` | Wraps a float model with a dictionary, YAML, or JSON configuration | [ModelAdapter](reference-api/neutrino.md#modeladapter) |
| `adapter.generate_config(path)` | Writes a YAML file listing every quantizable layer | [generate_config](reference-api/neutrino.md#generate_config) |
| `adapter.quantize()` | Returns the QAT model with fake quantizers | [quantize](reference-api/neutrino.md#quantize) |
| `adapter.export(model, output_path, mean, std)` | Exports a QAT model to ONNX QDQ | [export](reference-api/neutrino.md#export) |
| `adapter.ptq_export(output_path)` | Exports a float model to ONNX QDQ with calibration only | [ptq_export](reference-api/neutrino.md#ptq_export) |
| `adapter.apply_qmn(mean, std)` | Rounds the learned scales to powers of two (called by `export()`) | [apply_qmn](reference-api/neutrino.md#apply_qmn) |
| `adapter.analyze(fp32, ptq, qat)` | Per-layer metrics of quantized models | [analyze](reference-api/neutrino.md#analyze) |
| `adapter.update_config(**kwargs)` | Changes configuration keys after creation | [update_config](reference-api/neutrino.md#update_config) |
| `adapter.pass_config()` | Configuration without export-only keys, for checkpoints | [pass_config](reference-api/neutrino.md#pass_config) |
| `adapter.get_mappings_for_checkpoint()` | ONNX mappings to store in a checkpoint | [get_mappings_for_checkpoint](reference-api/neutrino.md#get_mappings_for_checkpoint) |
| `neutrino.export.ort_session_kwargs(path)` | ONNX Runtime session options for 4-bit models | [ort_session_kwargs](reference-api/neutrino-export.md#ort_session_kwargs) |
| `neutrino.debug.analyze_onnx(...)` | Per-layer analysis of ONNX files without an adapter | [analyze_onnx](reference-api/neutrino-debug.md#analyze_onnx) |

Deep dive: [Reference API](reference-api/index.md)

## Where to go next

| Your role | Read next |
|-----------|-----------|
| **ML engineer**: train and tune quantized models | [Configuration keys explained](configuration-guide.md), [Layer selection and mixed precision](layer-selection.md), [timm tutorial](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/how-to-quantize-an-image-classifier-with-qat.md), [Debug and analyze quantized models](debugging-tool.md) |
| **Embedded engineer**: deploy on integer hardware | [ONNX export and calibration](onnx-export.md), [QMN quantization](qmn-quantization.md), [Export keys explained](configuration-guide.md#export-keys), [Supported layers](supported-layers.md) |
| **Contributor**: extend Neutrino | [Architecture](architecture.md), [Reference API](reference-api/index.md), [Checkpoints and ONNX mappings](checkpoints-and-mappings.md) |

### Documentation map

| Topic | Page |
|-------|------|
| Overview and positioning | [Introduction](introduction.md) |
| Install Neutrino | [Installation](installation.md) |
| Quantize a first model | [Quick start](quickstart.md) |
| QAT, PTQ, and QDQ explained | [Core concepts](concepts.md) |
| Internals and data flow | [Architecture](architecture.md) |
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
| Step-by-step examples | [Tutorials](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md) |
| Changes per version | [Release notes](https://github.com/STMicroelectronics/neutrino/blob/main/CHANGELOG.md) |

Parts of this documentation were created with the assistance of generative AI tools.
