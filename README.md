# Neutrino

## Neural network quantization library for edge AI

**Version:** 2.0.0
**License:** See the [LICENSE](LICENSE.md)
**Author:** STMicroelectronics

Neutrino is a PyTorch library that quantizes neural networks for edge devices. It supports
**quantization-aware training (QAT)** and **post-training quantization (PTQ)** and exports standard
**ONNX QDQ** models.

```mermaid
flowchart TD
    A[Float PyTorch model] --> B["ModelAdapter(model, config)"]
    B --> C["quantize()"] --> D[Fine-tune in your training loop] --> E["export()"]
    B --> F["ptq_export()"]
    E --> G[ONNX QDQ model]
    F --> G
```

## Features

| Feature | Description |
|---------|-------------|
| **Quantization-aware training** | fake quantization of weights and activations with learned scales, in your own training loop |
| **Post-training quantization** | Calibration-only quantization, no training |
| **Broad layer support** | Conv1d, Conv2d, fused Conv+BatchNorm, Linear, LSTM, GRU, RNN, MultiheadAttention |
| **Mixed precision** | Global, per-layer (`layer_quant_config`), and input/output layer bit widths |
| **Power-of-two scales (QMN)** | Qm.n fixed-point weights and activations for shift-only rescaling |
| **ONNX QDQ export** | Learned scales transferred to ONNX; calibration with images or `.npy` data |
| **YAML configuration** | Reproducible runs; `generate_config()` lists every quantizable layer |
| **Framework integration** | Custom models, timm, Ultralytics YOLO, tsai, STM32 model zoo models |

## Installation

Requirements: Python 3.10 or later, PyTorch 2.13 or later (tested with 2.14.1), ONNX, and ONNX Runtime.

```bash
python3.10 -m venv venv_neutrino
source venv_neutrino/bin/activate
git clone https://github.com/STMicroelectronics/neutrino.git
cd neutrino
pip install --upgrade pip
pip install -e ".[cpu]"
```

See [Installation](docs/installation.md) for tested versions and optional extras.

## Quick start

```python
from torchvision.models import resnet18, ResNet18_Weights
from neutrino import ModelAdapter

model = resnet18(weights=ResNet18_Weights.DEFAULT).cuda()

adapter = ModelAdapter(model, config_dict={
    "pattern": "conv|linear|input|output",
    "bn_fuse": True,
    "img_size": 224,
    "wbits": 8,
    "abits": 8,
    "export_img_size": 224,
    "calib_path": "calib_images/",
    "data_source": "imagenet",
    "per_channel": False,
    "ActivationSymmetric": True,
    "WeightSymmetric": True,
})

qat_model = adapter.quantize()
# ... fine-tune qat_model with your training loop ...
adapter.export(model=qat_model, output_path="exports/resnet18_w8a8.onnx",
               mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

The full walkthrough, including PTQ, is in the [Quick start](docs/quickstart.md).

## Documentation

The user manual lives in [`docs/`](docs/) and is published on the ST Edge AI documentation site.

**Start here:** [Neutrino in action](docs/neutrino-in-action.md) is the one-page tour: a first
quantized model in five minutes, a day-one checklist, and a brief of every feature with links to
the pages below.

| Topic | Page |
|-------|------|
| Everything on one page | [Neutrino in action](docs/neutrino-in-action.md) |
| Overview and positioning | [Introduction](docs/introduction.md) |
| Install Neutrino | [Installation](docs/installation.md) |
| Quantize a first model | [Quick start](docs/quickstart.md) |
| QAT, PTQ, QDQ explained | [Core concepts](docs/concepts.md) |
| Internals and data flow | [Architecture](docs/architecture.md) |
| Every configuration key | [Configuration reference](docs/configuration.md) |
| What each key means and changes | [Configuration keys explained](docs/configuration-guide.md) |
| Choose layers and bit widths | [Layer selection and mixed precision](docs/layer-selection.md) |
| What is quantized per layer type | [Supported layers](docs/supported-layers.md) |
| Power-of-two scales | [QMN quantization](docs/qmn-quantization.md) |
| Export and calibration | [ONNX export and calibration](docs/onnx-export.md) |
| Find the layers that lose accuracy | [Debug and analyze quantized models](docs/debugging-tool.md) |
| Resume training, mapping files | [Checkpoints and ONNX mappings](docs/checkpoints-and-mappings.md) |
| Python API, module by module | [Reference API](docs/reference-api/index.md) |
| Errors and fixes | [Troubleshooting and FAQ](docs/troubleshooting.md) |
| Terms | [Glossary](docs/glossary.md) |
| Release history | [Changelog](CHANGELOG.md) |

Step-by-step tutorials (image classification, YOLOv8 detection, time series, PTQ) are in the
[Neutrino examples repository](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md).


## Coverage merge gate

Public and internal CI fail when total coverage is below 82% by default.
To override this threshold, set the Actions repository variable `COVERAGE_MIN`
under **Settings > Secrets and variables > Actions > Variables** to a number
without a percent sign (for example, `85`). Both workflows expose this value as
an environment variable. Local coverage commands also honor `COVERAGE_MIN`,
defaulting to `82` when it is unset.

To block merging, configure branch protection or a ruleset on each target branch
to require both Python 3.10 and 3.11 test checks:

- Public GitHub: `🧪 Test (Python 3.10)` and `🧪 Test (Python 3.11)`.
- Internal GitHub: `🧪 Tests (Python 3.10)` and `🧪 Tests (Python 3.11)`.

Use the checks from the workflow active on that GitHub instance. Restrict bypass
permissions if the gate must also apply to administrators. A failed workflow
alone does not prevent merging unless its checks are required.

## Repository structure

```text
neutrino/            # Library sources (ModelAdapter in model_adapter.py)
docs/                # User manual (published to the documentation site)
docs/reference-api/  # Reference API, one page per module (published)
tests/               # Unit and integration tests (pytest)
CHANGELOG.md         # Release notes (published)
LICENSE.md           # License (published)
DOCUMENTATION_GUIDE.md
```

## License

This project is licensed under the BSD 3-Clause License. See the [LICENSE](LICENSE.md) file for
details.

## Acknowledgments

- [PyTorch](https://pytorch.org/) - Deep learning framework
- [ONNX Runtime](https://onnxruntime.ai/) - High-performance inference
- [timm](https://github.com/huggingface/pytorch-image-models) - PyTorch image models
- [Ultralytics](https://ultralytics.com/) - YOLO implementation
- [tsai](https://github.com/timeseriesAI/tsai) - Time-series AI models
- The quantization research community for foundational QAT/PTQ techniques
