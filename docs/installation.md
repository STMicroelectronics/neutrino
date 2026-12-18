---
myst:
  html_meta:
    description: "Install the Neutrino quantization library from source, check the tested Python, PyTorch, ONNX, and ONNX Runtime versions, and verify the installation."
---

# Installing Neutrino

This page lists the Neutrino 2.0.0 requirements and the installation steps on Linux, Windows, and
macOS.

## Software requirements

| Component | Supported versions | Tested in continuous integration |
|-----------|--------------------|----------------------------------|
| Python | 3.10, 3.11, 3.12 | 3.10 and 3.11 |
| PyTorch | `torch>=2.13.0` | 2.13.0 (with torchvision 0.28.0) |
| ONNX | `onnx>=1.22.0,<2.0.0` | 1.22.0 |
| ONNX Runtime | `onnxruntime>=1.20.0,<2.0.0` | 1.20.1 |
| NumPy | `numpy>=1.26.4` | Latest compatible |
| Other dependencies | PyYAML 6.0.3, easydict 1.13, ordered-set, SciPy, Matplotlib, tqdm | Installed automatically |

- **GPU**: optional. QAT runs on any device supported by PyTorch; a CUDA GPU shortens fine-tuning.
- **Pillow**: needed to calibrate with images. Install `Pillow` if your environment does not
  already provide it.
- **ONNX Runtime**: choose one of the `cpu` or `gpu` extras in a clean environment. The two
  distributions both provide `import onnxruntime` and must not be installed together.
  `requirements.txt` pins the CPU version; do not install it in the GPU environment.
- **ONNX model compatibility**: ONNX Runtime 1.20 supports models with IR version at most 10.
  ONNX 1.22 defaults to IR 13 when creating a model with `onnx.helper.make_model`; specify
  `ir_version=10` and a runtime-supported opset when creating models that use compatible features.
  Do not lower an existing model's IR version without checking its features.
- **Minimum ONNX Runtime version**: ONNX Runtime 1.19 and earlier lack the calibration API used
  by fake-quant-aware calibration.

## Install from source

1. Create and activate a virtual environment:

   ```bash
   python3.10 -m venv venv_neutrino
   source venv_neutrino/bin/activate      # Windows: venv_neutrino\Scripts\activate
   python -m pip install --upgrade pip
   ```

2. Install PyTorch for your platform by following the
   [PyTorch installation guide](https://pytorch.org/get-started/locally/). For the tested
   configuration:

   ```bash
   pip install torch==2.13.0 torchvision==0.28.0
   ```

3. Clone the repository and install Neutrino in editable mode:

   ```bash
   git clone https://github.com/STMicroelectronics/neutrino.git
   cd neutrino
   pip install -e ".[cpu]"
   ```

   For a separate CUDA inference environment, use `pip install -e ".[gpu]"` instead.

## Install optional extras

Neutrino declares optional dependency groups in `pyproject.toml`:

| Extra | Installs | Use it for |
|-------|----------|-----------|
| `cpu` | `onnxruntime>=1.20.0,<2.0.0` | CPU inference, calibration, and export (recommended) |
| `gpu` | `onnxruntime-gpu==1.20.2` | CUDA inference; use instead of `cpu` (there is no `onnxruntime-gpu` 1.20.1) |
| `timm` | `timm>=0.9.0` | Image classification models from timm |
| `ultralytics` | `ultralytics>=8.0.0` | YOLO detection models |
| `dev` | pytest, pytest-cov, black, isort, flake8, pylint, mypy, pre-commit | Contributing to Neutrino |
| `docs` | Sphinx, MyST-Parser | Building documentation locally |
| `all` | `cpu`, `dev`, `docs`, `timm`, and `ultralytics` | Full CPU development environment |

```bash
pip install -e ".[timm]"
pip install -e ".[cpu,dev]"
```

The examples repository pins specific versions of timm, Ultralytics, and tsai. Follow the
[Tutorials](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md)
when you use those frameworks.

## Verify the installation

Run the following snippet:

```python
import neutrino
from neutrino import ModelAdapter

print("Neutrino version:", neutrino.__version__)
print("ModelAdapter available:", ModelAdapter.__name__)
```

Expected result: the script prints the installed version and `ModelAdapter available: ModelAdapter`
without errors.

> **Note:** When you install from a source checkout, `neutrino.__version__` shows the value committed
> in `neutrino/__init__.py`. Release wheels set the version from the Git tag (for example `v2.0.0`).

## Build a wheel

Release wheels are built from the Git tag in continuous integration. To build a wheel locally:

```bash
pip install build
python -m build --wheel --sdist
```

- By default (`NEUTRINO_PURE_WHEEL=1`), the wheel contains pure Python sources.
- With `NEUTRINO_PURE_WHEEL=0` and Cython installed, the modules are compiled to native
  extensions. Without Cython, the build falls back to pure Python.

## Run the test suite

```bash
pip install -e ".[dev]"
pytest tests/ -m "not slow"
```

Tests marked `slow`, `integration`, or `gpu` can be selected or excluded with `-m`. See `pytest.ini`
for the marker list.

## Next steps

- Quantize a first model: [Quick start](quickstart.md).
- Learn the vocabulary: [Core concepts](concepts.md).
- Fix installation problems: [Troubleshooting and FAQ](troubleshooting.md).
