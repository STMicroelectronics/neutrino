---
myst:
  html_meta:
    description: "Quick start for Neutrino: quantize a ResNet-18 with quantization-aware training (QAT) or post-training quantization (PTQ) and export an ONNX QDQ model."
---

# Quick start: quantize a first model with Neutrino

This page quantizes a torchvision ResNet-18 with Neutrino in two ways: **QAT** (fine-tuning, best
accuracy) and **PTQ** (no training, fastest). Both paths end with an ONNX QDQ model checked with
ONNX Runtime. For complete, runnable training scripts, see the
[Tutorials](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md).

## Prerequisites for the quick start

- Neutrino installed: see [Installation](installation.md).
- `torchvision` installed (`pip install torchvision`).
- A calibration folder `calib_images/` with representative RGB images (`.jpg`, `.png`, or `.bmp`),
  for example 100 to 500 images from the training set. Export uses the calibration images for
  tensors that have no learned scale.

## Quantization-aware training in four steps

```mermaid
sequenceDiagram
    participant U as Your script
    participant A as ModelAdapter
    participant T as Your training loop
    U->>A: ModelAdapter(model, config)
    U->>A: quantize()
    A-->>U: QAT model (fake-quantized layers)
    U->>T: fine-tune the QAT model
    T-->>U: trained QAT model
    U->>A: export(model, output_path, mean, std)
    A-->>U: path to the ONNX QDQ model
```

The sequence shows that Neutrino does not own the training loop: `quantize()` returns a regular
`nn.Module` that you train like the original model.

### Step 1: create the adapter

```python
import torch
from torchvision.models import resnet18, ResNet18_Weights
from neutrino import ModelAdapter

device = "cuda" if torch.cuda.is_available() else "cpu"
model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device)

config = {
    # Layer selection
    "pattern": "conv|linear|input|output",   # quantize convs, linears, first and last layer
    "bn_fuse": True,                          # fold BatchNorm into the preceding conv
    # QAT settings
    "img_size": 224,
    "wbits": 8,
    "abits": 8,
    # Export settings (required by export())
    "export_img_size": 224,
    "w_quant_bits": 8,
    "a_quant_bits": 8,
    "calib_path": "calib_images/",
    "data_source": "imagenet",                # ImageNet mean/std preprocessing for calibration
    "per_channel": False,
    "ActivationSymmetric": True,
    "WeightSymmetric": True,
}

adapter = ModelAdapter(model, config_dict=config)
```

The same settings can live in a YAML file: `ModelAdapter(model, config_dict="qat.yaml")`. See the
[Configuration reference](configuration.md).

### Step 2: insert fake quantization

```python
qat_model = adapter.quantize()
```

`quantize()` replaces each selected layer with its QAT counterpart (for example `nn.Conv2d` and the
following `nn.BatchNorm2d` become `QATConv2DBN`). `quantize()` also writes the PyTorch-to-ONNX
mapping files to `onnx_mappings/`. See [Checkpoints and ONNX mappings](checkpoints-and-mappings.md).

### Step 3: fine-tune in your training loop

```python
optimizer = torch.optim.SGD(qat_model.parameters(), lr=1e-3, momentum=0.9)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(10):
    qat_model.train()
    for images, labels in train_loader:          # your existing DataLoader
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(qat_model(images), labels)
        loss.backward()
        optimizer.step()
```

- Use a learning rate lower than for training from scratch, for example 1e-4 to 1e-3.
- The learned quantization scales are `nn.Parameter` objects, so the optimizer updates them with the
  weights.
- If any layer uses 16 bits, train in FP32: do not wrap the forward pass in `torch.autocast`, and
  disable AMP in trainers that enable it by default (for example `amp=False` in Ultralytics YOLO).
  See [16-bit QAT and automatic mixed precision (AMP)](troubleshooting.md#16-bit-qat-and-automatic-mixed-precision-amp).
- Save checkpoints with the mappings: see [Checkpoints and ONNX mappings](checkpoints-and-mappings.md).

### Step 4: export to ONNX QDQ

```python
onnx_path = adapter.export(
    model=qat_model,
    output_path="exports/resnet18_w8a8.onnx",
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
print(onnx_path)
```

Expected result:

- `exports/resnet18_w8a8.onnx`: static-batch ONNX QDQ model (input `input`, output `output`).
- `exports/dynamic_resnet18_w8a8.onnx`: dynamic-batch variant, written when the dynamic-batch
  PyTorch export succeeds.

## Post-training quantization in two steps

Use PTQ when fine-tuning is not possible. PTQ only needs the calibration images.

```python
model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()
adapter = ModelAdapter(model, config_dict=config)      # same config as above

adapter.generate_onnx_bitwidth_mapping()               # optional: enables per-layer bit widths
ptq_path = adapter.ptq_export(output_path="exports/resnet18_ptq_w8a8.onnx")
```

Expected result: `exports/resnet18_ptq_w8a8.onnx`, plus `exports/dynamic_resnet18_ptq_w8a8.onnx` when
the dynamic-batch export succeeds.

## Check the exported model with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
dummy = np.random.rand(1, 3, 224, 224).astype(np.float32)
logits = session.run(None, {input_name: dummy})[0]
print(logits.shape)   # (1, 1000)
```

For 4-bit models with a `Clip` or `Relu` in front of a quantizer, create the session with
`neutrino.export.ort_session_kwargs(path)`. See [ONNX export and calibration](onnx-export.md).

## Next steps

- Choose which layers to quantize and at which bit width:
  [Layer selection and mixed precision](layer-selection.md).
- Understand what stays in floating point: [Supported layers](supported-layers.md).
- Follow an end-to-end tutorial: [Tutorials](https://github.com/STMicroelectronics/neutrino-examples/blob/main/docs/tutorials/tutorials-index.md).
