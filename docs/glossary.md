---
myst:
  html_meta:
    description: "Glossary of the quantization terms used in the Neutrino documentation: QAT, PTQ, QDQ, QMN, scale, zero point, calibration, per-channel, mixed precision, and more."
---

# Glossary

Definitions of the terms used in the Neutrino documentation, in alphabetical order.

| Term | Definition |
|------|------------|
| **Activation** | The output tensor of a layer, used as the input of the next layer. Activation bit width is `abits`. |
| **Asymmetric quantization** | Quantization with a non-zero zero point, so that the integer range covers values not centered on zero. Selected with `act_symmetric: false` (QAT) or `ActivationSymmetric: false` (export). |
| **Bipolar / unipolar** | Signed (`bipolar`) or unsigned (`unipolar`) integer range. Set with `weight_polarity` and `act_polarity`. |
| **Bit width** | Number of bits of the integer representation. Notation **WxAy** means x-bit weights and y-bit activations, for example W8A8 or W4A8. |
| **Bit-width map** | The file `onnx_bitwidths.json` that stores the settings of each quantized layer, keyed by ONNX node name or `scope:<module path>`. See [Checkpoints and ONNX mappings](checkpoints-and-mappings.md). |
| **BatchNorm fusion (bn_fuse)** | Folding the BatchNorm parameters into the preceding convolution weight during QAT, so that the quantizer sees the deployed weight. Produces `QATConv2DBN` or `QATConv1DBN`. |
| **Calibration** | Running representative inputs through the float model to measure tensor ranges and derive scales. Neutrino reads images or `.npy` files from `calib_path`. |
| **Dynamic model** | The exported ONNX model with a dynamic batch dimension (`dynamic_` file-name prefix). |
| **Experiment folder** | The numbered folder `experiment_N/` created by each export under `out_dir`. |
| **Fake quantization** | Quantizing and immediately dequantizing a float tensor, so that training sees quantization error while computations stay in float. |
| **Fake-quant-aware calibration** | Calibration of the non-learned tensors on a graph where the learned layers are already fake-quantized (`fakequant_calibration: true`). |
| **Layer getter** | The Neutrino component that selects the layers to quantize from `pattern`, `skip_modules`, and `layer_quant_config`. |
| **Mixed precision** | Different bit widths for different layers, for example 8-bit input and output layers and 4-bit hidden layers. |
| **ModelAdapter** | The main Neutrino class. It wraps a PyTorch model and provides `quantize()`, `export()`, `ptq_export()`, and mapping management. |
| **ONNX** | Open Neural Network Exchange, an open file format for neural networks. |
| **ONNX Runtime** | The inference engine used by Neutrino to quantize (calibrate) and to validate exported models. |
| **Per-channel / per-tensor quantization** | One scale per output channel of a weight tensor, or one scale for the whole tensor. |
| **PTQ (post-training quantization)** | Quantization of a trained float model using calibration only, without retraining. Neutrino method: `ptq_export()`. |
| **QAT (quantization-aware training)** | Fine-tuning a model with fake quantization so that the weights adapt to quantization error. Neutrino methods: `quantize()` then `export()`. |
| **QDQ (QuantizeLinear / DequantizeLinear)** | The ONNX representation of a quantized model, in which quantized tensors pass through `QuantizeLinear` and `DequantizeLinear` nodes carrying the scale and zero point. |
| **QMN (Qm.n fixed point)** | Quantization with power-of-two scales (`2^-n`) and zero point 0, so that rescaling is a bit shift. See [QMN quantization](qmn-quantization.md). |
| **Scale** | The real-valued step between two consecutive integer levels: `x ≈ scale * (q - zero_point)`. |
| **Scope entry** | A `scope:<module path>` entry of the bit-width map that applies to every ONNX node of an LSTM, GRU, RNN, or MultiheadAttention module. |
| **SmoothQuant** | A PTQ technique that moves activation outliers into the weights before quantization (`smooth_quant: true`). Not compatible with QMN. |
| **Static model** | The exported ONNX model with a fixed batch size of 1. |
| **STE (straight-through estimator)** | Gradient approximation that treats rounding as the identity function during back-propagation. |
| **Symmetric quantization** | Quantization with zero point 0 and a range centered on zero. |
| **Zero point** | The integer that represents the real value 0. It is 0 for symmetric and QMN quantization. |
