---
myst:
  html_meta:
    description: "Troubleshooting and FAQ for Neutrino: configuration errors, missing calibration data, export failures, stale ONNX mappings, ONNX Runtime 4-bit loading errors, low accuracy after QAT, and frequently asked questions."
---

# Troubleshooting and FAQ

This page lists common Neutrino errors with their cause and fix, followed by frequently asked
questions. Error messages are quoted as Neutrino 1.1.18 prints them.

## Configuration errors

### bn_fuse requires conv or groups

- **Message**: `ValueError: bn_fuse=True requires pattern to include 'conv' or 'groups'`
- **Cause**: `bn_fuse: true` with a `pattern` that has no `conv` or `groups` keyword.
- **Fix**: add `conv` to `pattern`, or set `bn_fuse: false`.

### Unknown layer_quant_config module

- **Message**: `ValueError: Unknown layer_quant_config module: '<name>'`
- **Cause**: the key is not an exact path from `model.named_modules()`.
- **Fix**: print `[name for name, _ in model.named_modules()]`, or generate the list with
  `adapter.generate_config("qat.yaml")`. Use the path of the convolution for fused Conv+BatchNorm.

### Layer is not quantizable

- **Message**: `ValueError: Layer '<name>' is not quantizable by Neutrino`
- **Cause**: the module is not Conv1d, Conv2d, Linear, LSTM, GRU, RNN, or MultiheadAttention.
- **Fix**: remove the entry, or point it to the quantizable child module.

### Unsupported per-layer keys

- **Message**: `ValueError: Unsupported layer_quant_config keys for '<name>': [...]`
- **Fix**: use only `wbits`, `abits`, `weight_polarity`, `weight_channel_quant`, `act_polarity`,
  `act_symmetric`, `rnn_unroll`, `quantization_type`, `method`. Export keys such as `w_quant_bits`
  are global only.

### Invalid calibrate_method

- **Message**: `ValueError: Invalid calibrate_method '<value>'; expected one of: MinMax, Entropy, Percentile, Distribution`
- **Fix**: use one of the listed values (case-insensitive).

## Layer selection problems

### Fewer layers quantized than expected

- **Cause 1**: the layer type keyword is missing from `pattern` (for example `lstm` or `attention`).
- **Cause 2**: without `input`, the first convolution is skipped; without `output`, the last Linear is
  skipped. "First" and "last" follow `model.named_modules()` order.
- **Cause 3**: grouped or depthwise convolutions need `groups` in `pattern`.
- **Cause 4**: the module is in `skip_modules`.
- **Fix**: list the QAT layers after `quantize()`:

  ```python
  print([n for n, m in qat_model.named_modules() if type(m).__name__.startswith("QAT")])
  ```

  See [Layer selection and mixed precision](layer-selection.md).

### A layer is quantized although pattern excludes it

- **Cause**: the layer is listed in `layer_quant_config` (for example in a file from
  `generate_config()`). Listed layers are always quantized.
- **Fix**: remove the entry, or add the module to `skip_modules`.

## Export and calibration errors

### data_source is missing

- **Message**: `KeyError: 'data_source'` during `export()`, or
  `ValueError: Missing required config keys: ['data_source']` during `ptq_export()`.
- **Fix**: set `data_source` (`imagenet`, `coco`, or any name for `.npy` data).

### Calibration data not found

- **Messages**: `FileNotFoundError: Calibration path not found: <path>`,
  `ValueError: No calibration images or .npy files in <path>`,
  `ValueError: No valid images found in <path>`.
- **Fix**: point `calib_path` to a folder that contains `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.npy`
  files. Hidden files (starting with `.`) are ignored.

### Shape mismatch during export

- **Cause**: the dummy input built from `export_img_size` does not match the model input, for example
  a non-square image, a multi-input model, or a time-series model whose sequence length differs from
  `export_img_size`.
- **Fix**: set `export_img_size` (and `img_size`) to the real input size, or export the float graphs
  yourself and pass them with `export(onnx_model=[static_path, dynamic_path])`. See
  [ONNX export and calibration](onnx-export.md#reuse-pre-exported-onnx-graphs).

### img_size smaller than export_img_size

- **Message**: warning `img_size (<a>) is smaller than export_img_size (<b>); img_size is expected to be greater than or equal to export_img_size`
- **Fix**: use the same value for both, or a larger `img_size`.

### Dynamic-batch model is missing

- **Cause**: the dynamic-batch PyTorch export failed (the log shows `Error during ONNX export`). In
  Neutrino 1.1.18 the dynamic export path is built with `/` separators, so on Windows the dynamic
  model can be skipped.
- **Fix**: use the static model, run the export on Linux or macOS, or export both float graphs
  yourself and pass them with `onnx_model`.

### ONNX Runtime fails to load a 4-bit model

- **Message**: `Unexpected data type for QuantizeLinear input y_zero_point of 22/21`, or a 4-bit model
  that produces wrong results in ONNX Runtime.
- **Cause**: ONNX Runtime graph rewrites mishandle a `Clip` or `Relu` in front of a 4-bit
  `QuantizeLinear`.
- **Fix**: create the session with `**neutrino.export.ort_session_kwargs(path)`. See
  [ONNX export and calibration](onnx-export.md#load-4-bit-models-in-onnx-runtime).

### 2-bit and 16-bit export errors

- **Message**: `neutrino.export.precision.ExportPrecisionError: ...`, for example
  `Invalid 16-bit scale for 'onnx::Conv_2062'`.
- **Cause and fix**: see the error table in
  [ONNX export and calibration](onnx-export.md#2-bit-and-16-bit-export-errors).

### QMN errors

QMN has dedicated requirements (`act_symmetric: true`, `WeightSymmetric: true`,
`reduce_range: false`, calibration data, no SmoothQuant, no PTQ). See the error table in
[QMN quantization](qmn-quantization.md#requirements-and-incompatibilities).

## Mapping and checkpoint problems

### Wrong per-layer bit widths after changing the model

- **Cause**: `onnx_mappings/onnx_map_from_modules.json` from a previous model is reused (the
  PyTorch-to-ONNX names are cached).
- **Fix**: use one `onnx_mapping_dir` per model, delete the folder, or call
  `adapter.generate_onnx_bitwidth_mapping(force_regenerate=True)`.

### Checkpoint does not load

- **Message**: `RuntimeError: Error(s) in loading state_dict ... Missing key(s) ... Unexpected key(s)`
- **Cause**: the QAT layers built from the current configuration differ from the checkpoint (for
  example a different `pattern`, `bn_fuse`, or `rnn_unroll`).
- **Fix**: save `qat_config=adapter.pass_config()` in the checkpoint (it is merged on resume), and
  quantize the same float architecture. See [Checkpoints and ONNX mappings](checkpoints-and-mappings.md).

## Accuracy problems

| Symptom | Things to try |
|---------|---------------|
| Accuracy drops right after `quantize()` | Normal before fine-tuning; evaluate after a few epochs of QAT |
| Accuracy stays low after QAT | Lower learning rate (1e-4 to 1e-3), more epochs, start from W8A8 |
| 4-bit weights lose too much | Keep input and output layers at 8 bits (`input_layer_wbits`, `output_layer_wbits`), use `weight_channel_quant: true` |
| ONNX accuracy lower than PyTorch QAT accuracy | Same `mean`/`std` and `data_source` as training; try `fakequant_calibration: true`; check `nodes_to_exclude` for sensitive heads |
| Detection model loses all detections after export | Quantize the detection head carefully or keep it in float; see the YOLOv8 tutorial in the [Tutorials](https://github.com/STMicroelectronics/neutrino_examples/blob/main/docs/tutorials/tutorials-index.md) |
| 16-bit layers lose accuracy, the loss becomes NaN, or the exported model's accuracy differs from the accuracy measured during training | Disable automatic mixed precision (AMP) during QAT; see [16-bit QAT and automatic mixed precision (AMP)](#16-bit-qat-and-automatic-mixed-precision-amp) |

## Considerations and possible issues

### High-level guidance

- Use the fine-tune hyperparameter configuration for the best accuracy recovery.
- Neutrino fits best on models dominated by Conv and Linear layers.
- 5 to 10 epochs of QAT typically improve the accuracy, depending on the data size.

### If a large accuracy drop happens

- **BatchNorm fusion**: first try without BN fusion (`bn_fuse: false`). If the accuracy is good, test
  with BN fusion.
- **Fixed parameters**: avoid quantizing fixed (non-learnable) parameters, especially in the heads.
- **Small values**: layers with very small values can lead to zero values after quantization, in
  both QAT and PTQ.
- **1x1 convolutions**: quantizing many 1x1 convolution layers can degrade the accuracy.
- **Concatenation**: a `Concat` of tensors with very different ranges creates significant rounding
  issues.

### If errors occur

Possible causes:

- Layers that are not supported. See [Supported layers](supported-layers.md).
- Graph tracing issues.
- Layer naming mismatch. See [Layer selection and mixed precision](layer-selection.md).

### Accuracy becomes NaN or diverges

Reduce the learning rate and the weight decay. If any layer uses 16 bits, also check that AMP is
disabled; see [16-bit QAT and automatic mixed precision (AMP)](#16-bit-qat-and-automatic-mixed-precision-amp).

### 16-bit QAT and automatic mixed precision (AMP)

Fine-tune in FP32 when any layer uses 16-bit weights or activations (`wbits`/`abits`, the
`input_layer_*`/`output_layer_*` keys, or a `layer_quant_config` entry set to `16`). Disable
automatic mixed precision (`torch.autocast` with FP16 or BF16) for the whole QAT run, including
validation during training. Neutrino does not own the training loop and cannot turn AMP off for
you. Some trainers enable it by default, for example Ultralytics YOLO (`amp=True`; pass
`amp=False`). AMP is unrelated to Neutrino's per-layer mixed precision (different bit widths per
layer), which is safe to use.

- **Cause**: with AMP, activations reach the fake quantizers in FP16 or BF16, and the quantizer
  computes `x / s`, the clamp, and the rounding in that type. FP16 represents every integer only up
  to 2048 and BF16 only up to 256, but the 16-bit grid goes up to 32767 (signed) or 65535
  (unsigned). The values are therefore snapped to a coarser grid before rounding: above 32768,
  representable FP16 values are 32 apart and BF16 values 256 apart. The layer trains with far
  fewer levels than 16 bits. Unsigned codes near 65535 also exceed the FP16 maximum (65504) and
  become `inf`.
- **Symptoms**: no error is raised. Accuracy is lower than 16 bits should give, the loss becomes
  NaN, or the exported ONNX model, which ONNX Runtime evaluates in FP32 on the full 16-bit grid,
  does not reproduce the accuracy measured during training.
- **Fix**: disable AMP and retrain. 2-, 4-, and 8-bit quantizers are not affected, because their
  integer ranges fit exactly in FP16 and BF16.

### Export of unrolled LSTM, GRU, RNN, and attention

The ONNX export of the unrolled version of LSTM, GRU, RNN, and MultiheadAttention layers is limited.
Use wrapped mode (`rnn_unroll: false`) for models that you export. See
[Supported layers](supported-layers.md#lstm-gru-and-rnn-layers).

## Frequently asked questions

### Does Neutrino run integer inference in PyTorch?

No. Neutrino simulates quantization (fake quantization) in PyTorch. Integer inference runs on the
exported ONNX QDQ model, in ONNX Runtime or in your deployment tool chain.

### Can I keep my own training loop?

Yes. `quantize()` returns a regular `nn.Module`. Train it with your optimizer, scheduler, data
loaders, and distributed setup.

### What is the difference between wbits and w_quant_bits?

`wbits` / `abits` set the QAT quantizers (globally or per layer). `w_quant_bits` / `a_quant_bits` are
the export defaults for nodes without per-layer settings, and appear in the output file names.

### Can I export a time-series model?

Yes. Put `.npy` calibration data in `calib_path` and set `img_size` and `export_img_size` to the
sequence length. See [ONNX export and calibration](onnx-export.md#numpy-calibration-for-time-series-and-other-tensors).

### Can I use QMN with PTQ?

No. QMN scales are rounded from QAT-learned scales; `ptq_export()` raises `NotImplementedError`.

### Which layers stay in floating point?

Biases, BatchNorm parameters, nonlinear activations, and recurrent states. See
[Supported layers](supported-layers.md#what-neutrino-never-quantizes-during-qat).

### How do I report a problem?

Open an issue in the Neutrino repository with the Neutrino, PyTorch, ONNX, and ONNX Runtime versions,
your configuration file, and the full error message.
