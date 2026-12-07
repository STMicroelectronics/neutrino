# Changelog

All notable changes to Neutrino are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Quantizers of layers that only run in eval mode (such as the DFL convolution of a YOLO head, which
  is bypassed while training) are now initialized by `quantize()`. Before, their scale stayed at the
  constructor value 1.0 in the training model and was averaged into the EMA copy, which degraded
  validation accuracy while the training loss looked fine.

- `share_activation_scales: true`: layers that read the same tensor (for example the box and class
  branches of a detection head) share one input quantizer during QAT, so the export no longer has to
  pick one of several learned scales for that tensor. See [QMN quantization](docs/qmn-quantization.md).
- `qmn_aware_training: true`: QAT trains with power-of-two scales in the forward pass (the learned
  scale rounded to the nearest power of two, straight-through gradient) for every quantizer of
  `qmn` layers, so the weights and the other scales adapt to the constraint. `apply_qmn()` rounds
  these quantizers with `nearest` and leaves the model output unchanged. See
  [QMN quantization](docs/qmn-quantization.md).
- `qmn_reconstruction` (`method: adaround` or `adaquant`): after QMN rounding, `apply_qmn()` (and so
  `export()`) can reconstruct the weights layer by layer against the unrounded QAT model on the
  calibration data, so the weights adapt to the power-of-two scales. AdaQuant can also move each QMN
  scale by one power of two. See [QMN quantization](docs/qmn-quantization.md).

### Changed

- Minimum dependency versions raised to `onnx>=1.16.1` (ONNX 1.16.0 crashes during shape inference
  on 16-bit Q/DQ graphs) and `onnxruntime>=1.20.0` (earlier versions lack the calibration API used by
  fake-quant-aware calibration).
- The `gpu` extra now pins `onnxruntime-gpu==1.20.2`; `onnxruntime-gpu` 1.20.1 was never published.
- Documentation now states that 16-bit QAT must be fine-tuned without automatic mixed precision
  (AMP), because FP16/BF16 cannot represent the 16-bit integer grid. Some trainers, such as
  Ultralytics YOLO, enable AMP by default. See
  [Troubleshooting](docs/troubleshooting.md#16-bit-qat-and-automatic-mixed-precision-amp).

## [2.0.0] - 2026-11-13

### Added

- `ModelAdapter.analyze()` and the `neutrino.debug` package for investigating quantization accuracy
  layer by layer. Analyze PyTorch models or ONNX files, compare float, fake-quant, and exported
  quantized models, and review metrics such as SQNR, error, and cosine similarity. Reports identify
  potential problem layers and are saved as `per_layer_metrics.json`. See the
  [debugging guide](docs/debugging-tool.md).
- Options to keep intermediate ONNX exports and inspect their paths with
  `ModelAdapter.export_artifacts`.
- `max_samples` and `seed` options for calibration-data loaders to select a reproducible random
  subset of samples.
- Options to save the ONNX Runtime graphs used during analysis for further inspection.
- A user guide and API reference covering installation, quick start, configuration, supported
  layers, export, troubleshooting, and other topics.

### Changed

- The project is now distributed under the BSD 3-Clause license. See [LICENSE.md](LICENSE.md).
- Documentation diagrams now use a top-down layout.

### Fixed

- QAT fake-quant ONNX exports now honor the trained clipping range for quantizers below 8 bits,
  including 4-bit quantizers.
- Corrected behavior when batch-normalization fusion is disabled and fixed issues in layer-by-layer
  debugging analysis.

## [1.1.9] - 2026-10-29

### Added

- QMN weight quantization (`quantization_type.weights: qmn`), globally or per layer: after QAT,
  weight scales are rounded to powers of two (`qmn_rounding`: `mse` (default), `nearest`, `ceil`,
  `floor`) by `ModelAdapter.apply_qmn()`, called automatically by `export()`. Layers left in float
  in PyTorch also get a power-of-two scale computed from their weights. See
  [QMN quantization](https://github.com/STMicroelectronics/neutrino/blob/main/docs/qmn-quantization.md).
- QMN activation quantization (`quantization_type.activations: qmn`): learned activation scales are
  rounded in PyTorch on the calibration data; the ONNX export rounds calibrated scales, ties
  shared-scale tensors (Split, Slice, Reshape, Transpose, Resize, MaxPool, ...) and picks the
  lowest-error candidate, rounds element-wise constants, and keeps Relu/Clip. Supported for
  Conv/Linear, fused Conv+BN, LSTM/GRU/RNN, and attention quantizers.
- Checked QMN exports: every QMN weight, activation, and constant is verified (power-of-two scale,
  zero point 0) and a `RuntimeError` is raised on failure; possible int32 bias overflow is reported;
  a `<model>_qmn_report.json` is written next to the model.
- `quantization_type` (`weights`, `activations`, `qmn_rounding`) in the global configuration, in
  `layer_quant_config`, and in the output of `generate_config()`.
- Layer map `scope:<module>` entries, so that LSTM/GRU/RNN and attention per-layer settings reach the
  ONNX export.
- `neutrino.export.ort_session_kwargs()` and `ORT_INT4_UNSAFE_REWRITES` to load 4-bit models with a
  Clip or Relu in front of a quantizer in ONNX Runtime.

### Changed

- Invalid values or unknown fields in `quantization_type` raise `ValueError`; a non-dictionary
  `quantization_type` raises `TypeError`.
- QMN constraints are enforced: QMN weights require `WeightSymmetric: true` and
  `reduce_range: false`; QMN activations require `act_symmetric: true` and `calib_path`; SmoothQuant
  and `ptq_export()` reject `qmn` settings.
- The wheel and sdist version now comes from the git tag.
- CI pins `onnx==1.16.1` and `onnxruntime==1.20.1` alongside `torch==2.5.0` and
  `torchvision==0.20.0`.

### Removed

- Example configurations at the repository root (`resnet18_qat.yaml`, `yolo_qat.yaml`,
  `sample_yolo.yaml`, `fcn_qat.yaml`, `inceptiontime_qat.yaml`, `mobilenetv2_100_qat.yaml`),
  `RESNET18_QAT_CONFIG.md`, and `scripts/identify_io_layers.py`. Use
  `adapter.generate_config('my_model.yaml')` to create a per-layer configuration for a model.

### Fixed

- Learned quantizer scales are kept after loading a QAT checkpoint even when the dummy forward pass
  during quantization failed and left the quantizers uninitialized.
- Per-layer `quantization_type` is kept in the ONNX bit-width map written during quantization.
- 4-bit exports with a Clip/Relu in front of a 4-bit quantizer: the export's own ONNX Runtime
  sessions no longer use the Clip/Relu + QuantizeLinear rewrites of ONNX Runtime, which crash on
  (Clip) or silently drop (Relu) INT4 nodes; the export warns about such models.

## [1.1.8] - 2026-10-23

### Added

- Per-layer QAT configuration through `layer_quant_config`, with partial overrides by module name,
  validation of module names and supported settings, and generated YAML configs listing quantizable
  layers and their defaults.
- Independent weight and activation bitwidth settings for graph input and output layers, with
  automatic endpoint detection and a helper script for identifying model I/O layers.
- Example QAT configurations and usage guidance for ResNet-18, MobileNetV2-100, FCN, InceptionTime,
  and YOLO models.

### Changed

- ONNX bitwidth mappings and export overrides now account for per-layer and input/output
  quantization settings, including pure PTQ export when a QAT model is unavailable.
- Calibration settings are validated before export, and a warning is emitted when the configured
  training image size is smaller than the export image size.
- CI workflows now use pinned CPU-only PyTorch versions and updated proxy/workflow conditions.

### Fixed

- Improved ONNX QDQ export calibration for downstream tensors, including graph outputs whose ranges
  were not present in the QAT overrides.

## [1.1.7] - 2026-10-23

### Changed

- Use default values for SKIP_LAYERS precisions during the export process.
- Remove the extra Add op (in the fake quant model) introduced by the Conv bias when BatchNorm
  follows it.
- Setting heads with different precisions during the export.

## [1.1.6] - 2026-10-21

### Added

- Per-layer quantization settings with `layer_quant_config` (`wbits`, `abits`, `weight_polarity`,
  `weight_channel_quant`, `act_polarity`, `act_symmetric`, `rnn_unroll`), with partial overrides by
  module name and validation against the modules of the model. See
  [Layer selection and mixed precision](https://github.com/STMicroelectronics/neutrino/blob/main/docs/layer-selection.md).
- `ModelAdapter.generate_config()`: writes a commented YAML configuration that lists every
  quantizable layer with its settings.
- Input and output layer bit widths with automatic endpoint detection: `input_layer_wbits`,
  `input_layer_abits`, `output_layer_wbits`, `output_layer_abits`, and a
  `scripts/identify_io_layers.py` helper.
- Example QAT configurations for ResNet-18, MobileNetV2-100, FCN, InceptionTime, and YOLO models.

### Changed

- ONNX bit-width mappings and export overrides take per-layer and input/output settings into
  account, including pure PTQ export when no QAT model is available; the export warns when the
  configuration overrides settings.
- Calibration settings are validated before export, and a warning is emitted when `img_size` is
  smaller than `export_img_size`.
- CI uses pinned CPU-only PyTorch versions.

### Fixed

- A middle layer could be treated as an input layer.

## [1.1.5] - 2026-08-24

### Added

- `fakequant_calibration` option: during QAT export, tensors without a learned scale are calibrated
  on a graph where the learned layers are already fake-quantized.
- `output_path` argument of `export()` and `ptq_export()`: writes the static model to an explicit
  path and the dynamic model next to it with a `dynamic_` prefix.

## [1.1.4] - 2026-08-04

### Added

- ONNX Runtime calibration and quantization options exposed in the configuration:
  `calibrate_method`, `calib_moving_average`, `calib_moving_average_constant`, `smooth_quant`,
  `smooth_quant_alpha`, `smooth_quant_folding`, `reduce_range`, and `op_types_to_quantize`.

### Changed

- Support for newer ONNX Runtime versions.
- Per-channel export handling updated.

## [1.1.3] - 2026-06-09

### Fixed

- Export no longer inserts an additional `Add` node.
- Export fixes and lint fixes.

### Changed

- Cython wheel build updated.

## [1.1.2] - 2026-03-20

### Changed

- Maintenance release; no functional change to the library.

## [1.1.1] - 2026-03-20

### Added

- Conv1d support (`QATConv1D`) and fused Conv1d + BatchNorm1d (`QATConv1DBN`).
- LSTM, GRU, and RNN support (`QATLSTM`, `QATGRU`, `QATRNN`) with wrapped and unrolled
  (`rnn_unroll`) modes.
- MultiheadAttention support (`QATMultiheadAttention`).
- Time-series calibration with `.npy` files during export.

## [1.1.0] - 2026-01-30

### Added

- `ModelAdapter` API with configuration, bit-width mapping, quantization, and export managers.
- PTQ export (`ptq_export()`).
- PyTorch-to-ONNX mapping generation and checkpoint helpers (`get_mappings_for_checkpoint()`,
  `load_mappings_from_checkpoint()`).

## [1.0.0] - 2025-10-29

### Added

- Initial release: quantization-aware training (LSQ) for Conv2d, Linear, and fused Conv2d + BatchNorm2d.
- ONNX QDQ export with calibration.
- 8-bit and 4-bit, per-channel and per-tensor, symmetric and asymmetric quantization.
- Support for timm and Ultralytics YOLO models.

[1.1.9]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.8...v1.1.9
[1.1.8]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.7...v1.1.8
[1.1.7]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.6...v1.1.7
[1.1.6]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.5...v1.1.6
[1.1.5]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.4...v1.1.5
[1.1.4]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.3...v1.1.4
[1.1.3]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.2...v1.1.3
[1.1.2]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/STMicroelectronics/neutrino/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/STMicroelectronics/neutrino/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/STMicroelectronics/neutrino/releases/tag/v1.0.0
