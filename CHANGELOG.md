# Changelog

All notable changes to Neutrino are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-18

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
- `ModelAdapter` configuration, bit-width mapping, quantization, and export APIs; PTQ export with
  `ptq_export()`; and checkpoint mapping helpers (`get_mappings_for_checkpoint()` and
  `load_mappings_from_checkpoint()`).
- Per-layer mixed-precision settings through `layer_quant_config`, with validated partial overrides
  for module names and settings including `wbits`, `abits`, `weight_polarity`,
  `weight_channel_quant`, `act_polarity`, `act_symmetric`, and `rnn_unroll`. Input/output bit-width
  options use automatically detected graph endpoints, and `ModelAdapter.generate_config()` creates
  a YAML file listing quantizable layers and defaults. `scope:<module>` mappings carry recurrent
  and attention layer settings through to ONNX export.
- QMN weight and activation quantization are configurable globally or per layer through
  `quantization_type` (`weights`, `activations`, and `qmn_rounding`). After QAT, weight scales can
  be rounded by `apply_qmn()` (also used by `export()`), including weights of layers left in float
  in PyTorch; `qmn_rounding` supports `mse` (default), `nearest`, `ceil`, and `floor`. Activation
  scales are calibrated in PyTorch and rounded in ONNX;
  shared-scale tensors across operations such as Split, Slice, Reshape, Transpose, Resize, and
  MaxPool are tied and the lowest-error candidate is selected, while element-wise constants are
  rounded and Relu/Clip are retained. The settings are available in `layer_quant_config` and
  generated configs. Supported quantizers include Conv/Linear, fused Conv+BN, recurrent layers, and
  attention.
- Checked QMN exports verify power-of-two scales and zero points of 0 for weights, activations, and
  constants, raise `RuntimeError` on verification failure, report possible int32 bias overflow, and
  write a `<model>_qmn_report.json` report.
- Configurable ONNX Runtime calibration and quantization through `calibrate_method`,
  `calib_moving_average`, `calib_moving_average_constant`, `smooth_quant`, `smooth_quant_alpha`,
  `smooth_quant_folding`, `reduce_range`, and `op_types_to_quantize`. `fakequant_calibration`
  calibrates tensors without learned scales after learned layers have been fake-quantized.
- Explicit `output_path` support in `export()` and `ptq_export()`; the dynamic model is written beside
  the static model with a `dynamic_` prefix. Time-series export calibration also supports `.npy`
  files.
- Quantizer support for Conv1d and fused Conv1d+BatchNorm1d, LSTM/GRU/RNN (wrapped or unrolled with
  `rnn_unroll`), and MultiheadAttention. Core quantization coverage includes Conv2d, Linear,
  fused Conv2d+BatchNorm2d, timm and Ultralytics YOLO models, and 8-bit/4-bit, per-channel or
  per-tensor, symmetric or asymmetric quantization.
- `neutrino.export.ort_session_kwargs()` and `ORT_INT4_UNSAFE_REWRITES` for loading 4-bit models
  with ONNX Runtime when a Clip or Relu precedes a 4-bit quantizer.

### Changed

- Unrolled LSTM / GRU / RNN (`rnn_unroll: true`) are now fully integer: QAT fake-quantizes every
  activation of the cell (projections, gates, products, hidden and cell states) with its own learned
  scale, matching what ONNX Runtime quantizes in the exported graph, and the export carries all of
  these scales into the QDQ model. Before, none of the unrolled layer's learned scales reached the
  export (the Gemm nodes were named differently in the float and fake-quant graphs) and ONNX Runtime
  calibrated them instead. Unrolled checkpoints saved before this change must be retrained.
- The input projection of unrolled layers is computed once per layer instead of once per time step.
- PTQ of LSTM / GRU / RNN stores `W` and `R` with the layer's weight type instead of the activation type
  (ONNX Runtime has no QDQ handler for these nodes): 4-bit instead of 8-bit weights for W4A8, 8-bit
  instead of 16-bit for W8A16. PTQ results of these layers change.
- Minimum PyTorch version raised to `torch>=2.13.0`.
- ONNX exports now explicitly use the legacy TorchScript exporter (`dynamo=False`), which newer
  PyTorch versions no longer select by default. `onnxscript` is not required for export.
- Per-layer and input/output bit-width settings are honored by ONNX mappings and export overrides,
  including pure PTQ export when no QAT model is available; exports warn when configuration
  overrides apply. Calibration settings are validated, and a warning is emitted when the training
  image size is smaller than the export image size.
- `quantization_type` rejects unknown fields or invalid values with `ValueError` and non-dictionary
  values with `TypeError`. QMN weights require `WeightSymmetric: true` and `reduce_range: false`;
  QMN activations require `act_symmetric: true` and `calib_path`. SmoothQuant and `ptq_export()`
  reject QMN settings.
- ONNX Runtime calibration/export compatibility and per-channel export handling were updated.
  `SKIP_LAYERS` use default precision values when omitted, and export supports heads with different
  precisions.
- Minimum dependency versions raised to `onnx>=1.22.0` and `onnxruntime>=1.20.0` (earlier
  ONNX Runtime versions lack the calibration API used by fake-quant-aware calibration).
  ONNX Runtime 1.20 supports IR version 10 or lower; ONNX 1.22 model creation defaults to IR 13.
- The `gpu` extra now pins `onnxruntime-gpu==1.20.2`; `onnxruntime-gpu` 1.20.1 was never published.
- Documentation now states that 16-bit QAT must be fine-tuned without automatic mixed precision
  (AMP), because FP16/BF16 cannot represent the 16-bit integer grid. Some trainers, such as
  Ultralytics YOLO, enable AMP by default. See
  [Troubleshooting](docs/troubleshooting.md#16-bit-qat-and-automatic-mixed-precision-amp).
- The project is now distributed under the BSD 3-Clause license. See [LICENSE.md](LICENSE.md).
- Documentation diagrams now use a top-down layout.
- The wheel and source distribution version comes from the git tag. CI uses pinned CPU-only PyTorch
  and ONNX dependencies; the Cython wheel build and workflow proxy/condition handling were updated.

### Fixed

- 4-bit weights (`w_quant_bits: 4`, e.g. W4A8 and W4A16) export with ONNX Runtime 1.20 and onnx 1.22.
  ONNX Runtime found no INT4 numpy types there and stopped with "Quantized weights ... must be 8-bit
  before packing as 4-bit values"; `neutrino.export` now registers them. See
  [ONNX export](docs/onnx-export.md#4-bit-weights-with-onnx-runtime-120-and-onnx-122).
- A learned activation scale on the output of a Transpose / Reshape / Gather / Slice / ... is no longer
  replaced by ONNX Runtime with the calibrated scale of the op's input (e.g. the input of a wrapped
  LSTM reached through a Transpose).
- The biases of ONNX LSTM / GRU / RNN nodes (wrapped mode) stay FP32 in the QAT export, as in QAT;
  ONNX Runtime quantized them to 8 bits.
- BatchNorm is only fused into a convolution that it directly normalizes (one producer, one
  consumer); a BatchNorm after a concatenation of convolution branches (tsai InceptionTime) is no
  longer fused into the last branch.
- RNN-first models whose input is channel-first (tsai: `(batch, c_in, seq_len)`) get a correctly
  shaped dummy input for graph parsing and export.
- 16-bit activation exports (e.g. W8A16) of LSTM / GRU / RNN models: the RNN scale extraction kept
  zero points as int32 (rejected by the 16-bit export), and hidden RNN layer outputs were requested as
  8-bit although the next layer reads them as 16-bit inputs.
- Symmetric activation quantizers use `|s|` as scale: a 16-bit scale (~1e-4) that an Adam step pushes
  below zero recovers instead of being clamped to 1e-8 (which dropped an unrolled GRU from 87 % to 35 %
  accuracy within one QAT epoch).
- When two layers learned different scales on both sides of a Transpose / MaxPool / Gather / ... ,
  the export requests the input's scale on the whole chain (what ONNX Runtime uses anyway); 16-bit
  exports rejected the model before (e.g. tsai InceptionTime W8A16).
- Graph analysis with the legacy (`torch.jit`) backend now supports models whose outputs are
  nested dicts, lists, or tuples (for example `{"boxes": Tensor, "feats": [Tensor, ...]}`). If
  tracing fails, the model is traced again with its outputs flattened to a tuple of tensors. The
  traced operations are unchanged.
- Learned quantizer scales are preserved when loading a QAT checkpoint even if quantization's dummy
  forward pass failed and left quantizers uninitialized. Per-layer `quantization_type` is also
  retained in the ONNX bit-width map.
- Fixed ONNX QDQ calibration for downstream tensors, including graph outputs missing ranges from
  QAT overrides, and corrected graph endpoint detection that could classify a middle layer as an
  input.
- Fake-quant and ONNX exports no longer insert an unnecessary `Add` node, including one introduced
  by Conv bias when BatchNorm follows it.
- For INT4 exports with Clip or Relu before a 4-bit quantizer, the export's own ONNX Runtime
  sessions avoid the Clip/Relu + QuantizeLinear rewrites that can crash on Clip or silently drop
  INT4 nodes on Relu; the export warns when such models are present.
- QAT fake-quant ONNX exports now honor the trained clipping range for quantizers below 8 bits,
  including 4-bit quantizers.
- Corrected behavior when batch-normalization fusion is disabled and fixed issues in layer-by-layer
  debugging analysis.

### Removed

- Repository-root example configurations (`resnet18_qat.yaml`, `yolo_qat.yaml`, `sample_yolo.yaml`,
  `fcn_qat.yaml`, `inceptiontime_qat.yaml`, and `mobilenetv2_100_qat.yaml`),
  `RESNET18_QAT_CONFIG.md`, and `scripts/identify_io_layers.py`. Use
  `adapter.generate_config('my_model.yaml')` to create a per-layer configuration instead.
