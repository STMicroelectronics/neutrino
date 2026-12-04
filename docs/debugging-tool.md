---
myst:
  html_meta:
    description: "Analyze quantized Neutrino models layer by layer: ModelAdapter.analyze(), the four comparisons between FP32, PTQ, QAT fake-quant and QAT final QDQ models, per-layer SQNR, MSE, error and cosine metrics, activation ranges, outlier flags, and the per_layer_metrics.json report."
---

# Debug and analyze quantized models

`ModelAdapter.analyze()` finds the layers that lose accuracy when a model is quantized. It runs the
same samples through a float model and its quantized variants, compares the output of every layer,
and writes the results to `per_layer_metrics.json`. This page describes the inputs, the four
comparisons, the metrics, the outlier rules, and the report.

## What is compared

Up to four ONNX models take part:

| Model | Key | Where it comes from |
|-------|-----|---------------------|
| Float model | `fp32` | The original model (ONNX file or PyTorch model) |
| PTQ QDQ model | `ptq` | `ptq_export()` of the float model |
| QAT final QDQ model | `qat` | `export()` of the QAT model |
| QAT fake-quant model | `qat_fakequant` | The graph that `export()` reads the learned scales from |

and four comparisons of a model against a reference:

| Comparison | Question it answers |
|------------|---------------------|
| `ptq_vs_fp32` | How much error does the PTQ model add? |
| `qat_vs_fp32` | How much error does the deployable QAT model have? |
| `qat_vs_fakequant` | Did the export keep what QAT learned? (export fidelity) |
| `fakequant_vs_fp32` | How much error did the QAT model have at training time? |

Read the last three together. `fakequant_vs_fp32` is the best the QAT export can reach,
`qat_vs_fp32` is what you get, and `qat_vs_fakequant` explains the gap. A low SQNR at a layer in
`qat_vs_fakequant` points to an export problem, for example a learned scale that did not reach the
final model, and not to a training problem.

A comparison runs when both of its models are available. Otherwise it is skipped and the reason is
written to `run_meta.comparisons_skipped`.

## Quick start

```python
from neutrino import ModelAdapter

adapter = ModelAdapter(float_model, config_dict="qat.yaml")
qat_model = adapter.quantize()
# ... train qat_model ...

report = adapter.analyze(fp32=float_model, ptq=float_model, qat=qat_model)

print(report.path)                                   # debug_outputs/analysis_1/per_layer_metrics.json
print(report.summary()["mean_sqnr_db"])
print(report.worst_layers("qat_vs_fp32", n=5))
print(report.flags)                                  # outliers
```

The models are exported on copies, so `float_model`, `qat_model`, and the adapter are not changed
(`adapter.export_artifacts` still lists the files of your last own export).
The export settings (`calib_path`, `export_img_size`, `data_source`, ...) come from the adapter's
configuration, as for `export()`.

## Inputs

`fp32`, `ptq`, and `qat` each take an ONNX file path or a loaded PyTorch model. `True` means the
adapter's own model. `qat_fakequant` takes an ONNX file path.

| Argument | PyTorch model | ONNX path |
|----------|---------------|-----------|
| `fp32` | Exported to a float ONNX graph | Used as is |
| `ptq` | A **float** model, exported with `ptq_export()` | A PTQ QDQ model |
| `qat` | A **QAT** model, exported with `export()`; this also gives the fake-quant model and the final model | A QAT final QDQ model |
| `qat_fakequant` | n/a | A QAT fake-quant model. Needed for the fake-quant comparisons when `qat` is a path |

Examples:

```python
# Only PTQ, from a model
adapter.analyze(ptq=float_model)

# Only ONNX files, nothing is exported
adapter.analyze(fp32="fp32.onnx", ptq="ptq.onnx", qat="qat.onnx", qat_fakequant="qat_fq.onnx")

# A QAT model against an ONNX float reference; only some comparisons
adapter.analyze(fp32="fp32.onnx", qat=qat_model, comparisons=["qat_vs_fp32", "qat_vs_fakequant"])
```

The float reference is chosen in this order:

1. `fp32`, when given.
2. The float graph of the PTQ export, when `ptq` is a model. It has the weights of the model you
   passed.
3. The float graph of the QAT export, when `qat` is a model. It holds the **QAT** weights: it does
   not include the change that QAT made to the weights. A warning is logged; pass `fp32` to compare
   with the original model.

Without a float reference, only `qat_vs_fakequant` can run. Passing a QAT model as `ptq`, or a float
model as `qat`, raises `ValueError`.

`ptq_export()` does not support `quantization_type = qmn`. With a QMN configuration, a `ptq` model is
not exported: `ptq_vs_fp32` is skipped with that reason in `run_meta.comparisons_skipped` (a warning is
logged), and the other comparisons still run. A PTQ ONNX file passed as `ptq` is used as usual.

### Calibration data

`calib_data` is the data the models run on: a folder, an array whose first axis indexes the samples,
or a list of arrays. By default it is the `calib_path` folder of the configuration, preprocessed
like the export calibration (`data_source`, `mean`, `std`, `export_img_size`). At most `num_samples`
(default 64) samples are used, chosen with `seed`, so that runs can be compared over time. From a
folder, only the chosen files are read, so a large calibration folder does not have to fit in memory.

Only models with one input are supported.

## Output

Each call creates `out_dir/analysis_N/per_layer_metrics.json` (default `out_dir` is
`debug_outputs/`). The ONNX files exported for the analysis are deleted afterwards unless
`keep_artifacts=True`; your own ONNX files are never changed or deleted. With
`keep_artifacts=True`, the exact ONNX graphs passed to ONNX Runtime for each model and layer chunk are
also saved under `analysis_N/artifacts/runtime_models/`. These graphs have that chunk's requested
intermediate tensors declared as graph outputs.

### Layers

A layer is one float output of one node of the reference graph: Conv, Gemm, but also Relu, Add,
Concat, pooling, and so on. Nodes that give no float tensor (Constant, Shape, integer outputs such
as ArgMax) are left out and listed in `skipped_layers`. Layers are keyed by node name. A second
output of the same node is keyed `<node>:<output index>`.

Use `include_op_types` and `exclude_op_types` to limit the layers.

### Report structure

```json
{
  "schema_version": 1,
  "run_meta": {
    "timestamp": "...", "neutrino_version": "...", "num_samples": 64, "seed": 0,
    "models": {"fp32": "...", "ptq": "...", "qat": "...", "fakequant": "..."},
    "reference_graph": "fp32",
    "sources": {"ptq": {"source": "exported_from_model", "path": "..."}},
    "layer_map": "path/to/layer_bitwidths.json",
    "comparisons_run": ["ptq_vs_fp32", "qat_vs_fp32", "qat_vs_fakequant", "fakequant_vs_fp32"],
    "comparisons_skipped": {},
    "thresholds": {}
  },
  "order": ["/model.22/dfl/conv/Conv", "..."],
  "layers": {
    "/model.22/dfl/conv/Conv": {
      "op_type": "Conv",
      "output_tensor": "/model.22/dfl/conv/Conv_output_0",
      "config": {
        "wbits": 8, "abits": 8,
        "weight_polarity": "bipolar", "weight_channel_quant": true,
        "act_polarity": "bipolar", "act_symmetric": true,
        "quantization_type": {"weights": "scale_offset", "activations": "scale_offset", "qmn_rounding": "mse"}
      },
      "quantized_output": {"ptq": true, "qat": true, "fakequant": true},
      "comparisons": {
        "ptq_vs_fp32":       {"sqnr_db": 22.4, "mse": 3.1e-4, "max_err": 0.41, "cos": 0.9961},
        "qat_vs_fp32":       {"sqnr_db": 27.9, "mse": 1.0e-4, "max_err": 0.22, "cos": 0.9987},
        "qat_vs_fakequant":  {"sqnr_db": 52.3, "mse": 2.0e-7, "max_err": 0.01, "cos": 1.0000},
        "fakequant_vs_fp32": {"sqnr_db": 28.0, "mse": 9.8e-5, "max_err": 0.21, "cos": 0.9988}
      },
      "weight_sqnr_db": {"ptq": 26.1, "qat": 31.2},
      "range": {
        "fp32": {"min": -1.2, "max": 5.3}, "ptq": {"min": -1.2, "max": 4.1},
        "qat": {"min": -1.1, "max": 5.0}, "fakequant": {"min": -1.1, "max": 5.0}
      },
      "quant": {
        "ptq": {
          "scale": 0.021, "zero_point": 0, "bits": 8, "clip_frac": 0.012,
          "observed_range": {"min": -1.2, "max": 4.1}, "representable_range": 5.36,
          "weight": {"bits": 8, "scale_min": 0.001, "scale_max": 0.004, "scale_mean": 0.002,
                     "num_channels": 16, "worst_channel_sqnr_db": 21.0}
        }
      },
      "flags": [{"rule": "heavy_clipping", "variant": "ptq", "value": 0.012, "threshold": 0.01}]
    }
  },
  "unmatched": {"ptq": ["..."]},
  "skipped_layers": {"argmax": "non-float output"},
  "summary": {
    "mean_sqnr_db": {"ptq_vs_fp32": 24.0},
    "worst_layers": {"ptq_vs_fp32": ["..."]},
    "by_op_type": {"Conv": {"count": 20, "mean_sqnr_db": {}, "min_sqnr_db": {}}},
    "flag_counts": {"heavy_clipping": 3}
  }
}
```

- `config` is a read-only copy of the layer's entry in `layer_bitwidths.json` (see
  [Checkpoints and ONNX mappings](checkpoints-and-mappings.md)); the file itself is never changed. It
  is present for layers that have an entry, including through a `scope:<module>` entry (then
  `config_scope` names the module), and absent for the other layers.
- `quantized_output` tells whether each model quantizes the layer's output. `quant` and
  `weight_sqnr_db` exist for `ptq` and `qat` only.
- `quant.<model>.scale` is one value for per-tensor quantizers; per-channel ones give `scale_min`,
  `scale_max`, `scale_mean`, and `num_channels`.
- A layer that cannot be found in a model is listed in `unmatched[<model>]` and in the layer's own
  `unmatched`; its comparisons with that model are missing.
- Values that are not finite are written as `null`, so the file is strict JSON.

### The returned report

`adapter.analyze()` returns an `AnalysisReport`:

| Member | Description |
|--------|-------------|
| `report.path` | The JSON file |
| `report.data` | The report as a dictionary |
| `report.summary()` | The `summary` block |
| `report.layers()` | `(name, layer)` pairs in execution order |
| `report.layer(name)` | One layer |
| `report.worst_layers(comparison, n=5, op_types=None)` | The layers with the lowest SQNR |
| `report.flags` | All outlier flags with their layer |
| `report.save(path)` | Write the report to another file |
| `report.compare(older, tolerance_db=1.0)` | SQNR change per layer against an older report (path, dictionary, or `AnalysisReport`); lists regressions and improvements |
| `AnalysisReport.load(path)` | Read a saved report |

The analysis writes nothing to the console except the warnings. Use `verbose=True` to also see the
console output of the exports.

## Metrics

All metrics compare the tensor that the next layer sees: the output of the layer after its
Quantize/Dequantize pair (or the tensor itself when it is not quantized), over all samples.

| Metric | Meaning |
|--------|---------|
| `sqnr_db` | `10 * log10(sum(ref^2) / sum((test - ref)^2))`, capped at 100 dB |
| `mse` | Mean squared error |
| `max_err` | Largest absolute error |
| `cos` | Cosine similarity, averaged over the samples |
| `weight_sqnr_db` | SQNR of the dequantized weight against the float weight (per-channel aware) |
| `range` | Minimum and maximum of the tensor the next layer sees, per model |
| `quant.clip_frac` | Fraction of values outside the logical integer range, measured before the 2-bit clamp when present |
| `quant.bits`, `quant.weight.bits` | Logical width from model metadata, then the layer map, then the ONNX dtype |
| `quant.storage_bits`, `quant.weight.storage_bits` | Width of the stored integer type (for example 8 for byte-backed 2-bit) |

The errors are **cumulative**: they include the error of all the layers before. A sudden drop of
SQNR between a layer and its inputs marks where the error starts.
`run_meta.quant_width_sources` lists the sources used for each model. These
fields are additive; the report schema stays at version 1.

## Outlier rules

Each rule adds an entry to the layer's `flags` with the rule name, the model (`variant`), the
measured `value`, and the `threshold`. The thresholds are written to `run_meta.thresholds`. Override
them with a dictionary or `DebugThresholds`:

```python
from neutrino.debug import DebugThresholds

adapter.analyze(ptq=float_model, thresholds={"clip_fraction": 0.001, "min_sqnr_db": {8: 30.0}})
```

| Rule | Flagged when | Threshold |
|------|--------------|-----------|
| `range_outlier` | The largest absolute activation is much larger than the median of all layers | `range_outlier_factor` = 10 |
| `scale_too_small` | The scale is below `min_scale`, or the quantizer range (scale times the integer range) is below this fraction of the range observed at its input | `min_scale` = 1e-8, `scale_small_ratio` = 0.25 |
| `scale_too_large` | The quantizer range is above this multiple of the observed range | `scale_large_ratio` = 4 |
| `heavy_clipping` | The fraction of clipped values is above the limit | `clip_fraction` = 0.01 |
| `low_sqnr` | The SQNR is below the limit for the layer's logical activation bit width | `min_sqnr_db` = {2: 3, 4: 10, 8: 20, 16: 40}, `default_min_sqnr_db` = 20 |
| `sqnr_drop` | The SQNR is lower than that of the worst input layer by more than this | `sqnr_drop_db` = 10 |
| `export_mismatch` | `qat_vs_fakequant` SQNR is below the limit at a fake-quantized output, or a required 2-bit clamp is missing | `export_fidelity_sqnr_db` = 40 for the SQNR check |

## Limits

- **16-bit reference models.** Re-export older 8-bit fake-quant graphs before
  using them to diagnose a 16-bit QAT export. New reference graphs keep the
  trained 16-bit grid. The debugger runs with graph optimizations disabled;
  it does not validate optimized kernels.
- **Layers are matched across graphs.** The PTQ and QAT final models are built from the float graph,
  so layers match by tensor name. The fake-quant graph comes from another export, with different
  names where BatchNorm is folded; those layers are paired by position and op type. Layers that
  cannot be matched with certainty are reported as `unmatched`; they are never guessed.
- **Folded bias and BatchNorm.** The bias `Add` and the `BatchNormalization` after a Conv can be
  folded into it in one graph and separate in another. With `bn_fuse: false`, for example, the
  fake-quant graph keeps every BatchNorm (ONNX Runtime folds BatchNorm only into a constant weight,
  and fake-quant weights are not constant), while the float and QDQ graphs fold it. A Conv output then
  holds a different value in each graph, so the Conv is compared after its bias/BatchNorm in the
  graph that keeps them. When the reference graph is the one that keeps them (for example the
  fake-quant graph when no float model is given), the Conv's own output is `unmatched` and the
  BatchNorm layer carries the comparison. Weight SQNR is not reported when BatchNorm is folded into
  the weights of only one of the two graphs.
- **Folded activations.** The quantizer can fold a Relu or Clip into the node before it. The Relu
  output is then measured on that node, and the node's own pre-activation output has no
  counterpart and is `unmatched` for that model. Its weight SQNR is still reported.
- **ONNX Runtime graph optimizations are off** while the models run, so that the QDQ nodes and
  intermediate tensors stay. Results are therefore the QDQ graph as exported.
- **Memory.** `max_taps_per_run` (default 64) limits how many layer outputs ONNX Runtime keeps in
  one pass. Lower it for large models; the result does not change.
- **Time.** Every sample runs through every model once per group of layers. Use fewer
  `num_samples` for a quick first look.

## Analyze ONNX files without an adapter

The same analysis is available for ONNX files alone:

```python
from neutrino.debug import analyze_onnx

report = analyze_onnx(
    fp32="fp32.onnx", ptq="ptq.onnx", qat="qat.onnx", qat_fakequant="qat_fq.onnx",
    calib_data=samples,                      # array, list of arrays, or folder
    layer_map_path="layer_bitwidths.json",   # optional
    output_path="per_layer_metrics.json",
    save_runtime_models_dir="runtime_models",  # optional; exact graphs passed to ONNX Runtime
)
```

## Keep the intermediate ONNX graphs of an export

`export()` and `ptq_export()` delete the float graph and the fake-quant graph they create. Pass
`keep_intermediates=True` to keep them. `adapter.export_artifacts` gives the paths after the call:
`fp32` is the float graph that was quantized (preprocessed, so its tensor names match the QDQ model),
`fakequant` exists for `export()` only, and `final` is the QDQ model.

```python
adapter.export(model=qat_model, out_dir="exports/", keep_intermediates=True)
adapter.export_artifacts   # {"final": ..., "fp32": ..., "fakequant": ...}
```

## Related pages

- [ONNX export and calibration](onnx-export.md)
- [Checkpoints and ONNX mappings](checkpoints-and-mappings.md)
- [Reference API: ModelAdapter.analyze](reference-api/neutrino.md#analyze)
- [Troubleshooting and FAQ](troubleshooting.md)
