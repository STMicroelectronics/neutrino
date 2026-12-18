---
myst:
  html_meta:
    description: "Reference of neutrino.debug: analyze_onnx, AnalysisReport, DebugThresholds, ModelPaths, and the COMPARISONS table for per-layer SQNR, error, range, and outlier analysis of quantized ONNX models."
---

# neutrino.debug

`neutrino.debug` computes per-layer metrics of quantized ONNX models against a float model and flags
outliers. [`ModelAdapter.analyze()`](neutrino.md#analyze) uses it after exporting PyTorch models; use
`analyze_onnx()` directly when you only have ONNX files. The comparisons, the report content, and the
outlier rules are explained in [Debug and analyze quantized models](../debugging-tool.md).

```python
from neutrino.debug import analyze_onnx, AnalysisReport, DebugThresholds, ModelPaths, COMPARISONS
```

## Summary

| API | Description |
|-----|-------------|
| [`analyze_onnx`](#analyze_onnx) | Per-layer metrics for ONNX models |
| [`AnalysisReport`](#analysisreport) | The result: `per_layer_metrics.json` as a Python object |
| [`DebugThresholds`](#debugthresholds) | Thresholds of the outlier rules |
| [`ModelPaths`](#modelpaths) | The ONNX files of one analysis |
| `COMPARISONS` | `{name: (test model, reference model)}` of the four comparisons |

## analyze_onnx

```python
analyze_onnx(fp32=None, ptq=None, qat=None, qat_fakequant=None, *, calib_data, layer_configs=None, layer_map_path=None, output_path=None, thresholds=None, comparisons=None, num_samples=64, seed=0, max_taps_per_run=64, save_runtime_models_dir=None, include_op_types=None, exclude_op_types=None, data_source="imagenet", mean=None, std=None, sources=None) -> AnalysisReport
```

Runs the samples through the given models and accumulates, per layer, the error of each comparison,
the activation range of each model, and the clipping of the quantizers.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `fp32`, `ptq`, `qat`, `qat_fakequant` | `str` | `None` | Paths of the float model, the PTQ QDQ model, the QAT final QDQ model, and the QAT fake-quant model. Give the ones you have. |
| `calib_data` | folder, array, or iterable | required | Samples to run: a folder of images or `.npy` files, an array whose first axis indexes the samples, or an iterable of arrays. Each sample keeps a batch dimension. |
| `layer_configs` | `Mapping[str, dict]` | `None` | Per-layer settings keyed by node name, as in `layer_bitwidths.json`; `scope:<module>` keys are supported. Copied into each layer's `config`. |
| `layer_map_path` | `str` | `None` | A `layer_bitwidths.json` file to read `layer_configs` from. |
| `output_path` | `str` | `None` | Where to write the JSON report. Nothing is written when `None`. |
| `thresholds` | `DebugThresholds` or `dict` | `None` | Outlier thresholds. |
| `comparisons` | iterable of `str` | `None` | Names to run. `None` runs every comparison whose two models are given. |
| `num_samples`, `seed` | `int` | `64`, `0` | At most this many samples are used, chosen with this seed. |
| `max_taps_per_run` | `int` | `64` | Layers read per ONNX Runtime pass. |
| `save_runtime_models_dir` | `str` | `None` | Optional directory to save the exact ONNX graph passed to ONNX Runtime for each model and layer chunk. |
| `include_op_types`, `exclude_op_types` | iterable of `str` | `None` | Restrict the layers by ONNX op type. |
| `data_source`, `mean`, `std` | | `"imagenet"`, `None` | Preprocessing when `calib_data` is an image folder. |
| `sources` | `dict` | `None` | Free-form record of where each model came from, stored in `run_meta.sources`. |

The layers come from the first available graph of `fp32`, `qat_fakequant`, `qat`, `ptq`
(`run_meta.reference_graph`).

**Returns:** [`AnalysisReport`](#analysisreport).

**Raises:** `ValueError` — when no comparison can run, a comparison name or threshold is unknown, a
model has more than one input, the models have different input shapes, or the samples do not fit
the model input; `FileNotFoundError` — when a model file does not exist.

## AnalysisReport

```python
AnalysisReport(data: dict, path: Optional[str] = None)
```

| Member | Description |
|--------|-------------|
| `data` | The report as a dictionary. Not-a-number and infinite values are `None`. |
| `path` | The file the report was written to, if any |
| `AnalysisReport.load(path)` | Read a saved report |
| `summary()` | `{"mean_sqnr_db", "worst_layers", "by_op_type", "flag_counts"}` |
| `layers()` | List of `(name, layer)` in execution order |
| `layer(name)` | One layer's dictionary |
| `flags` | Property: every flag as `{"layer", "op_type", "rule", "variant", "value", "threshold"}` |
| `worst_layers(comparison, n=5, op_types=None)` | `[{"layer", "op_type", "sqnr_db"}]`, lowest SQNR first |
| `save(path)` | Write the JSON file and return its path |
| `compare(other, tolerance_db=1.0)` | Per comparison: `layers` (`old`, `new`, `delta` of SQNR), `mean_delta_db`, `regressions`, `improvements`; also `added_layers` and `removed_layers`. `other` is the older report: a path, a dictionary, or an `AnalysisReport`. |

## DebugThresholds

```python
DebugThresholds(range_outlier_factor=10.0, min_scale=1e-8, scale_small_ratio=0.25, scale_large_ratio=4.0, clip_fraction=0.01, min_sqnr_db={4: 10.0, 8: 20.0, 16: 40.0}, default_min_sqnr_db=20.0, sqnr_drop_db=10.0, export_fidelity_sqnr_db=40.0)
```

A dataclass. `DebugThresholds.from_any(value)` accepts `None`, a `DebugThresholds`, or a dictionary
of overrides (unknown names raise `ValueError`). `to_dict()` gives the values written to
`run_meta.thresholds`. The rules are listed in
[Outlier rules](../debugging-tool.md#outlier-rules).

## ModelPaths

```python
ModelPaths(fp32=None, ptq=None, qat=None, fakequant=None, sources={})
```

A dataclass holding the ONNX files of one analysis. `available()` returns the ones that are set, by
name.

## Related pages

- [Debug and analyze quantized models](../debugging-tool.md)
- [neutrino](neutrino.md#analyze)
- [neutrino.export](neutrino-export.md)
