---
myst:
  html_meta:
    description: "Reference API of the Neutrino quantization library: index of every Python module (neutrino, neutrino.export, quantization primitives and QAT layers, graph, core, utils) with links to the per-module reference pages."
---

# Reference API

This section documents the Python API of Neutrino 1.1.18, one page per module. Most programs only
use [`neutrino.ModelAdapter`](neutrino.md#modeladapter); the other modules are documented for
inspecting a quantized model, building custom ONNX flows, and contributing to Neutrino.

For task-oriented explanations, start with the [Quick start](../quickstart.md) and the
[Configuration reference](../configuration.md).

## Python API

| Module | Stability | Content |
|--------|-----------|---------|
| [neutrino](neutrino.md) | Public | `ModelAdapter`: quantize (QAT), export to ONNX QDQ, PTQ export, QMN, configuration, and ONNX mappings |
| [neutrino.debug](neutrino-debug.md) | Public | Per-layer analysis of quantized models: `analyze_onnx`, `AnalysisReport`, `DebugThresholds` (also `ModelAdapter.analyze`) |
| [neutrino.export](neutrino-export.md) | Public | ONNX QDQ quantization with ONNX Runtime, calibration data readers, ONNX Runtime session options, QMN activation rounding |
| [neutrino.primitives.quantization](neutrino-primitives-quantization.md) | Advanced | `ModelQuantize`, the `QAT` transformation primitive, `BaseQuantizer`, and QMN power-of-two helpers |
| [neutrino.primitives.quantization.algorithms](neutrino-primitives-quantization-algorithms.md) | Advanced | QAT layers (`QATConv2D`, `QATLinear`, `QATLSTM`, `QATMultiheadAttention`, ...), fake quantizers, and export wrappers |
| [neutrino.graph](neutrino-graph.md) | Internal | Model graph representation and layer getters used to select the layers to quantize |
| [neutrino.core](neutrino-core.md) | Internal | `Optimus` engine that applies transformation primitives to the selected layers |
| [neutrino.utils](neutrino-utils.md) | Internal | Logging, model inspection, and general helpers |

Stability levels:

- **Public**: covered by the user manual; changes are listed in the
  [release notes](https://github.com/STMicroelectronics/neutrino/blob/main/CHANGELOG.md).
- **Advanced**: stable enough to inspect or extend a quantized model, but names and signatures can
  change between releases.
- **Internal**: documented for contributors and debugging; can change without notice.

## Package entry points

| Import | Content |
|--------|---------|
| `from neutrino import ModelAdapter` | Main API: quantize, export, manage mappings ([reference](neutrino.md#modeladapter)) |
| `neutrino.__version__` | Version string of the package ([reference](neutrino.md)) |
| `from neutrino.debug import analyze_onnx, AnalysisReport, DebugThresholds` | Per-layer metrics of quantized ONNX models ([reference](neutrino-debug.md)) |
| `from neutrino.export import ort_session_kwargs` | ONNX Runtime session options for 4-bit models ([reference](neutrino-export.md#ort_session_kwargs)) |
| `from neutrino.export import export_quantized_onnx` | Low-level ONNX QDQ quantization with ONNX Runtime ([reference](neutrino-export.md#export_quantized_onnx)) |
| `from neutrino.export import ORT_INT4_UNSAFE_REWRITES` | Names of the ONNX Runtime rewrites disabled for 4-bit models ([reference](neutrino-export.md#ort_int4_unsafe_rewrites)) |
| `from neutrino.primitives.quantization.algorithms import QATConv2D, ...` | QAT layer classes found in a quantized model ([reference](neutrino-primitives-quantization-algorithms.md)) |

## How the modules fit together

```mermaid
flowchart TD
    MA["neutrino.ModelAdapter"] --> MQ["neutrino.primitives.quantization<br/>ModelQuantize, ABQuantizer, QAT"]
    MQ --> CORE["neutrino.core<br/>Optimus"]
    CORE --> GRAPH["neutrino.graph<br/>layer getters"]
    CORE --> LAYERS["neutrino.primitives.quantization.algorithms<br/>QAT layers"]
    MA --> EXP["neutrino.export<br/>ONNX QDQ export"]
```

`ModelAdapter.quantize()` creates a `ModelQuantize`, which builds a layer getter from
`neutrino.graph` and a quantizer (`ABQuantizer`) that drives the `Optimus` engine. `Optimus` applies
the registered `QAT` primitive to every selected layer, which replaces it with the matching QAT layer.
`ModelAdapter.export()` and `ModelAdapter.ptq_export()` call `neutrino.export` to produce the ONNX
QDQ model. `neutrino.utils` is used by every module. See [Architecture](../architecture.md) for the
full data flow.

## Reading the reference pages

- Signature blocks show the import path, parameters, defaults, and return type as defined in the
  code. A default of `required` in a parameter table means the parameter has no default.
- Each page starts with a **Summary** table; each class has one section, and each public method one
  subsection.
- Configuration keys accepted by `ModelAdapter` are documented in the
  [Configuration reference](../configuration.md), not repeated on every page.

## Related pages

- [Quick start](../quickstart.md)
- [Configuration reference](../configuration.md)
- [Architecture](../architecture.md)
- [Glossary](../glossary.md)
