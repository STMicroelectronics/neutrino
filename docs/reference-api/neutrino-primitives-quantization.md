---
myst:
  html_meta:
    description: "Reference for neutrino.primitives.quantization: ModelQuantize, the QAT primitive and the primitive base classes, the base quantizers and quantization operations, and the QMN power-of-two scale helpers."
---

# neutrino.primitives.quantization

`neutrino.primitives.quantization` replaces the selected layers of a PyTorch model with
quantization-aware training (QAT) layers, and rounds learned scales to powers of two for QMN. It
contains `ModelQuantize` (configuration validation and layer replacement), the `QAT` primitive and
its base classes (`transform`), the quantizer applicators and quantization operations
(`base.quantizer`), and the QMN helpers (`qmn`). The QAT layers and learned-scale quantizers themselves are
documented in [neutrino.primitives.quantization.algorithms](neutrino-primitives-quantization-algorithms.md).

`neutrino/__init__.py` also imports `BaseQuantizer`, `ModelQuantize`, and `QAT`, so
`neutrino.BaseQuantizer`, `neutrino.ModelQuantize`, and `neutrino.QAT` are the same objects as the
ones documented here. They are not listed in `neutrino.__all__`, so `from neutrino import *` does not
import them.

> **Note:** Advanced API. Most programs use these classes indirectly through
> [ModelAdapter](neutrino.md#modeladapter); use them directly only to inspect or extend a quantized
> model. Names and signatures can change between releases.

```python
from neutrino.primitives.quantization import ModelQuantize
from neutrino.primitives.quantization.transform import QAT
from neutrino.primitives.quantization.transform.quantization import (
    Primitive, PrimitiveModelSideEffect, Quantization, get_layer_size, register,
)
from neutrino.primitives.quantization.base.quantizer import (
    ABQuantizer, BaseQuantizer, QuantizationOperation,
)
from neutrino.primitives.quantization import qmn
```

**How the pieces fit together**

```text
ModelAdapter.quantize()
└── ModelQuantize(model, model_args, None, None, config).quantize_model()
    ├── LayersGetter (pattern, skip_modules, bn_fuse)        -> selected layers
    ├── QuantizationOperation(method='qat', wbits, abits, ...) -> one LayerOperator 'qat' per layer
    │   (LayerwiseQuantizationGenerator when layer_quant_config is set)
    └── ABQuantizer.quantize() -> OptimusExecutor
        └── Optimus.make_primitive(operator) -> QAT(wbits, abits, ...)
            └── QAT.transform_layer(layer, bn_layer) -> QATConv2D, QATLinear, QATLSTM, ...
                └── ModelTransformer replaces the module in the model (in place)

ModelAdapter.apply_qmn()   (also called by ModelAdapter.export())
├── qmn.apply_qmn_to_model()      -> power-of-two weight scales
└── qmn.apply_qmn_activations()   -> power-of-two activation scales
```

1. `ModelAdapter.quantize()` creates a `ModelQuantize` with the resolved configuration and calls
   [`quantize_model`](#quantize_model).
2. `ModelQuantize` builds a layer getter from `pattern` and `skip_modules`, and one
   [`QuantizationOperation`](#quantizationoperation) from the global settings (one per layer with
   [`LayerwiseQuantizationGenerator`](#layerwisequantizationgenerator) when `layer_quant_config` is set).
3. [`ABQuantizer`](#abquantizer) turns the operation into one `LayerOperator` named `'qat'` per
   selected layer. The `OptimusExecutor` pairs a convolution with the BatchNorm that directly follows
   it (`bn_fuse: true`), applies the input/output bit widths, and asks `Optimus` for the primitive
   registered under the operator name (see [neutrino.core](neutrino-core.md)).
4. The [`QAT`](#qat) primitive, registered under `'qat'` by [`register`](#register), picks the QAT layer
   class from the type of the PyTorch layer (see [Layer mapping](#layer-mapping)).
5. `ModelTransformer` puts the QAT layer in place of the original module.
6. After training, `ModelAdapter.apply_qmn()` rounds the scales of QMN layers with the
   [`qmn`](#neutrinoprimitivesquantizationqmn) functions.

See [Neutrino architecture](../architecture.md) for the full `quantize()` and `export()` sequences.

## Summary

**Classes — `neutrino.primitives.quantization`**

| API | Description |
|-----|-------------|
| [`ModelQuantize`](#modelquantize) | Validates the quantization settings and replaces the selected layers with QAT layers. |

**Classes — `neutrino.primitives.quantization.transform`**

| API | Description |
|-----|-------------|
| [`QAT`](#qat) | Primitive `'qat'`: replaces one PyTorch layer with the matching QAT layer. |
| [`Quantization`](#quantization) | Abstract base class of quantization primitives (`wbits`, `abits`). |
| [`Primitive`](#primitive) | Abstract base class of every layer transformation run by `Optimus`. |
| [`PrimitiveModelSideEffect`](#primitivemodelsideeffect) | Model-wide change returned by a primitive and resolved after the layer transform. |

**Functions — `neutrino.primitives.quantization.transform`**

| API | Description |
|-----|-------------|
| [`register`](#register) | Class decorator that registers a primitive with `Optimus` under its `NAME`. |
| [`get_layer_size`](#get_layer_size) | Number of weight and bias elements of a layer or of a sequence of layers. |

**Classes — `neutrino.primitives.quantization.base.quantizer`**

| API | Description |
|-----|-------------|
| [`BaseQuantizer`](#basequantizer) | Applicator that generates quantization operators and executes them on a model. |
| [`ABQuantizer`](#abquantizer) | Quantizer used by `ModelQuantize`: one operation (or one generator) for all selected layers. |
| [`Quantizer`](#quantizer) | Quantizer built with a no-op operation. |
| [`QuantizationOperation`](#quantizationoperation) | Operation holding the quantization method and parameters, turned into a `LayerOperator` per layer. |
| [`LayerwiseQuantizationGenerator`](#layerwisequantizationgenerator) | Generator that merges global settings with `layer_quant_config` entries, layer by layer. |

**Functions — `neutrino.primitives.quantization.base.quantizer`**

| API | Description |
|-----|-------------|
| [`quantize`](#quantize) | Quantizes explicit lists of layers, methods, and parameters, without a quantizer object. |
| [`log_op`](#log_op) | Logs the names and parameters of a list of operators at debug level. |

**`neutrino.primitives.quantization.qmn`** (see [neutrino.primitives.quantization.qmn](#neutrinoprimitivesquantizationqmn))

| API | Description |
|-----|-------------|
| [`apply_qmn_to_model`](#apply_qmn_to_model) | Rounds the weight scales of every QMN layer to powers of two, in place. |
| [`apply_qmn_activations`](#apply_qmn_activations) | Rounds the activation scales of every QMN layer to powers of two, in place, from calibration data. |
| [`round_scale_to_pow2`](#round_scale_to_pow2) | Rounds a per-tensor or per-channel scale to a power of two. |
| [`pick_exponent`](#pick_exponent) | Chooses the exponent `k` (scale `2^k`) of a per-tensor scale. |
| [`window_exponents`](#window_exponents) | Candidate exponents around `log2(scale)` used by the `mse` mode. |
| [`resolve_quantization_type`](#resolve_quantization_type) | Merges the per-layer `quantization_type` over the global one. |
| [`any_qmn`](#any_qmn) | Tells whether weights or activations are QMN globally or for any layer. |
| [`quant_range`](#quant_range) | Integer range `(qmin, qmax)` for a bit width. |
| [`is_power_of_two`](#is_power_of_two) | Tells whether every element of a scale is a positive, finite power of two. |
| [`qmn_format`](#qmn_format) | Fractional and integer bits (Qm.n) of power-of-two scales. |
| [`Pow2ErrorTotals`](#pow2errortotals) | Running squared-error totals for a set of candidate exponents. |
| [`QMN_ROUNDING_MODES`](#qmn_rounding_modes) | Valid `qmn_rounding` values. |

## ModelQuantize

```python
class neutrino.primitives.quantization.ModelQuantize(model, model_args, target_metric, target_fn, config, model_transformer=None)
```

Validates the quantization settings of `config` and replaces the selected layers of `model` with QAT
layers. Defined in `neutrino/primitives/quantization/quantize.py`. Also available as
`neutrino.ModelQuantize`.

`ModelAdapter` creates a `ModelQuantize` the first time `quantize()` runs (with `target_metric=None`
and `target_fn=None`) and reuses it on later calls. `ModelAdapter` and `OptimusExecutor` also read the class attributes
(`default_quant_config`, `quantizable_types`) and call the `validate_*` class methods.

The constructor:

1. Copies `default_layergetter_params` and `default_quant_config`, validates
   `config['quantization_type']` with [`validate_quantization_type`](#validate_quantization_type), then
   overwrites the defaults with the `config` values whose keys exist in the defaults.
2. Validates `config['layer_quant_config']` with
   [`validate_layer_quant_config`](#validate_layer_quant_config) and the QMN constraints with
   [`validate_qmn_compatibility`](#validate_qmn_compatibility).
3. Creates `ModelTransformer(model, model_args, inplace=True)` when `model_transformer` is `None`, and
   an `Optimus(model_transformer, config=config)`.

Only `quantization_type` and `layer_quant_config` are validated here. Other global values are copied
as given; `ModelAdapter` validates them before.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model to quantize. Modified in place when `model_transformer` is `None`. |
| `model_args` | `tuple` | required | Example inputs. After each layer replacement, `ModelTransformer` runs `model(*model_args)` to check the new model. |
| `target_metric` | any | required | Stored as an attribute; not used by `ModelQuantize`. |
| `target_fn` | any | required | Stored as an attribute; not used by `ModelQuantize`. |
| `config` | `dict` | required | Resolved configuration. See the configuration keys below. |
| `model_transformer` | `ModelTransformer` or `None` | `None` | Existing transformer to use instead of a new in-place one. See [neutrino.core](neutrino-core.md). |

**Configuration keys read**

| Key | Read by | Effect |
|-----|---------|--------|
| `method`, `wbits`, `abits`, `weight_polarity`, `weight_channel_quant`, `act_polarity`, `act_symmetric`, `rnn_unroll` | `ModelQuantize` | Parameters of the QAT primitive. Defaults in `default_quant_config`. `method` must name a registered primitive; only `'qat'` is registered. |
| `quantization_type` | `ModelQuantize` | Validated and kept in `quant_config`, but not passed to the QAT primitive. Used by the [`qmn`](#neutrinoprimitivesquantizationqmn) functions and recorded in the bit-width map. |
| `layer_quant_config` | `ModelQuantize`, `OptimusExecutor` | Per-layer overrides (validated). |
| `pattern`, `skip_modules` | [`get_layer_getter`](#get_layer_getter) | Layer selection. See [Layer selection and mixed precision](../layer-selection.md). |
| `bn_fuse` | `LayersGetter.factory` | **Required key**: read as `config['bn_fuse']`, so a missing key raises `KeyError` in `quantize_model()`. |
| `include_rnn`, `include_attention` | Layer getter | Override the recurrent and attention selection of `pattern`. |
| `model_args` | `OptimusExecutor` | Example inputs used to trace the model and detect input and output layers; inferred when missing. |
| `input_layer_wbits`, `input_layer_abits`, `output_layer_wbits`, `output_layer_abits` | `OptimusExecutor` | Bit widths of input and output layers. |
| `onnx_mapping_dir`, `mapping_json_path`, `bitwidth_json_path` | `OptimusExecutor` | Location of the mapping files. The folder is created, and `onnx_bitwidths.json` is updated for the layers found in the module-to-ONNX mapping. |

See [Configuration reference](../configuration.md) for the meaning and the defaults of these keys.

**Class attributes**

| Name | Value |
|------|-------|
| `default_layergetter_params` | `{'pattern': '', 'skip_modules': None}` |
| `default_quant_config` | `{'method': 'qat', 'wbits': 8, 'weight_polarity': 'bipolar', 'weight_channel_quant': False, 'abits': 8, 'act_symmetric': True, 'act_polarity': 'bipolar', 'rnn_unroll': False, 'quantization_type': {'weights': 'scale_offset', 'activations': 'scale_offset', 'qmn_rounding': 'mse'}}` |
| `layer_override_keys` | `frozenset` of the `default_quant_config` keys: the keys allowed in a `layer_quant_config` entry. |
| `quantizable_types` | `(torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN, torch.nn.MultiheadAttention)` |
| `layer_value_validators` | Validators of the per-layer values: `wbits`, `abits` (positive `int`, not `bool`), `weight_polarity`, `act_polarity` (`'bipolar'` or `'unipolar'`), `weight_channel_quant`, `act_symmetric`, `rnn_unroll` (`bool`). |

**Instance attributes**

| Name | Description |
|------|-------------|
| `model`, `model_args`, `target_metric`, `target_fn`, `config` | Constructor arguments. |
| `layergetter_config` | `pattern` and `skip_modules` after merging `config`. |
| `quant_config` | `default_quant_config` merged with `config`, including the validated `quantization_type`. |
| `layer_quant_config` | Validated `config['layer_quant_config']` (`{}` when missing). |
| `model_transformer` | `ModelTransformer` that replaces the modules and records the changelog. |
| `optimus` | `Optimus` instance that holds the transformer and the configuration. |

**Raises:** `TypeError` — `quantization_type`, `layer_quant_config`, or a `layer_quant_config` entry is
not a dictionary; `ValueError` — invalid `quantization_type` or `layer_quant_config`, or QMN
activations with `act_symmetric: false`.

**Example**

```python
import torch
from neutrino.primitives.quantization import ModelQuantize

model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU(),
    torch.nn.Flatten(), torch.nn.Linear(8 * 30 * 30, 10),
)
example = torch.randn(1, 3, 32, 32)
config = {
    "pattern": "conv|linear|input|output",
    "bn_fuse": False,          # required by the layer getter
    "wbits": 8,
    "abits": 8,
    "model_args": (example,),
}
quantizer = ModelQuantize(model, model_args=(example,), target_metric=None,
                          target_fn=None, config=config)
qat_model, status = quantizer.quantize_model()
for name, module in qat_model.named_modules():
    if type(module).__name__.startswith("QAT"):
        print(name, type(module).__name__)
```

### validate_quantization_type

```python
classmethod ModelQuantize.validate_quantization_type(value, defaults=None, context='quantization_type')
```

Validates a `quantization_type` mapping and returns it merged over the defaults.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `value` | `dict` | required | Mapping with optional keys `weights`, `activations` (`'qmn'` or `'scale_offset'`), and `qmn_rounding` (`'mse'`, `'nearest'`, `'ceil'`, `'floor'`). |
| `defaults` | `dict` or `None` | `None` | Values used for the missing keys. `None` uses `default_quant_config['quantization_type']`. |
| `context` | `str` | `'quantization_type'` | Prefix of the error messages. |

**Returns:** `dict` — `{**defaults, **value}`.

**Raises:** `TypeError` — `value` is not a dictionary; `ValueError` — unknown key, invalid
`weights` or `activations` value, or invalid `qmn_rounding`.

**Example**

```python
ModelQuantize.validate_quantization_type({"weights": "qmn"})
# {'weights': 'qmn', 'activations': 'scale_offset', 'qmn_rounding': 'mse'}
```

### validate_qmn_rounding

```python
staticmethod ModelQuantize.validate_qmn_rounding(value, context='qmn_rounding')
```

Checks a `qmn_rounding` value.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `value` | `str` | required | Rounding mode. |
| `context` | `str` | `'qmn_rounding'` | Prefix of the error message. |

**Returns:** `str` — `value`, unchanged.

**Raises:** `ValueError` — `value` is not one of `'mse'`, `'nearest'`, `'ceil'`, `'floor'`.

### validate_qmn_compatibility

```python
classmethod ModelQuantize.validate_qmn_compatibility(config, layer_quant_config=None)
```

Checks that QMN activations use the symmetric activation quantizer, globally and for every
`layer_quant_config` entry. QMN has no zero point, so it cannot use the asymmetric quantizer. For a
layer, the resolved `quantization_type` (see [`resolve_quantization_type`](#resolve_quantization_type))
and `act_symmetric` (layer entry, then `config`, then `True`) are checked.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `config` | `dict` | required | Global configuration (`quantization_type`, `act_symmetric`). |
| `layer_quant_config` | `dict` or `None` | `None` | Per-layer overrides. |

**Returns:** `None`.

**Raises:** `ValueError` —
`<where>: quantization_type.activations = qmn requires act_symmetric = true (QMN has no zero point)`,
where `<where>` is `global config` or `layer_quant_config.<name>`; also the errors of [`validate_quantization_type`](#validate_quantization_type) for the global value.

### validate_layer_quant_config

```python
classmethod ModelQuantize.validate_layer_quant_config(model, layer_quant_config, quant_method='qat')
```

Validates `layer_quant_config` against the modules of `model`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model whose `named_modules()` names are the valid keys. |
| `layer_quant_config` | `dict` or `None` | required | Module path to partial settings. `None` is read as `{}`. |
| `quant_method` | `str` | `'qat'` | Global method; a per-layer `method` must be equal to it. |

**Returns:** `dict` — `layer_quant_config` itself (`{}` when `None`).

**Raises**

| Condition | Exception |
|-----------|-----------|
| `layer_quant_config` is not a dictionary | `TypeError: layer_quant_config must be a dictionary of module names to dictionaries` |
| Name not found in `model.named_modules()` | `ValueError: Unknown layer_quant_config module: '<name>'` |
| Entry is not a dictionary | `TypeError: Configuration for '<name>' must be a dictionary` |
| Module is not an instance of `quantizable_types` | `ValueError: Layer '<name>' is not quantizable by Neutrino` |
| Key not in `layer_override_keys` | `ValueError: Unsupported layer_quant_config keys for '<name>': [...]` |
| `method` different from `quant_method` | `ValueError: Per-layer method overrides are not supported` |
| Invalid `quantization_type` | Errors of [`validate_quantization_type`](#validate_quantization_type), with context `layer_quant_config.<name>.quantization_type` |
| Value rejected by `layer_value_validators` | `ValueError: Invalid layer_quant_config value for '<name>.<key>': <value>` |

`rnn_unroll` is accepted on every quantizable layer; only LSTM, GRU, and RNN layers use it.

### get_layer_getter

```python
ModelQuantize.get_layer_getter()
```

Builds the layer getter with `LayersGetter.factory(pattern=..., skip_modules=..., quant_config=self.config,
model_args=self.model_args)`. See [neutrino.graph](neutrino-graph.md) and
[Layer selection and mixed precision](../layer-selection.md).

**Returns:** `LayersGetter` — the getter that selects the layers to quantize.

**Raises:** `KeyError` — `config` has no `bn_fuse` key; `ValueError` — `bn_fuse` is true, `pattern`
contains a layer keyword other than `conv`, and contains neither `conv` nor `groups`
(`bn_fuse=True requires pattern to include 'conv' or 'groups'`).

### quantize_model

```python
ModelQuantize.quantize_model(fine_tuner=None, dryrun=False)
```

Replaces the selected layers of `model` with QAT layers:

1. Builds the layer getter with [`get_layer_getter`](#get_layer_getter).
2. Removes `quantization_type` from the global and per-layer settings (it is not a QAT primitive
   parameter).
3. With a non-empty `layer_quant_config`, creates a
   [`LayerwiseQuantizationGenerator`](#layerwisequantizationgenerator) and an
   `ABQuantizer(optimus, optimus_generator=generator)`. Otherwise creates
   `ABQuantizer(optimus, layer_getter=layer_getter, **quant_config)`.
4. Calls `quantizer.quantize(model, fine_tuner=fine_tuner, dryrun=dryrun)`.

When the check forward pass fails after a replacement, the failure is logged and the replacement is
kept; no exception is raised.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `fine_tuner` | any | `None` | Forwarded to the executor, which does not use it. |
| `dryrun` | `bool` | `False` | Forwarded to the primitive constructor (`Primitive.dryrun`); `QAT` does not use it. |

**Returns:** `tuple` — `(model, ExecutionStatus.SUCCESS)`: the same `model` object, modified in place,
and the status enum of [neutrino.utils](neutrino-utils.md).

**Raises:** `KeyError` — no `bn_fuse` key in `config`; `ValueError` — invalid `bn_fuse` / `pattern`
combination, or an `input_layer_*` / `output_layer_*` value that is not a positive integer;
`RuntimeError` — `<method> primitive not registered in Optimus` when `method` is not `'qat'`.

### export_changelog

```python
ModelQuantize.export_changelog(changelog_path)
```

Writes the changelog of `model_transformer` to `changelog_path` as JSON. The changelog has one entry
per replaced module: flat-view index, module path, and operator state (`name`, `params`, `chained`).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `changelog_path` | `str` | required | Output JSON file. |

**Returns:** `None`.

### load_changelog

```python
ModelQuantize.load_changelog(changelog_path)
```

Reads a changelog written by [`export_changelog`](#export_changelog) and stores it in
`model_transformer`. The model itself is not changed.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `changelog_path` | `str` | required | JSON file to read. |

**Returns:** `list` — a copy of the loaded entries (`ModelChangeLogEntry` named tuples).

## QAT

```python
class neutrino.primitives.quantization.transform.QAT(*args, weight_polarity, weight_channel_quant=False, act_symmetric=True, act_polarity='bipolar', rnn_unroll=False, **kwargs)
```

Primitive that replaces one PyTorch layer with its QAT counterpart. Defined in
`neutrino/primitives/quantization/transform/quantization.py` and exported by
`neutrino.primitives.quantization.transform`. Also available as `neutrino.QAT`.

`QAT` subclasses [`Quantization`](#quantization) with `NAME = 'qat'`. The `@register` decorator
registers it with `Optimus` when the module is imported (`neutrino/__init__.py` imports it). For each
`LayerOperator` named `'qat'`, `Optimus.make_primitive()` creates `QAT(dryrun=dryrun, **operator.params)`
and the executor calls [`transform_layer`](#transform_layer).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `*args` | | | `wbits` and `abits`, forwarded to [`Quantization`](#quantization). They can also be passed as keywords. |
| `wbits` | `int` | required | Weight bit width. |
| `abits` | `int` | required | Activation bit width. |
| `weight_polarity` | `str` | required (keyword-only) | `'bipolar'` (signed) or `'unipolar'` (unsigned) weights. Passed to the QAT layer as `polarity`; not checked here. |
| `weight_channel_quant` | `bool` | `False` | One weight scale per output channel. Passed as `channel_quant`. |
| `act_symmetric` | `bool` | `True` | `False` selects the asymmetric activation quantizer. Passed as `act_symmetric`. |
| `act_polarity` | `str` | `'bipolar'` | `'bipolar'` or `'unipolar'` activations. Passed as `act_bipolar=(act_polarity == 'bipolar')`. |
| `rnn_unroll` | `bool` | `False` | Passed as `unroll` to `QATLSTM`, `QATGRU`, and `QATRNN`. |
| `**kwargs` | | | `wbits` and `abits` when passed as keywords, and `dryrun` (`bool`, default `False`, see [`Primitive`](#primitive)). No other keyword is accepted. |

**Attributes:** `NAME` (`'qat'`), `wbits`, `abits`, `weight_polarity`, `weight_channel_quant`,
`act_symmetric`, `act_polarity`, `rnn_unroll`, `dryrun`.

**Raises:** `AssertionError` — `act_polarity` is not `'bipolar'` or `'unipolar'`; `TypeError` — an
unexpected keyword argument reaches `Primitive.__init__`.

`QAT` inherits [`transform_layer`](#transform_layer), [`estimate_size`](#estimate_size), and
[`operator_factory`](#operator_factory). `transform_layer()` always returns `(new_layer, None)`:
`QAT` has no model side effect.

**Example**

```python
import torch
from neutrino.primitives.quantization.transform import QAT

qat = QAT(8, 8, weight_polarity="bipolar", weight_channel_quant=True)
new_layer, side_effect = qat.transform_layer(torch.nn.Conv2d(3, 16, 3))
print(type(new_layer).__name__, side_effect)  # QATConv2D None
```

### Layer mapping

`QAT` tests the layer in the order below (`isinstance` checks, so subclasses match too) and builds the
first matching QAT layer:

| Condition | QAT layer created |
|-----------|-------------------|
| `bn_layer` is given and `layer` is a `torch.nn.Conv1d` | [`QATConv1DBN`](neutrino-primitives-quantization-algorithms.md#qatconv1dbn)`(layer, bn_layer, ...)` |
| `bn_layer` is given (any other layer) | [`QATConv2DBN`](neutrino-primitives-quantization-algorithms.md#qatconv2dbn)`(layer, bn_layer, ...)` |
| `torch.nn.Linear` | [`QATLinear`](neutrino-primitives-quantization-algorithms.md#qatlinear) |
| `torch.nn.Conv1d` | [`QATConv1D`](neutrino-primitives-quantization-algorithms.md#qatconv1d) |
| `torch.nn.Conv2d` | [`QATConv2D`](neutrino-primitives-quantization-algorithms.md#qatconv2d) |
| `torch.nn.LSTM` | [`QATLSTM`](neutrino-primitives-quantization-algorithms.md#qatlstm)`(..., unroll=rnn_unroll)` |
| `torch.nn.GRU` | [`QATGRU`](neutrino-primitives-quantization-algorithms.md#qatgru)`(..., unroll=rnn_unroll)` |
| `torch.nn.RNN` | [`QATRNN`](neutrino-primitives-quantization-algorithms.md#qatrnn)`(..., unroll=rnn_unroll)` |
| `torch.nn.MultiheadAttention` | [`QATMultiheadAttention`](neutrino-primitives-quantization-algorithms.md#qatmultiheadattention) |
| Any other type (for example `torch.nn.Conv3d`) | None: the layer is returned unchanged and a warning `Unknown layer type ...` is logged. |

Every QAT layer receives the positional arguments `(layer, [bn_layer,] wbits, abits, act_symmetric,
weight_polarity, weight_channel_quant, act_bipolar)`. The executor passes a `bn_layer` only when
`bn_fuse: true` selects BatchNorm layers and a `Conv1d` / `Conv2d` operator is immediately followed by
a `BatchNorm1d` / `BatchNorm2d` operator; the BatchNorm module is then replaced by
`torch.nn.Identity`. See [Supported layers](../supported-layers.md) for what each QAT layer quantizes.

## Quantization

```python
class neutrino.primitives.quantization.transform.quantization.Quantization(wbits, abits, **kwargs)
```

Abstract base class of quantization primitives, mainly used for `isinstance` checks. Subclass of
[`Primitive`](#primitive). It does not implement `_transform_layer` and keeps `NAME = NotImplemented`,
so it cannot be instantiated or registered; use a subclass such as [`QAT`](#qat).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `wbits` | `int` | required | Weight bit width. |
| `abits` | `int` | required | Activation bit width. |
| `**kwargs` | | | Forwarded to [`Primitive`](#primitive) (`dryrun`). |

**Attributes:** `wbits`, `abits`, `dryrun`.

`Quantization` overrides the hook used by [`operator_factory`](#operator_factory):
`operator_factory(wbits, abits, **kwargs)` returns `(NAME, {**kwargs, 'wbits': wbits, 'abits': abits})`.

## Primitive

```python
class neutrino.primitives.quantization.transform.quantization.Primitive(dryrun=False)
```

Abstract base class (`abc.ABC`) of every operation that transforms a layer, or a layer and its
BatchNorm, into new layers. `Optimus` creates primitives from their registered `NAME`; see
[neutrino.core](neutrino-core.md).

A subclass must:

- set the class attribute `NAME` (a string; the default is `NotImplemented`);
- implement `_transform_layer(self, layer, bn_layer=None)` (underscore method, documented because it is
  the extension point), which returns the new layer, or a 2-tuple `(new_layer, side_effect)` with a
  [`PrimitiveModelSideEffect`](#primitivemodelsideeffect);
- be decorated with [`register`](#register) to be available to `Optimus`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `dryrun` | `bool` | `False` | Requests a faster dry-run transform. Stored as `dryrun`; its use is up to the subclass. |

**Attributes:** `NAME` (class attribute), `dryrun`.

**Example**

```python
from neutrino.primitives.quantization.transform.quantization import Primitive, register

@register
class KeepLayer(Primitive):
    NAME = "keep_layer"

    def _transform_layer(self, layer, bn_layer=None):
        return layer

print(KeepLayer.operator_factory(alpha=1))  # ('keep_layer', {'alpha': 1})
```

### estimate_size

```python
Primitive.estimate_size(layer)
```

Returns the size of the layer produced by the primitive. The default implementation logs an info
message, runs [`transform_layer`](#transform_layer) on a deep copy of `layer` (the original is not
modified), and returns [`get_layer_size`](#get_layer_size) of the result. Subclasses can override it
with a cheaper estimate.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer` | `torch.nn.Module` | required | Layer to measure. |

**Returns:** number of weight and bias elements of the transformed layer (NumPy integer).

### transform_layer

```python
Primitive.transform_layer(layer, bn_layer=None)
```

Calls `_transform_layer(layer, bn_layer)` and normalizes the result to a 2-tuple.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer` | `torch.nn.Module` | required | Layer to transform. |
| `bn_layer` | `torch.nn.Module` or `None` | `None` | BatchNorm to fuse with `layer`, if any. |

**Returns:** `tuple` — `(new_layer, side_effect)`. `side_effect` is the
[`PrimitiveModelSideEffect`](#primitivemodelsideeffect) returned by `_transform_layer`, or `None`.

### operator_factory

```python
classmethod Primitive.operator_factory(*args, **kwargs)
```

Returns the `(name, params)` pair used to build a `LayerOperator` for this primitive. By default,
`params` is a copy of `kwargs` and `args` are ignored; [`Quantization`](#quantization) adds `wbits` and
`abits` from `args`.

**Returns:** `tuple` — `(NAME, params)`.

**Example**

```python
from neutrino.primitives.quantization.transform import QAT

QAT.operator_factory(4, 8, weight_polarity="bipolar")
# ('qat', {'weight_polarity': 'bipolar', 'wbits': 4, 'abits': 8})
```

## PrimitiveModelSideEffect

```python
class neutrino.primitives.quantization.transform.quantization.PrimitiveModelSideEffect(primitive)
```

Abstract base class (`abc.ABC`) of a model-wide change that a primitive cannot apply on its own,
because a primitive only sees one layer. A primitive returns it as the second element of
`_transform_layer`; the executor resolves it with the `ModelTransformer` before replacing the layer.
`QAT` never returns one.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `primitive` | [`Primitive`](#primitive) | required | Primitive that produced the side effect. Stored as `primitive`. |

### resolve

```python
PrimitiveModelSideEffect.resolve(model_transformer)
```

Abstract. Applies the change to the model, for example by propagating the effect of the primitive to
other layers.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model_transformer` | `ModelTransformer` | required | Transformer of the model being modified. |

**Returns:** a falsy value on success. When the return value is truthy, the executor logs it, cancels
the primitive, and does not replace the layer. When the executor has no `ModelTransformer`, it raises
`TypeError` instead of calling `resolve`.

## register

```python
neutrino.primitives.quantization.transform.quantization.register(cls)
```

Class decorator that registers a [`Primitive`](#primitive) subclass with `Optimus`
(`Optimus.register_primitive(cls)`). After registration, `Optimus.make_primitive()` creates `cls` for
every `LayerOperator` whose name is `cls.NAME`, and `Optimus` instances expose a primitive method named
`cls.NAME`. Registering a `NAME` that is already registered replaces the previous class (info log).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `cls` | `type` | required | Primitive class with a `NAME`. |

**Returns:** `type` — `cls`, unchanged.

**Raises:** `TypeError` — `cls.NAME` is `NotImplemented`, or `NAME` is an existing `Optimus`
attribute; `ValueError` — `NAME` starts with an underscore.

## get_layer_size

```python
neutrino.primitives.quantization.transform.quantization.get_layer_size(layer)
```

Returns the number of elements of `layer.weight` plus `layer.bias` (0 when `bias` is `None`). For an
iterable layer (for example `torch.nn.Sequential` or a list of layers) with at least one element,
returns the sum of the sizes of its elements.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer` | `torch.nn.Module` or iterable | required | Layer or layers to measure. |

**Returns:** number of parameters (NumPy integer).

**Raises:** `AttributeError` — a non-iterable layer (or an empty iterable) has no `weight` or `bias`
attribute.

**Example**

```python
import torch
from neutrino.primitives.quantization.transform.quantization import get_layer_size

get_layer_size(torch.nn.Linear(10, 4))  # 44 (40 weights + 4 biases)
```

## BaseQuantizer

```python
class neutrino.primitives.quantization.base.quantizer.BaseQuantizer(optimus, optimus_generator)
```

Applicator whose operations are [`QuantizationOperation`](#quantizationoperation) objects: it generates
one `LayerOperator` per layer with its generator, then executes the operators on the model. Defined in
`neutrino/primitives/quantization/base/quantizer.py` (`base/__init__.py` exports nothing). Also
available as `neutrino.BaseQuantizer`.

`BaseQuantizer` subclasses `OptimusApplicator` and inherits its constructor and its methods `apply`,
`get_layers`, `get_operator_names`, and `get_op_params` (see [neutrino.core](neutrino-core.md)).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` or `OptimusExecutor` | required | An `Optimus` is wrapped in `OptimusExecutor(optimus)`, which reads `optimus.config`. |
| `optimus_generator` | `OptimusGenerator` | required | Generator of the `LayerOperator` list, for example [`LayerwiseQuantizationGenerator`](#layerwisequantizationgenerator). |

**Attributes:** `optimus_executor`, `optimus_generator`.

### BaseQuantizer.quantize

```python
BaseQuantizer.quantize(*args, **kwargs)
```

Alias of the inherited `apply(model, fine_tuner=None, dryrun=False, verbose=False)`: generates the
operators from `model` and executes them.

**Returns:** `torch.nn.Module` — `model`, modified in place.

### BaseQuantizer.lazy_quantize

```python
BaseQuantizer.lazy_quantize(model, methods=None, q_params=None, lgetter=None, fine_tuner=None, verbose=False)
```

Quantizes the layers returned by `lgetter` (or by the generator's layer getter), with methods and
parameters taken from the generated operators unless given, through the module function
[`quantize`](#quantize).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model to quantize in place. |
| `methods` | `list` or `None` | `None` | One method name (or `None` to keep the layer) per layer. `None` uses the operator names. |
| `q_params` | `list` or `None` | `None` | One parameter dictionary per layer. `None` uses the operator parameters. |
| `lgetter` | `LayersGetter` or `None` | `None` | Layer getter. `None` uses `get_layers(model)`. |
| `fine_tuner` | any | `None` | Forwarded to the executor, which does not use it. |
| `verbose` | `bool` | `False` | Logs the operators with [`log_op`](#log_op). |

**Returns:** `torch.nn.Module` — `model`, modified in place.

**Raises:** `RuntimeError` — `methods`, `q_params`, and the layers do not have the same length.

## ABQuantizer

```python
class neutrino.primitives.quantization.base.quantizer.ABQuantizer(optimus, layer_getter=None, optimus_generator=None, **q_params)
```

Quantizer used by [`ModelQuantize.quantize_model`](#quantize_model). Subclass of
[`BaseQuantizer`](#basequantizer) and `ABOptimusApplicator`.

- With `optimus_generator`, uses it as is; `layer_getter` and `q_params` are ignored.
- Otherwise, creates `QuantizationOperation(**q_params)` and an `OptimusSimpleGenerator(layer_getter,
  operation)` that applies the same operation to every selected layer.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` or `OptimusExecutor` | required | See [`BaseQuantizer`](#basequantizer). |
| `layer_getter` | `LayersGetter` | `None` | Layer getter of the generated `OptimusSimpleGenerator`. Pass a `LayersGetter` instance: any other value goes through `LayersGetter.factory()` without a configuration and raises `TypeError`. |
| `optimus_generator` | `OptimusGenerator` or `None` | `None` | Ready-made generator. |
| `**q_params` | | | Keyword arguments of [`QuantizationOperation`](#quantizationoperation); must contain at least `method` and `wbits` when `optimus_generator` is `None`. |

**Raises:** `TypeError` — `optimus_generator` is `None` and `q_params` lacks `method` or `wbits`.

From `ABOptimusApplicator`, `ABQuantizer` also has the `operation` property (get or set the operation
of the generator) and the methods `generate_layer_operators(layers)`, `operations(filter_none=False)`,
and the static method `make_generator(operation=None, layer_getter=None, **kwargs)`.

## Quantizer

```python
class neutrino.primitives.quantization.base.quantizer.Quantizer(optimus, layer_getter=None)
```

Subclass of [`BaseQuantizer`](#basequantizer). The constructor builds its generator with
`build_generator(layer_getter)`, that is with a `NoneOperation`.

> **Warning:** The class docstring describes a quantizer of Conv2D layers with `q_params`, but the
> constructor has no `q_params` argument: every generated operator is a no-op, and `quantize()` leaves
> the layers unchanged. Use [`ABQuantizer`](#abquantizer) to quantize layers.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` or `OptimusExecutor` | required | See [`BaseQuantizer`](#basequantizer). |
| `layer_getter` | `LayersGetter` | `None` | Layer getter of the generator. |

### build_generator

```python
staticmethod Quantizer.build_generator(layer_getter, q_params=None)
```

Builds an `OptimusSimpleGenerator` that applies one operation to every layer.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer_getter` | `LayersGetter` | required | Layer getter of the generator. |
| `q_params` | `dict` or `None` | `None` | `None` uses a `NoneOperation`; otherwise `QuantizationOperation(**q_params)`. |

**Returns:** `OptimusSimpleGenerator`.

## QuantizationOperation

```python
class neutrino.primitives.quantization.base.quantizer.QuantizationOperation(method, wbits, abits=None, **kwargs)
```

Operation that stores a quantization method and its parameters before the layer is known, and turns
them into a `LayerOperator` for each layer. Subclass of `OptimusOperation` (see
[neutrino.core](neutrino-core.md)). The class docstring says it only applies to Conv2D layers; the
code has no such restriction.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `method` | `str` | required | Name of a registered primitive (`'qat'`). Stored as `name`. |
| `wbits` | `int` | required | Weight bit width. |
| `abits` | `int` or `None` | `None` | Activation bit width. `None` uses `wbits`. |
| `**kwargs` | | | Other primitive parameters (`weight_polarity`, `weight_channel_quant`, `act_symmetric`, `act_polarity`, `rnn_unroll`). Stored as `extra_q_params`. |

**Attributes:** `name`, `wbits`, `abits`, `extra_q_params`, and the class attribute
`DEFAULT_PARAMS_MAP`.

`DEFAULT_PARAMS_MAP` maps preset names to constructor arguments for the inherited
`OptimusOperation.factory(op_params)`: `qat_2`, `qat_2_1`, `qat_4`, `qat_8`, `qat_2_8`, `qat_4_8`,
`qat_8_2`, `qat_8_4`, `qat_4_2`, `qat_2_4` (`qat_<wbits>` or `qat_<wbits>_<abits>`).

> **Warning:** The presets also contain `weight_quantizer`, `act_quantizer`, and `act_channel_quant`.
> These keys are forwarded to the `QAT` primitive, which does not accept them, so executing an
> operator built from a preset raises `TypeError`. `ModelQuantize` does not use the presets.

Other inherited methods: `make_from_args(layer, *args, **kwargs)` (class method),
`make_from_template(layer=None, **kwargs)`, and `iter_over(make_method)` (static method).

**Example**

```python
from neutrino.primitives.quantization.base.quantizer import QuantizationOperation

op = QuantizationOperation("qat", 4, weight_polarity="bipolar")
op.to_dict()
# {'weight_polarity': 'bipolar', 'wbits': 4, 'abits': 4, 'method': 'qat'}
```

### q_params

```python
property QuantizationOperation.q_params
```

New dictionary with `extra_q_params`, `wbits`, and `abits`: the parameters passed to the primitive.

### make_layer_operator

```python
QuantizationOperation.make_layer_operator(layer)
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer` | `torch.nn.Module` | required | Layer the operator applies to. |

**Returns:** `LayerOperator` — `LayerOperator(layer, name, q_params)`.

**Raises:** `RuntimeError` — `<name> primitive not registered in Optimus` when no primitive is
registered under `name`.

### to_dict

```python
QuantizationOperation.to_dict()
```

**Returns:** `dict` — [`q_params`](#q_params) plus `'method': name`.

## LayerwiseQuantizationGenerator

```python
class neutrino.primitives.quantization.base.quantizer.LayerwiseQuantizationGenerator(layer_getter, operation, global_params, layer_params)
```

Generator that builds one [`QuantizationOperation`](#quantizationoperation) per layer, from the global
settings overridden by the exact-name entry of the layer. Subclass of `OptimusSimpleGenerator`.
[`ModelQuantize.quantize_model`](#quantize_model) uses it when `layer_quant_config` is not empty.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer_getter` | `LayersGetter` | required | Getter with `get_named_from_model()` (for example the one of [`get_layer_getter`](#get_layer_getter)). |
| `operation` | `OptimusOperation` | required | Default operation, returned by `operations()`. Not used by `generate()`. |
| `global_params` | `dict` | required | `QuantizationOperation` keyword arguments shared by all layers (`method`, `wbits`, ...). |
| `layer_params` | `dict` | required | Module path to overriding keyword arguments. |

**Attributes:** `layer_getter`, `global_params`, `layer_params`.

### generate

```python
LayerwiseQuantizationGenerator.generate(model)
```

1. Gets the selected `(name, layer)` pairs with `layer_getter.get_named_from_model(model)`.
2. Adds the layers listed in `layer_params` that the getter did not select, except the names in
   `layer_getter.skip_modules` (info log), in `model.named_modules()` order.
3. For each layer, merges `global_params` with its `layer_params` entry and creates
   `QuantizationOperation(**params).make_layer_operator(layer)`.

`global_params` and `layer_params` must not contain `quantization_type`: every key reaches the `QAT`
primitive, which rejects unknown keywords. `ModelQuantize` removes it.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model to scan. |

**Returns:** `list` — one `LayerOperator` per layer.

**Raises:** `RuntimeError` — the method is not a registered primitive.

## quantize

```python
neutrino.primitives.quantization.base.quantizer.quantize(optimus, model, methods, q_params, layers, fine_tuner=None, verbose=False, op_cls=QuantizationOperation)
```

Quantizes `model` from explicit lists, without a quantizer object. For each layer, a `None` method
creates a no-op operator (the layer is kept); otherwise the operator is
`op_cls.make_from_args(layer, method, **params)`. The operators are executed by
`OptimusExecutor(optimus)`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` | required | `Optimus` whose `model_transformer` wraps `model`. |
| `model` | `torch.nn.Module` | required | Model to quantize in place. |
| `methods` | `list` | required | One method name or `None` per layer. |
| `q_params` | `list` of `dict` | required | One dictionary of `op_cls` keyword arguments (without the method) per layer. |
| `layers` | `list` | required | Modules of `model` to transform. |
| `fine_tuner` | any | `None` | Forwarded to the executor, which does not use it. |
| `verbose` | `bool` | `False` | Logs the operators with [`log_op`](#log_op). |
| `op_cls` | `type` | `QuantizationOperation` | Operation class used to build the operators. |

**Returns:** `torch.nn.Module` — `model`, modified in place.

**Raises:** `RuntimeError` — `Lists of layers, q_params should be of equal length` when `layers`,
`q_params`, and `methods` have different lengths.

**Example**

```python
from neutrino.primitives.quantization.base.quantizer import quantize

# quantizer is the ModelQuantize of the example above, before quantize_model()
quantize(quantizer.optimus, model, ["qat", None],
         [{"wbits": 4, "weight_polarity": "bipolar"}, {}], [model[0], model[3]])
```

## log_op

```python
neutrino.primitives.quantization.base.quantizer.log_op(operations)
```

Logs, at debug level, the names and then the parameters of `operations` (`None` for no-op operators).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `operations` | `list` | required | `LayerOperator` objects. |

**Returns:** `None`.

## neutrino.primitives.quantization.qmn

```python
from neutrino.primitives.quantization import qmn
```

QMN (Qm.n fixed point) helpers. A QMN tensor is stored as integers `q` with `real = q * 2^-n` and zero
point 0, so every rescaling is a bit shift. Defined in `neutrino/primitives/quantization/qmn.py`; the
names are not re-exported by any `__init__.py`.

`ModelAdapter.apply_qmn()` (called by `ModelAdapter.export()`) runs
[`apply_qmn_to_model`](#apply_qmn_to_model), then [`apply_qmn_activations`](#apply_qmn_activations), on
the model after QAT; it also prevents a second run on the same model. The ONNX export
([neutrino.export](neutrino-export.md)) reuses `is_power_of_two`, `qmn_format`, `quant_range`,
`round_scale_to_pow2`, `pick_exponent`, `window_exponents`, and `Pow2ErrorTotals`. See
[QMN quantization](../qmn-quantization.md) for the workflow and the rounding modes.

### apply_qmn_to_model

```python
neutrino.primitives.quantization.qmn.apply_qmn_to_model(model, quantization_type, layer_quant_config=None, model_args=None)
```

Rounds, in place, the scale of every weight quantizer (`QATQuan_w`) of every QAT layer
(`QuantizedModule`) whose resolved `quantization_type.weights` is `'qmn'`. The rounding mode is the
layer's `qmn_rounding` (default `'mse'`).

1. When a target quantizer is not initialized yet, or is not a power of two with `mse`, runs one forward
   pass on `model_args` in eval mode without gradients, and captures the tensor each quantizer receives
   (for example the BatchNorm-folded weight of `QATConv2DBN`). The training flag of every module is
   restored afterwards.
2. Rounds every scale that is not already a power of two with
   [`round_scale_to_pow2`](#round_scale_to_pow2) (per channel along axis 0 when the quantizer is
   per-channel and has several scales).
3. Freezes every target scale (`requires_grad=False`), marks the quantizer initialized
   (`init_state = 1`), and sets `quantization_type = 'qmn'` and `qmn_rounding` on it. Scales that were
   already powers of two are kept, frozen, and recorded.
4. Sets `model._neutrino_qmn_weights_applied = True`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model after QAT. |
| `quantization_type` | `dict` | required | Global `quantization_type`. |
| `layer_quant_config` | `dict` or `None` | `None` | Per-layer configuration; a layer's `quantization_type` fields win. |
| `model_args` | `tuple` or `None` | `None` | Positional inputs of the capture forward pass. |

**Returns:** `list` of `dict` — one record per weight quantizer of a QMN layer, with the keys `kind`
(`'weight'`), `layer`, `quantizer`, `bits`, `signed`, `per_channel`, `rounding`, `old_scale`,
`new_scale`, `frac_bits`, and `int_bits`.

**Raises:** `ValueError` — `apply_qmn needs model_args to run a forward pass` when a forward pass is
needed and `model_args` is `None`; `RuntimeError` — an `mse` weight quantizer did not run during the
forward pass.

### apply_qmn_activations

```python
neutrino.primitives.quantization.qmn.apply_qmn_activations(model, quantization_type, layer_quant_config=None, batches=None)
```

Rounds, in place, the scale of every symmetric activation quantizer (`QATQuan_a_sym`) of every QAT
layer whose resolved `quantization_type.activations` is `'qmn'`.

1. Sets `model._neutrino_qmn_activations_applied = True`, and returns `[]` when there is no target.
2. Runs one pass over `batches` in eval mode without gradients (a tuple or list batch is unpacked as
   positional arguments), with a forward hook on each target. For `mse`, the hook accumulates the
   error of each candidate exponent in a [`Pow2ErrorTotals`](#pow2errortotals) built from
   [`window_exponents`](#window_exponents) of the (initialized) scale.
3. Rounds every scale that is not already a power of two with [`pick_exponent`](#pick_exponent).
   A non-`mse` quantizer that never ran and was never initialized is skipped with a warning.
4. Freezes the scale, marks the quantizer initialized, and sets `quantization_type` and
   `qmn_rounding` on it, as for weights.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `torch.nn.Module` | required | Model after QAT. |
| `quantization_type` | `dict` | required | Global `quantization_type`. |
| `layer_quant_config` | `dict` or `None` | `None` | Per-layer configuration; a layer's `quantization_type` fields win. |
| `batches` | iterable or `None` | `None` | Calibration inputs on the model device: tensors, or tuples of positional arguments. Required when at least one layer has QMN activations. |

**Returns:** `list` of `dict` — one record per rounded activation quantizer, with the same keys as
[`apply_qmn_to_model`](#apply_qmn_to_model), `kind='activation'` and `per_channel=False`.

**Raises:** `ValueError` — a QMN layer contains an asymmetric quantizer (`QATQuan_a_asym`); `ValueError`
— `QMN activations need calibration data (calib_path) to round their scales` when `batches` is empty;
`RuntimeError` — an `mse` activation quantizer did not run on the calibration data.

### round_scale_to_pow2

```python
neutrino.primitives.quantization.qmn.round_scale_to_pow2(scale, mode, x=None, bits=8, signed=True, axis=None)
```

Rounds a quantization scale to a power of two. The absolute value of the scale is used.

| Mode | Exponent |
|------|----------|
| `'floor'` | `floor(log2(s))` |
| `'ceil'` | `ceil(log2(s))` |
| `'nearest'` | `floor(log2(s) + 0.5)` (nearest in the log2 domain) |
| `'mse'` | The exponent from `floor(log2(s)) - 1` to `ceil(log2(s)) + 1` with the smallest squared quantization error on `x`; ties keep the larger scale |

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `scale` | `torch.Tensor`, NumPy array, or scalar | required | One scale (per tensor) or one scale per channel of `x` along `axis`. |
| `mode` | `str` | required | One of [`QMN_ROUNDING_MODES`](#qmn_rounding_modes). |
| `x` | tensor or `None` | `None` | Tensor quantized with this scale; required for `'mse'`. |
| `bits` | `int` | `8` | Bit width of the integer grid used by `'mse'`. |
| `signed` | `bool` | `True` | Signed (two's complement) or unsigned integer grid. |
| `axis` | `int` or `None` | `None` | Channel axis of `x` for per-channel scales; `None` for per-tensor. |

**Returns:** scales with the shape of `scale`: a NumPy array when `scale` is not a tensor, otherwise a
tensor on the device of `scale`, with its dtype (`torch.float32` when `scale` is not floating point).

**Raises:** `ValueError` — invalid `mode`; `'mse'` without `x`; several scales with `axis=None`; or a
number of scales different from the number of channels along `axis`.

**Example**

```python
import torch
from neutrino.primitives.quantization.qmn import round_scale_to_pow2

round_scale_to_pow2(torch.tensor(0.3), "nearest")  # tensor(0.2500)
round_scale_to_pow2(torch.tensor(0.3), "ceil")     # tensor(0.5000)
```

### pick_exponent

```python
neutrino.primitives.quantization.qmn.pick_exponent(mode, scale, totals=None)
```

Chooses the exponent `k` (scale `2^k`) of a per-tensor scale. `'floor'`, `'ceil'`, and `'nearest'` work
as in [`round_scale_to_pow2`](#round_scale_to_pow2). `'mse'` returns
`totals.best(window_exponents(scale))`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `mode` | `str` | required | One of [`QMN_ROUNDING_MODES`](#qmn_rounding_modes). |
| `scale` | `float` | required | Trained scale (its absolute value is used). |
| `totals` | [`Pow2ErrorTotals`](#pow2errortotals) or `None` | `None` | Error totals covering the window of `scale`; required for `'mse'`. |

**Returns:** `int` — the exponent; `0` when `scale` is zero or not finite.

**Raises:** `ValueError` — invalid `mode`; `'mse'` without `totals`; no measured candidate in the
window.

### window_exponents

```python
neutrino.primitives.quantization.qmn.window_exponents(scale)
```

Candidate exponents of the `'mse'` mode: from `floor(log2(s)) - 1` to `ceil(log2(s)) + 1`. When `s` is
already a power of two `2^k`, the window is `k - 1, k, k + 1`. A zero or non-finite scale uses the
window around `2^0`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `scale` | `float` | required | Scale (its absolute value is used). |

**Returns:** `list` of `int`.

**Example**

```python
window_exponents(0.3)   # [-3, -2, -1, 0]
window_exponents(0.25)  # [-3, -2, -1]
```

### resolve_quantization_type

```python
neutrino.primitives.quantization.qmn.resolve_quantization_type(global_type, layer_quant_config, name)
```

Returns the `quantization_type` of one layer: the fields of its `layer_quant_config` entry win; missing
fields, and layers without an entry, use `global_type`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `global_type` | `dict` | required | Global `quantization_type`. |
| `layer_quant_config` | `dict` or `None` | required | Per-layer configuration. |
| `name` | `str` | required | Module path of the layer. |

**Returns:** `dict` — `{**global_type, **layer_quantization_type}`.

### any_qmn

```python
neutrino.primitives.quantization.qmn.any_qmn(global_type, layer_quant_config, kind='weights')
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `global_type` | `dict` or `None` | required | Global `quantization_type`. |
| `layer_quant_config` | `dict` or `None` | required | Per-layer configuration. |
| `kind` | `str` | `'weights'` | `'weights'` or `'activations'`. |

**Returns:** `bool` — `True` when `kind` is `'qmn'` globally or in the `quantization_type` of any
`layer_quant_config` entry.

### quant_range

```python
neutrino.primitives.quantization.qmn.quant_range(bits, signed)
```

Integer range used by the QAT quantizers.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `bits` | `int` | required | Bit width. |
| `signed` | `bool` | required | Two's complement range when `True`. |

**Returns:** `tuple` — `(-2^(bits-1), 2^(bits-1) - 1)` when signed, `(0, 2^bits - 1)` otherwise.

### is_power_of_two

```python
neutrino.primitives.quantization.qmn.is_power_of_two(scale)
```

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `scale` | tensor, NumPy array, or scalar | required | Scale or scales to check. |

**Returns:** `bool` — `True` when every element is a positive, finite power of two; `False` for an
empty input.

### qmn_format

```python
neutrino.primitives.quantization.qmn.qmn_format(scale, bits, signed)
```

Qm.n format of power-of-two scales: fractional bits `n = -log2(scale)` and integer bits
`m = bits - n - 1` when signed, `m = bits - n` otherwise. `n` is truncated to an integer, so the result
is exact only for powers of two.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `scale` | tensor, NumPy array, or scalar | required | One or more scales. |
| `bits` | `int` | required | Bit width. |
| `signed` | `bool` | required | Signed integer grid. |

**Returns:** `tuple` — `(frac_bits, int_bits)`, two lists with one `int` per scale.

**Example**

```python
qmn_format(0.125, 8, True)  # ([3], [4])  -> Q4.3
```

### Pow2ErrorTotals

```python
class neutrino.primitives.quantization.qmn.Pow2ErrorTotals(exponents, bits=8, signed=True, clamp=None)
```

Running sum of squared quantization error for a fixed set of candidate exponents. It measures the
`'mse'` mode over a whole calibration set without storing the data. The fake quantization
`Q(x; 2^k)` divides by the scale, rounds, clamps to [`quant_range`](#quant_range)`(bits, signed)`, and
multiplies back, like the QAT quantizers.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `exponents` | iterable of `int` | required | Candidate exponents (duplicates removed, sorted). |
| `bits` | `int` | `8` | Bit width. |
| `signed` | `bool` | `True` | Signed integer grid. |
| `clamp` | callable or `None` | `None` | Function applied to each batch before measuring, for example `lambda x: x.clamp_min(0)`. |

**Attributes:** `exponents`, `bits`, `signed`, `qmin`, `qmax`, `clamp`, `errors` (exponent to
accumulated error, `float`), `count` (number of values seen).

**update(x)** — Adds `sum((Q(x; 2^k) - x)^2)` of the batch `x` (tensor or NumPy array, flattened,
computed in `float32` and summed in `float64`) to every candidate. An empty batch is ignored. Returns
`None`.

**best(candidates=None)** — Returns the exponent with the lowest total error among `candidates`
(default: all exponents); ties go to the larger exponent. Candidates that were never tracked are
ignored. Raises `ValueError` when no candidate is left.

**Example**

```python
import torch
from neutrino.primitives.quantization.qmn import Pow2ErrorTotals

totals = Pow2ErrorTotals([-7, -6, -5, -4], bits=8, signed=True)
for batch in [torch.randn(1000), torch.randn(1000)]:
    totals.update(batch)
k = totals.best()  # scale = 2 ** k
```

### QMN_ROUNDING_MODES

```python
neutrino.primitives.quantization.qmn.QMN_ROUNDING_MODES = ('mse', 'nearest', 'ceil', 'floor')
```

Valid values of `quantization_type.qmn_rounding`. See
[QMN quantization](../qmn-quantization.md#rounding-modes).

## Related pages

- [Reference API overview](index.md)
- [neutrino.primitives.quantization.algorithms](neutrino-primitives-quantization-algorithms.md)
- [Neutrino architecture](../architecture.md)
- [Layer selection and mixed precision](../layer-selection.md)
- [Supported layers](../supported-layers.md)
- [QMN quantization](../qmn-quantization.md)
