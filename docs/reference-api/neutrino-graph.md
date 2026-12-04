---
myst:
  html_meta:
    description: "Reference of neutrino.graph: the layer getters and condition helpers that select the layers to quantize, and the Graph, NodeView, and Node classes built from a traced PyTorch model."
---

# neutrino.graph

`neutrino.graph` selects the layers that Neutrino quantizes and builds a light computation graph of a
PyTorch model. The layer getters in `neutrino.graph.lgetter` turn `pattern`, `skip_modules`,
`bn_fuse`, `include_rnn`, and `include_attention` into a filter over `model.named_modules()`. The
classes in `neutrino.graph.graph` represent the traced model as nodes and edges; Neutrino uses the
graph to find the input and output layers of a model. You need this module only to debug layer
selection or to write a custom layer getter.

> **Note:** Internal API, documented for contributors and advanced debugging. It can change
> between releases without notice; prefer [ModelAdapter](neutrino.md#modeladapter).

`neutrino/graph/__init__.py` exports nothing, so import from the submodules:

```python
from neutrino.graph.lgetter import LayersGetter, TorchModuleFlatGetter, JITGraphGetter
from neutrino.graph.graph import Graph, NodeView, Node, GraphParsingError
```

`neutrino.graph.lgetter` also imports `Graph`, `Node`, and `GraphParsingError` from
`neutrino.graph.graph`, so `from neutrino.graph.lgetter import GraphParsingError` works too.

## Summary

**neutrino.graph.lgetter: classes**

| API | Description |
|-----|-------------|
| [`LayersGetter`](#layersgetter) | Base class: selects the modules of a model with a `condition(name, layer)` callable. |
| [`DefaultFlatGetter`](#defaultflatgetter) | Flat selection in `named_modules()` order, with first-conv and last-Linear trimming. |
| [`TorchModuleFlatGetter`](#torchmoduleflatgetter) | Getter built by `LayersGetter.factory` for `ModelAdapter`; adds `skip_modules`. |
| [`GraphGetter`](#graphgetter) | Abstract getter that orders layers with a parsed `Graph`. |
| [`JITGraphGetter`](#jitgraphgetter) | `GraphGetter` that parses a model with `torch.jit.trace`. |
| [`FixedGetter`](#fixedgetter) | Returns a fixed list of layers. |
| [`PrimitiveGetter`](#primitivegetter) | Returns the layers changed by given operations of an `Optimus` changelog. |

**neutrino.graph.lgetter: functions**

| API | Description |
|-----|-------------|
| [`base_condition`](#base_condition) | Builds the layer-type condition (conv, linear, groups, pointwise, RNN, attention, BatchNorm). |
| [`skip_module_condition`](#skip_module_condition) | Builds a condition that excludes (or keeps only) given modules or module names. |
| [`chain_conditions`](#chain_conditions) | Combines conditions with AND or OR. |

**neutrino.graph.graph: classes**

| API | Description |
|-----|-------------|
| [`NodeView`](#nodeview) | Ordered set of `Node` objects with filtering and ordering helpers. |
| [`Graph`](#graph) | Validated directed acyclic graph of `Node` objects, immutable with respect to its nodes. |
| [`Node`](#node) | Graph node holding a layer, its edges, and an attribute dictionary. |

**neutrino.graph.graph: functions**

| API | Description |
|-----|-------------|
| [`type_preserving_operation`](#type_preserving_operation) | Decorator: wraps a method that returns nodes into a new `Graph` or `NodeView`. |
| [`check_claims`](#check_claims) | Decorator: blocks edge changes on nodes claimed by a `Graph`. |

**neutrino.graph.graph: exceptions**

| API | Description |
|-----|-------------|
| [`GraphParsingError`](#graphparsingerror) | Raised when a model cannot be parsed into a `Graph`. |

## How ModelAdapter selects layers

`ModelAdapter.quantize()` creates a
[`ModelQuantize`](neutrino-primitives-quantization.md#modelquantize) object
(`neutrino/primitives/quantization/quantize.py`). Its `get_layer_getter()` method makes a call
equivalent to:

```python
LayersGetter.factory(
    pattern=config.get("pattern", ""),
    skip_modules=config.get("skip_modules"),
    quant_config=config,          # the full configuration dictionary
    model_args=model_args,
)
```

The factory always returns a [`TorchModuleFlatGetter`](#torchmoduleflatgetter). The configuration
keys map to the getter as follows:

| Configuration key | Getter argument or condition | Effect |
|-------------------|------------------------------|--------|
| `pattern` contains `input` | `include_first=True` | Keeps the first selected module when it is a convolution. |
| `pattern` contains `output` | `include_last=True`, `remove_last=False` | Keeps the last selected module when it is a `Linear`. |
| `pattern` contains `groups` | `include_groups=True` | Also selects convolutions with `groups > 1`. |
| `pattern` contains `linear` or `fc` | `include_linear=True` | Selects `nn.Linear`. |
| `pattern` contains `rnn`, `lstm`, or `gru` | `include_rnn=True` | Selects `nn.LSTM`, `nn.GRU`, and `nn.RNN`. |
| `pattern` contains `attention`, `transformer`, or `mha` | `include_attention=True` | Selects `nn.MultiheadAttention`; its internal `Linear` projections are then excluded. |
| `pattern` contains `conv` | `include_conv` | Used only by the `bn_fuse` check. Non-grouped convolutions are always selected. |
| `bn_fuse` | read by [`base_condition`](#base_condition) | `BatchNorm1d` and `BatchNorm2d` are selected when `true`. |
| `include_rnn`, `include_attention` | read by [`base_condition`](#base_condition) | Override the values derived from `pattern`. |
| `skip_modules` | [`skip_module_condition`](#skip_module_condition) chained with AND | Excludes the listed module paths. |

Keywords are matched with substring tests (`"fc" in pattern`); `pattern` is not a regular
expression. There are no separate `include` or `exclude` keys: use `pattern` keywords and
`skip_modules`.

The selected layers then reach the quantizer in one of two ways:

- Without `layer_quant_config`, the `Optimus` generator calls
  [`get_from_model`](#defaultflatgetter).
- With `layer_quant_config`,
  [`LayerwiseQuantizationGenerator`](neutrino-primitives-quantization.md#layerwisequantizationgenerator)
  calls [`get_named_from_model`](#defaultflatgetter) and adds every module listed in `layer_quant_config`
  that is not in `skip_modules`, even when the getter did not select it.

Two other components use this module:

- The [`OptimusExecutor`](neutrino-core.md#optimusexecutorexecute) parses the model with
  [`JITGraphGetter`](#jitgraphgetter) and compares each layer with `graph.inputs()` and
  `graph.outputs()` to apply `input_layer_*` and `output_layer_*` bit widths. The bit-width mapping
  manager in `neutrino/model_adapter.py` does the same on a copy of the model in train mode when one
  of these keys is set.
- [`ModelTransformer`](neutrino-core.md#modeltransformer) records the index of each replaced layer in
  [`LayersGetter.flat_view`](#layersgetter) in its changelog, and
  [`Optimus.rebuild_arch`](neutrino-core.md#optimusrebuild_arch) uses the same view to find layers
  again.

> **Warning:** Trimming happens after filtering. When `skip_modules` removes the first or last
> layer, the next selected convolution (without `input`) or the previous selected `Linear` (without
> `output`) is trimmed instead. "First" and "last" follow `model.named_modules()` order.

See [Layer selection and mixed precision](../layer-selection.md) for the user-level rules.

## LayersGetter

```python
class neutrino.graph.lgetter.LayersGetter(condition)
```

Base class of all layer getters. A getter fetches modules from a model and filters them with
`condition`. Defined in `neutrino/graph/lgetter.py`.

`LayersGetter` derives from `abc.ABC` but declares no abstract method, so it can be instantiated
with any condition.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `condition` | callable | required | `condition(name, layer) -> bool`, called with each `(name, module)` pair of `model.named_modules()`. Stored as `self.condition`. |

**Methods**

| Method | Description |
|--------|-------------|
| `get_from_model(model)` | Returns a list of the modules `m` of `model.named_modules()` for which `self.condition(n, m)` is true, in `named_modules()` order. |
| `LayersGetter.flat_view(model)` | Static method. Returns the layers selected by `DefaultFlatGetter(include_conv=True, include_linear=True, include_groups=True, include_pointwise=True, include_first=True, remove_last=False, include_rnn=True, include_attention=True, quant_config=None)`: every convolution, `Linear` (except inside `MultiheadAttention`), RNN, and attention layer, plus BatchNorm layers when the global `bn_fuse` is true, without trimming. `ModelTransformer` uses the index in this list to identify layers. |
| [`LayersGetter.factory(...)`](#layersgetterfactory) | Static method. Builds the getter used by `ModelAdapter`. |

**Example**

```python
import torch.nn as nn
from neutrino.graph.lgetter import LayersGetter

model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3))
getter = LayersGetter(lambda name, layer: isinstance(layer, nn.Conv2d))
print(len(getter.get_from_model(model)))  # 2
```

### LayersGetter.factory

```python
LayersGetter.factory(pattern=None,
                     skip_modules: Optional[List[str]] = None,
                     quant_config: Optional[Dict[str, Any]] = None,
                     model_args: Optional[Union[Dict[str, Any], Tuple[Any, ...]]] = None)
```

Static method. Parses `pattern` and returns a [`TorchModuleFlatGetter`](#torchmoduleflatgetter).
When `pattern` is already a `LayersGetter`, the factory returns it unchanged.

Flags derived from `pattern` (`None` is treated as `""`):

| Flag | Value |
|------|-------|
| `include_first` | `"input" in pattern` |
| `include_last` | `"output" in pattern` |
| `remove_last` | `"output" not in pattern` |
| `include_groups` | `"groups" in pattern` |
| `include_linear` | `"linear"` or `"fc"` in `pattern` |
| `include_conv` | `"conv" in pattern`, or `True` when `pattern` contains none of `conv`, `linear`, `fc`, `rnn`, `lstm`, `gru`, `attention`, `transformer`, `mha` |
| `include_rnn` | `"rnn"`, `"lstm"`, or `"gru"` in `pattern` |
| `include_attention` | `"attention"`, `"transformer"`, or `"mha"` in `pattern` |

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `pattern` | `str`, `LayersGetter`, or `None` | `None` | Keyword string, or a getter returned as is. |
| `skip_modules` | `Optional[List[str]]` | `None` | Module paths to exclude. |
| `quant_config` | `Optional[Dict[str, Any]]` | `None` | Configuration dictionary. Must contain the key `bn_fuse` unless `pattern` is a getter. Also read by [`base_condition`](#base_condition). |
| `model_args` | `Optional[Union[Dict[str, Any], Tuple[Any, ...]]]` | `None` | Example inputs; stored on the getter, not used for selection. |

**Returns:** `LayersGetter` — `pattern` itself, or a new `TorchModuleFlatGetter`.

**Raises:** `ValueError` — when `quant_config['bn_fuse']` is true, `include_conv` is false, and
`groups` is not in `pattern` (for example `pattern="linear"`); `TypeError` — when `quant_config` is
`None` and `pattern` is not a getter; `KeyError` — when `quant_config` has no `bn_fuse` key.

**Example**

```python
import torch.nn as nn
from neutrino.graph.lgetter import LayersGetter

model = nn.Sequential(
    nn.Conv2d(3, 16, 3),               # "0"
    nn.ReLU(),                         # "1"
    nn.Conv2d(16, 16, 3, groups=16),   # "2" depthwise
    nn.Conv2d(16, 32, 1),              # "3" pointwise
    nn.AdaptiveAvgPool2d(1),           # "4"
    nn.Flatten(),                      # "5"
    nn.Linear(32, 10),                 # "6"
)
getter = LayersGetter.factory("conv|linear|output", quant_config={"bn_fuse": False})
print([name for name, _ in getter.get_named_from_model(model)])
```

```text
['3', '6']
```

`"0"` is trimmed because `input` is not in `pattern`, and `"2"` is not selected because `groups` is
not in `pattern`. With `"conv|groups|linear|input|output"` the result is `['0', '2', '3', '6']`.

## DefaultFlatGetter

```python
class neutrino.graph.lgetter.DefaultFlatGetter(include_conv=True, include_linear=False, include_groups=False,
                                                include_pointwise=True, include_first=False, remove_last=True,
                                                include_rnn=True, include_attention=True, quant_config=None)
```

Selects layers with [`base_condition`](#base_condition) in `model.named_modules()` order, then trims
the first and last selected layers. Subclass of [`LayersGetter`](#layersgetter).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `include_conv` | `bool` | `True` | Select convolutions (`torch.nn.modules.conv._ConvNd` subclasses). |
| `include_linear` | `bool` | `False` | Select `nn.Linear`. |
| `include_groups` | `bool` | `False` | Also select convolutions with `groups > 1`. |
| `include_pointwise` | `bool` | `True` | Select convolutions whose kernel size is 1 in every dimension. |
| `include_first` | `bool` | `False` | Keep the first selected layer. When `False`, the first layer is removed only if it is a convolution and at least two layers are selected. |
| `remove_last` | `bool` | `True` | Remove the last selected layer when it is an `nn.Linear`. |
| `include_rnn` | `bool` | `True` | Select `nn.LSTM`, `nn.GRU`, `nn.RNN`. |
| `include_attention` | `bool` | `True` | Select `nn.MultiheadAttention`. |
| `quant_config` | `dict` or `None` | `None` | Passed to [`base_condition`](#base_condition) (`bn_fuse`, `include_rnn`, `include_attention`). |

**Methods**

| Method | Returns | Description |
|--------|---------|-------------|
| `get_from_model(model)` | `list` of `nn.Module` | Selected layers after trimming. Linear layers inside an `nn.MultiheadAttention` are excluded when `include_attention` is true. |
| `get_named_from_model(model)` | `list` of `(str, nn.Module)` | Same selection, with the dotted module name of each layer. |

Trimming order: the last `Linear` is removed first (if `remove_last`), then the first convolution (if
not `include_first`).

## TorchModuleFlatGetter

```python
class neutrino.graph.lgetter.TorchModuleFlatGetter(
    include_conv: bool,
    include_first: bool,
    include_last: bool,
    remove_last: bool,
    include_linear: bool,
    include_groups: bool,
    include_rnn: bool = True,
    include_attention: bool = True,
    skip_modules: Optional[List[str]] = None,
    quant_config: Optional[Dict[str, Any]] = None,
    model_args: Optional[Union[Dict[str, Any], Tuple[Any, ...]]] = None,
)
```

The getter returned by [`LayersGetter.factory`](#layersgetterfactory) and used by `ModelAdapter`.
Subclass of [`DefaultFlatGetter`](#defaultflatgetter); `get_from_model` and `get_named_from_model`
behave as in the parent class. The condition is
[`base_condition`](#base_condition)`(quant_config, include_linear, include_groups, include_pointwise=True, include_rnn, include_attention)`,
chained with `skip_module_condition(match_modules_names=skip_modules)` when `skip_modules` is not
empty.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `include_conv` | `bool` | required | Stored only. Convolutions are always selected (the base condition uses `include_conv=True`). |
| `include_first` | `bool` | required | Keep a first convolution. |
| `include_last` | `bool` | required | Stored only; trimming of the last layer is controlled by `remove_last`. |
| `remove_last` | `bool` | required | Remove a last `Linear`. |
| `include_linear` | `bool` | required | Select `nn.Linear`. |
| `include_groups` | `bool` | required | Also select grouped and depthwise convolutions. |
| `include_rnn` | `bool` | `True` | Select LSTM, GRU, RNN (overridden by `quant_config['include_rnn']` when present). |
| `include_attention` | `bool` | `True` | Select `MultiheadAttention` (overridden by `quant_config['include_attention']` when present). |
| `skip_modules` | `Optional[List[str]]` | `None` | Exact module paths never selected. |
| `quant_config` | `Optional[Dict[str, Any]]` | `None` | Configuration dictionary passed to `base_condition`. |
| `model_args` | `Optional[Union[Dict[str, Any], Tuple[Any, ...]]]` | `None` | Stored only. |

Every argument is stored as an attribute of the same name. `LayerwiseQuantizationGenerator` reads
`skip_modules` to avoid forcing skipped layers listed in `layer_quant_config`.

## GraphGetter

```python
class neutrino.graph.lgetter.GraphGetter(strict_parsing=False, include_linear=False, include_groups=False,
                                          include_pointwise=True, include_rnn=True, include_attention=True,
                                          trim_io=True, view_type='computational', sub_view_type='shortest',
                                          match_modules=None, match_modules_names=None,
                                          include_matching_modules=False)
```

Abstract getter that orders the selected layers with a parsed [`Graph`](#graph). Subclasses implement
`parse_model(model)`, which returns a `Graph`. Use [`JITGraphGetter`](#jitgraphgetter) for a concrete
implementation.

The condition is `base_condition(None, include_linear, True, include_groups, include_pointwise, include_rnn, include_attention)`
chained (AND) with
`skip_module_condition(match_modules, match_modules_names, include_matching_modules)`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `strict_parsing` | `bool` | `False` | Re-raise `GraphParsingError`. When `False`, fall back to a `DefaultFlatGetter`. |
| `include_linear` | `bool` | `False` | Select `nn.Linear`. |
| `include_groups` | `bool` | `False` | Also select grouped convolutions. |
| `include_pointwise` | `bool` | `True` | Select 1x1 convolutions. |
| `include_rnn` | `bool` | `True` | Select LSTM, GRU, RNN. |
| `include_attention` | `bool` | `True` | Select `MultiheadAttention`. |
| `trim_io` | `bool` or `int` | `True` | Number of times (`int(trim_io)`) the input and output nodes are removed. Non-computational views support at most 1. |
| `view_type` | `str` | `'computational'` | `'computational'`, `'distance_from_outputs'`, or `'distance_from_inputs'`. |
| `sub_view_type` | `str` | `'shortest'` | `'shortest'` or `'longest'` path, for the distance views. |
| `match_modules` | iterable of `nn.Module` or `None` | `None` | Modules matched by `skip_module_condition`. |
| `match_modules_names` | iterable of `str` or `None` | `None` | Module names matched by `skip_module_condition`. |
| `include_matching_modules` | `bool` | `False` | `False`: exclude matched modules. `True`: keep only matched modules. |

**Raises:** `AssertionError` — when `view_type` or `sub_view_type` is not one of the allowed values.

**Class attributes**

| Name | Value |
|------|-------|
| `recognized_layer_types` | `(Linear, _ConvNd, BatchNorm1d, BatchNorm2d, LSTM, GRU, RNN, MultiheadAttention)` |

**Methods**

| Method | Description |
|--------|-------------|
| `parse_model(model)` | Abstract. Returns a `Graph` for `model`. |
| `get_from_model(model)` | See below. |

`get_from_model(model)`:

1. Calls `parse_model(model)`. On `GraphParsingError`, logs an error and re-raises if
   `strict_parsing`; otherwise logs a warning and returns
   `DefaultFlatGetter(include_linear=..., include_groups=..., include_pointwise=..., include_rnn=..., include_attention=...).get_from_model(model)`.
   This fallback ignores the `match_modules*` arguments and uses the `DefaultFlatGetter` trimming
   defaults.
2. `'computational'` view: keeps the nodes whose layer is a `recognized_layer_types` instance
   (connectivity preserved), trims the endpoints `int(trim_io)` times, sorts by
   `native_depth`, and filters with the condition. Returns a `list` of modules.
3. Distance views: groups the nodes by distance from the outputs (descending) or the inputs
   (ascending), removes the input and output nodes of the full graph when `trim_io` is 1, filters
   with the condition, and drops empty groups. Returns a `list` of `list` of modules.

## JITGraphGetter

```python
class neutrino.graph.lgetter.JITGraphGetter(strict_parsing=False, include_linear=False, include_groups=False,
                                             include_pointwise=True, include_rnn=True, include_attention=True,
                                             trim_io=True, view_type='computational', sub_view_type='shortest',
                                             match_modules=None, match_modules_names=None,
                                             include_matching_modules=False, model_args=None)
```

[`GraphGetter`](#graphgetter) that builds the graph by tracing the model with `torch.jit.trace`.
Neutrino creates it with only `model_args` and calls `parse_model` to find the input and output
layers.

**Parameters**

Same as [`GraphGetter`](#graphgetter), plus:

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model_args` | tuple, `torch.Tensor`, other object, or `None` | `None` | Example inputs for tracing. A tensor or other object is wrapped in a 1-tuple; tensors are moved to the device of the model. `None`: inferred (see below). |

**Class attributes**

| Name | Description |
|------|-------------|
| `GETATTR_KIND`, `PARAM_KIND` | `'prim::GetAttr'`, `'prim::Param'`: TorchScript node kinds used to resolve module paths of weights. |
| `CONSUMING_OP` | `frozenset` of ATen operators that become nodes: `addmm`, `matmul`, `linear`, `_convolution`, `batch_norm`, `lstm`, `gru`, `rnn_tanh`, `rnn_relu`, `_native_multi_head_attention`, `scaled_dot_product_attention` (all `aten::`). |
| `FUNCTIONAL_OP` | `{'aten::add_': 'Add', 'aten::add': 'Add'}`: operators that become nodes whose `layer` is the string `'Add'`. |
| `CONV_NODES`, `LINEAR_NODES`, `RNN_NODES`, `ATTENTION_NODES` | Tuples of ATen operator names by layer family. Not used by Neutrino. |
| `DEFAULT_IMAGE_SHAPE` | `(1, 3, 320, 320)`: last-resort example input shape. |

### JITGraphGetter.parse_model

```python
JITGraphGetter.parse_model(model)
```

Returns the [`Graph`](#graph) of `model`. The result is cached: a second call with the same model
object returns the same `Graph`.

1. Takes the device of the first parameter of `model`.
2. Uses `model_args`, or infers example inputs when it is `None`. The resolved inputs replace
   `self.model_args` and are reused by later calls.
3. If the model contains an `nn.MultiheadAttention`, builds a chain of nodes from the layers selected
   by a `DefaultFlatGetter` (convolutions; `Linear` only if `include_linear`; RNN and attention per the
   flags; BatchNorm if the global `bn_fuse` is true; no trimming), connected in `named_modules()`
   order, with `native_depth` 0, 100, 200, and so on. Otherwise calls
   [`parse_jit`](#jitgraphgetterparse_jit).
4. Wraps every exception of step 3 in `GraphParsingError`.

Example inputs are inferred in this order:

| Source | Example input |
|--------|---------------|
| `model._neutrino_model_args` (set by `ModelAdapter.quantize()`) | Used as given; tensors moved to the model device |
| First convolution is a `Conv2d` | `(1, in_channels, 320, 320)` |
| First convolution is a `Conv1d` | `(1, in_channels, 320)` |
| First LSTM, GRU, or RNN | `(1, 64, input_size)` if `batch_first`, else `(64, 1, input_size)` |
| First `MultiheadAttention` | Three identical tensors (query, key, value) of `(1, 64, embed_dim)` if `batch_first`, else `(64, 1, embed_dim)` |
| First `Linear` | First shape that runs in a forward pass: `(1, in_features)`, then `(1, c, l)` with `c * l == in_features`, `1 < c <= 256`, `l >= 4`, then `(1, in_features, s)` for `s` in 48, 64, 128, 320; `(1, in_features)` if none runs |
| None of the above | `DEFAULT_IMAGE_SHAPE` |

**Returns:** `Graph` — with `model` stored in `graph.model`.

**Raises:** `GraphParsingError` — when tracing or graph construction fails; `StopIteration` — when
`model` has no parameters.

> **Note:** For a `Linear`-first model, inference calls `model.eval()` and does not restore the
> previous mode. Pass `model_args` to avoid inference.

### JITGraphGetter.parse_jit

```python
JITGraphGetter.parse_jit(model, model_args)
```

Traces `model` with `torch.jit.trace(model, example_inputs=model_args)`, inlines the graph, and walks
it from the outputs. Each `CONSUMING_OP` or `FUNCTIONAL_OP` operator becomes a [`Node`](#node):

- `native_depth` is the unique id of the first output value of the operator in the trace.
- For a `CONSUMING_OP`, `layer` is the module whose `weight` the operator reads and `name` is its
  dotted path; both stay `None` if no weight is attributed to the operator.
- For a `FUNCTIONAL_OP`, `layer` is `'Add'` and `name` is `None`. `Add` nodes without edges are
  dropped.

**Returns:** `list` of `Node` (not yet a `Graph`).

**Raises:** `RuntimeError` — when `torch.jit.trace` fails (logged first) or when the module path of a
weight cannot be resolved.

**Example**

```python
import torch
import torch.nn as nn
from neutrino.graph.lgetter import JITGraphGetter

model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3))
graph = JITGraphGetter(model_args=(torch.rand(1, 3, 32, 32),)).parse_model(model)
print([n.name for n in graph.inputs()], [n.name for n in graph.outputs()])  # ['0'] ['2']
```

## FixedGetter

```python
class neutrino.graph.lgetter.FixedGetter(layers, condition=lambda l: l)
```

Returns a fixed set of layers given at construction. Subclass of [`LayersGetter`](#layersgetter).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layers` | `nn.Module` or iterable of `nn.Module` | required | Layers to return; converted with `cast_tuple` and stored in `self.layers`. |
| `condition` | callable | `lambda l: l` | One-argument filter `condition(layer)`. The default keeps every truthy layer. |

**Methods**

| Method | Description |
|--------|-------------|
| `get_from_model(model)` | Returns `list(filter(condition, layers))`. |

**Raises:** `AssertionError` — in `get_from_model`, when a layer is not a named submodule of `model`
(the root module, whose name is `""`, also fails).

## PrimitiveGetter

```python
class neutrino.graph.lgetter.PrimitiveGetter(optimus, primitives)
```

Returns the layers changed by given operations, read from the changelog of an `Optimus` object.
Subclass of [`LayersGetter`](#layersgetter); it does not call the parent constructor and has no
`condition` attribute.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` | required | Object with a `model_transformer.changelog` attribute (see [Optimus](neutrino-core.md#optimus) and [ModelChangeLogEntry](neutrino-core.md#modelchangelogentry)). |
| `primitives` | `str` or iterable of `str` | required | Operation names; converted with `cast_tuple`. |

**Methods**

| Method | Description |
|--------|-------------|
| `get_from_model(model)` | For each changelog entry whose `op['name']` is in `primitives`, returns `get_submodule(model, entry.submodule_name)`, in changelog order. |

## base_condition

```python
neutrino.graph.lgetter.base_condition(quant_config, include_linear=True, include_conv=True, include_groups=False,
                                      include_pointwise=True, include_rnn=True, include_attention=True)
```

Builds the layer-type condition used by every getter.

When `quant_config` is a non-empty `dict`:

- the module-level variable `neutrino.graph.lgetter.bn_fuse` is set to `quant_config.get('bn_fuse', False)`;
- `include_rnn` and `include_attention` are replaced by `quant_config['include_rnn']` and
  `quant_config['include_attention']` when these keys exist.

The returned `condition(name, layer)` is true for:

| Layer type | Condition |
|------------|-----------|
| `BatchNorm1d`, `BatchNorm2d` | The current value of `neutrino.graph.lgetter.bn_fuse` |
| `nn.Linear` | `include_linear`, except for a `Linear` inside an `nn.MultiheadAttention` when `include_attention` is true |
| Convolution (`_ConvNd`) | `include_conv`, and (`include_groups` or `groups <= 1`), and (`include_pointwise` or a kernel size other than 1) |
| `nn.LSTM`, `nn.GRU`, `nn.RNN` | `include_rnn` |
| `nn.MultiheadAttention` | `include_attention` |

Every other module returns false.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `quant_config` | `dict` or `None` | required | Configuration dictionary, or `None` to leave `bn_fuse` unchanged and use the arguments as given. |
| `include_linear` | `bool` | `True` | Select `nn.Linear`. |
| `include_conv` | `bool` | `True` | Select convolutions. |
| `include_groups` | `bool` | `False` | Also select convolutions with `groups > 1`. |
| `include_pointwise` | `bool` | `True` | Select convolutions whose kernel size is 1 in every dimension. |
| `include_rnn` | `bool` | `True` | Select LSTM, GRU, RNN. |
| `include_attention` | `bool` | `True` | Select `MultiheadAttention`. |

**Returns:** callable — `condition(name, layer) -> bool`.

> **Note:** `bn_fuse` is global state shared by all conditions; the last `base_condition` call with
> a configuration dictionary decides whether BatchNorm layers are selected. The set of `Linear` layers
> inside `MultiheadAttention` modules is filled only while `DefaultFlatGetter.get_from_model` or
> `get_named_from_model` runs; with a plain `LayersGetter`, those layers are not excluded.

## skip_module_condition

```python
neutrino.graph.lgetter.skip_module_condition(match_modules=None, match_modules_names=None,
                                             include_matching_modules=False)
```

Builds a condition that matches modules by object or by name. A layer matches when it is in
`match_modules` or its name is in `match_modules_names`.

| `include_matching_modules` | Matching layer | Other layers |
|----------------------------|----------------|--------------|
| `False` (skip a set of layers) | `False` | `True` |
| `True` (keep only a set of layers) | `True` | `False` |

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `match_modules` | collection of `nn.Module` or `None` | `None` | Modules to match (`in` test). |
| `match_modules_names` | collection of `str` or `None` | `None` | Exact dotted module names to match. |
| `include_matching_modules` | `bool` | `False` | See the table above. |

**Returns:** callable — `condition(name, layer) -> bool`.

## chain_conditions

```python
neutrino.graph.lgetter.chain_conditions(conditions, and_chain=True)
```

Combines conditions. The result returns `all(...)` of the conditions when `and_chain` is true and
`any(...)` otherwise.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `conditions` | iterable of callables | required | Each `cond(name, layer) -> bool`. Must be re-iterable (a list or tuple). |
| `and_chain` | `bool` | `True` | `True`: AND. `False`: OR. |

**Returns:** callable — `condition(name, layer) -> bool`.

**Example**

```python
import torch.nn as nn
from neutrino.graph.lgetter import (LayersGetter, base_condition,
                                    skip_module_condition, chain_conditions)

model = nn.Sequential()
model.add_module("features", nn.Conv2d(3, 8, 3))
model.add_module("pool", nn.AdaptiveAvgPool2d(1))
model.add_module("flatten", nn.Flatten())
model.add_module("classifier", nn.Linear(8, 10))

condition = chain_conditions((
    base_condition(None, include_linear=True, include_groups=True),
    skip_module_condition(match_modules_names=["classifier"]),
))
layers = LayersGetter(condition).get_from_model(model)  # [features]
```

## NodeView

```python
class neutrino.graph.graph.NodeView(nodes)
```

An ordered set of [`Node`](#node) objects with helper methods. Unlike [`Graph`](#graph), a
`NodeView` is not validated. Defined in `neutrino/graph/graph.py`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nodes` | iterable of `Node` | required | Stored as an `OrderedSet` (duplicates removed, order kept). |

`NodeView` supports `iter()`, `len()`, `in`, indexing (`view[i]`), and `reversed()`.

**Properties and methods**

| Member | Returns | Description |
|--------|---------|-------------|
| `nodes` | `OrderedSet` | Copy of the node set. |
| `inputs()` | `OrderedSet` | Nodes without input edges. |
| `outputs()` | `OrderedSet` | Nodes without output edges. |
| `unconnected()` | `OrderedSet` | Nodes without input and output edges. |
| `to_layers()` | iterator | `layer` of each node (a `map` object). |
| `to_attribute(attr)` | iterator | `getattr(node, attr)` for each node. |
| `computational_view()` | same type as `self` | Nodes sorted by `native_depth`. |
| `filter(condition)` | `NodeView` | Nodes for which `condition(node)` is true. Always a `NodeView`, also on a `Graph`. |
| `nodes_layer_filter(condition)` | `NodeView` | Nodes for which `condition(node.name, node.layer)` is true. |
| `copy()` | same type as `self` | New `Node` objects with the same layers and copied attributes; edges between copied nodes are rebuilt. |
| `NodeView.get_nodes_from_copy(cpy_nodes, nodes)` | `OrderedSet` | Static method. The nodes of `cpy_nodes` with the same `native_depth` as `nodes`, in the order of `nodes`. |

Edges are checked on the node, so `inputs()` and `outputs()` also consider edges to nodes outside
the view.

## Graph

```python
class neutrino.graph.graph.Graph(nodes, model=None, parent_graph=None)
```

A directed acyclic graph of [`Node`](#node) objects that represents a model. Subclass of
[`NodeView`](#nodeview). A `Graph` is immutable with respect to its nodes: every method that changes
the structure returns a new `Graph`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nodes` | iterable of `Node` | required | Nodes of the graph. |
| `model` | `nn.Module` or `None` | `None` | Model the graph represents; stored in `self.model`. |
| `parent_graph` | `Graph` or `None` | `None` | Graph this one is derived from; stored in `self.parent_graph`. When `None`, the new graph claims every node (see [`Node.claim`](#node)). |

**Raises:** `TypeError` — when depth-first searches from the root nodes and from the leaf nodes both
fail to reach exactly `nodes`; `TypeError` — when the graph has more than one node and at least one
node without edges.

**Methods** (in addition to the [`NodeView`](#nodeview) methods)

| Method | Returns | Description |
|--------|---------|-------------|
| `dfs_view(flow='inputs')` | `Graph` | Same nodes in depth-first order. |
| `topo_view(flow='inputs')` | `Graph` | Same nodes in topological order along `flow`. |
| `endpoints_trimmed_view(trim=1, trim_inputs=None, trim_outputs=None)` | `Graph` | Copy without the input nodes (repeated `trim_inputs` times) and output nodes (repeated `trim_outputs` times); `None` uses `trim`. |
| `subgraph(sub_nodes, preserve_connectivity=False)` | `Graph` | Copy that keeps only `sub_nodes`. With `preserve_connectivity=True`, `A->B->C` with `sub_nodes={A, C}` gives `A->C`. |
| `distance_from_outputs_view(layer_types=None, grouped=False, include_output_nodes=False, shortest_path=True, reverse=True)` | `list` or `NodeView` | Nodes ordered by distance from the output nodes. |
| `distance_from_inputs_view(layer_types=None, grouped=False, include_input_nodes=False, shortest_path=True, reverse=True)` | `list` or `NodeView` | Nodes ordered by distance from the input nodes. |

`flow` is `'inputs'` (start at the output nodes and follow input edges) or `'outputs'` (start at the
input nodes and follow output edges); any other value raises `ValueError`. `topo_view(flow='outputs')`
lists inputs first.

Distance views:

- `layer_types`: when given, a type or tuple of types; the distance is computed on the subgraph of
  nodes whose `layer` is an instance (connectivity preserved). The returned nodes are copies with a
  `'dtn'` (distance) entry in `attributes`.
- `shortest_path`: `True` uses the shortest path, `False` the longest path.
- `reverse`: `True` lists the farthest nodes first.
- `include_*_nodes`: include distance 0 (the endpoint nodes themselves).
- `grouped`: `True` returns a `list` of `NodeView`, one per distance (each sorted by `native_depth`);
  `False` returns a flat `list` of `Node`.
- Returns an empty `NodeView` when the (sub)graph has fewer than two nodes.

**Example**

```python
from neutrino.graph.graph import Graph, Node

a, b, c = Node("conv_a", 0, "a"), Node("conv_b", 1, "b"), Node("conv_c", 2, "c")
b.add_input(a)
c.add_input(b)
graph = Graph([a, b, c])

sub = graph.subgraph([a, c], preserve_connectivity=True)
print(list(sub.to_layers()))  # ['conv_a', 'conv_c']
```

## Node

```python
class neutrino.graph.graph.Node(layer, native_depth, target, inputs=None, outputs=None)
```

A graph node and its edges. Uses `__slots__` (`_inputs`, `_outputs`, `layer`, `attributes`,
`_claimed_graph`).

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer` | any | required | Layer the node represents (an `nn.Module`, the string `'Add'`, or `None`). Stored in `self.layer`. |
| `native_depth` | `int` | required | Order key of the computational view; must be unique in a graph. |
| `target` | `str` or `None` | required | Dotted module name; returned by `name`. |
| `inputs` | iterable of `Node` or `None` | `None` | Initial input nodes. The reverse edges are not added; use `add_input`. |
| `outputs` | iterable of `Node` or `None` | `None` | Initial output nodes. The reverse edges are not added; use `add_output`. |

**Properties**

| Property | Description |
|----------|-------------|
| `attributes` | `dict`, initially `{'native_depth': native_depth, 'target': target}`. |
| `native_depth` | `attributes['native_depth']`. |
| `name` | `attributes['target']`. |
| `inputs`, `outputs` | Iterators over the input and output nodes. |
| `claimed_graph` | The `Graph` that claimed the node, or `None`. |

**Methods**

| Method | Description |
|--------|-------------|
| `claim(graph)` | Marks the node as owned by `graph` (logs a debug message when it was already claimed). |
| `add_input(node)` / `add_output(node)` | Adds an edge in both directions. |
| `remove_input(node)` / `remove_output(node)` | Removes an edge in both directions. |
| `clip_inputs()` / `clip_outputs()` | Removes all input or output edges. |
| `pop(preserve_connectivity=False)` | Removes all edges and returns the node. With `preserve_connectivity=True`, every input node is connected to every output node. |

**Raises:** `RuntimeError` — from `add_input`, `add_output`, `remove_input`, `remove_output`, `pop`
(and so `clip_inputs`, `clip_outputs`) when one of the nodes involved is claimed by a graph.

## type_preserving_operation

```python
neutrino.graph.graph.type_preserving_operation(func)
```

Decorator for `NodeView` and `Graph` methods that return a collection of nodes. The wrapper builds a
new object of the type of `self`:

- a `Graph` subclass: `type(self)(nodes, model=self.model, parent_graph=self)`;
- exactly `NodeView`: `NodeView(nodes)`.

**Raises:** `TypeError` — `"Does not understand type"` for any other type of `self`.

## check_claims

```python
neutrino.graph.graph.check_claims(func)
```

Decorator for `Node` methods that change edges. Before calling `func`, the wrapper checks every
positional argument (the node itself and the other node).

**Raises:** `RuntimeError` — when any positional argument has been claimed by a `Graph`.

## GraphParsingError

```python
class neutrino.graph.graph.GraphParsingError(Exception)
```

Raised by [`JITGraphGetter.parse_model`](#jitgraphgetterparse_model) when the model cannot be parsed;
the original exception is chained as `__cause__`. [`GraphGetter.get_from_model`](#graphgetter)
catches it and falls back to a flat selection unless `strict_parsing=True`.

## Related pages

- [Reference API overview](index.md)
- [Layer selection and mixed precision](../layer-selection.md)
- [Neutrino architecture](../architecture.md)
- [Supported layers](../supported-layers.md)
- [neutrino.core](neutrino-core.md)
