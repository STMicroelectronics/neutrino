---
myst:
  html_meta:
    description: "Reference for neutrino.core: the Optimus layer-transformation engine (operators, operations, generators, applicators, executor, primitive registry) and ModelTransformer, which replaces modules and records a changelog."
---

# neutrino.core

`neutrino.core` is the engine that turns a list of selected layers into QAT layers inside a PyTorch
model. It has two submodules: `neutrino.core.optimus` builds and executes per-layer operators, and
`neutrino.core.transformation` replaces modules in the model and records each change. Read this page to
debug a quantization run or to extend the quantization pipeline.

> **Note:** Internal API, documented for contributors and advanced debugging. It can change
> between releases without notice; prefer [ModelAdapter](neutrino.md#modeladapter).

`neutrino/core/__init__.py` exports nothing. Import from the submodules:

```python
from neutrino.core.optimus import Optimus, OptimusExecutor, LayerOperator, OptimusOperation
from neutrino.core.transformation import ModelTransformer
```

**How `ModelAdapter.quantize()` uses this package.** `ModelAdapter.quantize()` creates a
`ModelQuantize` object (see [neutrino.primitives.quantization](neutrino-primitives-quantization.md)).
`ModelQuantize` wraps the model in a [`ModelTransformer`](#modeltransformer) with `inplace=True` and
creates an [`Optimus`](#optimus) with the resolved configuration. `ModelQuantize.quantize_model()` then
runs an `ABQuantizer`, which is an [`ABOptimusApplicator`](#aboptimusapplicator):

1. The **generator** selects layers with a layer getter (see [neutrino.graph](neutrino-graph.md)) and
   creates one [`LayerOperator`](#layeroperator) per layer. Without `layer_quant_config`, the generator
   is an [`OptimusSimpleGenerator`](#optimussimplegenerator). With `layer_quant_config`, it is a
   `LayerwiseQuantizationGenerator`, a subclass that merges per-layer overrides.
2. The **applicator** passes the operators to an [`OptimusExecutor`](#optimusexecutor).
3. The **executor** fuses each Conv operator with a directly following BatchNorm operator, applies
   input/output layer bits, and records per-layer settings in `onnx_bitwidths.json`.
4. [`Optimus`](#optimus) looks up the **primitive** registered under the operator name (`'qat'`) and
   builds it. The primitive returns the new QAT layer.
5. [`ModelTransformer`](#modeltransformer) puts the new layer in the model, runs a test forward pass,
   and appends a [`ModelChangeLogEntry`](#modelchangelogentry) to its changelog.

```mermaid
flowchart TD
    MA["ModelAdapter.quantize()"] --> MQ["ModelQuantize.quantize_model()"]
    MQ --> AP["ABQuantizer (applicator)"]
    AP --> GEN["Generator: layer getter + one LayerOperator per layer"]
    GEN -->|"list of LayerOperator"| EX["OptimusExecutor.execute()"]
    EX --> OP["Optimus.make_primitive()"]
    OP --> PR["QAT primitive: transform_layer()"]
    PR -->|"new QAT layer"| EX
    EX --> MT["ModelTransformer.replace_submodule_in_model()"]
    EX --> BW["onnx_bitwidths.json"]
```

The diagram reads top to bottom. The generator produces the operators, the executor resolves each
operator into a primitive, and the primitive returns a QAT layer. The executor then gives the layer to
`ModelTransformer`, which changes the model, and updates the bit-width file. See
[Neutrino architecture](../architecture.md#what-quantize-does) for the surrounding steps (configuration,
dummy input, ONNX mapping).

## Summary

**Classes — `neutrino.core.optimus`**

| API | Description |
|-----|-------------|
| [`Optimus`](#optimus) | Primitive registry; links operators, primitives, and the `ModelTransformer`. |
| [`OptimusExecutor`](#optimusexecutor) | Executes a list of operators on a model and updates the bit-width file. |
| [`LayerOperator`](#layeroperator) | One primitive (name and parameters) bound to one layer. |
| [`OptimusOperation`](#optimusoperation) | Layer-independent operation template that creates `LayerOperator` objects. |
| [`NoneOperation`](#noneoperation) | Operation that leaves the layer unchanged. |
| [`OptimusApplicator`](#optimusapplicator) | Abstract base: runs a generator, then an executor. |
| [`ABOptimusApplicator`](#aboptimusapplicator) | Applicator with a single operation for all layers; base of `ABQuantizer`. |
| [`OptimusGenerator`](#optimusgenerator) | Abstract base: creates operators for the layers selected by a layer getter. |
| [`OptimusSimpleGenerator`](#optimussimplegenerator) | Generator that applies one operation to every selected layer. |
| [`OptimusPolicyFunctionalGenerator`](#optimuspolicyfunctionalgenerator) | Generator whose operator parameters come from a function of the layers. |
| [`PrimitiveMethod`](#primitivemethod) | Callable returned by `Optimus.<primitive name>`. |
| [`ScalingOperation`](#scalingoperation) | Abstract operation with a `temperature` and a `multiple`. |
| [`RankSlicingOperation`](#rankslicingoperation) | `ScalingOperation` named `'slicing'` that computes new ranks. |

**Classes — `neutrino.core.transformation`**

| API | Description |
|-----|-------------|
| [`ModelTransformer`](#modeltransformer) | Replaces submodules, checks the model with a forward pass, keeps a changelog. |
| [`ModelChangeLogEntry`](#modelchangelogentry) | Named tuple for one changelog entry. |
| [`InputOutputShape`](#inputoutputshape) | Named tuple `(in_channels, in_height, in_width, out_channels)`. |

**Functions — `neutrino.core.optimus`**

| API | Description |
|-----|-------------|
| [`load_json_or_empty`](#load_json_or_empty) | Reads a JSON file; returns `{}` when the file is missing or invalid. |
| [`save_json`](#save_json) | Writes JSON with indentation; creates parent directories. |
| [`find_module_names`](#find_module_names) | Names under which a module instance appears in a model. |
| [`find_weight_param_name`](#find_weight_param_name) | Parameter name of a module's `weight`. |
| [`pytorch_name_to_simple_key`](#pytorch_name_to_simple_key) | Converts `a.b.c` to `/a/b/c/Conv`. |
| [`compare_layers`](#compare_layers) | Compares two layers by type and key hyperparameters. |
| [`extract_module_from_node`](#extract_module_from_node) | Gets the `nn.Module` held by a graph node. |
| [`layer_in_graph`](#layer_in_graph) | Equivalence check of a layer against graph input/output nodes. |
| [`layer_is_graph_endpoint`](#layer_is_graph_endpoint) | Identity check of a layer against graph nodes. |
| [`update_operator`](#update_operator) | Creates a `'qat'` `LayerOperator` from a parameter dictionary. |
| [`scale_rank`](#scale_rank) | Scales a rank by a factor and rounds it up to a multiple. |

**Functions — `neutrino.core.transformation`**

| API | Description |
|-----|-------------|
| [`de_parallel`](#de_parallel) | Returns the wrapped module of `DataParallel` / `DistributedDataParallel`. |
| [`is_parallel`](#is_parallel) | `True` if the model is `DataParallel` or `DistributedDataParallel`. |

## Optimus

```python
class neutrino.core.optimus.Optimus(model_transformer=None, config=None)
```

Bridge between operators and primitives. `Optimus` holds the primitive registry, creates primitives
from operators, and gives the executor access to the `ModelTransformer`.

The registry is a class attribute, so it is shared by all instances. A primitive class registers itself
with a decorator when its module is imported. In the current code, the only registered primitive is
`QAT` (name `'qat'`), defined in `neutrino/primitives/quantization/transform/quantization.py`.
`neutrino/__init__.py` imports `QAT`, so importing any `neutrino` module registers it.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model_transformer` | `ModelTransformer` or `None` | `None` | Transformer that applies the changes. Required by `OptimusExecutor.execute()` and `execute_operator()`. |
| `config` | `dict` or `None` | `None` | Neutrino configuration. Stored as `{}` when `None`. Executors read `model_args`, mapping paths, `input_layer_*` / `output_layer_*` bits, `layer_quant_config`, and `quantization_type` from it. |

**Attributes**

| Name | Description |
|------|-------------|
| `model_transformer` | The `model_transformer` argument. |
| `config` | The configuration dictionary. |
| `DEFAULT_EXECUTOR` | Class attribute: executor class used by `execute()` and primitive methods (`OptimusExecutor`). |

**Primitive methods.** Accessing an unknown attribute on an instance calls `__getattr__`. If the name
is a registered primitive method (for example `optimus.qat`), it returns a
[`PrimitiveMethod`](#primitivemethod). If the name is a registered primitive whose method was disabled,
it raises `RuntimeError`. Otherwise it raises `AttributeError`.

### Optimus.register_primitive

```python
classmethod Optimus.register_primitive(primitive_cls, primitive_method=True)
```

Adds `primitive_cls` to the registry under `primitive_cls.NAME`. Registering an existing name replaces
the previous class and logs a message.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `primitive_cls` | class | required | Primitive class with a `NAME` attribute. Built as `primitive_cls(dryrun=..., **operator.params)`. |
| `primitive_method` | `PrimitiveMethod`, `str`, or `bool` | `True` | `PrimitiveMethod`: registered under its `name`. `str`: method name; the method is created on access. Other true value: method name is `NAME`. False value: no primitive method. |

**Raises:** `ValueError` — the method name starts with `_`; `TypeError` — the method name is an existing
attribute of `Optimus` (for example `execute`).

### Optimus.has_primitive

```python
classmethod Optimus.has_primitive(primitive_name)
```

**Returns:** `bool` — `True` if `primitive_name` is registered.

### Optimus.primitives

```python
classmethod Optimus.primitives()
```

**Returns:** `tuple` — names of the registered primitives, for example `('qat',)`.

### Optimus.make_primitive

```python
Optimus.make_primitive(operator, dryrun=False)
```

Creates the primitive registered under `operator.name`, called as
`primitive_cls(dryrun=dryrun, **operator.params)`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `operator` | `LayerOperator` | required | Operator that names the primitive and gives its parameters. |
| `dryrun` | `bool` | `False` | Passed to the primitive constructor. |

**Returns:** primitive instance.

**Raises:** `RuntimeError` — `operator.name` is not registered.

### Optimus.estimate_size

```python
Optimus.estimate_size(operator)
```

Creates the primitive with `dryrun=True` and returns `primitive.estimate_size(operator.layer)`. Not used
by the quantization pipeline.

### Optimus.execute

```python
Optimus.execute(*args, verbose=False, **kwargs)
```

General entry point. Creates a new `DEFAULT_EXECUTOR(self, config=self.config)` at each call, then
selects a mode from the keyword arguments. A single positional argument is used as `operator`.

| Mode | Selected when | Call made |
|------|---------------|-----------|
| Primitive | `primitive` in `kwargs` | `executor.resolve_primitive(**kwargs)`; `kwargs` must contain `primitive`, `layer`, and `bn_layer`. Returns the new layers. |
| Operator | `primitive` and `fine_tuner` not in `kwargs` | Optional `layer` is packaged with `operator` by `LayerOperator.factory()`. Then `executor.resolve_operator(**kwargs)`. Returns the new layers. |
| Model | `fine_tuner` in `kwargs` (value can be `None`) | Requires `model`. A sequence `operator` calls `executor.execute(**kwargs)`; a single operator calls `executor.execute_operator(**kwargs)`. |

`verbose=True` logs the selected mode.

**Raises:** `RuntimeError` — more than one positional argument; both `primitive` and `operator` given;
`primitive` or `layer` is `None` in primitive mode; `operator` is `None` in operator or model mode;
`model` missing in model mode; a sequence `operator` contains an object that is not a `LayerOperator`.

> **Warning:** `resolve_operator()` and `execute_operator()` require `graph_inputs` and
> `graph_outputs`, so operator and model modes raise `TypeError` unless you pass them in `kwargs`.
> Model mode with a sequence also raises `TypeError` because `OptimusExecutor.execute()` expects the
> keyword `operators`, not `operator`. The quantization pipeline does not call `Optimus.execute()`.

### Optimus.rebuild_arch

```python
Optimus.rebuild_arch(changelog, dryrun=False)
```

Replays a changelog (list of [`ModelChangeLogEntry`](#modelchangelogentry)) on
`model_transformer.get_model()`. With an empty changelog, it logs a message and returns the model.
Otherwise, for each entry, it finds the layer (by `submodule_name` if `fview_idx` is a tuple or list,
else by index in `LayersGetter.flat_view(model)`), calls `execute(operator=..., model=..., dryrun=...)`,
and replaces the submodule by name.

> **Warning:** With a non-empty changelog, the inner `execute()` call raises `TypeError` (missing
> `graph_inputs` and `graph_outputs`). `rebuild_arch()` is not used by the quantization pipeline.

## OptimusExecutor

```python
class neutrino.core.optimus.OptimusExecutor(optimus, config=None)
```

Executes a list of [`LayerOperator`](#layeroperator) objects on a model. For each operator, the
executor resolves the primitive through `optimus`, transforms the layer, and replaces it with
`optimus.model_transformer`. It also records the per-layer settings in the bit-width file and applies
the input/output layer bits from the configuration (see
[Input and output layer keys](../configuration.md#input-and-output-layer-keys)).

The constructor:

1. Uses `config`, or `optimus.config` when `config` is `None` and `optimus.config` is a `dict`.
2. Sets `mapping_json_path` and `bitwidth_json_path`: from `config['mapping_json_path']` and
   `config['bitwidth_json_path']` when both keys exist, otherwise
   `<onnx_mapping_dir>/onnx_map_from_modules.json` and `<onnx_mapping_dir>/onnx_bitwidths.json`
   (`onnx_mapping_dir` defaults to `'onnx_mappings'`). It creates the parent directories.
3. Validates the `input_layer_wbits`, `input_layer_abits`, `output_layer_wbits`, and
   `output_layer_abits` values found in `config` or `optimus.config`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` | required | Provides `make_primitive()`, `model_transformer`, and a fallback `config`. |
| `config` | `dict` or `None` | `None` | Executor configuration. Keys not found here are looked up in `optimus.config`. |

**Attributes**

| Name | Description |
|------|-------------|
| `optimus` | The `optimus` argument. |
| `config` | Resolved configuration (`{}` if none). |
| `mapping_json_path` | Path of the PyTorch-to-ONNX mapping file (read only). |
| `bitwidth_json_path` | Path of the bit-width file (read and written). |
| `IO_BIT_KEYS` | Class attribute: `('input_layer_wbits', 'input_layer_abits', 'output_layer_wbits', 'output_layer_abits')`. |
| `LAYER_ENTRY_KEYS` | Class attribute: `('wbits', 'abits', 'weight_polarity', 'weight_channel_quant', 'act_polarity', 'act_symmetric')`. |

**Raises:** `ValueError` — an `IO_BIT_KEYS` value is set and is not a positive integer (`bool` is
rejected).

### OptimusExecutor.execute

```python
OptimusExecutor.execute(model, operators, fine_tuner=None, dryrun=False)
```

Executes `operators` in order on `model`:

1. Traces `model` with `JITGraphGetter(model_args=...)` to find the graph input and output nodes.
   `model_args` comes from `config['model_args']`, then `optimus.config['model_args']`.
2. Skips operators that are `None` or have `name is None` (for example from
   [`NoneOperation`](#noneoperation)).
3. When a `Conv1d`/`Conv2d` operator is directly followed by a `BatchNorm1d`/`BatchNorm2d` operator, executes
   the pair as one fused operator and advances by two.
4. Skips a BatchNorm operator that is not preceded by a Conv operator.
5. Executes every other operator with [`execute_operator()`](#optimusexecutorexecute_operator).
6. Logs a warning when `input_layer_*` or `output_layer_*` bits are configured but no input or output
   layer was quantized.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `nn.Module` | required | Model to transform. Must be the model held by `optimus.model_transformer`. |
| `operators` | sequence of `LayerOperator` | required | Operators, in layer order. |
| `fine_tuner` | any | `None` | Accepted and ignored. |
| `dryrun` | `bool` | `False` | Passed to the primitives. |

**Returns:** `nn.Module` — `model`, changed in place.

### OptimusExecutor.execute_operator

```python
OptimusExecutor.execute_operator(model, operator, graph_inputs, graph_outputs, fine_tuner=None, dryrun=False)
```

Resolves one operator with [`resolve_operator()`](#optimusexecutorresolve_operator) and updates the model.
`operator` is a `LayerOperator` or a `(conv_operator, bn_operator)` tuple. For a tuple, the BatchNorm
module is replaced with `nn.Identity` (`ModelTransformer.remove_bn_submodule_in_model()`). If the new
layers are not `None`, the operator layer is replaced with `ModelTransformer.replace_submodule_in_model()`;
a failed replacement is logged.

`graph_inputs` and `graph_outputs` are the input and output nodes of the traced graph. `fine_tuner` is
ignored.

**Returns:** the new layers, or `None` when the primitive returned `None`.

### OptimusExecutor.resolve_operator

```python
OptimusExecutor.resolve_operator(operator, graph_inputs, graph_outputs, model, dryrun=False)
```

Runs the operator chain from [`LayerOperator.make_operator_chain()`](#layeroperatormake_operator_chain).
For the first operator of the chain:

1. Finds the module names with [`find_module_names()`](#find_module_names) and the ONNX name from the
   mapping file (first name only).
2. Detects input and output layers with [`layer_is_graph_endpoint()`](#layer_is_graph_endpoint).
3. For an input or output layer, replaces `wbits` / `abits` (default `8` when missing) with the
   configured `input_layer_*` / `output_layer_*` value. A `wbits` or `abits` key set for the layer in
   `layer_quant_config` takes precedence. When a layer is both input and output, `input_layer_*` is
   checked first. The change is written to `operator.params`.
4. If the layer has an ONNX name, stores its settings (`LAYER_ENTRY_KEYS` plus `quantization_type`) in
   the bit-width data. Missing keys come from the configuration, then from `ModelQuantize.default_quant_config`.

Then, for every operator of the chain, it creates the primitive with `optimus.make_primitive()` and
calls [`resolve_primitive()`](#optimusexecutorresolve_primitive). The next operator receives the new
layers. The chain stops with a warning when a primitive returns `None`. Finally, the bit-width data is
written to `bitwidth_json_path` if it is not empty (only on rank 0 when `torch.distributed` is
initialized).

**Returns:** `tuple` — `(new_layers, primitive)` from the last primitive executed.

**Raises:** `RuntimeError` — an operator names an unregistered primitive.

### OptimusExecutor.resolve_primitive

```python
staticmethod OptimusExecutor.resolve_primitive(primitive, layer, bn_layer, model_transformer=None)
```

Calls `primitive.transform_layer(layer, bn_layer)`, which returns `(new_layers, side_effect)`. If
`side_effect` is not `None`, it calls `side_effect.resolve(model_transformer)`; a true return value
cancels the primitive.

**Returns:** the new layers, or `None` when the side effect cancels the primitive.

**Raises:** `TypeError` — the primitive returns a side effect and `model_transformer` is `None`.

## LayerOperator

```python
class neutrino.core.optimus.LayerOperator(layer, name, params=None)
```

One primitive bound to one layer: the primitive `name` (for example `'qat'`) and the keyword arguments
of the primitive constructor. Other operators can be chained after it; the executor applies them to the
layer returned by the previous one.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `layer` | `nn.Module` | required | Layer to transform. |
| `name` | `str` or `None` | required | Registered primitive name. `None` means "do nothing". |
| `params` | `dict` or `None` | `None` | Primitive parameters. `{}` when `None`. |

**Attributes:** `layer`, `name`, `params`, `chained` (list of chained operator specifications, initially
`[]`). The class uses `__slots__`.

Pickling keeps `name`, `params`, and `chained` only; after unpickling, `layer` is `None`. The pickled
state (`{'name': ..., 'params': ..., 'chained': ...}`) is also what `ModelTransformer` stores in the
changelog.

### LayerOperator.chain

```python
LayerOperator.chain(obj)
```

Appends `obj` to `chained`. `obj` can be any specification accepted by
[`LayerOperator.factory()`](#layeroperatorfactory).

### LayerOperator.make_operator_chain

```python
LayerOperator.make_operator_chain()
```

Generator of functions. Each function takes a layer and returns an operator: the first returns `self`;
the next ones return `LayerOperator.factory(c, layer)` for each `c` in `chained`.

### LayerOperator.get_param

```python
LayerOperator.get_param(param, get=TrueNoneToken)
```

Returns `params[param]`. `'name'` returns `name` and `'params'` returns the whole `params` dictionary.
When `get` is given, behaves like `params.get(param, get)`.

**Raises:** `KeyError` — `param` is missing and `get` is not given. (`TrueNoneToken` is a sentinel from
`neutrino.utils`.)

### LayerOperator.factory

```python
staticmethod LayerOperator.factory(obj, layer)
```

Creates a new `LayerOperator` for `layer` from an operator specification. Parameters and chain are
copied.

| `obj` type | Interpretation |
|------------|----------------|
| `OptimusOperation` | `obj.make_layer_operator(layer)` |
| `LayerOperator` | Copies `name`, `params`, and `chained`. |
| `tuple` of 2 | `(name, params)` |
| `tuple` of 3 | `(name, params, chained)` |
| `dict` | Key `name`; optional `params` (default `{}`) and `chained` (default `[]`); no other keys. |

**Returns:** `LayerOperator`.

**Raises:** `TypeError` — tuple length is not 2 or 3, the `dict` has other keys, or the type is not
supported.

**Example**

```python
from torch import nn
from neutrino.core.optimus import LayerOperator

conv = nn.Conv2d(3, 8, 3)
op = LayerOperator.factory(("qat", {"wbits": 4, "abits": 8, "weight_polarity": "bipolar"}), conv)
op.get_param("wbits")         # 4
op.get_param("act_polarity", get="bipolar")  # 'bipolar'
```

## OptimusOperation

```python
class neutrino.core.optimus.OptimusOperation(name)
```

Operation defined before the layer is known. Its instance attributes, except `name`, become the
operator parameters when [`make_layer_operator()`](#optimusoperationmake_layer_operator) binds it to a
layer. The quantization pipeline uses the subclass `QuantizationOperation`
(`neutrino/primitives/quantization/base/quantizer.py`), which overrides `make_layer_operator()` and
`to_dict()`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `name` | `str` or `None` | required | Primitive name of the operators created. |

**Attributes:** `name`; class attribute `DEFAULT_PARAMS_MAP = {}`, a map of preset names to constructor
arguments used by [`factory()`](#optimusoperationfactory).

### OptimusOperation.to_dict

```python
OptimusOperation.to_dict()
```

**Returns:** `dict` — shallow copy of the instance attributes (including `name`).

### OptimusOperation.iter_over

```python
staticmethod OptimusOperation.iter_over(make_method)
```

Wraps `make_method` so it accepts one layer or a list/tuple of layers.

**Returns:** function `(layer, *args, **kwargs)` that returns a `map` iterator of
`make_method(l, *args, **kwargs)` for each layer `l`.

### OptimusOperation.make_layer_operator

```python
OptimusOperation.make_layer_operator(layer)
```

**Returns:** `LayerOperator(layer, self.name, params)`, where `params` holds the instance attributes
except `name`.

### OptimusOperation.make_from_args

```python
classmethod OptimusOperation.make_from_args(layer, *args, **kwargs)
```

Equivalent to `cls(*args, **kwargs).make_layer_operator(layer)`.

### OptimusOperation.make_from_template

```python
OptimusOperation.make_from_template(layer=None, **kwargs)
```

Creates a new operation from `to_dict()` updated with `kwargs` (nested update), through
[`factory()`](#optimusoperationfactory). Invalid keywords make the constructor fail.

**Returns:** the new `OptimusOperation` when `layer` is `None`, otherwise its `LayerOperator` for `layer`.

### OptimusOperation.factory

```python
classmethod OptimusOperation.factory(op_params)
```

| `op_params` | Result |
|-------------|--------|
| `str` key of `DEFAULT_PARAMS_MAP` | `cls(**copy_of_preset)` |
| `None` | `NoneOperation()` |
| `OptimusOperation` | `op_params` unchanged |
| `dict` | `cls(**op_params)` |

**Raises:** `TypeError` — any other value (including a `str` that is not a preset name).

## NoneOperation

```python
class neutrino.core.optimus.NoneOperation()
```

[`OptimusOperation`](#optimusoperation) with `name=None`. Its operators have `name is None`, so
`OptimusExecutor.execute()` skips them and the layer is unchanged. `to_dict()` returns `{}`.

## OptimusApplicator

```python
class neutrino.core.optimus.OptimusApplicator(optimus, optimus_generator)
```

Abstract base (no abstract methods) that combines a generator and an executor. In the quantization
pipeline, `BaseQuantizer` and `ABQuantizer` (`neutrino/primitives/quantization/base/quantizer.py`)
derive from it.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `optimus` | `Optimus` or `OptimusExecutor` | required | An `Optimus` is wrapped in `OptimusExecutor(optimus)`. |
| `optimus_generator` | `OptimusGenerator` | required | Generator of the operators. |

**Attributes:** `optimus_executor`, `optimus_generator`.

| Method | Description |
|--------|-------------|
| `get_layers(model)` | Layers selected by `optimus_generator.layer_getter.get_from_model(model)`. |
| `apply(model, fine_tuner=None, dryrun=False, verbose=False)` | Calls `optimus_generator.generate(model)`, then `optimus_executor.execute(model, operators, fine_tuner=fine_tuner, dryrun=dryrun)`, and returns its result (the model). `verbose=True` logs the operators. |
| `get_operator_names(operators)` | Same as `get_op_params(operators, 'name')`. |
| `get_op_params(operators, param, get=TrueNoneToken)` | Static. List of `op.get_param(param, get=get)`, with `None` for `None` operators or operators with `name is None`. |

## ABOptimusApplicator

```python
class neutrino.core.optimus.ABOptimusApplicator(optimus, optimus_generator)
```

[`OptimusApplicator`](#optimusapplicator) that applies one operation to all selected layers.
`ABQuantizer` derives from it.

| Member | Description |
|--------|-------------|
| `make_generator(operation=None, layer_getter=None, **kwargs)` | Static. Returns `OptimusSimpleGenerator(layer_getter, operation)`; `kwargs` are ignored. |
| `operation` | Property. Gets or sets the `_operation` of the generator (an `OptimusSimpleGenerator`). |
| `generate_layer_operators(layers)` | Delegates to `optimus_generator`. |
| `operations(filter_none=False)` | Delegates to `optimus_generator`. |

## OptimusGenerator

```python
class neutrino.core.optimus.OptimusGenerator(layer_getter)
```

Abstract base of the generators. The constructor stores `LayersGetter.factory(layer_getter)` in
`layer_getter`: a `LayersGetter` is used as is, and a string is used as a `pattern`. See
[neutrino.graph](neutrino-graph.md).

| Method | Description |
|--------|-------------|
| `generate(model)` | Returns `generate_layer_operators(layer_getter.get_from_model(model))`. |
| `generate_layer_operators(layers)` | Abstract. Returns the operators for `layers`. |
| `operations(filter_none=False)` | Abstract. Returns an iterable of the operations handled by the generator; with `filter_none=True`, without `NoneOperation`. |

## OptimusSimpleGenerator

```python
class neutrino.core.optimus.OptimusSimpleGenerator(layer_getter, operation)
```

[`OptimusGenerator`](#optimusgenerator) that applies `operation` to every selected layer. It is the
generator of the pipeline when `layer_quant_config` is empty; `LayerwiseQuantizationGenerator`
subclasses it and overrides `generate()` for per-layer overrides.

| Method | Description |
|--------|-------------|
| `generate_layer_operators(layers)` | One operator per layer from `operation.make_layer_operator(layer)`; a `None` operation is replaced with `NoneOperation()`. Returns a `list`. |
| `operations(filter_none=False)` | Generator that yields `operation`; with `filter_none=True`, nothing if `operation` is `None` or a `NoneOperation`. |

## OptimusPolicyFunctionalGenerator

```python
class neutrino.core.optimus.OptimusPolicyFunctionalGenerator(layer_getter, function, operation)
```

[`OptimusGenerator`](#optimusgenerator) whose operator parameters are computed from the layers.
`function(layers)` returns one `dict` of parameters per layer; each `dict` is applied with
`operation.make_from_template(layer, **params)`. `set_function_param(name, param)` sets an attribute on
`function`. `operations(filter_none=False)` returns `iter((operation,))`. Not used by the quantization
pipeline.

## PrimitiveMethod

```python
class neutrino.core.optimus.PrimitiveMethod(optimus_executor, operator_factory, name)
```

Callable returned by `Optimus.__getattr__` for a registered primitive method (for example
`optimus.qat`). Its `repr` is `<optimus primitive method 'qat'>`. Not used by the quantization pipeline.

```python
PrimitiveMethod.__call__(model, layer, *args, fine_tuner=None, dryrun=False, **kwargs)
```

Builds an operator with `operator_factory(layer, *args, **kwargs)` (for registered primitives:
`LayerOperator.factory(primitive_cls.operator_factory(*args, **kwargs), layer)`) and calls
`optimus_executor.execute_operator(model, operator, fine_tuner=fine_tuner, dryrun=dryrun)`.

> **Warning:** `execute_operator()` also requires `graph_inputs` and `graph_outputs`, which this call
> does not pass, so calling a `PrimitiveMethod` raises `TypeError` in the current code.

## ScalingOperation

```python
class neutrino.core.optimus.ScalingOperation(name, temperature, multiple=1)
```

Abstract [`OptimusOperation`](#optimusoperation) with attributes `temperature` and `multiple`. Subclasses
implement `compute_op_params(layer)`. `make_layer_operator(layer)` asserts that `temperature` is not
`None` and returns `LayerOperator(layer, name, compute_op_params(layer))`. Not used by the quantization
pipeline.

## RankSlicingOperation

```python
class neutrino.core.optimus.RankSlicingOperation(*args, **kwargs)
```

[`ScalingOperation`](#scalingoperation) with `name='slicing'`; `args` and `kwargs` are `temperature`
and `multiple`. `compute_op_params(layer_group)` returns `{'rank': (r1, r2)}`, with
`r1 = scale_rank(layer_group[0].weight.shape[0], t1, multiple)` and
`r2 = scale_rank(layer_group[-1].weight.shape[1], t2, multiple)`. `(t1, t2)` is `temperature` when it is
a tuple, otherwise both equal `temperature`. `factory()` accepts and removes a `'name'` key, which must be
`'slicing'`.

Not used by the quantization pipeline: no primitive named `'slicing'` is registered.

## ModelTransformer

```python
class neutrino.core.transformation.ModelTransformer(model: nn.Module, model_args: tuple, inplace=False)
```

Replaces submodules of a model, checks each change with a forward pass, and keeps a changelog of the
successful replacements. `ModelQuantize` creates it with `inplace=True`, so the model given to
`ModelAdapter` is changed directly.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `nn.Module` | required | Model to transform. Must have at least one parameter. |
| `model_args` | `tuple` | required | Positional inputs for the test forward pass `model(*model_args)`. |
| `inplace` | `bool` | `False` | `True`: use `model` directly. `False`: use a deep copy of `de_parallel(model)`. |

**Attributes**

| Name | Description |
|------|-------------|
| `model_args` | The `model_args` argument. |
| `changelog` | Property. Deep copy of the list of [`ModelChangeLogEntry`](#modelchangelogentry). |

**Raises:** `ValueError` — the device type of the first parameter is not `'cpu'` or `'cuda'`;
`StopIteration` — the model has no parameters.

### ModelTransformer.get_model

```python
ModelTransformer.get_model()
```

**Returns:** `nn.Module` — the transformed model, moved to the device of the original model.

### ModelTransformer.replace_submodule_by_name

```python
ModelTransformer.replace_submodule_by_name(submodule_name, new_submodule, operator) -> ExecutionStatus
```

Replaces the submodule at the dotted path `submodule_name`:

1. Computes `fview_idx`, the index of the old layer in `LayersGetter.flat_view(model)` (a tuple of
   indices when the old layer is an `nn.Sequential`).
2. Sets `new_submodule` on the parent module, moved to the model device. A `list` or `tuple` is wrapped
   in `nn.Sequential`.
3. Runs `model(*model_args)`. An exception is logged and gives `ExecutionStatus.FAILED`; the replacement
   is **not** undone.
4. On success, appends `ModelChangeLogEntry(fview_idx, submodule_name, operator.__getstate__())`.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `submodule_name` | `str` | required | Dotted module path, for example `'features.0'`. |
| `new_submodule` | `nn.Module`, `list`, or `tuple` | required | Replacement module(s). |
| `operator` | `LayerOperator` | required | Operator recorded in the changelog. |

**Returns:** `ExecutionStatus` — `SUCCESS` or `FAILED` (enum from [neutrino.utils](neutrino-utils.md)).

**Raises:** `AttributeError` — the path does not exist; `ValueError` — the old layer is not in the flat
view.

### ModelTransformer.replace_submodule_in_model

```python
ModelTransformer.replace_submodule_in_model(submodule, new_submodule, operator) -> ExecutionStatus
```

Finds the name of the `submodule` instance in the model, then calls
[`replace_submodule_by_name()`](#modeltransformerreplace_submodule_by_name).

**Raises:** `RuntimeError` — `submodule` does not belong to the model.

### ModelTransformer.remove_bn_submodule_in_model

```python
ModelTransformer.remove_bn_submodule_in_model(submodule, new_submodule, operator)
```

Replaces `submodule` (a BatchNorm fused into the preceding Conv) with `nn.Identity()`. `new_submodule`
and `operator` are ignored. No forward pass and no changelog entry.

### ModelTransformer.clone

```python
ModelTransformer.clone()
```

**Returns:** `ModelTransformer` — new transformer on a deep copy of the model, with a copy of the
changelog.

### ModelTransformer.export_changelog

```python
ModelTransformer.export_changelog(changelog_path)
```

Writes the changelog to `changelog_path` as JSON (each entry is a list
`[fview_idx, submodule_name, op]`). `ModelQuantize.export_changelog()` calls it.

### ModelTransformer.load_changelog

```python
ModelTransformer.load_changelog(changelog_path)
```

Reads a JSON changelog, replaces the current changelog with it, and returns a copy. The model is not
changed. `ModelQuantize.load_changelog()` calls it.

**Returns:** `list` of `ModelChangeLogEntry`.

**Example**

```python
import torch
from torch import nn
from neutrino.core.transformation import ModelTransformer
from neutrino.core.optimus import Optimus, OptimusExecutor, LayerOperator

model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3))
model_args = (torch.randn(1, 3, 32, 32),)
transformer = ModelTransformer(model, model_args, inplace=True)
optimus = Optimus(transformer, config={"model_args": model_args,
                                       "onnx_mapping_dir": "<path/to/onnx_mappings>"})

params = {"wbits": 8, "abits": 8, "weight_polarity": "bipolar"}
operators = [LayerOperator(model[2], "qat", params)]
OptimusExecutor(optimus).execute(model, operators)   # model[2] is now a QAT layer

transformer.export_changelog("<path/to/changelog.json>")
```

## ModelChangeLogEntry

```python
class neutrino.core.transformation.ModelChangeLogEntry(fview_idx, submodule_name, op)
```

Named tuple for one replacement made by `ModelTransformer`.

| Field | Description |
|-------|-------------|
| `fview_idx` | Index (or tuple of indices) of the replaced layer in `LayersGetter.flat_view(model)`. After a JSON round trip, a tuple becomes a list. |
| `submodule_name` | Dotted path of the replaced submodule. |
| `op` | Operator state, normally `{'name': ..., 'params': ..., 'chained': ...}`. |

The `name` property returns `op[0]` if `op` is a tuple, `op['name']` if it is a `dict`, otherwise
`op.name`.

## InputOutputShape

```python
neutrino.core.transformation.InputOutputShape(in_channels, in_height, in_width, out_channels)
```

Named tuple defined in `transformation.py`. Not used by the quantization pipeline.

## load_json_or_empty

```python
neutrino.core.optimus.load_json_or_empty(path)
```

Returns the parsed content of the JSON file at `path`. Returns `{}` (with a logged warning for the last
three cases) when the file does not exist, is empty, is not valid JSON, or cannot be read. The executor
uses it to read the mapping and bit-width files.

## save_json

```python
neutrino.core.optimus.save_json(path, data)
```

Writes `data` to `path` as JSON with `indent=2`. Creates the parent directories.

## find_module_names

```python
neutrino.core.optimus.find_module_names(model: torch.nn.Module, target_module: torch.nn.Module)
```

**Returns:** `list[str]` — names from `model.named_modules()` whose module **is** `target_module`
(identity check). Empty if not found; several names if the module is shared.

## find_weight_param_name

```python
neutrino.core.optimus.find_weight_param_name(model: torch.nn.Module, target_module: torch.nn.Module)
```

**Returns:** `str` or `None` — name in `model.named_parameters()` of the parameter that is
`target_module.weight`; `None` if `target_module` has no `weight` or it is not found. Not used by the
quantization pipeline.

## pytorch_name_to_simple_key

```python
neutrino.core.optimus.pytorch_name_to_simple_key(pytorch_name)
```

**Returns:** `str` — `"/" + pytorch_name.replace(".", "/") + "/Conv"`, for example `'features.12.conv'`
→ `'/features/12/conv/Conv'`. Not used by the quantization pipeline.

## compare_layers

```python
neutrino.core.optimus.compare_layers(layer1: nn.Module, layer2: nn.Module) -> bool
```

Returns `True` when both layers have the same type, the same key attributes, and the same bias presence.

| Layer type | Attributes compared |
|------------|---------------------|
| `nn.Conv2d`, `nn.Conv1d` | `in_channels`, `out_channels`, `kernel_size`, `stride`, `padding` |
| `nn.Linear` | `in_features`, `out_features` |
| `nn.LSTM`, `nn.GRU`, `nn.RNN` | `input_size`, `hidden_size`, `num_layers`, `bidirectional`, `batch_first` |
| `nn.MultiheadAttention` | `embed_dim`, `num_heads`, `kdim`, `vdim`, `batch_first`, `dropout` |
| Other | `weight` shape, when both layers have a non-`None` `weight` |

> **Note:** Two different layers with the same configuration compare equal.

## extract_module_from_node

```python
neutrino.core.optimus.extract_module_from_node(node) -> nn.Module
```

Returns the first attribute among `layer`, `module`, `value`, `obj` of `node` that is an `nn.Module`,
else `node` itself if it is an `nn.Module`, else `None`.

## layer_in_graph

```python
neutrino.core.optimus.layer_in_graph(target_layer: nn.Module, graph_inputs, graph_outputs) -> bool
```

Returns `True` if [`compare_layers()`](#compare_layers) matches `target_layer` with the module of any
node in `graph_inputs` or `graph_outputs`. Because the check is by equivalence, a middle layer with the
same configuration as an input or output layer also matches. Not used by the quantization pipeline,
which uses [`layer_is_graph_endpoint()`](#layer_is_graph_endpoint).

## layer_is_graph_endpoint

```python
neutrino.core.optimus.layer_is_graph_endpoint(target_layer: nn.Module, nodes) -> bool
```

Returns `True` if `target_layer` **is** the module held by one of `nodes` (identity check through
[`extract_module_from_node()`](#extract_module_from_node)). `OptimusExecutor` uses it to detect input
and output layers.

## update_operator

```python
neutrino.core.optimus.update_operator(qat, operator_config: dict)
```

**Returns:** `LayerOperator(qat, 'qat', operator_config.copy())`, where `qat` is the layer. No graph
search is made. Not used by the quantization pipeline.

## scale_rank

```python
neutrino.core.optimus.scale_rank(r, t, m=1)
```

**Returns:** `int` — `max(1, floor(r * t))` rounded up to a multiple of `m`. Used by
[`RankSlicingOperation`](#rankslicingoperation); not used by the quantization pipeline.

## de_parallel

```python
neutrino.core.transformation.de_parallel(model)
```

**Returns:** `model.module` if [`is_parallel(model)`](#is_parallel), otherwise `model`. Used by
`ModelTransformer` when `inplace=False`.

## is_parallel

```python
neutrino.core.transformation.is_parallel(model)
```

**Returns:** `bool` — `True` if `model` is an `nn.parallel.DataParallel` or
`nn.parallel.DistributedDataParallel`.

## Related pages

- [Reference API overview](index.md)
- [Neutrino architecture](../architecture.md)
- [neutrino.primitives.quantization](neutrino-primitives-quantization.md)
- [neutrino.graph](neutrino-graph.md)
- [Layer selection and mixed precision](../layer-selection.md)
