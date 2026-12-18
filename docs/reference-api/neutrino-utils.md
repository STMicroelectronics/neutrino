---
myst:
  html_meta:
    description: "Reference of neutrino.utils: logging setup and log locations, model inspection helpers, submodule lookup, dictionary, math and casting helpers, and small enums used across Neutrino."
---

# neutrino.utils

`neutrino.utils` holds the shared helpers of Neutrino: logger setup, model and submodule inspection,
dictionary merging, small math and casting functions, and enums. Use it to turn on Neutrino logging,
to write logs to a file, or to inspect a model while debugging.

> **Note:** Internal API, documented for contributors and advanced debugging. It can change
> between releases without notice; prefer [ModelAdapter](neutrino.md#modeladapter).

```python
from neutrino.utils import setup_logging, get_logger, model_info, get_submodule
```

Everything is defined in `neutrino/utils/utils.py`. `neutrino/utils/__init__.py` runs
`from .utils import *`, and `utils.py` defines no `__all__`, so every module-level name that does not
start with an underscore is re-exported (see [Exported names](#exported-names)).

## Summary

**Logging**

| API | Description |
|-----|-------------|
| [`get_logger`](#get_logger) | Returns a logger; configures the `neutrino` root logger on first use. |
| [`setup_logging`](#setup_logging) | Configures the `neutrino` logger, optionally with a log file. |
| [`get_log_dir`](#get_log_dir) | Creates and returns a timestamped log directory. |
| [`get_log_formatter`](#other-logging-helpers) | Returns the standard Neutrino log formatter. |
| [`StreamToLogger`](#other-logging-helpers) | File-like object that echoes writes and sends each line to a logger. |
| [`get_neutrino_root`](#other-logging-helpers) | Returns the directory that contains the `neutrino` package. |
| [`NT_ROOT`](#other-logging-helpers) | Constant: `get_neutrino_root()` at import time. |

**Model inspection**

| API | Description |
|-----|-------------|
| [`model_info`](#model_info) | Logs and returns the number of modules, parameters, and trainable parameters. |
| [`get_submodule`](#get_submodule) | Returns a submodule from its dotted name. |
| [`get_num_params`](#other-model-helpers) | Number of parameters. |
| [`get_num_gradients`](#other-model-helpers) | Number of parameters with `requires_grad`. |
| [`switch_train_mode`](#other-model-helpers) | Context manager that temporarily sets train or eval mode. |
| [`get_submodule_name`](#other-model-helpers) | Returns the dotted name of a submodule. |
| [`get_module_parent_name`](#other-model-helpers) | Splits a dotted name into parent path and last atom. |
| [`TorchModuleUtils`](#torchmoduleutils) | Static helpers for convolution and Linear modules. |

**Dict helpers**

| API | Description |
|-----|-------------|
| [`update_dict`](#dict-helpers) | Recursive in-place merge. |
| [`update_dict_matching_keys`](#dict-helpers) | Recursive in-place update of existing keys only. |
| [`nested_dict_shallow_copy`](#dict-helpers) | Copy of a dictionary and of its nested dictionaries. |

**Math and list helpers**

| API | Description |
|-----|-------------|
| [`is_integer`](#math-and-list-helpers) | True for integers and integer-valued floats. |
| [`ceil`](#math-and-list-helpers), [`floor`](#math-and-list-helpers) | Ceiling and floor as `int`. |
| [`multiple_of`](#math-and-list-helpers) | Rounds up to a multiple of `m`. |
| [`split_list_in_chunks`](#math-and-list-helpers) | Splits a list into chunks. |
| [`cast_tuple`](#math-and-list-helpers), [`cast_list`](#math-and-list-helpers) | Converts a value or iterable to a tuple or list. |

**Misc**

| API | Description |
|-----|-------------|
| [`Device`](#device) | Enum of devices: `CPU` (`'cpu'`) and `GPU` (`'cuda'`). |
| [`ExecutionStatus`](#other-helpers) | Enum: `SUCCESS`, `FAILED`. |
| [`SingletonToken`](#other-helpers) | Base class for classes with a single instance. |
| [`Missing`](#other-helpers), [`TrueNoneToken`](#other-helpers) | Token meaning "no value given" (distinct from `None`). |
| [`safe_open`](#other-helpers) | Context manager that refuses to open symbolic links. |
| [`get_timestamp`](#other-helpers) | Current local time as `YYYY-MM-DD_HH-MM-SS`. |
| [`get_string_hash`](#other-helpers) | Truncated SHA-256 hex digest of a value. |

## get_logger

```python
neutrino.utils.get_logger(name: Optional[str] = None, log_file: Optional[str] = None) -> logging.Logger
```

Returns `logging.getLogger(name)`, configured on the first call for each name. Every Neutrino module
creates its logger with `get_logger(__name__)`.

| Call | Configuration applied on the first call |
|------|-----------------------------------------|
| `name` is `None` or `'neutrino'` | Level `DEBUG`. Adds a console handler on `sys.stdout` at `INFO` (`ERROR` when `RANK` is not `0` or `-1`). If `log_file` is set, adds a `logging.FileHandler(log_file)` at `DEBUG` (`ERROR` when `RANK` is not `0` or `-1`). Both handlers use [`get_log_formatter()`](#other-logging-helpers). |
| Any other name | Level `DEBUG`, `propagate = True`, no handler. `log_file` is ignored. |
| A name already configured by `get_logger` | Returned unchanged; `log_file` is ignored. |

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `name` | `Optional[str]` | `None` | Logger name, usually `__name__`. `None` means `'neutrino'`. |
| `log_file` | `Optional[str]` | `None` | Log file path; used only when the `neutrino` logger is configured for the first time. |

**Returns:** `logging.Logger` — the logger.

**Raises:** `ValueError` — when the `RANK` environment variable is not an integer (only on the
first `'neutrino'` call).

Neutrino itself never calls `get_logger('neutrino')` or [`setup_logging`](#setup_logging). Its module
loggers (`neutrino.<module>`) have no handler of their own and propagate their records:

- Without any logging configuration, Python's last-resort handler prints only warnings and errors
  to `stderr`.
- After `setup_logging()`, `INFO` and higher messages go to `stdout`, and `DEBUG` and higher go to
  the log file if one is set.
- With your own root handler (for example `logging.basicConfig(level=logging.INFO)`), Neutrino
  `DEBUG` messages also reach it, because the loggers created by `get_logger` are set to `DEBUG` and
  propagation checks only handler levels. Set a level on your handler to filter them.

> **Note:** The `neutrino` logger keeps the default `propagate = True`. If the root logger also has a
> handler, messages can be printed twice.

## setup_logging

```python
neutrino.utils.setup_logging(log_dir: Optional[str] = None, log_file: Optional[str] = None) -> logging.Logger
```

Configures the `neutrino` logger with `get_logger('neutrino', log_file=...)`. Call it once, before the
first Neutrino call that could configure the `neutrino` logger.

- `log_file` set: the file handler writes to `log_file`; `log_dir` is ignored.
- Only `log_dir` set: creates `log_dir` (with parents) and writes to `<log_dir>/neutrino.log`.
- Neither set: console handler only; no file is written.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `log_dir` | `Optional[str]` | `None` | Directory of the log file `neutrino.log`. It does not use [`get_log_dir`](#get_log_dir) when `None`. |
| `log_file` | `Optional[str]` | `None` | Explicit log file path; overrides `log_dir`. |

**Returns:** `logging.Logger` — the `neutrino` logger.

> **Warning:** If the `neutrino` logger was already configured (by an earlier `setup_logging()` or
> `get_logger()` / `get_logger('neutrino')` call), the call returns it unchanged and no log file is
> added.

**Example**

```python
from neutrino import ModelAdapter
from neutrino.utils import get_log_dir, setup_logging

setup_logging(log_dir=get_log_dir())   # console + <log dir>/<yymmdd_HHMMSS>/neutrino.log
adapter = ModelAdapter(model, config_dict="<path/to/config.yaml>")
```

## get_log_dir

```python
neutrino.utils.get_log_dir() -> Path
```

Creates and returns a new log directory named after the current local time:

```text
<NEUTRINO_LOG_DIR or NT_ROOT/logs>/<yymmdd_HHMMSS>/
```

The base directory is the `NEUTRINO_LOG_DIR` environment variable when set, otherwise `logs` in
[`NT_ROOT`](#other-logging-helpers) (the directory that contains the `neutrino` package; for an
installed wheel, the `site-packages` directory). The directory is created with its parents.

Neutrino does not call `get_log_dir`; pass its result to [`setup_logging`](#setup_logging) to write
logs there.

**Returns:** `pathlib.Path` — the created directory, or `None` when the `RANK` environment variable is
set to a value other than `0` or `-1` (non-main process in distributed training). Passing `None` to
`setup_logging(log_dir=...)` gives console logging only.

**Raises:** `ValueError` — when `RANK` is not an integer.

> **Note:** Set `NEUTRINO_LOG_DIR` to a writable directory when Neutrino is installed in a read-only
> location.

## Other logging helpers

| API | Description |
|-----|-------------|
| `neutrino.utils.get_log_formatter() -> logging.Formatter` | Returns `logging.Formatter("%(asctime)s - %(levelname)-8s - %(name)s - %(message)s [%(filename)s:%(lineno)d]", "%Y-%m-%d %H:%M:%S")`. |
| `neutrino.utils.get_neutrino_root() -> Path` | Returns `Path(utils.py).resolve().parents[2]`: the directory that contains the `neutrino` package directory (the docstring says "package root"). |
| `neutrino.utils.NT_ROOT` | `Path` constant: `get_neutrino_root()` evaluated at import time. Default base of [`get_log_dir`](#get_log_dir). |
| `class neutrino.utils.StreamToLogger(logger_instance: logging.Logger, stream=sys.stdout, log_level: int = logging.INFO)` | File-like object. `write(buf)` writes `buf` to `stream` and buffers it; a write of exactly `"\n"` calls `flush()`. `flush()` logs each buffered line at `log_level`, then flushes `stream` and the handlers of the logger. Attributes: `logger`, `stream`, `log_level`, `linebuf`. The default `stream` is the `sys.stdout` object at import time. |

**Example**

```python
import logging
import sys
from neutrino.utils import StreamToLogger, get_log_formatter

prints = logging.getLogger("prints")
prints.setLevel(logging.INFO)
handler = logging.FileHandler("<path/to/prints.log>")
handler.setFormatter(get_log_formatter())
prints.addHandler(handler)

sys.stdout = StreamToLogger(prints)
print("epoch 1 done")   # shown on the console and written to prints.log
```

## model_info

```python
neutrino.utils.model_info(model: nn.Module, detailed: bool = False, verbose: bool = True,
                          imgsz: int = 640) -> Optional[Tuple[int, int, int]]
```

Logs a one-line summary of `model` at `INFO` level and returns its counts:

```text
<name> summary[ (fused)]: <layers> layers, <params> parameters, <gradients> gradients
```

`<name>` is the stem of `model.yaml_file` (or `model.yaml['yaml_file']`) with `yolo` replaced by
`YOLO`, otherwise `Model`. ` (fused)` is added when `model.is_fused()` exists and returns true.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `model` | `nn.Module` | required | Model to summarize. |
| `detailed` | `bool` | `False` | Also log one line per parameter: index, name, `requires_grad`, number of elements, shape, mean, standard deviation. |
| `verbose` | `bool` | `True` | `False`: return `None` immediately, without computing or logging anything. |
| `imgsz` | `int` | `640` | Not used. |

**Returns:** `Optional[Tuple[int, int, int]]` — `(num_layers, num_params, num_gradients)`, where
`num_layers` counts every module of `model.modules()` (the root and containers included), or `None`
when `verbose=False`.

The summary is logged with the `neutrino.utils.utils` logger, so it is visible only when logging is
configured (see [setup_logging](#setup_logging)).

**Example**

```python
import torch.nn as nn
from neutrino.utils import model_info

model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Linear(8, 2))
print(model_info(model))  # (4, 242, 242)
```

## get_submodule

```python
neutrino.utils.get_submodule(module: nn.Module, submodule_name: str) -> nn.Module
```

Returns the submodule at the dotted path `submodule_name`, following attributes one name at a time.
The empty string returns `module` itself. Names from `model.named_modules()`, such as
`layer1.0.conv1`, are valid paths.

**Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `module` | `nn.Module` | required | Parent module. |
| `submodule_name` | `str` | required | Dotted path, for example `'layer1.conv1'`. |

**Returns:** `nn.Module` — the submodule.

**Raises:** `AttributeError` — when a name on the path does not exist, or when an attribute on the
path is not an `nn.Module` (for example `'conv1.weight'`).

**Example**

```python
from neutrino.utils import get_submodule, get_submodule_name

conv = get_submodule(model, "layer1.0.conv1")
assert get_submodule_name(conv, model) == "layer1.0.conv1"
```

## Other model helpers

| API | Description |
|-----|-------------|
| `neutrino.utils.get_num_params(model: nn.Module) -> int` | Sum of `numel()` of all parameters. |
| `neutrino.utils.get_num_gradients(model: nn.Module) -> int` | Sum of `numel()` of the parameters with `requires_grad=True`. |
| `neutrino.utils.switch_train_mode(model: nn.Module, is_training: bool = False)` | Context manager. Calls `model.train(is_training)` on entry and `model.train(<original model.training>)` on exit, also after an exception. On exit every submodule gets the mode of the root module. |
| `neutrino.utils.get_submodule_name(submodule: nn.Module, module: nn.Module) -> Optional[str]` | Dotted name of `submodule` in `module.named_modules()` (identity test), `""` for `module` itself, or `None` if not found. |
| `neutrino.utils.get_module_parent_name(target: str) -> Tuple[str, str]` | Splits on the last dot: `'foo.bar.baz'` gives `('foo.bar', 'baz')`; `'conv'` gives `('', 'conv')`. |

**Example**

```python
import torch
from neutrino.utils import switch_train_mode

with switch_train_mode(model, is_training=False), torch.no_grad():
    outputs = model(inputs)
```

## TorchModuleUtils

```python
class neutrino.utils.TorchModuleUtils
```

Namespace of static methods for convolution and Linear modules. "Convolution" means a subclass of
`torch.nn.modules.conv._ConvNd` (including transposed convolutions).

| Method | Returns | Description |
|--------|---------|-------------|
| `conv_forward_cls(m: nn.Module)` | `type` | `nn.Conv1d`, `nn.Conv2d`, or `nn.Conv3d`, from the length of `m.kernel_size`. Raises `ValueError("Unknown Conv dimension")` for any other module. |
| `is_conv(m: nn.Module) -> bool` | `bool` | `True` for a convolution. |
| `conv_dim(m: nn.Module) -> int` | `int` | `len(m.kernel_size)`. Raises `TypeError` when `m` is not a convolution. |
| `is_transpose(m: nn.Module) -> bool` | `bool` | `True` for a transposed convolution. |
| `get_layer_size(layer) -> int` | `int` | Number of elements of `layer.weight` plus `layer.bias` (if not `None`). For a non-module iterable, the sum over its items. |
| `get_out_channels(m: nn.Module) -> int` | `int` | `out_channels` of a convolution or `out_features` of a `Linear`. Raises `NotImplementedError` for other modules. |

**Example**

```python
import torch.nn as nn
from neutrino.utils import TorchModuleUtils

conv = nn.Conv1d(4, 8, 3)
TorchModuleUtils.conv_dim(conv)          # 1
TorchModuleUtils.get_out_channels(conv)  # 8
TorchModuleUtils.get_layer_size(conv)    # 104 (8*4*3 weights + 8 biases)
```

## Dict helpers

| API | Description |
|-----|-------------|
| `neutrino.utils.update_dict(d: dict, u: dict) -> dict` | Copies every key of `u` into `d`. When `u[k]` is a mapping and `d[k]` is a `dict`, merges recursively instead of replacing. Changes `d` in place and returns it. |
| `neutrino.utils.update_dict_matching_keys(d: dict, u: dict) -> None` | Same, but only for keys already in `d` (also in nested dictionaries); other keys of `u` are ignored. Changes `d` in place. `ModelQuantize` uses it to apply the configuration onto its defaults. |
| `neutrino.utils.nested_dict_shallow_copy(d: dict) -> dict` | Returns a copy of `d` in which every nested `dict` is also copied; other values are shared. Keeps the `EasyDict` type when the optional `easydict` package is installed. |

**Example**

```python
from neutrino.utils import update_dict, update_dict_matching_keys

defaults = {"wbits": 8, "quantization_type": {"weights": "scale_offset"}}
update_dict_matching_keys(defaults, {"wbits": 4, "unknown": 1})
# defaults == {"wbits": 4, "quantization_type": {"weights": "scale_offset"}}
update_dict(defaults, {"quantization_type": {"activations": "qmn"}})
# defaults["quantization_type"] == {"weights": "scale_offset", "activations": "qmn"}
```

## Math and list helpers

| API | Description |
|-----|-------------|
| `neutrino.utils.is_integer(n) -> bool` | `True` for an `int` (including `bool`) or a `float` with an integer value; `False` otherwise (also for NumPy integer scalars, which are not `int`). |
| `neutrino.utils.ceil(x) -> int` | `int(np.ceil(x))`. |
| `neutrino.utils.floor(x) -> int` | `int(np.floor(x))`. |
| `neutrino.utils.multiple_of(x, m: int)` | Rounds `x` up to the nearest multiple of `m`: an `int` for a scalar, a `tuple` for an iterable. Raises `AssertionError` unless `m` is a positive `int`. `multiple_of(10, 8)` is `16`; `multiple_of((10, 17), 8)` is `(16, 24)`. |
| `neutrino.utils.split_list_in_chunks(arr: list, chunk_size: int) -> list` | Consecutive slices of length `chunk_size`; the last one can be shorter. |
| `neutrino.utils.cast_tuple(x) -> tuple` | `None` gives `()`; a `str` gives `(x,)`; a tuple is returned as is; another iterable is converted with `tuple(x)`; any other value gives `(x,)`. |
| `neutrino.utils.cast_list(x) -> list` | Same rules as `cast_tuple`, returning a `list` (`None` gives `[]`). |

## Device

```python
class neutrino.utils.Device(Enum)
```

Device enum. [`ModelTransformer`](neutrino-core.md#modeltransformer) converts its device string with
`Device(device_string)`.

| Member | Value |
|--------|-------|
| `Device.CPU` | `'cpu'` |
| `Device.GPU` | `'cuda'` |

**Methods**

| Method | Description |
|--------|-------------|
| `Device.from_string(key: str) -> 'Device'` | Class method. Returns `Device(key)`. |

**Raises:** `ValueError` — from `Device(...)` and `from_string` for any other string, for example
`'cuda:0'`.

**Example**

```python
import torch
from neutrino.utils import Device

device = Device.from_string("cuda" if torch.cuda.is_available() else "cpu")
model.to(device.value)
```

## Other helpers

| API | Description |
|-----|-------------|
| `class neutrino.utils.ExecutionStatus(Enum)` | `SUCCESS = 1`, `FAILED = 2`. Returned by `ModelTransformer` module replacement and by `ModelQuantize.quantize_model`. |
| `class neutrino.utils.SingletonToken` | Base class: each subclass has a single instance (`cls()` always returns the same object). `copy.copy` and `copy.deepcopy` return the instance itself; `repr()` is the class name. |
| `neutrino.utils.Missing` | Instance of the private class `_Missing(SingletonToken)`. Marks "no value given", distinct from a valid `None`. `repr(Missing)` is `'_Missing'`. |
| `neutrino.utils.TrueNoneToken` | Alias of `Missing`, kept for backward compatibility; used as a default by `Optimus.get_op_params`. |
| `neutrino.utils.safe_open(file: Path, *args, **kwargs)` | Context manager. Raises `RuntimeError` when `file` is a symbolic link; otherwise yields `open(str(file), *args, **kwargs)`. `file` must be a `pathlib.Path` (a `str` raises `AttributeError`). |
| `neutrino.utils.get_timestamp() -> str` | Current local time formatted as `'%Y-%m-%d_%H-%M-%S'`. |
| `neutrino.utils.get_string_hash(value, max_hash_symbols: int = 16) -> str` | First `max_hash_symbols` hexadecimal characters of the SHA-256 digest of `str(value)`. |

**Example**

```python
from pathlib import Path
from neutrino.utils import safe_open, get_string_hash

with safe_open(Path("<path/to/config.yaml>"), "r", encoding="utf-8") as f:
    text = f.read()
print(get_string_hash(text))  # 16 hexadecimal characters
```

## Environment variables

| Variable | Read by | Effect |
|----------|---------|--------|
| `RANK` | [`get_logger`](#get_logger), [`get_log_dir`](#get_log_dir) | Process rank in distributed training (default `-1`). Ranks other than `0` and `-1` log only errors and get no log directory. Must be an integer. |
| `NEUTRINO_LOG_DIR` | [`get_log_dir`](#get_log_dir) | Base directory for timestamped log directories. Default: `NT_ROOT/logs`. |

## Exported names

Because `utils.py` has no `__all__`, `from neutrino.utils import *` exports every public name of
`utils.py`:

- the functions, classes, and constants documented on this page;
- `logger`, the module logger (`neutrino.utils.utils`);
- names imported by `utils.py`: `os`, `sys`, `hashlib`, `logging`, `datetime`, `Path`,
  `contextmanager`, `Enum`, `Tuple`, `Optional`, `Iterable`, `Mapping`, `np`, `nn`, and `easydict`
  (`None` when the package is not installed). Do not rely on these.

Underscore names (`_LOGGERS_CONFIGURED`, `_cast_iterable`, `_Missing`) are not exported.

## Related pages

- [Reference API overview](index.md)
- [neutrino.graph](neutrino-graph.md)
- [neutrino.core](neutrino-core.md)
- [Neutrino architecture](../architecture.md)
