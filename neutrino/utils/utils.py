###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Neutrino Utilities Module

Provides logging, model utilities, and helper functions.
"""

import os
import sys
import hashlib
import logging
import datetime
from pathlib import Path
from contextlib import contextmanager
from enum import Enum
from typing import Tuple, Optional
from collections.abc import Iterable, Mapping

import numpy as np
from torch import nn

try:
    import easydict
except ImportError:
    easydict = None


# ============================================================================
# PATH CONFIGURATION
# ============================================================================

def get_neutrino_root() -> Path:
    """Get the neutrino package root directory."""
    return Path(__file__).resolve().parents[2]


NT_ROOT = get_neutrino_root()


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

_LOGGERS_CONFIGURED = set()


def get_log_formatter() -> logging.Formatter:
    """Get standard log formatter."""
    log_format = "%(asctime)s - %(levelname)-8s - %(name)s - %(message)s [%(filename)s:%(lineno)d]"
    return logging.Formatter(log_format, "%Y-%m-%d %H:%M:%S")


def get_log_dir() -> Path:
    """Get or create log directory with timestamp."""
    rank = int(os.getenv('RANK', "-1"))
    if rank not in (0, -1):
        return None

    now = datetime.datetime.now()
    date_time = now.strftime("%y%m%d_%H%M%S")

    # Use environment variable or default
    log_base = os.environ.get('NEUTRINO_LOG_DIR', os.path.join(NT_ROOT, 'logs'))
    logdir = Path(log_base) / date_time

    # Create with exist_ok=True to avoid race conditions
    logdir.mkdir(parents=True, exist_ok=True)

    return logdir


def get_logger(name: Optional[str] = None, log_file: Optional[str] = None) -> logging.Logger:
    """
    Get a configured logger instance.

    Args:
        name: Logger name (typically __name__). If None, returns root logger.
        log_file: Optional path to log file.

    Returns:
        Configured logger instance.
    """
    if name is None:
        name = 'neutrino'

    logger = logging.getLogger(name)

    # Only configure once per logger
    if name in _LOGGERS_CONFIGURED:
        return logger

    # Set level
    logger.setLevel(logging.DEBUG)

    # Prevent propagation to avoid duplicate logs
    if name != 'neutrino':
        logger.propagate = True
        _LOGGERS_CONFIGURED.add(name)
        return logger

    # Configure root neutrino logger
    rank = int(os.getenv('RANK', "-1"))

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(get_log_formatter())
    console_level = logging.INFO if rank in (0, -1) else logging.ERROR
    console_handler.setLevel(console_level)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(get_log_formatter())
        file_handler.setLevel(logging.DEBUG if rank in (0, -1) else logging.ERROR)
        logger.addHandler(file_handler)

    _LOGGERS_CONFIGURED.add(name)
    return logger


def setup_logging(log_dir: Optional[str] = None, log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging for the application.

    Call this once at the start of your application.

    Args:
        log_dir: Directory for log files. If None, uses default.
        log_file: Specific log file path. Overrides log_dir if provided.

    Returns:
        Root neutrino logger.
    """
    if log_file is None and log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        log_file = str(log_path / 'neutrino.log')

    return get_logger('neutrino', log_file=log_file)


# Create default logger (lazy initialization)
logger = get_logger(__name__)


# ============================================================================
# STREAM TO LOGGER (for capturing print statements)
# ============================================================================

class StreamToLogger:
    """
    Fake file-like stream object that redirects writes to a logger instance.
    """
    def __init__(self, logger_instance: logging.Logger, stream=sys.stdout,
                 log_level: int = logging.INFO):
        self.logger = logger_instance
        self.stream = stream
        self.log_level = log_level
        self.linebuf = ''

    def write(self, buf: str):
        self.stream.write(buf)
        self.linebuf += buf
        if buf == '\n':
            self.flush()

    def flush(self):
        for line in self.linebuf.rstrip().splitlines():
            self.logger.log(self.log_level, line.rstrip())
        self.linebuf = ''
        self.stream.flush()
        for handler in self.logger.handlers:
            handler.flush()


# ============================================================================
# ENUMS
# ============================================================================

class ExecutionStatus(Enum):
    SUCCESS = 1
    FAILED = 2


class Device(Enum):
    CPU = 'cpu'
    GPU = 'cuda'

    @classmethod
    def from_string(cls, key: str) -> 'Device':
        """Create Device from string."""
        # return cls._value2member_map_[key]
        return cls(key)


# ============================================================================
# MODEL UTILITIES
# ============================================================================

def model_info(model: nn.Module, detailed: bool = False, verbose: bool = True,
               imgsz: int = 640) -> Optional[Tuple[int, int, int]]:
    """
    Print or return a summary of a PyTorch model.

    Args:
        model: Model instance to summarize.
        detailed: If True, print per-parameter details.
        verbose: If False, suppress log output.
        imgsz: Image size (unused, retained for compatibility).

    Returns:
        Tuple of (num_layers, num_params, num_gradients) or None if not verbose.
    """
    if not verbose:
        return None

    total_params = sum(p.numel() for p in model.parameters())
    total_grads = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_layers = sum(1 for _ in model.modules())

    if detailed:
        header = f"{'Layer':>5} {'Name':>40} {'Grad?':>8} {'#Params':>12} {'Shape':>20} {'Mean':>10} {'Std':>10}"
        logger.info(header)
        for idx, (name, p) in enumerate(model.named_parameters()):
            logger.info(
                f"{idx:5d} {name:>40} {str(p.requires_grad):>8} "
                f"{p.numel():12d} {str(list(p.shape)):>20} "
                f"{p.mean():10.3g} {p.std():10.3g}"
            )

    # Determine model name
    fused_flag = getattr(model, "is_fused", lambda: False)()
    model_name = "Model"

    yaml_file = getattr(model, "yaml_file", None)
    if yaml_file is None and hasattr(model, "yaml") and isinstance(model.yaml, dict):
        yaml_file = model.yaml.get("yaml_file", None)

    if yaml_file:
        model_name = Path(yaml_file).stem.replace("yolo", "YOLO") or "Model"

    fused_str = " (fused)" if fused_flag else ""
    logger.info(f"{model_name} summary{fused_str}: {total_layers} layers, "
                f"{total_params:,} parameters, {total_grads:,} gradients")

    return total_layers, total_params, total_grads


def get_num_params(model: nn.Module) -> int:
    """Return the total number of parameters in a model."""
    return sum(x.numel() for x in model.parameters())


def get_num_gradients(model: nn.Module) -> int:
    """Return the total number of parameters with gradients."""
    return sum(x.numel() for x in model.parameters() if x.requires_grad)


@contextmanager
def switch_train_mode(model: nn.Module, is_training: bool = False):
    """Context manager to temporarily switch model training mode."""
    is_original_mode_training = model.training
    model.train(is_training)
    try:
        yield
    finally:
        model.train(is_original_mode_training)


# ============================================================================
# MODULE UTILITIES
# ============================================================================

def get_module_parent_name(target: str) -> Tuple[str, str]:
    """
    Split a qualname into parent path and last atom.

    Example: 'foo.bar.baz' -> ('foo.bar', 'baz')
    """
    *parent, name = target.rsplit('.', 1)
    return parent[0] if parent else "", name


def get_submodule(module: nn.Module, submodule_name: str) -> nn.Module:
    """
    Get a submodule by its dotted name.

    Args:
        module: Parent module.
        submodule_name: Dotted path to submodule (e.g., 'layer1.conv1').

    Returns:
        The requested submodule.

    Raises:
        AttributeError: If submodule doesn't exist.
    """
    if submodule_name == "":
        return module

    for name in submodule_name.split("."):
        if not hasattr(module, name):
            raise AttributeError(
                f"Cannot retrieve submodule '{submodule_name}': "
                f"{module._get_name()} has no attribute '{name}'"
            )

        module = getattr(module, name)

        if not isinstance(module, nn.Module):
            raise AttributeError(
                f"Cannot retrieve submodule '{submodule_name}': "
                f"'{name}' is not an nn.Module"
            )

    return module


def get_submodule_name(submodule: nn.Module, module: nn.Module) -> Optional[str]:
    """Find the name of a submodule within a parent module."""
    for n, m in module.named_modules():
        if m is submodule:
            return n
    return None


# ============================================================================
# DICT UTILITIES
# ============================================================================

def update_dict(d: dict, u: dict) -> dict:
    """
    Update dict d with values from dict u, supporting nested dicts.
    """
    for k, v in u.items():
        if isinstance(v, Mapping) and isinstance(d.get(k, None), dict):
            d[k] = update_dict(d[k], v)
        else:
            d[k] = v
    return d


def update_dict_matching_keys(d: dict, u: dict) -> None:
    """
    Update dict d with values from dict u, only for existing keys.
    """
    for k, v in u.items():
        if isinstance(v, Mapping) and isinstance(d.get(k, None), dict):
            update_dict_matching_keys(d[k], v)
        elif k in d:
            d[k] = v


def nested_dict_shallow_copy(d: dict) -> dict:
    """
    Perform shallow copies of all nested dicts.
    """
    cd = d.copy()
    if easydict is not None and isinstance(d, easydict.EasyDict):
        cd = easydict.EasyDict(cd)
    for k, v in d.items():
        if isinstance(v, dict):
            cd[k] = nested_dict_shallow_copy(v)
    return cd


# ============================================================================
# STRING/HASH UTILITIES
# ============================================================================

def get_string_hash(value, max_hash_symbols: int = 16) -> str:
    """Get a hash of a string value."""
    if not isinstance(value, str):
        value = str(value)
    return hashlib.sha256(value.encode()).hexdigest()[:max_hash_symbols]


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.datetime.strftime(
        datetime.datetime.now(), '%Y-%m-%d_%H-%M-%S'
    )


# ============================================================================
# NUMERIC UTILITIES
# ============================================================================

def is_integer(n) -> bool:
    """Check if n is an integer or integer-valued float."""
    if isinstance(n, int):
        return True
    if isinstance(n, float):
        return n.is_integer()
    return False


def ceil(x) -> int:
    """Ceiling function returning int."""
    return int(np.ceil(x))


def floor(x) -> int:
    """Floor function returning int."""
    return int(np.floor(x))


def multiple_of(x, m: int):
    """Round x up to the nearest multiple of m."""
    assert isinstance(m, int) and m > 0

    y = _cast_iterable(x, tuple)
    if y is None:
        return int(ceil(x / m) * m)

    return tuple(int(ceil(i / m) * m) for i in x)


def split_list_in_chunks(arr: list, chunk_size: int) -> list:
    """Split a list into chunks of given size."""
    return [arr[i:i + chunk_size] for i in range(0, len(arr), chunk_size)]


# ============================================================================
# CASTING UTILITIES
# ============================================================================

def _cast_iterable(x, iter_type):
    """Cast x to an iterable type."""
    if isinstance(x, str):
        return iter_type([x])
    if isinstance(x, iter_type):
        return x
    if isinstance(x, Iterable):
        return iter_type(x)
    return None


def cast_tuple(x) -> tuple:
    """Cast x to a tuple."""
    if x is None:
        return tuple()
    y = _cast_iterable(x, tuple)
    return y if y is not None else (x,)


def cast_list(x) -> list:
    """Cast x to a list."""
    if x is None:
        return []
    y = _cast_iterable(x, list)
    return y if y is not None else [x]


# ============================================================================
# FILE UTILITIES
# ============================================================================

@contextmanager
def safe_open(file: Path, *args, **kwargs):
    """Open a file safely, checking for symlinks."""
    if file.is_symlink():
        raise RuntimeError(f'File {str(file)} is a symbolic link')
    with open(str(file), *args, **kwargs) as f:
        yield f


# ============================================================================
# TORCH MODULE UTILITIES
# ============================================================================

class TorchModuleUtils:
    """Utility methods for PyTorch modules."""

    @staticmethod
    def conv_forward_cls(m: nn.Module):
        """Get the Conv class for a given conv module."""
        if isinstance(m, nn.modules.conv._ConvNd):
            kernel_size = m.kernel_size
            if len(kernel_size) == 1:
                return nn.Conv1d
            if len(kernel_size) == 2:
                return nn.Conv2d
            if len(kernel_size) == 3:
                return nn.Conv3d
        raise ValueError("Unknown Conv dimension")

    @staticmethod
    def is_conv(m: nn.Module) -> bool:
        """Check if module is a convolution."""
        return isinstance(m, nn.modules.conv._ConvNd)

    @staticmethod
    def conv_dim(m: nn.Module) -> int:
        """Get the dimensionality of a conv module."""
        if isinstance(m, nn.modules.conv._ConvNd):
            return len(m.kernel_size)
        raise TypeError("Module is not a nn.Conv type")

    @staticmethod
    def is_transpose(m: nn.Module) -> bool:
        """Check if module is a transposed convolution."""
        return isinstance(m, nn.modules.conv._ConvTransposeNd)

    @staticmethod
    def get_layer_size(layer) -> int:
        """Get the total number of parameters in a layer."""
        if isinstance(layer, Iterable) and not isinstance(layer, nn.Module):
            return sum(TorchModuleUtils.get_layer_size(l) for l in layer)
        bias_size = np.prod(layer.bias.shape) if layer.bias is not None else 0
        return int(np.prod(layer.weight.shape) + bias_size)

    @staticmethod
    def get_out_channels(m: nn.Module) -> int:
        """Get output channels/features of a layer."""
        if isinstance(m, nn.modules.conv._ConvNd):
            return m.out_channels
        if isinstance(m, nn.Linear):
            return m.out_features
        raise NotImplementedError(f"get_out_channels not implemented for {type(m)}")


# ============================================================================
# SINGLETON TOKEN
# ============================================================================

class SingletonToken:
    """Base class for singleton tokens."""
    __instance = None

    def __init_subclass__(cls):
        cls.__instance = None

    def __new__(cls, *args, **kwargs):
        if cls.__instance is not None:
            return cls.__instance
        obj = super().__new__(cls)
        cls.__instance = obj
        return obj

    def __deepcopy__(self, memodict=None):
        return self

    def __copy__(self):
        return self

    def __repr__(self):
        return type(self).__name__


class _Missing(SingletonToken):
    """
    Token for distinguishing between a valid None and a value not given.
    """
    pass


Missing = _Missing()
TrueNoneToken = Missing  # Backward compatibility
