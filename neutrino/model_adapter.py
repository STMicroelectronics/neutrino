###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Model Adapter for Quantization and ONNX Export

Provides a clean API for quantizing PyTorch models and exporting to ONNX.
"""

import os
import json
import logging
import tempfile
from pathlib import Path
import subprocess
from copy import deepcopy
from typing import Optional, Dict, Any, Tuple, List
from collections import OrderedDict

import yaml
import torch
from torch import nn
import onnx

from neutrino.graph.lgetter import JITGraphGetter, _build_mha_internal_paths
from neutrino.primitives.quantization.quantize import ModelQuantize
from neutrino.primitives.quantization.qmn import (
    any_qmn, apply_qmn_activations, apply_qmn_to_model, enable_pow2_training,
)
from neutrino.primitives.quantization.quantizer_init import init_eval_only_quantizers
from neutrino.primitives.quantization.scale_sharing import share_activation_scales
from neutrino.primitives.quantization.qmn_reconstruction import (
    reconstruct_qmn, validate_reconstruction_config,
)
from neutrino.primitives.quantization.algorithms.qat.qat_base import (
    QATQuan_w, QATQuan_a_sym, QATQuan_a_asym, QuantizedModule,
    QuantizedRNN, QuantizedMultiheadAttention,
)
from neutrino.export import export_quantized_onnx, export_with_validation
from neutrino.export.data_reader import load_calibration_samples
from neutrino.primitives.quantization.algorithms import ExportMode

# Use standard logging
logger = logging.getLogger(__name__)


def _json_default(value):
    """json.dump fallback for numpy scalars/arrays and sets found in the QMN report."""
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


PTQ_QMN_UNSUPPORTED = "PTQ export does not support quantization_type = qmn"


def _ptq_unsupported_reason(config) -> Optional[str]:
    """Why ``ptq_export`` cannot run with this configuration, or ``None`` when it can."""
    qtype = config.get('quantization_type', {})
    layer_cfg = config.get('layer_quant_config', {})
    if any_qmn(qtype, layer_cfg, 'weights') or any_qmn(qtype, layer_cfg, 'activations'):
        return PTQ_QMN_UNSUPPORTED
    return None


def _scope_modules(model: nn.Module) -> List[str]:
    """
    Paths of LSTM/GRU/RNN and MultiheadAttention modules (plain or already QAT-wrapped).

    Their per-layer settings are written to the layer map as ``scope:<path>`` entries, because the
    ONNX export matches these layers by node-name prefix rather than by one Conv/Gemm node.
    """
    scoped_types = (nn.LSTM, nn.GRU, nn.RNN, nn.MultiheadAttention,
                    QuantizedRNN, QuantizedMultiheadAttention)
    names = [name for name, module in model.named_modules() if name and isinstance(module, scoped_types)]
    # A QAT wrapper keeps the original nn.LSTM inside (e.g. 'lstm.rnn_module'); keep only the outer one.
    return [name for name in names if not any(name.startswith(other + '.') for other in names)]


def _infer_dummy_input(model: nn.Module, device: torch.device,
                       img_size: int = 224) -> torch.Tensor:
    """
    Infer a suitable dummy input tensor by inspecting the model's first layer.

    Priority:
      1. First Conv2d  -> (1, in_channels, img_size, img_size)
      2. First Conv1d  -> (1, in_channels, img_size)
      3. First RNN     -> (1, img_size, input_size) or (img_size, 1, input_size),
                          validated with trial forward; falls back to channel-first
                          (1, input_size, img_size) for models that transpose internally (tsai)
      4. First MultiheadAttention -> (1, img_size, embed_dim) or (img_size, 1, embed_dim)
      5. First Linear  -> (1, img_size, in_features), validated with trial forward;
                          if 3D fails, try 2D and other candidates
      6. Fallback      -> (1, 3, img_size, img_size)   [backward compatible]

    ``img_size`` is used as the sequence length for RNN/Attention/Linear models.
    For tsai time-series models, configs override ``img_size`` with the actual
    dataset sequence length (e.g. 140 for ECG5000).
    """
    first_conv2d = None
    first_conv1d = None
    first_linear = None
    first_rnn = None
    first_attention = None

    for m in model.modules():
        if first_conv2d is None and isinstance(m, nn.Conv2d):
            first_conv2d = m
        elif first_conv1d is None and isinstance(m, nn.Conv1d):
            first_conv1d = m
        elif first_rnn is None and isinstance(m, (nn.LSTM, nn.GRU, nn.RNN, QuantizedRNN)):
            first_rnn = m
        elif first_attention is None and isinstance(m, nn.MultiheadAttention):
            first_attention = m
        elif first_linear is None and isinstance(m, nn.Linear):
            first_linear = m
        # Stop early if we found Conv (most common case)
        if first_conv2d or first_conv1d:
            break

    if first_conv2d is not None:
        logger.debug("Inferred dummy input from Conv2d (in_channels=%d)", first_conv2d.in_channels)
        return torch.rand((1, first_conv2d.in_channels, img_size, img_size), device=device)

    if first_conv1d is not None:
        logger.debug("Inferred dummy input from Conv1d (in_channels=%d)", first_conv1d.in_channels)
        return torch.rand((1, first_conv1d.in_channels, img_size), device=device)

    if first_rnn is not None:
        input_size = first_rnn.input_size
        batch_first = getattr(first_rnn, 'batch_first', False)
        seq_len = img_size  # use img_size as seq_len (overridden by dataset in configs)
        logger.debug("Inferred dummy input from RNN (input_size=%d, seq_len=%d, batch_first=%s)",
                    input_size, seq_len, batch_first)
        default_shape = (1, seq_len, input_size) if batch_first else (seq_len, 1, input_size)
        # Models that wrap the RNN may take channel-first input and transpose it
        # internally (e.g. tsai: (batch, c_in, seq_len)), so validate with a trial forward.
        # QAT RNNs skip nn.LSTM's input-size check, so also verify the tensor reaching the RNN.
        candidates = [default_shape, (1, input_size, seq_len)]
        seen = []
        hook = first_rnn.register_forward_pre_hook(
            lambda _m, args: seen.append(args[0].shape if args and torch.is_tensor(args[0]) else None))
        was_training = model.training
        model.eval()
        try:
            for shape in candidates:
                dummy = torch.rand(shape, device=device)
                seen.clear()
                try:
                    with torch.no_grad():
                        model(dummy)
                except Exception:
                    continue
                if seen and seen[0] is not None and seen[0][-1] != input_size:
                    continue
                logger.debug("RNN-first model: shape %s accepted", shape)
                return dummy
        finally:
            hook.remove()
            if was_training:
                model.train()
        logger.warning("RNN-first model: no candidate worked, using %s", default_shape)
        return torch.rand(default_shape, device=device)

    if first_attention is not None:
        embed_dim = first_attention.embed_dim
        batch_first = getattr(first_attention, 'batch_first', False)
        seq_len = img_size  # use img_size as seq_len (overridden by dataset in configs)
        logger.debug("Inferred dummy input from MultiheadAttention (embed_dim=%d, seq_len=%d, batch_first=%s)",
                    embed_dim, seq_len, batch_first)
        if batch_first:
            # (batch, seq_len, embed_dim)
            return torch.rand((1, seq_len, embed_dim), device=device)
        else:
            # (seq_len, batch, embed_dim)
            return torch.rand((seq_len, 1, embed_dim), device=device)

    if first_linear is not None:
        in_f = first_linear.in_features
        logger.debug("Inferred dummy input from Linear (in_features=%d)", in_f)

        # Build candidate shapes: try 3D (batch, seq_len, features) first
        # since models with Linear first layers often expect 3D input,
        # then fall back to 2D (batch, features)
        candidates = [
            (1, img_size, in_f),   # 3D: (batch, seq_len, features) — most common for seq models
            (1, in_f),             # 2D: (batch, features)
        ]

        # Also try factored 3D shapes if in_features is factorable
        import math
        for c in range(1, int(math.isqrt(in_f)) + 1):
            if in_f % c == 0:
                l = in_f // c
                if 1 < c <= 256 and l >= 4:
                    candidates.append((1, c, l))
                if c != l and 1 < l <= 256 and c >= 4:
                    candidates.append((1, l, c))

        was_training = model.training
        model.eval()
        for shape in candidates:
            try:
                dummy = torch.rand(shape, device=device)
                with torch.no_grad():
                    model(dummy)
                logger.debug("Linear-first model: shape %s accepted", shape)
                if was_training:
                    model.train()
                return dummy
            except Exception:
                continue
        if was_training:
            model.train()

        logger.warning("Linear-first model: no candidate worked, using (1, %d)", in_f)
        return torch.rand((1, in_f), device=device)

    logger.warning("Could not infer model input shape, defaulting to (1, 3, %d, %d)", img_size, img_size)
    return torch.rand((1, 3, img_size, img_size), device=device)


class _ConfigManager:
    """Internal: Handles configuration operations."""

    DEFAULT_CONFIG = {
        'img_size': 320,
        'export_img_size': 320,
        'w_quant_bits': 8,
        'a_quant_bits': 8,
        'bn_fuse': False,
        'wbits': 8,
        'abits': 8,
        'quantization_type': {
            'weights': 'scale_offset',
            'activations': 'scale_offset',
            'qmn_rounding': 'mse',
        },
        'onnx_mapping_dir': 'onnx_mappings',
        'calib_path': 'calib_data/',
        'per_channel': True,
        'ActivationSymmetric': False,
        'WeightSymmetric': True,
        # Calibration / quantization export options (forwarded to
        # export_quantized_onnx at PTQ/QAT export time).
        'op_types_to_quantize': None,
        'calibrate_method': 'MinMax',
        'calib_moving_average': False,
        'calib_moving_average_constant': 0.01,
        'smooth_quant': False,
        'smooth_quant_alpha': 0.5,
        'smooth_quant_folding': True,
        'reduce_range': False,
        'fakequant_calibration': False,
    }

    def __init__(self, config_dict: Optional[Any] = None, **overrides):
        self._config = self.DEFAULT_CONFIG.copy()
        loaded = self._load(config_dict)
        if loaded:
            self._config.update(loaded)
        if overrides:
            self._config.update(overrides)
        self._config['quantization_type'] = ModelQuantize.validate_quantization_type(
            self._config.get('quantization_type', {})
        )
        self._validate_calibrate_method(self._config.get('calibrate_method'))
        self._warn_img_size_below_export_size()

    def _warn_img_size_below_export_size(self):
        img_size = self._config.get('img_size')
        export_img_size = self._config.get('export_img_size')
        if (isinstance(img_size, (int, float)) and isinstance(export_img_size, (int, float))
                and img_size < export_img_size):
            logger.warning(
                f"img_size ({img_size}) is smaller than export_img_size ({export_img_size}); "
                f"img_size is expected to be greater than or equal to export_img_size")

    @staticmethod
    def _validate_calibrate_method(value):
        """Reject unsupported calibration methods before export begins."""
        if value is None:
            return
        method = getattr(value, 'name', value)
        supported = ('minmax', 'entropy', 'percentile', 'distribution')
        if not isinstance(method, str) or method.strip().lower() not in supported:
            choices = 'MinMax, Entropy, Percentile, Distribution'
            raise ValueError(f"Invalid calibrate_method {value!r}; expected one of: {choices}")

    @staticmethod
    def _load(config_dict) -> dict:
        if config_dict is None:
            return {}
        if isinstance(config_dict, dict):
            return config_dict.copy()
        if isinstance(config_dict, (str, Path)):
            config_path = str(config_dict)
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")
            with open(config_path, 'r') as f:
                if config_path.endswith(('.yaml', '.yml')):
                    return yaml.safe_load(f) or {}
                if config_path.endswith('.json'):
                    return json.load(f)
        raise ValueError(f"config_dict must be dict, path, or None, got {type(config_dict)}")

    def get(self, key: str, default=None):
        return self._config.get(key, default)

    def __getitem__(self, key: str):
        return self._config[key]

    def __contains__(self, key: str) -> bool:
        return key in self._config

    def update(self, **kwargs):
        if 'calibrate_method' in kwargs:
            self._validate_calibrate_method(kwargs['calibrate_method'])
        if 'quantization_type' in kwargs:
            kwargs['quantization_type'] = ModelQuantize.validate_quantization_type(kwargs['quantization_type'])
        self._config.update(kwargs)
        if 'img_size' in kwargs or 'export_img_size' in kwargs:
            self._warn_img_size_below_export_size()

    def to_dict(self) -> dict:
        return self._config.copy()

    def validate_keys(self, required: List[str]):
        missing = [k for k in required if k not in self._config]
        if missing:
            raise ValueError(f"Missing required config keys: {missing}")


class _BitwidthMappingManager:
    """Internal: Manages ONNX bitwidth mappings."""

    def __init__(self, config: _ConfigManager):
        self.config = config
        self.pytorch_to_onnx: Dict[str, str] = {}
        self.onnx_bitwidths: Dict[str, Any] = {}
        self._setup_paths()

    def _setup_paths(self):
        """Setup mapping file paths from config."""
        if 'mapping_json_path' in self.config and 'bitwidth_json_path' in self.config:
            self.mapping_path = self.config['mapping_json_path']
            self.bitwidth_path = self.config['bitwidth_json_path']
        else:
            base_dir = self.config.get('onnx_mapping_dir', 'onnx_mappings')
            self.mapping_path = os.path.join(base_dir, 'onnx_map_from_modules.json')
            self.bitwidth_path = os.path.join(base_dir, 'onnx_bitwidths.json')
            self.config.update(
                mapping_json_path=self.mapping_path,
                bitwidth_json_path=self.bitwidth_path
            )

        # Create directories
        for path in [self.mapping_path, self.bitwidth_path]:
            dir_path = os.path.dirname(path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)

    def _build_layer_quant_mapping(self, pt_to_onnx: dict, default_bits: int,
                                  input_layers=(), output_layers=(), scope_modules=()) -> dict:
        """
        Per-layer settings for the ONNX export, keyed by ONNX node name.

        ``scope_modules`` (LSTM/GRU/RNN/MultiheadAttention module paths) additionally get an entry
        ``"scope:<module path>"``. These layers are not matched to a single ONNX node by execution
        order (an LSTM becomes an LSTM node, attention becomes several MatMul nodes), so the export
        finds their settings by ONNX node-name prefix instead (see ``get_override_config``).
        """
        layer_quant_config = self.config.get('layer_quant_config', {}) or {}
        layer_defaults = {
            key: self.config.get(key, ModelQuantize.default_quant_config[key])
            for key in ModelAdapter._LAYER_CONFIG_KEYS
        }
        layer_defaults['wbits'] = self.config.get('wbits', default_bits)
        mapping = {}
        for pt_name, onnx_name in pt_to_onnx.items():
            if onnx_name is None:
                continue
            settings = layer_defaults.copy()
            for key in ('wbits', 'abits'):
                for role, names in (('input', input_layers), ('output', output_layers)):
                    value = self.config.get(f'{role}_layer_{key}')
                    if pt_name in names and value is not None:
                        settings[key] = value
                        break
            settings.update(layer_quant_config.get(pt_name, {}))
            settings['quantization_type'] = ModelQuantize.validate_quantization_type(
                settings['quantization_type'], defaults=layer_defaults['quantization_type']
            )
            mapping[onnx_name] = settings
        for pt_name in scope_modules:
            # Same precedence as above: layer entry > global (input/output bits do not apply here).
            settings = {**layer_defaults, **layer_quant_config.get(pt_name, {})}
            settings['quantization_type'] = ModelQuantize.validate_quantization_type(
                settings['quantization_type'], defaults=layer_defaults['quantization_type']
            )
            mapping[f'scope:{pt_name}'] = settings
        return mapping

    def generate(self, model: nn.Module, dummy_input: torch.Tensor,
                 default_bits: int = 8, force: bool = False,
                 save: bool = True) -> Tuple[dict, list]:
        """
        Generate PyTorch to ONNX mapping.

        Uses ONNX export method first (most accurate), falls back to name-based
        method only if ONNX export fails.
        """
        input_layers, output_layers = set(), set()
        if any(self.config.get(f'{role}_layer_{key}') is not None
               for role in ('input', 'output') for key in ('wbits', 'abits')):
            graph = JITGraphGetter(model_args=(dummy_input,)).parse_model(deepcopy(model).train())
            input_layers = {node.name for node in graph.inputs()}
            output_layers = {node.name for node in graph.outputs()}

        # Check for cached mapping
        if not force and os.path.exists(self.mapping_path):
            logger.info(f"Loading existing mapping from {self.mapping_path}")
            try:
                with open(self.mapping_path, 'r') as f:
                    content = f.read().strip()
                    if content:
                        self.pytorch_to_onnx = json.loads(content)
                    else:
                        logger.warning(f"Mapping file is empty: {self.mapping_path}")
                        self.pytorch_to_onnx = {}

                if os.path.exists(self.bitwidth_path):
                    with open(self.bitwidth_path, 'r') as f:
                        content = f.read().strip()
                        if content:
                            self.onnx_bitwidths = json.loads(content)
                        else:
                            logger.warning(f"Bitwidth file is empty: {self.bitwidth_path}")
                            self.onnx_bitwidths = {}

                if self.pytorch_to_onnx:
                    self.onnx_bitwidths = self._build_layer_quant_mapping(
                        self.pytorch_to_onnx, default_bits, input_layers, output_layers,
                        scope_modules=_scope_modules(model),
                    )
                    if save:
                        self._save_mappings()
                    logger.info(f"Loaded {len(self.pytorch_to_onnx)} mappings from cache")
                    return self.pytorch_to_onnx, []

            except json.JSONDecodeError as e:
                logger.warning(f"Failed to load cached mapping: {e}, regenerating...")

        logger.info("Generating ONNX mapping...")

        try:
            logger.info("Using ONNX export method (recommended)")
            pt_to_onnx, unmapped = self._generate_via_onnx_export(model, dummy_input, default_bits)
        except Exception as e:
            logger.warning(f"ONNX export method failed: {e}")
            logger.warning("Falling back to name-based method (may be inaccurate for some models)")
            pt_to_onnx, unmapped = self._generate_name_based(model, default_bits)

        self.pytorch_to_onnx = pt_to_onnx

        self.onnx_bitwidths = self._build_layer_quant_mapping(
            pt_to_onnx, default_bits, input_layers, output_layers,
            scope_modules=_scope_modules(model),
        )

        # Save mappings
        if save:
            self._save_mappings()

        logger.info(f"Generated mapping: {len(pt_to_onnx)} PyTorch->ONNX, {len(unmapped)} unmapped")
        return pt_to_onnx, unmapped

    def _generate_via_onnx_export(self, model: nn.Module, dummy_input: torch.Tensor,
                                   default_bits: int) -> Tuple[dict, list]:
        """
        Generate mapping by actually exporting to ONNX and reading real node names.
        """
        logger.info("Exporting model to ONNX for accurate mapping...")

        # Create temp file for ONNX export
        temp_dir = tempfile.mkdtemp()
        temp_onnx = os.path.join(temp_dir, 'temp_model.onnx')

        try:
            # Get device and move model/input to CPU for export
            device = next(model.parameters()).device
            model_cpu = deepcopy(model).cpu().eval()
            dummy_cpu = dummy_input.cpu()

            # Export to ONNX
            with torch.no_grad():
                torch.onnx.export(
                    model_cpu,
                    dummy_cpu,
                    temp_onnx,
                    export_params=True,
                    opset_version=13,
                    do_constant_folding=True,
                    input_names=["input"],
                    output_names=["output"],
                    verbose=False,
                    dynamo=False
                )

            logger.info(f"ONNX export successful: {temp_onnx}")

            # Load ONNX model and extract node names
            onnx_model = onnx.load(temp_onnx)
            onnx_nodes = self._get_onnx_conv_linear_nodes(onnx_model)

            # Get PyTorch modules in the order they actually run (matches ONNX node order)
            pytorch_modules = self._get_pytorch_modules_in_call_order(model_cpu, dummy_cpu)

            # Match by execution order
            pytorch_to_onnx, unmapped = self._match_by_execution_order(pytorch_modules, onnx_nodes)

            return pytorch_to_onnx, unmapped

        finally:
            # Cleanup temp files
            if os.path.exists(temp_onnx):
                os.remove(temp_onnx)
            if os.path.exists(temp_dir):
                try:
                    os.rmdir(temp_dir)
                except OSError:
                    pass

    def _get_onnx_conv_linear_nodes(self, onnx_model) -> List[Tuple[str, str]]:
        """
        Extract Conv, Gemm/MatMul nodes from ONNX graph in execution order.

        Returns:
            List of (node_name, op_type) tuples
        """
        nodes = []

        for node in onnx_model.graph.node:
            if node.op_type in ('Conv', 'Gemm', 'MatMul'):
                # Get the node name
                if node.name:
                    name = node.name
                elif node.output:
                    name = node.output[0]
                else:
                    continue

                # Decode if bytes
                if isinstance(name, bytes):
                    name = name.decode('utf-8')

                # Ensure it starts with /
                if not name.startswith('/'):
                    name = '/' + name

                nodes.append((name, node.op_type))

        logger.debug(f"Found {len(nodes)} Conv/Gemm/MatMul nodes in ONNX")
        return nodes

    def _get_pytorch_conv_linear_modules(self, model: nn.Module) -> List[Tuple[str, nn.Module, str]]:
        """
        Extract Conv, Linear, and MultiheadAttention modules from PyTorch model.

        Note: MultiheadAttention contains internal Linear layers (q_proj, k_proj, v_proj, out_proj)
        which are captured separately. We track MHA for awareness but its internal
        Linear layers handle the actual weight mapping.

        Returns:
            List of (name, module, op_type) tuples
        """
        modules = []

        for name, mod in model.named_modules():
            # Conv1d/Conv2d/Conv3d
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                modules.append((name, mod, 'Conv'))
            elif isinstance(mod, nn.Linear):
                modules.append((name, mod, 'Gemm'))
            # Note: MultiheadAttention's internal projections are nn.Linear
            # and will be captured above when iterating through named_modules

        logger.debug(f"Found {len(modules)} Conv/Linear modules in PyTorch")
        return modules

    def _get_pytorch_modules_in_call_order(self, model: nn.Module, dummy_input: torch.Tensor) -> List[Tuple[str, nn.Module, str]]:
        """
        Conv/Linear modules in forward-call order, as torch.onnx traces them.

        ``named_modules()`` follows registration order, which differs from execution order
        whenever a block defines layers in a different order than it calls them (e.g. YOLO C2f).
        Modules that never run are appended at the end so they stay unmapped.
        """
        registered = self._get_pytorch_conv_linear_modules(model)
        types = {name: op_type for name, _, op_type in registered}
        calls: List[Tuple[str, nn.Module, str]] = []
        hooks = []

        def make_hook(name):
            def hook(module, args, output):
                calls.append((name, module, types[name]))
            return hook

        for name, mod, _ in registered:
            hooks.append(mod.register_forward_hook(make_hook(name)))
        try:
            with torch.no_grad():
                model(dummy_input)
        except Exception as e:
            logger.warning(f"Could not trace module call order ({e}); using registration order")
            return registered
        finally:
            for h in hooks:
                h.remove()

        called = {name for name, _, _ in calls}
        return calls + [entry for entry in registered if entry[0] not in called]

    def _match_by_execution_order(self, pytorch_modules: List[Tuple],
                                   onnx_nodes: List[Tuple]) -> Tuple[dict, list]:
        """
        Match PyTorch modules to ONNX nodes by execution order within each type.
        """
        pytorch_to_onnx = OrderedDict()
        unmapped = []

        # Separate by type
        pt_convs = [(n, m) for n, m, t in pytorch_modules if t == 'Conv']
        pt_linears = [(n, m) for n, m, t in pytorch_modules if t == 'Gemm']

        onnx_convs = [(name, t) for name, t in onnx_nodes if t == 'Conv']
        onnx_linears = [(name, t) for name, t in onnx_nodes if t in ('Gemm', 'MatMul')]

        logger.info(f"PyTorch: {len(pt_convs)} Conv, {len(pt_linears)} Linear")
        logger.info(f"ONNX:    {len(onnx_convs)} Conv, {len(onnx_linears)} Gemm/MatMul")

        # Match Conv layers by order
        for i, (pt_name, _) in enumerate(pt_convs):
            if pytorch_to_onnx.get(pt_name) is not None:
                continue  # module called more than once: keep its first node
            if i < len(onnx_convs):
                onnx_name, _ = onnx_convs[i]
                pytorch_to_onnx[pt_name] = onnx_name
                logger.debug(f"[MAPPED] {pt_name} -> {onnx_name}")
            else:
                pytorch_to_onnx[pt_name] = None
                unmapped.append(pt_name)
                logger.warning(f"[UNMAPPED] {pt_name} - no corresponding ONNX node")

        # Match Linear layers by order
        for i, (pt_name, _) in enumerate(pt_linears):
            if pytorch_to_onnx.get(pt_name) is not None:
                continue
            if i < len(onnx_linears):
                onnx_name, _ = onnx_linears[i]
                pytorch_to_onnx[pt_name] = onnx_name
                logger.debug(f"[MAPPED] {pt_name} -> {onnx_name}")
            else:
                pytorch_to_onnx[pt_name] = None
                unmapped.append(pt_name)
                logger.warning(f"[UNMAPPED] {pt_name} - no corresponding ONNX node")

        return pytorch_to_onnx, unmapped

    def _generate_name_based(self, model: nn.Module, default_bits: int) -> Tuple[dict, list]:
        """
        Generate mapping from module names (FALLBACK only).
        """
        logger.warning("Using name-based mapping - results may be inaccurate!")

        pytorch_to_onnx = OrderedDict()

        for name, mod in model.named_modules():
            # Conv1d/Conv2d/Conv3d
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                onnx_name = "/" + name.replace(".", "/") + "/Conv"
                pytorch_to_onnx[name] = onnx_name
            elif isinstance(mod, nn.Linear):
                onnx_name = "/" + name.replace(".", "/") + "/Gemm"
                pytorch_to_onnx[name] = onnx_name
            # Note: MultiheadAttention's internal Linear layers are captured above

        logger.info(f"Name-based mapping generated {len(pytorch_to_onnx)} entries (may be inaccurate)")
        return pytorch_to_onnx, []

    def _save_mappings(self):
        """Save mappings to JSON files."""
        # Filter out None values
        valid_mapping = {k: v for k, v in self.pytorch_to_onnx.items() if v is not None}

        if valid_mapping:
            with open(self.mapping_path, 'w') as f:
                json.dump(valid_mapping, f, indent=2)
            logger.info(f"Saved PyTorch->ONNX mapping to {self.mapping_path} ({len(valid_mapping)} entries)")

        if self.onnx_bitwidths:
            with open(self.bitwidth_path, 'w') as f:
                json.dump(self.onnx_bitwidths, f, indent=2)
            logger.info(f"Saved bitwidth mapping to {self.bitwidth_path} ({len(self.onnx_bitwidths)} entries)")

    def load_from_files(self) -> Tuple[Dict, Dict]:
        """Load mappings from JSON files."""
        if os.path.exists(self.mapping_path):
            try:
                with open(self.mapping_path, 'r') as f:
                    content = f.read().strip()
                    if content:
                        self.pytorch_to_onnx = json.loads(content)
                        logger.info(f"Loaded PyTorch->ONNX mapping: {len(self.pytorch_to_onnx)} entries")
                    else:
                        logger.warning(f"Mapping file is empty: {self.mapping_path}")
                        self.pytorch_to_onnx = {}
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse {self.mapping_path}: {e}")
                self.pytorch_to_onnx = {}

        if os.path.exists(self.bitwidth_path):
            try:
                with open(self.bitwidth_path, 'r') as f:
                    content = f.read().strip()
                    if content:
                        self.onnx_bitwidths = json.loads(content)
                        logger.info(f"Loaded ONNX bitwidths: {len(self.onnx_bitwidths)} entries")
                    else:
                        logger.warning(f"Bitwidth file is empty: {self.bitwidth_path}")
                        self.onnx_bitwidths = {}
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse {self.bitwidth_path}: {e}")
                self.onnx_bitwidths = {}

        return self.pytorch_to_onnx, self.onnx_bitwidths

    def save_to_files(self):
        """Save mappings to JSON files."""
        self._save_mappings()

    def merge_bitwidths_from_file(self):
        """Overlay bitwidths written during quantization (e.g. IO-layer overrides) onto the in-memory map."""
        if not os.path.exists(self.bitwidth_path):
            return
        try:
            with open(self.bitwidth_path, 'r') as f:
                content = f.read().strip()
            if content:
                self.onnx_bitwidths.update(json.loads(content))
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to merge {self.bitwidth_path}: {e}")

    def get_checkpoint_data(self) -> dict:
        """Get mapping data for checkpoint saving."""
        return {
            'onnx_pytorch_mapping': self.pytorch_to_onnx,
            'onnx_bitwidth_mapping': self.onnx_bitwidths
        }

    def load_from_checkpoint(self, ckpt: dict):
        """Load mappings from checkpoint."""
        if 'onnx_pytorch_mapping' in ckpt:
            self.pytorch_to_onnx = ckpt['onnx_pytorch_mapping']
            logger.info(f"Loaded PyTorch->ONNX mapping from checkpoint: {len(self.pytorch_to_onnx)} entries")
        if 'onnx_bitwidth_mapping' in ckpt:
            self.onnx_bitwidths = ckpt['onnx_bitwidth_mapping']
            logger.info(f"Loaded ONNX bitwidths from checkpoint: {len(self.onnx_bitwidths)} entries")

    def has_mappings(self) -> bool:
        """Check if mappings are loaded."""
        return bool(self.pytorch_to_onnx) or bool(self.onnx_bitwidths)


class _QuantizationManager:
    """Internal: Handles quantization operations."""

    def __init__(self, model: nn.Module, config: _ConfigManager, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        self.quantizer = None

    def quantize(self, fine_tuner=None, dryrun: bool = False,
                 model_args: Optional[tuple] = None) -> nn.Module:
        """
        Quantize the model.
        """
        # Infer from model instead of assuming (1, 3, H, W)
        if model_args is None:
            img_size = self.config.get('img_size', 224)
            dummy = _infer_dummy_input(self.model, self.device, img_size)
            model_args = (dummy,)

        if self.quantizer is None:
            config_dict = self.config.to_dict()
            config_dict['model_args'] = model_args

            # Attach to model as temporary attribute for JITGraphGetter
            self.model._neutrino_model_args = model_args

            self.quantizer = ModelQuantize(
                self.model,
                model_args=model_args,
                target_metric=None,
                target_fn=None,
                config=config_dict
            )

        quantized, _ = self.quantizer.quantize_model(fine_tuner, dryrun)
        logger.info("Quantization completed")
        return quantized

    @staticmethod
    def load_checkpoint(path: str, device: torch.device) -> dict:
        """Load checkpoint from file."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return torch.load(path, map_location=device, weights_only=False)

    @staticmethod
    def load_weights(model: nn.Module, ckpt: dict) -> nn.Module:
        """Load weights from checkpoint into model."""
        state_dict = ckpt.get('state_dict', ckpt)

        # Handle DataParallel prefix
        if all(k.startswith('module.') for k in state_dict.keys()):
            state_dict = {k[7:]: v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=True)
        # ``init_state`` is not saved in checkpoints. Quantization normally sets it through the
        # dummy forward after each layer replacement, but if that forward failed (only logged),
        # the first forward after loading would overwrite the trained scales from data.
        # Activation quantizers still at their constructor default (1.0) never ran, so keep them lazy.
        for module in model.modules():
            if isinstance(module, QATQuan_w):
                module.init_state = 1
            elif isinstance(module, (QATQuan_a_sym, QATQuan_a_asym)):
                untouched = module.s.numel() == 1 and float(module.s) == 1.0
                module.init_state = 0 if untouched else 1
        return model


class _ONNXExporter:
    """Internal: Handles ONNX exports."""

    def __init__(self, config: _ConfigManager, mapping: _BitwidthMappingManager, device: torch.device):
        self.config = config
        self.mapping = mapping
        self.device = device
        # Paths of the last export: the final model, and the float and fake-quant graphs it was built
        # from when ``keep_intermediates`` was set.
        self.last_artifacts: Dict[str, str] = {}

    @staticmethod
    def _next_folder(base_dir: str, prefix: str = "experiment") -> str:
        """Create next numbered experiment folder."""
        p = Path(base_dir)
        p.mkdir(parents=True, exist_ok=True)

        existing = []
        for x in p.glob(f"{prefix}_*"):
            if x.is_dir():
                try:
                    num = int(x.name.split('_')[-1])
                    existing.append(num)
                except ValueError:
                    continue

        next_id = max(existing) + 1 if existing else 1
        new_p = p / f"{prefix}_{next_id}"
        new_p.mkdir(exist_ok=False)
        return str(new_p)

    @staticmethod
    def _preprocess(input_path: str, output_path: str):
        """Preprocess ONNX model for quantization."""
        result = subprocess.run([
            "python", "-m", "onnxruntime.quantization.preprocess",
            "--input", input_path,
            "--output", output_path,
            "--skip_symbolic_shape", "True"
        ], check=True, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"ONNX preprocessing failed: {result.stderr}")
            raise RuntimeError("ONNX preprocessing failed")

    def _skip_module_nodes(self) -> List[str]:
        """ONNX nodes of the ``skip_modules``: no QAT scale is taken for them, so the export PTQ-calibrates them."""
        skip_modules = self.config.get('skip_modules', []) or []
        if not skip_modules:
            return []
        if not self.mapping.pytorch_to_onnx:
            self.mapping.load_from_files()
        nodes = []
        for module_name in skip_modules:
            node = self.mapping.pytorch_to_onnx.get(module_name)
            if node is None:
                logger.warning(f"skip_modules: no ONNX node found for module {module_name!r}; "
                               f"its QAT scales are not skipped in the export")
            elif node not in nodes:
                nodes.append(node)
        return nodes

    def _get_layer_map_path(self, out_dir: str) -> Optional[str]:
        """Get or create layer map file for export."""
        # If we have bitwidths in memory, write them to a temp file
        if self.mapping.onnx_bitwidths:
            temp_path = os.path.join(out_dir, 'layer_bitwidths.json')
            os.makedirs(out_dir, exist_ok=True)
            with open(temp_path, 'w') as f:
                json.dump(self.mapping.onnx_bitwidths, f, indent=2)
            logger.info(f"Created layer map at {temp_path} with {len(self.mapping.onnx_bitwidths)} entries")
            return temp_path

        # Otherwise use the configured path
        if os.path.exists(self.mapping.bitwidth_path):
            return self.mapping.bitwidth_path

        logger.warning("No bitwidth mapping available for export")
        return None

    def _get_calibration_export_kwargs(self) -> dict:
        """
        Collect the calibration/quantization export options from config
        and package them as kwargs ready to forward to
        ``export_quantized_onnx``.
        """
        return {
            'op_types_to_quantize': self.config.get('op_types_to_quantize', None),
            'calibrate_method': self.config.get('calibrate_method', 'MinMax'),
            'calib_moving_average': bool(self.config.get('calib_moving_average', False)),
            'calib_moving_average_constant': self.config.get('calib_moving_average_constant', 0.01),
            'smooth_quant': bool(self.config.get('smooth_quant', False)),
            'smooth_quant_alpha': self.config.get('smooth_quant_alpha', 0.5),
            'smooth_quant_folding': bool(self.config.get('smooth_quant_folding', True)),
            'reduce_range': bool(self.config.get('reduce_range', False)),
            'fakequant_calibration': bool(self.config.get('fakequant_calibration', False)),
        }

    def export_ptq(self, model: nn.Module, onnx_paths: Optional[List[str]],
                   out_dir: str, layer_map: Optional[str] = None,
                   output_path: Optional[str] = None,
                   keep_intermediates: bool = False) -> str:
        """
        Export model using Post-Training Quantization.

        Args:
            output_path: Optional explicit path (directory + filename) for the
                final static PTQ ONNX model. When given, the static model is
                written exactly there instead of
                ``experiment_{x}/model_ptq_{w}W_{a}A.onnx``, and the dynamic
                variant (if any) is written next to it with a ``dynamic_``
                prefix. Intermediate ONNX files still use the experiment
                folder and are cleaned up afterwards.
            keep_intermediates: Keep the float graph the quantizer used. Its path
                is stored in ``last_artifacts['fp32']``.

        Returns:
            Path to the exported static PTQ ONNX model.
        """
        self.last_artifacts = {}
        self.config.validate_keys([
            "export_img_size", "w_quant_bits", "a_quant_bits", "per_channel",
            "calib_path", "data_source", "ActivationSymmetric", "WeightSymmetric"
        ])

        # Validate calibration path
        calib_path = self.config['calib_path']
        if not os.path.exists(calib_path):
            raise FileNotFoundError(f"Calibration path not found: {calib_path}")

        out_dir = self._next_folder(out_dir)
        img_size = int(self.config['export_img_size'])
        device = next(model.parameters(), torch.empty(0, device=self.device)).device
        dummy = _infer_dummy_input(model, device, img_size)

        # Get layer map
        if layer_map is None:
            layer_map = self._get_layer_map_path(out_dir)

        # Handle ONNX paths
        if onnx_paths and len(onnx_paths) >= 2:
            manual_path = onnx_paths[0]
            dynamic_path = onnx_paths[1]
        else:
            manual_path = os.path.join(out_dir, "model_manual.onnx")
            dynamic_path = os.path.join(out_dir, "dynamic_model_manual.onnx")

            logger.info("Exporting PyTorch model to ONNX...")
            model.eval()

            export_with_validation(
                model=model,
                dummy_input=dummy,
                export_path=manual_path,
                export_mode=ExportMode.MANUAL_EXPORT,
                device=device,
                validate=False,
            )

            if not os.path.exists(manual_path):
                raise FileNotFoundError(f"Failed to create: {manual_path}")

            if not os.path.exists(dynamic_path):
                logger.warning("Dynamic model not created, skipping dynamic PTQ")
                dynamic_path = None

        w_bits = int(self.config['w_quant_bits'])
        a_bits = int(self.config['a_quant_bits'])

        nodes_to_exclude = list(self.config.get('nodes_to_exclude', []))

        # Calibration / quantization export options (CalibrationMethod,
        # SmoothQuant, op_types_to_quantize, reduce_range, ...)
        calib_export_kwargs = self._get_calibration_export_kwargs()

        # Export static PTQ
        # Honor a user-provided output path/name so downstream (model zoo)
        # integration doesn't depend on the internal
        # experiment_{x}/model_ptq_{w}W_{a}A.onnx layout.
        if output_path:
            ptq_static_path = os.path.abspath(output_path)
            parent_dir = os.path.dirname(ptq_static_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
        else:
            ptq_static_path = os.path.join(out_dir, f"model_ptq_{w_bits}W_{a_bits}A.onnx")

        logger.info("Running PTQ export (static)...")
        static_info = export_quantized_onnx(
            manual_path,
            model_with_qdq=None,
            output_path=ptq_static_path,
            w_quant_bits=w_bits,
            a_quant_bits=a_bits,
            img_size=img_size,
            calib_dataset_path=self.config['calib_path'],
            per_channel=bool(self.config['per_channel']),
            data_source=self.config['data_source'],
            activation_symmetric=bool(self.config['ActivationSymmetric']),
            weight_symmetric=bool(self.config['WeightSymmetric']),
            layer_map_path=layer_map,
            nodes_to_exclude=nodes_to_exclude,
            **calib_export_kwargs
        )

        # Export dynamic PTQ if available
        if dynamic_path and os.path.exists(dynamic_path):
            if output_path:
                # Place the dynamic model alongside the user-provided static
                # path, prefixed so the two don't collide.
                ptq_dynamic_path = os.path.join(
                    os.path.dirname(ptq_static_path),
                    f"dynamic_{os.path.basename(ptq_static_path)}"
                )
            else:
                ptq_dynamic_path = os.path.join(out_dir, f"dynamic_model_ptq_{w_bits}W_{a_bits}A.onnx")
            logger.info("Running PTQ export (dynamic)...")
            export_quantized_onnx(
                dynamic_path,
                model_with_qdq=None,
                output_path=ptq_dynamic_path,
                w_quant_bits=w_bits,
                a_quant_bits=a_bits,
                img_size=img_size,
                calib_dataset_path=self.config['calib_path'],
                per_channel=bool(self.config['per_channel']),
                data_source=self.config['data_source'],
                activation_symmetric=bool(self.config['ActivationSymmetric']),
                weight_symmetric=bool(self.config['WeightSymmetric']),
                layer_map_path=layer_map,
                nodes_to_exclude=nodes_to_exclude,
                **calib_export_kwargs
            )

        logger.info(f"PTQ export completed: {ptq_static_path}")

        # Cleanup intermediate files (only if we created them)
        if not onnx_paths:
            to_remove = [dynamic_path] if keep_intermediates else [manual_path, dynamic_path]
            for f in to_remove:
                if f and os.path.exists(f):
                    os.remove(f)

        self.last_artifacts = {'final': ptq_static_path}
        if keep_intermediates:
            self.last_artifacts['fp32'] = (static_info or {}).get('float_model') or manual_path
        return ptq_static_path

    @staticmethod
    def _compare_qmn_activations(static_act: Optional[dict], dynamic_act: Optional[dict]) -> List[dict]:
        """
        Compare the QMN activation scales of the static and dynamic exports.

        Both are calibrated separately on the same data, so their scales should be identical. Only
        tensor names present in both graphs are compared (the dynamic graph has extra shape
        computations with their own auto-generated names). Differences are warned, not raised.
        """
        static_tensors = (static_act or {}).get('tensors', {})
        dynamic_tensors = (dynamic_act or {}).get('tensors', {})
        mismatches = []
        for name in sorted(set(static_tensors) & set(dynamic_tensors)):
            if static_tensors[name]['scale'] != dynamic_tensors[name]['scale']:
                mismatches.append({'tensor': name, 'static_scale': static_tensors[name]['scale'],
                                   'dynamic_scale': dynamic_tensors[name]['scale']})
        if mismatches:
            logger.warning(f"QMN: {len(mismatches)} activation scale(s) differ between the static and dynamic "
                           f"ONNX exports, e.g. '{mismatches[0]['tensor']}' "
                           f"({mismatches[0]['static_scale']} vs {mismatches[0]['dynamic_scale']})")
        return mismatches

    def export_qat(self, model: nn.Module, onnx_paths: Optional[List[str]],
                   out_dir: str, layer_map: Optional[str] = None,
                   mean: Optional[List[float]] = None, std: Optional[List[float]] = None,
                   output_path: Optional[str] = None,
                   qmn_records: Optional[List[dict]] = None,
                   keep_intermediates: bool = False) -> str:
        """
        Export QAT model to ONNX.

        Args:
            output_path: Optional explicit path (directory + filename) for the
                final static QDQ ONNX model. When given, the static model is
                written exactly there instead of
                ``experiment_{x}/model_qat_{w}W_{a}A.onnx``, and the dynamic
                variant (if any) is written next to it with a ``dynamic_``
                prefix. Intermediate ONNX files still use the experiment
                folder and are cleaned up afterwards.
            qmn_records: PyTorch QMN rounding records from ``apply_qmn``; when given, a
                ``<static model name>_qmn_report.json`` is written next to the static model.
            keep_intermediates: Keep the float graph the quantizer used and the fake-quant
                graph the learned scales were read from. Their paths are stored in
                ``last_artifacts['fp32']`` and ``last_artifacts['fakequant']``.

        Returns:
            Path to the exported static QDQ ONNX model.
        """
        self.last_artifacts = {}
        if self.config.get('reduce_range', False):
            logger.warning("reduce_range is true but should be false for QAT export; "
                           "it is only meant to be configurable for PTQ export")

        out_dir = self._next_folder(out_dir)
        img_size = int(self.config['export_img_size'])
        device = next(model.parameters(), torch.empty(0, device=self.device)).device
        dummy = _infer_dummy_input(model, device, img_size)

        # Get layer map
        if layer_map is None:
            layer_map = self._get_layer_map_path(out_dir)

        model.eval()

        # Handle ONNX paths
        if onnx_paths and len(onnx_paths) >= 2:
            manual_path = onnx_paths[0]
            dynamic_path = onnx_paths[1]
        else:
            manual_path = os.path.join(out_dir, 'model_manual.onnx')
            dynamic_path = os.path.join(out_dir, 'dynamic_model_manual.onnx')

            logger.info("Exporting manual ONNX model...")
            export_with_validation(
                model=model,
                dummy_input=dummy,
                export_path=manual_path,
                export_mode=ExportMode.MANUAL_EXPORT,
                device=device,
                opset_version=self.config.get('opset_version', 17),
                validate=False,
            )

            if not os.path.exists(manual_path):
                raise FileNotFoundError(f"Failed to create: {manual_path}")

        # Export fake-quantized ONNX
        fake_path = os.path.join(out_dir, 'model_fakequant.onnx')
        logger.info("Exporting fake-quantized ONNX model...")
        export_with_validation(
            model=model,
            dummy_input=dummy,
            export_path=fake_path,
            export_mode=ExportMode.FAKE_QUANT_EXPORT,
            device=device,
            validate=False,
        )

        if not os.path.exists(fake_path):
            raise FileNotFoundError(f"Fake-quant ONNX export failed: {fake_path}")

        # Preprocess ONNX models
        proc_manual = os.path.join(out_dir, 'proc_manual.onnx')
        proc_dynamic = os.path.join(out_dir, 'proc_dynamic.onnx')
        proc_fake = os.path.join(out_dir, 'proc_fake.onnx')

        logger.info("Preprocessing ONNX models...")
        self._preprocess(manual_path, proc_manual)

        if os.path.exists(dynamic_path):
            self._preprocess(dynamic_path, proc_dynamic)

        self._preprocess(fake_path, proc_fake)

        # Final export
        w_bits = int(self.config['w_quant_bits'])
        a_bits = int(self.config['a_quant_bits'])

        nodes_to_exclude = list(self.config.get('nodes_to_exclude', []))
        skip_module_nodes = self._skip_module_nodes()
        # Unrolled RNN cells are exported as element-wise ops whose learned scales are matched by name.
        unrolled_rnn_scopes = [name for name, module in model.named_modules()
                               if isinstance(module, QuantizedRNN) and getattr(module, 'unroll', False)]

        # Calibration / quantization export options (CalibrationMethod,
        # SmoothQuant, op_types_to_quantize, reduce_range, ...)
        calib_export_kwargs = self._get_calibration_export_kwargs()

        # Honor a user-provided output path/name for the static QDQ model so
        # downstream (model zoo) integration doesn't depend on the internal
        # experiment_{x}/model_qat_{w}W_{a}A.onnx layout.
        if output_path:
            final_static = os.path.abspath(output_path)
            parent_dir = os.path.dirname(final_static)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
        else:
            final_static = os.path.join(out_dir, f'model_qat_{w_bits}W_{a_bits}A.onnx')
        logger.info("Exporting final QAT model (static)...")

        static_info = export_quantized_onnx(
            proc_manual,
            model_with_qdq=proc_fake,
            output_path=final_static,
            w_quant_bits=w_bits,
            a_quant_bits=a_bits,
            img_size=img_size,
            calib_dataset_path=self.config['calib_path'],
            per_channel=bool(self.config['per_channel']),
            data_source=self.config['data_source'],
            activation_symmetric=bool(self.config['ActivationSymmetric']),
            weight_symmetric=bool(self.config['WeightSymmetric']),
            mean=mean,
            std=std,
            layer_map_path=layer_map,
            nodes_to_exclude=nodes_to_exclude,
            skip_override_nodes=skip_module_nodes,
            activation_scopes=unrolled_rnn_scopes,
            quantization_type=self.config.get('quantization_type'),
            **calib_export_kwargs
        )

        # Dynamic version
        dynamic_info = None
        if os.path.exists(proc_dynamic):
            if output_path:
                # Place the dynamic model alongside the user-provided static
                # path, prefixed so the two don't collide.
                final_dynamic = os.path.join(
                    os.path.dirname(final_static),
                    f'dynamic_{os.path.basename(final_static)}'
                )
            else:
                final_dynamic = os.path.join(out_dir, f'dynamic_model_qat_{w_bits}W_{a_bits}A.onnx')
            logger.info("Exporting final QAT model (dynamic)...")
            dynamic_info = export_quantized_onnx(
                proc_dynamic,
                model_with_qdq=proc_fake,
                output_path=final_dynamic,
                w_quant_bits=w_bits,
                a_quant_bits=a_bits,
                img_size=img_size,
                calib_dataset_path=self.config['calib_path'],
                per_channel=bool(self.config['per_channel']),
                data_source=self.config['data_source'],
                activation_symmetric=bool(self.config['ActivationSymmetric']),
                weight_symmetric=bool(self.config['WeightSymmetric']),
                mean=mean,
                std=std,
                layer_map_path=layer_map,
                nodes_to_exclude=nodes_to_exclude,
                skip_override_nodes=skip_module_nodes,
                activation_scopes=unrolled_rnn_scopes,
                quantization_type=self.config.get('quantization_type'),
                **calib_export_kwargs
            )

        logger.info(f"QAT export completed: {final_static}")

        if qmn_records is not None:
            report_path = f"{os.path.splitext(final_static)[0]}_qmn_report.json"
            report = {
                'pytorch_weights': [r for r in qmn_records if r.get('kind', 'weight') == 'weight'],
                'pytorch_activations': [r for r in qmn_records if r.get('kind') == 'activation'],
                'onnx_static': (static_info or {}).get('qmn_tensors', {}),
            }
            static_act = (static_info or {}).get('qmn_activations')
            if static_act is not None:
                report['onnx_static_activations'] = static_act
            if dynamic_info is not None:
                report['onnx_dynamic'] = dynamic_info.get('qmn_tensors', {})
                dynamic_act = dynamic_info.get('qmn_activations')
                if dynamic_act is not None:
                    report['onnx_dynamic_activations'] = dynamic_act
                    report['static_dynamic_mismatches'] = self._compare_qmn_activations(static_act, dynamic_act)
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=_json_default)
            logger.info(f"QMN report written to {report_path}")

        self.last_artifacts = {'final': final_static}
        if keep_intermediates:
            self.last_artifacts['fp32'] = (static_info or {}).get('float_model') or proc_manual
            self.last_artifacts['fakequant'] = proc_fake

        # Cleanup intermediate files. Only delete the manual/dynamic ONNX we
        # created ourselves — never user-supplied input graphs (onnx_paths).
        intermediates = [proc_dynamic, fake_path]
        if not keep_intermediates:
            intermediates.extend([proc_manual, proc_fake])
        if not onnx_paths:
            intermediates.append(dynamic_path)
            if not keep_intermediates:
                intermediates.append(manual_path)
        for f in intermediates:
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass

        return final_static


class ModelAdapter(nn.Module):
    """
    Model adapter for quantization and ONNX export.

    This class provides a unified interface for:
    - Quantizing PyTorch models (QAT)
    - Exporting to ONNX format
    - Managing bitwidth mappings

    Example:
        >>> model = resnet18(pretrained=True)
        >>> adapter = ModelAdapter(model, config_dict='qat.yaml')
        >>> quantized_model = adapter.quantize()
        >>> adapter.export(out_dir='exports/')

    Calibration / quantization export options (all optional, forwarded to
    ``export_quantized_onnx`` at PTQ/QAT export time; set via
    ``config_dict``/``**overrides`` or ``update_config``):
        - op_types_to_quantize: Optional explicit list of op types to
          quantize. Defaults to auto-detection from the graph.
        - calibrate_method: "MinMax" (default), "Entropy", "Percentile",
          or "Distribution".
        - calib_moving_average / calib_moving_average_constant: enable and
          configure moving-average min/max calibration (MinMax method only).
        - smooth_quant / smooth_quant_alpha / smooth_quant_folding: enable
          and configure SmoothQuant activation/weight migration.
        - reduce_range: quantize weights to 7 bits instead of 8, useful for
          some non-VNNI x86 targets.
        - fakequant_calibration: forward the fake-quant calibration flag to
          ``export_quantized_onnx``. Relevant to the QAT export path, where a
          fake-quant graph is available; defaults to False.
    """

    def __init__(self, model: nn.Module, config_dict: Optional[Any] = None, **overrides):
        """
        Initialize ModelAdapter.

        Args:
            model: PyTorch model to quantize
            config_dict: Configuration dict or path to YAML/JSON config file
            **overrides: Additional config overrides
        """
        super().__init__()
        self.model = model

        # Determine device
        try:
            self.device = next(model.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")

        # Initialize internal managers
        self._config = _ConfigManager(config_dict, **overrides)
        ModelQuantize.validate_layer_quant_config(
            model,
            self._config.get('layer_quant_config', {}),
            self._config.get('method', ModelQuantize.default_quant_config['method']),
        )
        ModelQuantize.validate_qmn_compatibility(
            self._config.to_dict(), self._config.get('layer_quant_config', {})
        )
        self._mapping = _BitwidthMappingManager(self._config)
        self._quantizer = _QuantizationManager(model, self._config, self.device)
        self._exporter = _ONNXExporter(self._config, self._mapping, self.device)

        logger.debug(f"ModelAdapter initialized for {model.__class__.__name__} on {self.device}")

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Forward pass with optional normalization."""
        if "mean" in self._config and "std" in self._config:
            mean = torch.tensor(self._config['mean'], device=x.device, dtype=x.dtype)
            std = torch.tensor(self._config['std'], device=x.device, dtype=x.dtype)
            mean = mean.view(1, -1, 1, 1)
            std = std.view(1, -1, 1, 1)
            x = (x - mean) / std
        return self.model(x, *args, **kwargs)

    _LAYER_CONFIG_KEYS = ('wbits', 'abits', 'weight_polarity', 'weight_channel_quant',
                          'act_polarity', 'act_symmetric', 'quantization_type')

    def generate_config(self, path: Optional[str] = 'qat.yaml') -> dict:
        """
        Build the current config with every quantizable layer listed under
        ``layer_quant_config`` and write it to ``path`` (skipped if ``path`` is None).

        Each layer gets ``wbits``, ``abits``, ``weight_polarity``, ``weight_channel_quant``
        (False = per-tensor, True = per-channel), ``act_polarity`` and ``act_symmetric``
        and ``quantization_type`` (plus ``rnn_unroll`` for LSTM/GRU/RNN layers),
        inherited from the global config. Quantization types default to ``scale_offset``;
        Weights and activations accept ``qmn`` or ``scale_offset``.
        ``quantization_type.qmn_rounding`` defaults to ``mse`` and may be overridden
        per layer together with the other quantization type settings.
        ``share_activation_scales`` and ``qmn_aware_training`` default to False.
        Existing per-layer overrides are preserved.
        Every listed layer is quantized, even if ``pattern`` would exclude it; remove an
        entry or add it to ``skip_modules`` to leave that layer unquantized.
        """
        cfg = self._config.to_dict()
        cfg['quantization_type'] = ModelQuantize.validate_quantization_type(cfg['quantization_type'])
        ModelQuantize.validate_layer_quant_config(
            self.model, cfg.get('layer_quant_config'), cfg.get('method', 'qat')
        )
        cfg.setdefault('skip_modules', [])
        cfg.setdefault('nodes_to_exclude', [])
        for key in ('input_layer_wbits', 'input_layer_abits',
                'output_layer_wbits', 'output_layer_abits'):
            cfg.setdefault(key, None)
        cfg.setdefault('share_activation_scales', False)
        cfg.setdefault('qmn_aware_training', False)
        defaults = {k: cfg.get(k, ModelQuantize.default_quant_config[k]) for k in self._LAYER_CONFIG_KEYS}
        rnn_defaults = {'rnn_unroll': cfg.get('rnn_unroll', ModelQuantize.default_quant_config['rnn_unroll'])}
        existing = cfg.get('layer_quant_config') or {}
        mha_internal = _build_mha_internal_paths(self.model)

        cfg['layer_quant_config'] = {
            name: {**defaults,
                   **(rnn_defaults if isinstance(mod, (nn.LSTM, nn.GRU, nn.RNN)) else {}),
                   **existing.get(name, {}),
                   'quantization_type': ModelQuantize.validate_quantization_type(
                       existing.get(name, {}).get('quantization_type', {}),
                       defaults=cfg['quantization_type'],
                       context=f"layer_quant_config.{name}.quantization_type",
                   )}
            for name, mod in self.model.named_modules()
            if name and name not in mha_internal and isinstance(mod, ModelQuantize.quantizable_types)
        }

        if path:
            sections = [
                (
                    '# Layer getter config: which layers are quantized.',
                    [
                        '# pattern: "|"-separated keywords (substring match, not a regex), e.g. conv|linear|output.',
                        '#   conv: regular (non-grouped) convs; these are always selected, even without the keyword.',
                        '#   groups: also grouped/depthwise convs. linear or fc: Linear layers.',
                        '#   rnn, lstm or gru: recurrent layers. attention, transformer or mha: MultiheadAttention.',
                        '#   input: keep the first selected layer when it is a conv. Without it only a first conv',
                        '#     is dropped; a first RNN, Linear or attention layer is always kept.',
                        '#   output: keep the last layer when it is a Linear (dropped otherwise).',
                        '# Layers listed in layer_quant_config are quantized even if pattern does not select them.',
                        '# bn_fuse: true or false; fold each BatchNorm into the conv before it during QAT.',
                        '# skip_modules: PyTorch module paths never quantized; wins over pattern and layer_quant_config.',
                        '# include_rnn, include_attention: optional true or false; override whether pattern selects',
                        '#   LSTM/GRU/RNN or MultiheadAttention layers.',
                    ],
                    ('pattern', 'bn_fuse', 'skip_modules', 'include_rnn', 'include_attention'),
                ),
                (
                    '# Quantization config. Global values apply to quantized layers not listed in layer_quant_config',
                    [
                        '# and to keys a listed layer leaves out (input/output layers: see input_layer_* below).',
                        '# img_size: positive integer used during quantization; image side length, or for time-series',
                        '#   models the dataset sequence length (seq_len), which it must equal.',
                        '# method: quantization method; only qat is supported.',
                        '# qat_checkpoint: null or path to a QAT checkpoint (.pth); quantize() reloads its weights,',
                        '#   config and ONNX mappings.',
                        '# wbits, abits: positive integer weight/activation bit widths.',
                        '# weight_polarity, act_polarity: bipolar (signed) or unipolar (unsigned).',
                        '# weight_channel_quant: true = per-channel, false = per-tensor weight scales.',
                        '# act_symmetric: true or false (false = asymmetric activation quantizer).',
                        '# quantization_type: weights and activations = scale_offset or qmn.',
                        '#   Both default to scale_offset. qmn_rounding = mse, nearest, ceil, or floor',
                        '#   (default mse). Per-layer quantization_type values override global values;',
                        '#   omitted local fields inherit the corresponding global value.',
                        '#   weights = qmn: power-of-two weight scales (zero point 0), rounded after QAT.',
                        '#   activations = qmn: power-of-two activation scales (zero point 0); needs',
                        '#   act_symmetric = true and calibration data (calib_path). A layer owns its',
                        '#   input and output; other tensors follow the global value; QMN wins.',
                        '# share_activation_scales: true or false (default false). true ties the input quantizers',
                        '#   of layers that read the very same tensor (same bit width, sign and activations',
                        '#   quantization type) into one learned scale, so the export sees one scale per tensor.',
                        '#   Set it for training and for export.',
                        '# qmn_aware_training: true or false (default false). true makes QAT use each QMN',
                        '#   quantizer\'s learned scale rounded to the nearest power of two in the forward pass;',
                        '#   apply_qmn() then rounds those quantizers with nearest. Only affects layers whose',
                        '#   quantization_type weights/activations is qmn. Set it for training and for export.',
                        '# rnn_unroll: true or false (LSTM/GRU/RNN layers only); true unrolls cell by cell.',
                        '# layer_quant_config: per-layer settings keyed by PyTorch module path. For each key:',
                        '#   1. the value in the layer entry wins;',
                        '#   2. else, for wbits/abits of an input/output layer, input_layer_*/output_layer_*;',
                        '#   3. else the global value above.',
                        '# Every listed layer is quantized, even if pattern would exclude it; remove an entry',
                        '# or add it to skip_modules to leave that layer unquantized.',
                        '# Per-layer keys: wbits/abits (positive integers), weight_polarity/act_polarity',
                        '# (bipolar or unipolar), weight_channel_quant/act_symmetric (true or false),',
                        '# rnn_unroll (true or false; LSTM/GRU/RNN entries only), quantization_type',
                        '# (including its qmn_rounding field).',
                    ],
                    ('img_size', 'method', 'qat_checkpoint', 'wbits', 'weight_polarity',
                     'weight_channel_quant', 'abits', 'act_polarity', 'act_symmetric',
                     'rnn_unroll', 'quantization_type', 'share_activation_scales',
                     'qmn_aware_training', 'layer_quant_config'),
                ),
                (
                    '# Optional input/output layer bitwidths: null or a positive integer.',
                    [
                        '# Input layers start the model graph; output layers produce the model outputs',
                        '# (e.g. every final conv of a YOLO Detect head), detected with the model in train mode.',
                        "# They fill only the wbits/abits missing from that layer's layer_quant_config entry;",
                        '# null falls back to the global wbits/abits. Generated entries include wbits/abits,',
                        '# so remove them from an input/output layer entry to use these values.',
                    ],
                    ('input_layer_wbits', 'input_layer_abits',
                     'output_layer_wbits', 'output_layer_abits'),
                ),
                (
                    '# ONNX mapping files connect PyTorch modules to exported ONNX nodes.',
                    [
                        '# onnx_mapping_dir: directory holding both files; mapping_json_path and',
                        '# bitwidth_json_path override it when both are set. Values: filesystem paths.',
                    ],
                    ('onnx_mapping_dir', 'mapping_json_path', 'bitwidth_json_path'),
                ),
                (
                    '# Export config.',
                    [
                        '# export_img_size: positive integer used for export; image side length (expected to be',
                        '#   <= img_size, a warning is logged otherwise), or for time-series models the dataset',
                        '#   sequence length (seq_len), which it must equal.',
                        '# w_quant_bits, a_quant_bits: 2, 4, 8 or 16; per-layer export overrides take precedence.',
                        '# calib_path: calibration-data directory path (required for export). Holds images, or for',
                        '#   time-series models .npy files: one calib_data.npy of shape (N, c_in, seq_len), or one',
                        '#   .npy file per sample.',
                        '# per_channel, ActivationSymmetric, WeightSymmetric: true or false.',
                        '# data_source: coco or imagenet selects image preprocessing; ignored for .npy calibration,',
                        '#   so a dataset name (e.g. ECG5000) is fine there.',
                        '# opset_version: positive integer ONNX opset for QAT export (default 17).',
                        '# nodes_to_exclude: list of ONNX node names to leave unquantized.',
                        '# op_types_to_quantize: null for automatic detection or a list of ONNX op types.',
                    ],
                    ('export_img_size', 'w_quant_bits', 'a_quant_bits', 'calib_path',
                     'per_channel', 'ActivationSymmetric', 'WeightSymmetric', 'data_source',
                     'opset_version', 'nodes_to_exclude', 'op_types_to_quantize'),
                ),
                (
                    '# Optional calibration and quantization tuning.',
                    [
                        '# calibrate_method: MinMax, Entropy, Percentile, or Distribution (experimental).',
                        '# calib_moving_average, smooth_quant, smooth_quant_folding,',
                        '# fakequant_calibration: true or false.',
                        '# reduce_range: true or false; for PTQ export only, keep false for QAT (warning otherwise).',
                        '# calib_moving_average_constant, smooth_quant_alpha: numeric values from 0 to 1.',
                    ],
                    ('calibrate_method', 'calib_moving_average',
                     'calib_moving_average_constant', 'smooth_quant', 'smooth_quant_alpha',
                     'smooth_quant_folding', 'reduce_range', 'fakequant_calibration'),
                ),
                (
                    '# Keys not read by Neutrino, kept for scripts that load this file.',
                    [
                        '# default_bits: read only by example scripts (default bits for ONNX mapping generation).',
                        '# act_channel_quant: ignored; activation quantization is always per-tensor.',
                    ],
                    ('default_bits', 'act_channel_quant'),
                ),
            ]
            lines = ['# Neutrino configuration generated by ModelAdapter.', '']
            written_keys = set()
            for comment, option_comments, keys in sections:
                section = {key: cfg[key] for key in keys if key in cfg}
                if section:
                    lines.extend((comment, *option_comments,
                                  yaml.safe_dump(section, sort_keys=False).rstrip(), ''))
                    written_keys.update(section)

            additional = {key: value for key, value in cfg.items() if key not in written_keys}
            if additional:
                lines.extend((
                    '# Additional configuration options.',
                    yaml.safe_dump(additional, sort_keys=False).rstrip(),
                    '',
                ))

            with open(path, 'w') as f:
                f.write('\n'.join(lines))
            logger.info(f"Wrote config with {len(cfg['layer_quant_config'])} layers to {path}")
        return cfg

    def update_config(self, **kwargs):
        """Update configuration parameters."""
        if 'quantization_type' in kwargs:
            kwargs['quantization_type'] = ModelQuantize.validate_quantization_type(kwargs['quantization_type'])
        if 'layer_quant_config' in kwargs:
            ModelQuantize.validate_layer_quant_config(
                self.model,
                kwargs['layer_quant_config'],
                kwargs.get('method', self._config.get('method', 'qat')),
            )
        merged = {**self._config.to_dict(), **kwargs}
        ModelQuantize.validate_qmn_compatibility(merged, merged.get('layer_quant_config', {}))
        self._config.update(**kwargs)
        # Re-setup paths if relevant keys changed
        if any(k in kwargs for k in ['onnx_mapping_dir', 'mapping_json_path', 'bitwidth_json_path']):
            self._mapping._setup_paths()

    # Keys that belong to ONNX export config and should not be saved in
    # QAT checkpoints.  They are only relevant at export time.
    _EXPORT_KEYS = frozenset({
        'export_img_size', 'w_quant_bits', 'a_quant_bits', 'calib_path',
        'per_channel', 'ActivationSymmetric', 'WeightSymmetric',
        'data_source', 'opset_version', 'nodes_to_exclude',
        'op_types_to_quantize', 'calibrate_method', 'calib_moving_average',
        'calib_moving_average_constant', 'smooth_quant', 'smooth_quant_alpha',
        'smooth_quant_folding', 'reduce_range', 'fakequant_calibration',
    })

    def pass_config(self) -> dict:
        """Get a copy of the configuration dictionary, excluding export-only keys."""
        return {k: v for k, v in self._config.to_dict().items()
                if k not in self._EXPORT_KEYS}


    def generate_onnx_bitwidth_mapping(
        self,
        model: Optional[nn.Module] = None,
        dummy_input: Optional[torch.Tensor] = None,
        default_bits: int = 8,
        force_regenerate: bool = False,
        save_to_files: bool = True,
        **kwargs
    ) -> Tuple[dict, list]:
        """
        Generate ONNX bitwidth mapping.

        This method exports the model to ONNX and extracts actual node names,
        then matches them to PyTorch modules by execution order.
        """
        if model is None:
            model = deepcopy(self.model)
        # Infer from model instead of assuming (1, 3, H, W)
        if dummy_input is None:
            img_size = self._config.get('export_img_size', self._config.get('img_size', 224))
            dummy_input = _infer_dummy_input(model, self.device, int(img_size))

        return self._mapping.generate(model, dummy_input, default_bits, force_regenerate, save_to_files)

    def get_bitwidth_mapping_paths(self) -> dict:
        """Get paths to bitwidth mapping files."""
        return {
            'mapping_json_path': self._mapping.mapping_path,
            'bitwidth_json_path': self._mapping.bitwidth_path
        }

    def set_bitwidth_mapping_paths(
        self,
        mapping_json_path: Optional[str] = None,
        bitwidth_json_path: Optional[str] = None
    ):
        """Set custom paths for bitwidth mapping files."""
        if mapping_json_path:
            self._mapping.mapping_path = mapping_json_path
            self._config.update(mapping_json_path=mapping_json_path)
        if bitwidth_json_path:
            self._mapping.bitwidth_path = bitwidth_json_path
            self._config.update(bitwidth_json_path=bitwidth_json_path)

    def load_mappings_from_files(self) -> Tuple[Dict, Dict]:
        """Load mappings from JSON files."""
        return self._mapping.load_from_files()

    def save_mappings_to_files(self):
        """Save current mappings to JSON files."""
        self._mapping.save_to_files()

    def get_mappings_for_checkpoint(self) -> dict:
        """Get mapping data for including in checkpoints."""
        return self._mapping.get_checkpoint_data()

    def load_mappings_from_checkpoint(self, ckpt: dict):
        """Load mappings from a checkpoint dict."""
        self._mapping.load_from_checkpoint(ckpt)

    def has_mappings(self) -> bool:
        """Check if mappings are loaded."""
        return self._mapping.has_mappings()

    # Property access for backward compatibility
    @property
    def onnx_pytorch_mapping(self) -> dict:
        return self._mapping.pytorch_to_onnx

    @onnx_pytorch_mapping.setter
    def onnx_pytorch_mapping(self, value: dict):
        self._mapping.pytorch_to_onnx = value

    @property
    def onnx_bitwidth_mapping(self) -> dict:
        return self._mapping.onnx_bitwidths

    @onnx_bitwidth_mapping.setter
    def onnx_bitwidth_mapping(self, value: dict):
        self._mapping.onnx_bitwidths = value

    def quantize(
        self,
        fine_tuner=None,
        dryrun: bool = False,
        model_args: Optional[tuple] = None,
        generate_bitwidth_mapping: bool = True
    ) -> nn.Module:
        """
        Quantize the model.
        """
        # Handle checkpoint loading
        if self._config.get('qat_checkpoint'):
            ckpt_path = self._config['qat_checkpoint']
            logger.info(f"Loading checkpoint: {ckpt_path}")

            ckpt = self._quantizer.load_checkpoint(ckpt_path, self.device)

            if 'qat_config' in ckpt:
                self._config.update(**ckpt['qat_config'])
                self._config.update(qat_checkpoint=ckpt_path)

            if 'onnx_pytorch_mapping' in ckpt or 'onnx_bitwidth_mapping' in ckpt:
                self._mapping.load_from_checkpoint(ckpt)
                generate_bitwidth_mapping = False

        # Infer from model instead of assuming (1, 3, H, W)
        if model_args is None:
            img_size = self._config.get('img_size', 224)
            dummy = _infer_dummy_input(self.model, self.device, int(img_size))
            model_args = (dummy,)

        # Generate bitwidth mapping if needed
        if generate_bitwidth_mapping:
            self.generate_onnx_bitwidth_mapping(
                dummy_input=model_args[0],
                default_bits=self._config.get('wbits', 8),
                force_regenerate=False
            )

        # Quantize
        self.model = self._quantizer.quantize(fine_tuner, dryrun, model_args)
        self._mapping.merge_bitwidths_from_file()

        # Load weights from checkpoint if available
        if self._config.get('qat_checkpoint'):
            self.model = self._quantizer.load_weights(self.model, ckpt)

        try:
            init_eval_only_quantizers(self.model, model_args)
        except Exception as e:  # pylint: disable=broad-except
            logger.warning(f"Could not initialize eval-only quantizers: {e}")

        if self._config.get('share_activation_scales'):
            self._share_activation_scales(self.model, model_args)

        if self._config.get('qmn_aware_training'):
            self._enable_qmn_aware_training(self.model)

        return self.model

    def _share_activation_scales(self, model: nn.Module, model_args: tuple) -> list:
        """Layers that read the same tensor share one input quantizer (``share_activation_scales``)."""
        qtype = ModelQuantize.validate_quantization_type(self._config.get('quantization_type', {}))
        layer_cfg = self._config.get('layer_quant_config', {})
        return share_activation_scales(model, model_args, qtype, layer_cfg)

    def _enable_qmn_aware_training(self, model: nn.Module) -> int:
        """Train the QMN quantizers of ``model`` with power-of-two scales (``qmn_aware_training``)."""
        qtype = ModelQuantize.validate_quantization_type(self._config.get('quantization_type', {}))
        layer_cfg = self._config.get('layer_quant_config', {})
        count = enable_pow2_training(model, qtype, layer_cfg)
        if count:
            logger.info(f"QMN-aware training: {count} quantizer(s) use power-of-two scales in the forward pass")
        else:
            logger.warning("qmn_aware_training is set but no quantizer has quantization_type = qmn; "
                           "nothing changed")
        return count

    def ptq_export(
        self,
        model: Optional[nn.Module] = None,
        onnx_model: Optional[List[str]] = None,
        out_dir: str = "ptq_outputs/",
        layer_map_path: Optional[str] = None,
        output_path: Optional[str] = None,
        keep_intermediates: bool = False
    ) -> str:
        """
        Export model using Post-Training Quantization.

        Args:
            model: Model to export (defaults to a copy of the adapter's model).
            onnx_model: Optional pre-exported [manual, dynamic] input ONNX
                paths to reuse instead of re-exporting from PyTorch.
            out_dir: Base directory for the experiment folder holding
                intermediate files (and the static model when ``output_path``
                is not given).
            layer_map_path: Optional path to the per-layer bitwidth map.
            output_path: Optional explicit path (directory + filename) for the
                final static PTQ ONNX model. When provided, the static model is
                written there directly.
            keep_intermediates: Keep the float ONNX graph that was quantized; its path is in
                ``export_artifacts['fp32']``.

        Returns:
            Path to the exported static PTQ ONNX model.
        """
        if model is None:
            model = deepcopy(self.model)

        unsupported = _ptq_unsupported_reason(self._config)
        if unsupported:
            raise NotImplementedError(f"{unsupported}; use QAT and export() instead")

        return self._exporter.export_ptq(
            model, onnx_model, out_dir, layer_map_path, output_path=output_path,
            keep_intermediates=keep_intermediates,
        )

    def apply_qmn(self, model: Optional[nn.Module] = None,
                  model_args: Optional[tuple] = None,
                  mean: Optional[List[float]] = None,
                  std: Optional[List[float]] = None,
                  reconstruction: Optional[dict] = None) -> List[dict]:
        """
        Round the scales of every QMN layer to powers of two, in place.

        Call after QAT and before export; ``export()`` calls it automatically. Each layer's
        ``quantization_type.qmn_rounding`` (default ``mse``) picks the power of two. The rounded
        scales are frozen. Running it again on the same model does nothing.

        Order (one-shot):
          1. weights of layers with ``weights: qmn`` (needs one forward pass on ``model_args``);
          2. activations of layers with ``activations: qmn``: one pass over the export calibration
             data (``calib_path``), preprocessed exactly like ONNX calibration (``data_source``,
             ``mean``/``std``, ``export_img_size``). The weights are already rounded at this point;
          3. optionally, layer-wise AdaRound / AdaQuant reconstruction against the model before
             rounding (``reconstruction``), which adapts the weights to the power-of-two scales.

        Args:
            model: Quantized model (defaults to the adapter's model).
            model_args: Inputs for the forward pass that captures the weights seen by each
                quantizer; inferred from ``img_size`` if omitted.
            mean / std: Image normalization, the same values passed to ``export()``.
            reconstruction: ``qmn_reconstruction`` settings (``method``: ``adaround`` or
                ``adaquant``, ``iters``, ...; see ``neutrino.primitives.quantization.qmn_reconstruction``).
                Defaults to the ``qmn_reconstruction`` entry of the configuration. It needs
                ``calib_path`` and, to have the unrounded model as teacher, must be given on the
                first ``apply_qmn`` call of the model.

        Returns:
            One record per rounded quantizer (``kind`` = ``weight`` or ``activation``: old/new
            scale, Qm.n format). The same list object is returned by later calls. The
            per-layer reconstruction report is kept in ``model._neutrino_qmn_reconstruction``.
        """
        if model is None:
            model = self.model
        if not any(isinstance(m, QuantizedModule) for m in model.modules()):
            raise RuntimeError("apply_qmn needs a quantized model; call quantize() first")

        qtype = ModelQuantize.validate_quantization_type(self._config.get('quantization_type', {}))
        layer_cfg = self._config.get('layer_quant_config', {})
        want_weights = any_qmn(qtype, layer_cfg, 'weights')
        want_activations = any_qmn(qtype, layer_cfg, 'activations')
        # One list per model, extended by each step, so repeated calls return the same object.
        if getattr(model, '_neutrino_qmn_records', None) is None:
            model._neutrino_qmn_records = []
        records = model._neutrino_qmn_records
        weights_done = getattr(model, '_neutrino_qmn_weights_applied', False)
        activations_done = getattr(model, '_neutrino_qmn_activations_applied', False)
        rec_config = reconstruction if reconstruction is not None else self._config.get('qmn_reconstruction')
        if rec_config:
            rec_config = validate_reconstruction_config(rec_config)
        if (weights_done or not want_weights) and (activations_done or not want_activations):
            if reconstruction and getattr(model, '_neutrino_qmn_reconstruction', None) is None:
                raise ValueError("QMN reconstruction needs the model before rounding as teacher; "
                                 "pass it on the first apply_qmn call")
            logger.info("QMN scales already applied to this model; skipping")
            return records

        batches = None
        if want_activations and not activations_done:
            # Fail before touching the model: activations cannot be rounded without data.
            batches = self._load_qmn_calibration_batches(model, mean, std)
        elif rec_config:
            batches = self._load_qmn_calibration_batches(model, mean, std, purpose='qmn_reconstruction')
        # The unrounded model is the target that reconstruction tries to reproduce.
        teacher = deepcopy(model) if rec_config else None
        if want_weights and not weights_done:
            if model_args is None:
                device = next(model.parameters()).device
                model_args = (_infer_dummy_input(model, device, int(self._config.get('img_size', 224))),)
            records.extend(apply_qmn_to_model(model, qtype, layer_cfg, model_args))
        if want_activations and not activations_done:
            records.extend(apply_qmn_activations(model, qtype, layer_cfg, batches))
        if teacher is not None:
            model._neutrino_qmn_reconstruction = reconstruct_qmn(model, teacher, batches, rec_config, records)
            del teacher
        model._neutrino_qmn_applied = True
        return records

    def _load_qmn_calibration_batches(self, model: nn.Module, mean=None, std=None,
                                      purpose: str = 'quantization_type.activations = qmn') -> List[torch.Tensor]:
        """
        Calibration inputs for the PyTorch QMN activation pass, as tensors on the model's device.

        Uses the same folder and preprocessing as the ONNX calibration (``calib_path``,
        ``data_source``, ``mean``/``std``, images resized to ``export_img_size``) so the PyTorch
        and ONNX decisions are made on identical data. There is no fallback: missing or empty
        calibration data raises.
        """
        calib_path = self._config.get('calib_path')
        if not calib_path or not os.path.isdir(calib_path):
            raise ValueError(f"{purpose} needs calibration data, but calib_path "
                             f"{calib_path!r} is not a folder")
        size = int(self._config.get('export_img_size', self._config.get('img_size', 224)))
        try:
            samples = load_calibration_samples(calib_path, size, size,
                                               data_source=self._config.get('data_source', 'coco'),
                                               mean=mean, std=std)
        except (FileNotFoundError, ValueError) as e:
            raise ValueError(f"{purpose} needs calibration data in "
                             f"calib_path {calib_path!r}: {e}") from e
        if not samples:
            raise ValueError(f"{purpose}: no calibration samples in {calib_path!r}")
        device = next(model.parameters()).device
        return [torch.from_numpy(sample).to(device) for sample in samples]

    def _check_qmn_export_flags(self):
        """
        Reject export settings QMN cannot honour; return True when any QMN (weights or
        activations) is configured.

        * QMN weights need symmetric (zero point 0), full-range integer weights;
        * SmoothQuant rewrites weights/activations and inserts nodes, so no QMN at all;
        * QMN activations need calibration data (checked before the long export starts).
        """
        qtype = self._config.get('quantization_type', {})
        layer_cfg = self._config.get('layer_quant_config', {})
        weights = any_qmn(qtype, layer_cfg, 'weights')
        activations = any_qmn(qtype, layer_cfg, 'activations')
        if not weights and not activations:
            return False
        if self._config.get('smooth_quant', False):
            raise ValueError("quantization_type = qmn cannot be combined with smooth_quant = true")
        if weights and not self._config.get('WeightSymmetric', True):
            raise ValueError("quantization_type.weights = qmn requires WeightSymmetric = true")
        if weights and self._config.get('reduce_range', False):
            raise ValueError("quantization_type.weights = qmn requires reduce_range = false")
        if activations:
            calib_path = self._config.get('calib_path')
            if not calib_path or not os.path.isdir(calib_path):
                raise ValueError(f"quantization_type.activations = qmn needs calibration data, but "
                                 f"calib_path {calib_path!r} is not a folder")
        if self._config.get('qmn_reconstruction'):
            validate_reconstruction_config(self._config['qmn_reconstruction'])
            calib_path = self._config.get('calib_path')
            if not calib_path or not os.path.isdir(calib_path):
                raise ValueError(f"qmn_reconstruction needs calibration data, but "
                                 f"calib_path {calib_path!r} is not a folder")
        return True

    def export(
        self,
        model: Optional[nn.Module] = None,
        onnx_model: Optional[List[str]] = None,
        layer_map_path: Optional[str] = None,
        out_dir: str = 'export_outputs/',
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
        output_path: Optional[str] = None,
        keep_intermediates: bool = False
    ) -> str:
        """
        Export QAT model to ONNX.

        Args:
            model: Model to export (defaults to the adapter's own model).
            onnx_model: Optional pre-exported [manual, dynamic] input ONNX
                paths to reuse instead of re-exporting from PyTorch.
            layer_map_path: Optional path to the per-layer bitwidth map.
            out_dir: Base directory for the experiment folder holding
                intermediate files (and the static model when ``output_path``
                is not given).
            mean / std: Optional normalization stats forwarded to the exporter.
            output_path: Optional explicit path (directory + filename) for the
                final static QDQ ONNX model. When provided, the static model is
                written there directly.
            keep_intermediates: Keep the float ONNX graph that was quantized and the
                fake-quant ONNX graph the learned scales were read from; their paths are in
                ``export_artifacts['fp32']`` and ``export_artifacts['fakequant']``.

        Returns:
            Path to the exported static QDQ ONNX model.
        """
        if model is None:
            model = self.model

        qmn_records = None
        if self._check_qmn_export_flags() and any(isinstance(m, QuantizedModule) for m in model.modules()):
            qmn_records = self.apply_qmn(model, mean=mean, std=std)

        return self._exporter.export_qat(
            model, onnx_model, out_dir, layer_map_path, mean, std,
            output_path=output_path, qmn_records=qmn_records,
            keep_intermediates=keep_intermediates,
        )

    def analyze(
        self,
        fp32=None,
        ptq=None,
        qat=None,
        qat_fakequant: Optional[str] = None,
        calib_data=None,
        out_dir: str = 'debug_outputs/',
        layer_map_path: Optional[str] = None,
        comparisons: Optional[List[str]] = None,
        thresholds=None,
        num_samples: int = 64,
        seed: int = 0,
        keep_artifacts: bool = False,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
        max_taps_per_run: int = 64,
        include_op_types: Optional[List[str]] = None,
        exclude_op_types: Optional[List[str]] = None,
        verbose: bool = False,
    ):
        """
        Compute per-layer error and SQNR metrics of quantized models against the float model.

        ``fp32``, ``ptq`` and ``qat`` each take an ONNX path or a loaded PyTorch model; ``True``
        means the adapter's own model. PyTorch models are exported on copies, so the adapter and
        the models are left unchanged. Comparisons (each runs when its models are available)::

            ptq_vs_fp32         PTQ QDQ vs float
            qat_vs_fp32         QAT final QDQ vs float
            qat_vs_fakequant    QAT final QDQ vs QAT fake-quant (export fidelity)
            fakequant_vs_fp32   QAT fake-quant vs float

        The result is written to ``<out_dir>/analysis_N/per_layer_metrics.json``.

        Args:
            fp32: Float model or float ONNX file. Without it, the float graph of the PTQ export
                (else of the QAT export) is the reference.
            ptq: Float model to PTQ-export, or a PTQ QDQ ONNX file.
            qat: QAT model to export (its fake-quant and final QDQ models are both analyzed), or a
                QAT final QDQ ONNX file.
            qat_fakequant: QAT fake-quant ONNX file, when ``qat`` is an ONNX file.
            calib_data: Samples to run: a folder, an array of samples, or a list of arrays. Defaults
                to the ``calib_path`` folder of the configuration, preprocessed like the export.
            out_dir: Parent of the ``analysis_N/`` folder.
            layer_map_path: Per-layer settings file (``layer_bitwidths.json``); defaults to the
                adapter's bit-width map. Each layer's settings are copied into the report.
            comparisons: Subset of the comparisons above to run.
            thresholds: ``DebugThresholds`` or a dict of overrides for the outlier rules.
            num_samples, seed: Number of samples used and the seed that picks them.
            keep_artifacts: Keep the ONNX files exported for the analysis and save the exact
                per-model, per-chunk ONNX graphs passed to ONNX Runtime under
                ``analysis_N/artifacts/runtime_models/``.
            mean, std: Image normalization, as for ``export()``.
            max_taps_per_run: Layers read per ONNX Runtime pass; lower it to save memory.
            include_op_types, exclude_op_types: Restrict the layers by op type.
            verbose: Show the console output of the exports.

        Returns:
            An ``AnalysisReport``; ``report.path`` is the JSON file.
        """
        from neutrino.debug.resolver import analyze_with_adapter  # pylint: disable=import-outside-toplevel
        return analyze_with_adapter(
            self, fp32=fp32, ptq=ptq, qat=qat, qat_fakequant=qat_fakequant, calib_data=calib_data,
            out_dir=out_dir, layer_map_path=layer_map_path, comparisons=comparisons,
            thresholds=thresholds, num_samples=num_samples, seed=seed, keep_artifacts=keep_artifacts,
            mean=mean, std=std, max_taps_per_run=max_taps_per_run, include_op_types=include_op_types,
            exclude_op_types=exclude_op_types, verbose=verbose,
        )

    @property
    def export_artifacts(self) -> Dict[str, str]:
        """
        ONNX files of the last ``export()`` or ``ptq_export()`` call, by name: ``final`` (the static
        QDQ model) and, when called with ``keep_intermediates=True``, ``fp32`` (the float graph that was
        quantized) and, for ``export()``, ``fakequant`` (the fake-quant graph the learned scales were
        read from). Empty before the first export.
        """
        return dict(self._exporter.last_artifacts)

    def __repr__(self) -> str:
        return f"ModelAdapter(model={self.model.__class__.__name__}, device={self.device})"