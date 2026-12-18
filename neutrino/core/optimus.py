###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

import os
from abc import ABC, abstractmethod
from collections.abc import Collection
from numbers import Integral

import torch
from torch import nn

import json
from pathlib import Path

from neutrino.utils import (
    TrueNoneToken,
    nested_dict_shallow_copy,
    update_dict,
    get_submodule,
    floor,
    multiple_of,
    get_logger,
)
from neutrino.graph.lgetter import LayersGetter, JITGraphGetter
from neutrino.core.transformation import ExecutionStatus

logger = get_logger(__name__)


def load_json_or_empty(path):
    """Load JSON file or return empty dict if not found or invalid."""
    path = Path(path)

    if not path.exists():
        return {}

    try:
        if path.stat().st_size == 0:
            logger.warning(f"JSON file is empty: {path}, returning empty dict")
            return {}

        with path.open("r") as f:
            return json.load(f)

    except json.JSONDecodeError:
        logger.warning(f"JSON file is invalid or partially written: {path}, returning empty dict")
        return {}

    except Exception as e:
        logger.warning(f"Failed to read JSON file {path}: {e}, returning empty dict")
        return {}


def save_json(path, data):
    """Save data to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


class LayerOperator:
    """
    Helper class that represents an optimus primitive on a layer.

    :param layer (BaseLayer): A layer instance.
    :param name (str): Name of the optimus primitive.
    :param params (dict): Parameters to pass to the optimus primitive.

    It is possible to chain operators to this one by calling :meth:`chain`. This will be interpreted by the executor
    as the next operator in line using the layer coming out of the previous one.

    .. note::
        Pickling this operator is possible at the price of losing its :attr:`layer` reference (generally speaking,
        :class:`BaseLayer` are not picklable).
    """
    __slots__ = ('layer', 'name', 'params', 'chained')

    def __init__(self, layer, name, params=None):
        self.layer = layer
        self.name = name
        self.params = {} if params is None else params
        self.chained = []

    def __getstate__(self):
        state = dict(name=self.name, params=self.params, chained=self.chained)
        return state

    def __setstate__(self, state):
        self.layer = None
        self.name = state['name']
        self.params = state['params']
        self.chained = state['chained']

    def __repr__(self):
        s = '' if len(self.chained) == 0 else '<Chaining: %s>' % ', '.join(repr(c) for c in self.chained)
        return "LayerOperator({}, {}".format(self.name, self.params) + "%s)" % s

    def chain(self, obj):
        """
        Adds a new ``obj`` to the operator chain. The type of ``obj`` should be any recognized by
        :meth:`LayerOperator.package`.
        """
        self.chained.append(obj)

    def make_operator_chain(self):
        """
        Returns an iterable of lambda functions. Each lambda takes a layer as argument and return the next
        :class:`LayerOperator` in line along its :attr:`chained` attribute.
        """
        yield lambda l: self
        for c in self.chained:
            yield lambda l, c=c: self.factory(c, l)

    def get_param(self, param, get=TrueNoneToken):
        """
        Fetch the parameter ``param`` from its dict of parameters. Special rule on 'name' which points
        to attribute :attr:`name` and 'params' to attribute :attr:`params` (the whole dict). Optionally
        a ``get`` X can be given and acts like dict.get(param, X). By default raises a ``KeyError`` if
        ``param`` is not there and ``get`` is unspecified.
        """
        if param == 'name':
            return self.name
        if param == 'params':
            return self.params
        if get is TrueNoneToken:
            return self.params[param]
        return self.params.get(param, get)

    @staticmethod
    def factory(obj, layer):
        """
        Packages an ``obj`` and a ``layer`` into a :class:`LayerOperator`. There are 4 types of objects that can
        be interpreted as valid operator specifications:

        (1) :class:`OptimusOperation`,
        (2) :class:`LayerOperator`,
        (3) ``tuple`` of length 2 or 3
        (4) ``dict``ONLY with key 'name', optionally key 'params' (default={}) and optionally key 'chained' (default=[])

        Raises a ``TypeError`` if none of those 4 are recognized.
        Always returns a new :class:`LayerOperator`.
        """
        if isinstance(obj, OptimusOperation):
            return obj.make_layer_operator(layer)

        if isinstance(obj, LayerOperator):
            name, params, chain = obj.name, obj.params, obj.chained
        elif isinstance(obj, tuple):
            if len(obj) == 2:
                (name, params), chain = obj, []
            elif len(obj) == 3:
                name, params, chain = obj
            else:
                raise TypeError("Only length 2 or 3 when packaging a tuple as an operator.")
        elif isinstance(obj, dict) and 'name' in obj:
            obj = obj.copy()
            name, params, chain = obj.pop('name'), obj.pop('params', {}), obj.pop('chained', [])
            if len(obj) > 0:
                raise TypeError(
                    "Only key(s) 'name' (optionally 'params' or 'chained') when packaging a dict as an operator")
        else:
            raise TypeError("Failed packaging {} as an operator.".format(obj))

        # copy so guarantee the returned operator wont' have side-effects.
        op = LayerOperator(layer, name, params.copy())
        op.chained = chain.copy()
        return op


# 1) Return all module names that point to the same module instance
def find_module_names(model: torch.nn.Module, target_module: torch.nn.Module):
    matches = []
    for name, mod in model.named_modules():
        if mod is target_module:         # identity check
            matches.append(name)
    return matches  # could be [] or multiple names if shared


def find_weight_param_name(model: torch.nn.Module, target_module: torch.nn.Module):
    # look for a parameter object identical to module.weight
    if not hasattr(target_module, "weight"):
        return None
    for pname, p in model.named_parameters():
        if p is target_module.weight:
            return pname
    return None


def pytorch_name_to_simple_key(pytorch_name):
    # convert "features.12.conv" -> "/features/12/conv/Conv"
    # you can tweak the final "/Conv" if you don't want it
    key = "/" + pytorch_name.replace(".", "/") + "/Conv"
    return key


class OptimusOperation:
    """
    Converts a layer and arbitrary args to a :class:`LayerOperator`. The point of this class is to have
    an operation before knowing what layer will be affected by that operation. The layer only
    appears during :meth:`make_layer_operator`.
    """
    DEFAULT_PARAMS_MAP = {}

    def __init__(self, name):
        self.name = name

    def to_dict(self):
        """
        Converts itself to a ``dict``.
        """
        return self.__dict__.copy()

    @staticmethod
    def iter_over(make_method):
        """
        Returns a map-iterator of some ``make_method`` using ``layer`` and ``kwargs``. ``layer`` will be cast into
        a 1-tup (layer,) if it is not a list or a tuple. Useful for making operators in a for loop.
        """
        def itering_make(layer, *args, **kwargs):
            if not isinstance(layer, (list, tuple)):
                layer = (layer,)
            return map(lambda l: make_method(*((l,) + args), **kwargs), layer)
        return itering_make

    def make_layer_operator(self, layer):
        """
        Instantiates a :class:`LayerOperator` from ``layer``.
        """
        op_params = self.__dict__.copy()
        op = op_params.pop('name', None)
        return LayerOperator(layer, op, op_params)

    @classmethod
    def make_from_args(cls, layer, *args, **kwargs):
        """
        Instantiates a :class:`LayerOperator` from the class itself with ``args`` and ``kwargs``.
        """
        operation = cls(*args, **kwargs)
        return operation.make_layer_operator(layer)

    def make_from_template(self, layer=None, **kwargs):
        """
        Create a :class:`LayerOperator` from this :class:`OptimusOperation` as a template for its parameters.
        Anything specified in ``kwargs`` will take precedence over the current parameters of the instance.
        Note that it is possible this way to inject invalid keywords through ``kwargs`` and make the subsequent
        creation crash.
        """
        op_params = self.to_dict()
        op_params = update_dict(op_params, kwargs)
        new_op = self.factory(op_params)
        if layer is None:
            return new_op
        return new_op.make_layer_operator(layer)

    @classmethod
    def factory(cls, op_params):
        """
        Factory method to create a new :class:`OptimusOperation`. The default behavior is to interact with its
        class dict `DEFAULT_PARAMS_MAP`. If ``op_param`` is in this dict, it will use its value as constructor
        parameters. `None` is tolerated and returns :class:`NoneOperation`.
        """
        if isinstance(op_params, str) and op_params in cls.DEFAULT_PARAMS_MAP:
            op_params = nested_dict_shallow_copy(cls.DEFAULT_PARAMS_MAP[op_params])

        if op_params is None:
            return NoneOperation()
        if isinstance(op_params, OptimusOperation):
            return op_params
        if isinstance(op_params, dict):
            return cls(**op_params)
        raise TypeError("{} could not create operation".format(cls))


class NoneOperation(OptimusOperation):
    """
    Operation that does nothing and preserves layer as is.
    """
    def __init__(self):
        super().__init__(None)

    def to_dict(self):
        return {}


class OptimusApplicator(ABC):
    """
    Groups under one class both generating and executing optimus operators. Since we want the applicator to
    be flexible, the generator and executor are given as parameter. In most cases, only building the generator
    needs an implementation. Giving only :class:`Optimus` as executor will default to :class:`OptimusExecutor`.
    """
    def __init__(self, optimus, optimus_generator):
        self.optimus_executor = optimus if isinstance(optimus, OptimusExecutor) else OptimusExecutor(optimus)
        self.optimus_generator = optimus_generator

    def get_layers(self, model):
        """
        Returns layers fetched from its :class:`OptimusGenerator`'s :attr:`layer_getter`.
        """
        x = self.optimus_generator.layer_getter.get_from_model(model)
        return x

    def apply(self, model, fine_tuner=None, dryrun=False, verbose=False):
        """
        Generate operations according to its :attr:`generator` and execute them according its :attr:`executor`.

        :param fine_tuner: fine tuner object to trigger fine-tuning while transforming the model
        :param dryrun: passing True will trigger the dryrun versions of primitives speeding up creating a new model
        :param verbose: passing True will call :meth:`_log_operations`
        """
        operators = self.optimus_generator.generate(model)
        if verbose:
            self._log_operations(operators)
        return self.optimus_executor.execute(model, operators, fine_tuner=fine_tuner, dryrun=dryrun)

    def _log_operations(self, operations):
        logger.info('{}: {}'.format(type(self), operations))

    def get_operator_names(self, operators):
        return self.get_op_params(operators, 'name')

    @staticmethod
    def get_op_params(operators, param, get=TrueNoneToken):
        return [None if (op is None or op.name is None) else op.get_param(param, get=get) for op in operators]


class OptimusGenerator(ABC):
    """
    Generate a sequence of :class:`LayerOperator` that can be piped to the :class:`OptimusExecutor`.
    """
    def __init__(self, layer_getter):
        self.layer_getter = LayersGetter.factory(layer_getter)

    def generate(self, model):
        """
        Generates operators from a ``model``.
        """
        layers = self.layer_getter.get_from_model(model)
        return self.generate_layer_operators(layers)

    @abstractmethod
    def generate_layer_operators(self, layers):
        """
        Generates operators directly from ``layers``.
        """

    @abstractmethod
    def operations(self, filter_none=False):
        """
        Returns a list of :class:`OptimusOperation` handled by this optimus generator. This is usually
        tightly coupled with the logic of the generation and return values across instances
        of different classes should not be systematically interpreted the same way. When ``filter_none``
        is True, there should be no :class:`NoneOperation` in the list.

        Return type should be a py-generator/iterable.
        """


def compare_layers(layer1: nn.Module, layer2: nn.Module) -> bool:
    """
    Compare two layers (Conv2d, Linear, RNN, MultiheadAttention, etc.) for equivalence based on key parameters.
    """
    # The modules must be of the same type.
    if type(layer1) != type(layer2):
        return False

    # For Conv2d layers: compare common parameters.
    if isinstance(layer1, nn.Conv2d):
        attrs = ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding']
        for attr in attrs:
            if getattr(layer1, attr) != getattr(layer2, attr):
                return False

    # For Conv1d layers: compare common parameters.
    elif isinstance(layer1, nn.Conv1d):
        attrs = ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding']
        for attr in attrs:
            if getattr(layer1, attr) != getattr(layer2, attr):
                return False

    # For Linear layers: compare in_features and out_features.
    elif isinstance(layer1, nn.Linear):
        if layer1.in_features != layer2.in_features or layer1.out_features != layer2.out_features:
            return False

    # For RNN layers (LSTM, GRU, RNN): compare key parameters
    elif isinstance(layer1, (nn.LSTM, nn.GRU, nn.RNN)):
        attrs = ['input_size', 'hidden_size', 'num_layers', 'bidirectional', 'batch_first']
        for attr in attrs:
            if getattr(layer1, attr, None) != getattr(layer2, attr, None):
                return False

    # For MultiheadAttention layers: compare key parameters
    elif isinstance(layer1, nn.MultiheadAttention):
        attrs = ['embed_dim', 'num_heads', 'kdim', 'vdim', 'batch_first', 'dropout']
        for attr in attrs:
            if getattr(layer1, attr, None) != getattr(layer2, attr, None):
                return False

    # For any other types, try comparing weight shapes if weight exists
    else:
        if hasattr(layer1, 'weight') and hasattr(layer2, 'weight'):
            if layer1.weight is not None and layer2.weight is not None:
                if layer1.weight.shape != layer2.weight.shape:
                    return False
        # If no weight attribute, just check type equality (already done above)

    # Compare the presence of bias. (Note: even if bias tensors differ, the configuration matters.)
    bias1 = layer1.bias is not None if hasattr(layer1, 'bias') else False
    bias2 = layer2.bias is not None if hasattr(layer2, 'bias') else False
    if bias1 != bias2:
        return False

    return True


def extract_module_from_node(node) -> nn.Module:
    """
    Try to extract an nn.Module from a Node object.
    The function checks a few candidate attribute names that might hold the underlying module.
    """
    # Check common attribute names.
    for attr in ['layer', 'module', 'value', 'obj']:
        candidate = getattr(node, attr, None)
        if candidate is not None and isinstance(candidate, nn.Module):
            return candidate

    # If not found, check if the Node itself is an nn.Module.
    if isinstance(node, nn.Module):
        return node

    # If extraction fails, return None.
    return None


def layer_in_graph(target_layer: nn.Module, graph_inputs, graph_outputs) -> bool:
    """
    Check if target_layer is equivalent to any layer in the ordered sets graph_inputs or graph_outputs.

    Both graph_inputs and graph_outputs are expected to be OrderedSet instances containing Node objects.
    """
    # Combine the nodes from both ordered sets.
    all_nodes = list(graph_inputs) + list(graph_outputs)
    for node in all_nodes:
        mod = extract_module_from_node(node)
        if mod is None:
            # Optionally log a warning if extraction from this node fails.
            continue
        if compare_layers(target_layer, mod):
            return True
    return False


def layer_is_graph_endpoint(target_layer: nn.Module, nodes) -> bool:
    """
    True if ``target_layer`` is the very module held by one of ``nodes``. Unlike :func:`layer_in_graph`, this is an
    identity check, so a middle layer that merely has the same shape as an input/output layer is not matched.
    """
    return any(extract_module_from_node(node) is target_layer for node in nodes)


def update_operator(qat, operator_config: dict):
    """
    Searches for target_layer in the graph; if found, updates the operator configuration.
    """
    new_config = operator_config.copy()
    updated_operator = LayerOperator(qat, 'qat', new_config)
    return updated_operator


class OptimusExecutor:
    """
    Default implementation on how to execute :class:`LayerOperator` on some :class:`Model`.
    Now includes support for dynamic bitwidth mapping paths from config.
    """
    IO_BIT_KEYS = tuple(prefix + kind for prefix in ('input_layer_', 'output_layer_')
                        for kind in ('wbits', 'abits'))
    LAYER_ENTRY_KEYS = ('wbits', 'abits', 'weight_polarity', 'weight_channel_quant',
                        'act_polarity', 'act_symmetric')

    def __init__(self, optimus, config=None):
        self.optimus = optimus
        if config is None:
            optimus_config = getattr(optimus, 'config', None)
            config = optimus_config if isinstance(optimus_config, dict) else None
        self.config = config or {}
        self._matched_io_roles = set()

        # Set up bitwidth mapping paths from config
        self._setup_bitwidth_paths()
        self._validate_io_bits_config()

    def _setup_bitwidth_paths(self):
        """Setup paths for bitwidth mapping files from config."""
        # Check if paths are explicitly set in config
        if 'mapping_json_path' in self.config and 'bitwidth_json_path' in self.config:
            # Use explicit paths from config
            self.mapping_json_path = self.config['mapping_json_path']
            self.bitwidth_json_path = self.config['bitwidth_json_path']
            logger.info(f"OptimusExecutor using paths from config:")
        else:
            # Fall back to defaults
            base_dir = self.config.get('onnx_mapping_dir', 'onnx_mappings')

            self.mapping_json_path = os.path.join(base_dir, 'onnx_map_from_modules.json')
            self.bitwidth_json_path = os.path.join(base_dir, 'onnx_bitwidths.json')
            logger.info(f"OptimusExecutor using default paths:")

        logger.info(f"  Mapping JSON: {self.mapping_json_path}")
        logger.info(f"  Bitwidth JSON: {self.bitwidth_json_path}")

        # Ensure directories exist
        for path in [self.mapping_json_path, self.bitwidth_json_path]:
            path_dir = os.path.dirname(path)
            if path_dir:
                os.makedirs(path_dir, exist_ok=True)

    def _get_config_value(self, key, default=None):
        """Look up ``key`` in the executor config, then in the optimus config."""
        if key in self.config:
            return self.config[key]
        optimus_config = getattr(self.optimus, 'config', None)
        return optimus_config.get(key, default) if isinstance(optimus_config, dict) else default

    def _validate_io_bits_config(self):
        for key in self.IO_BIT_KEYS:
            value = self._get_config_value(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 1):
                raise ValueError(f"'{key}' must be a positive integer, got {value!r}")

    def _get_io_bits(self, kind, is_input, is_output):
        """
        Configured bits for an IO layer, or None. ``kind`` is 'wbits' or 'abits'. Checks
        'input_layer_<kind>' then 'output_layer_<kind>' for the roles the layer plays.
        """
        prefixes = (['input_layer_'] if is_input else []) + (['output_layer_'] if is_output else [])
        for prefix in prefixes:
            value = self._get_config_value(prefix + kind)
            if value is not None:
                return int(value)
        return None

    def _layer_entry(self, params, names=()):
        """Complete per-layer settings: layer params, then global config, then library defaults."""
        from neutrino.primitives.quantization.quantize import ModelQuantize
        defaults = ModelQuantize.default_quant_config
        entry = {
            key: params[key] if key in params else self._get_config_value(key, defaults[key])
            for key in self.LAYER_ENTRY_KEYS
        }
        # quantization_type is not a primitive parameter; resolve it from the config per layer.
        global_type = ModelQuantize.validate_quantization_type(
            self._get_config_value('quantization_type', {}) or {})
        layer_quant_config = self._get_config_value('layer_quant_config', {}) or {}
        layer_type = next(((layer_quant_config[n] or {}).get('quantization_type') or {}
                           for n in names if n in layer_quant_config), {})
        entry['quantization_type'] = {**global_type, **layer_type}
        return entry

    def _warn_unmatched_io_roles(self):
        for role in ('input', 'output'):
            configured = any(self._get_config_value(f'{role}_layer_{kind}') is not None
                             for kind in ('wbits', 'abits'))
            if configured and role not in self._matched_io_roles:
                logger.warning(
                    f"'{role}_layer_*' bits are configured but no {role} layer was quantized; "
                    f"check that 'pattern' includes '{role}'")

    def execute(self, model, operators, fine_tuner=None, dryrun=False):
        """
        Sequentially calls :meth:`execute_operator` on a sequence of operators. It also sets up the :class:`FineTuner`
        if it is defined on the sequence.
        """
        # CHANGED: pass model_args to JITGraphGetter so it uses the correct
        # dummy input shape (critical for non-vision models that expect 3D
        # input but whose first Linear would cause inference of 2D shape).
        # Try self.config first (set when Optimus.execute() creates executor),
        # then fall back to self.optimus.config (set when OptimusApplicator
        # creates executor via OptimusApplicator.__init__).
        jit_model_args = self.config.get('model_args', None)
        if jit_model_args is None and hasattr(self.optimus, 'config'):
            jit_model_args = self.optimus.config.get('model_args', None)
        a = JITGraphGetter(model_args=jit_model_args)
        graph = a.parse_model(model)
        graph_inputs = graph.inputs()
        graph_outputs = graph.outputs()
        _ = fine_tuner
        self._matched_io_roles = set()

        n = 0
        while n < len(operators):
            operator = operators[n]

            if operator is None or operator.name is None:
                logger.info("Skipping %d/%d operators" % (n + 1, len(operators)))
                n += 1
                continue

            # Check if current and next operators are a Conv + BatchNorm pair.
            # BN fusion only makes sense when Conv immediately precedes BN,
            # because the BN normalizes the Conv's output.
            # If BN comes first, it belongs to a previously processed Conv
            # in the computational graph — handle it standalone (skip it).
            is_conv = isinstance(operator.layer, (torch.nn.Conv1d, torch.nn.Conv2d))
            is_bn = isinstance(operator.layer, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))

            next_op = operators[n + 1] if n + 1 < len(operators) and operators[n + 1] is not None else None
            next_is_bn = next_op is not None and isinstance(next_op.layer, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))

            if is_conv and next_is_bn and self._is_fusable_conv_bn(graph, operator.layer, next_op.layer):
                # Conv followed by BN — fuse them
                logger.info("Applying %d-%d/%d operators (Conv + BatchNorm fused)" % (n + 1, n + 2, len(operators)))
                self.execute_operator(model, (operator, next_op), graph_inputs, graph_outputs, None, dryrun)
                n += 2
            elif is_bn:
                # Standalone BN (not preceded by Conv in this operator list).
                # Skip it — the BN will be handled during model export / folding.
                logger.info("Skipping %d/%d operators (standalone BatchNorm, no preceding Conv)" % (n + 1, len(operators)))
                n += 1
            else:
                logger.info("Applying %d/%d operators" % (n + 1, len(operators)))
                self.execute_operator(model, operator, graph_inputs, graph_outputs, None, dryrun)
                n += 1  # move to the next operator

        self._warn_unmatched_io_roles()
        return model

    @staticmethod
    def _is_fusable_conv_bn(graph, conv, bn):
        """
        True when ``bn`` normalizes exactly the output of ``conv``: matching channels and, in the
        traced graph, the BN's only producer is the Conv and the Conv's only consumer is the BN.
        Adjacent operators are not enough, e.g. a BN after a concat of several conv branches.
        """
        if conv.out_channels != bn.num_features:
            return False
        conv_node = next((n for n in graph if n.layer is conv), None)
        bn_node = next((n for n in graph if n.layer is bn), None)
        if conv_node is None or bn_node is None:
            return True
        return list(bn_node.inputs) == [conv_node] and list(conv_node.outputs) == [bn_node]

    def execute_operator(self, model, operator, graph_inputs, graph_outputs, fine_tuner=None, dryrun=False):
        """
        Full stack call executing a :class:`LayerOperator`.
        """
        _ = fine_tuner
        new_layers, _ = self.resolve_operator(operator, graph_inputs, graph_outputs, model=model, dryrun=dryrun)

        if isinstance(operator, tuple):
            # remove the bn from graph, because we fuse it with conv
            self.optimus.model_transformer.remove_bn_submodule_in_model(operator[1].layer, new_layers, operator[1])
            operator = operator[0]

        if new_layers is None:
            logger.info("{} returned None, no update".format(operator))
            return None

        # update the model
        logger.info("Updating model")
        success = self.optimus.model_transformer.replace_submodule_in_model(operator.layer, new_layers, operator)
        if success == ExecutionStatus.FAILED:
            logger.info(f"failed to substitute new layers {new_layers}")

        return new_layers

    def resolve_operator(self, operator, graph_inputs, graph_outputs, model, dryrun=False):
        new_layers = None
        primitive = None
        bn_layer = None

        if isinstance(operator, tuple):
            current_layer = operator[0].layer
            bn_layer = operator[1].layer
            operator = operator[0]
        else:
            current_layer = operator.layer

        # Load mappings (for tracking only, not for gating quantization)
        mapping = load_json_or_empty(self.mapping_json_path)
        bitwidth_data = load_json_or_empty(self.bitwidth_json_path)

        for op_lambda in operator.make_operator_chain():
            op = op_lambda(current_layer)

            if op is not operator:
                logger.info("Chaining: %s", op)
            else:
                names = find_module_names(model, op.layer)

                # Get ONNX name for tracking (optional, doesn't affect quantization)
                onnx_name = mapping.get(names[0]) if names else None

                # Input/output detection for special handling
                is_input_layer = layer_is_graph_endpoint(op.layer, graph_inputs)
                is_output_layer = layer_is_graph_endpoint(op.layer, graph_outputs)
                is_io_layer = is_input_layer or is_output_layer
                if is_input_layer:
                    self._matched_io_roles.add('input')
                if is_output_layer:
                    self._matched_io_roles.add('output')

                if is_io_layer:
                    layer_quant_config = self._get_config_value('layer_quant_config', {}) or {}
                    layer_config = next((layer_quant_config[n] for n in names if n in layer_quant_config), {})
                    target_wbits = op.params.get('wbits', 8)
                    target_abits = op.params.get('abits', 8)
                    cfg_io_wbits = self._get_io_bits('wbits', is_input_layer, is_output_layer)
                    cfg_io_abits = self._get_io_bits('abits', is_input_layer, is_output_layer)
                    # Per-layer bits win; input/output bits only fill what the layer entry leaves out.
                    io_wbits = (target_wbits if 'wbits' in layer_config or cfg_io_wbits is None
                                else cfg_io_wbits)
                    io_abits = (target_abits if 'abits' in layer_config or cfg_io_abits is None
                                else cfg_io_abits)

                    if io_wbits != target_wbits or io_abits != target_abits:
                        op.params['wbits'] = io_wbits
                        op.params['abits'] = io_abits
                        logger.info(f"IO layer adjusted to {io_wbits}W/{io_abits}A (from {target_wbits}W/{target_abits}A)")
                    else:
                        logger.info(f"IO layer kept at {io_wbits}W/{io_abits}A")

                # Track bitwidth if we have ONNX mapping
                if onnx_name is not None:
                    bitwidth_data[onnx_name] = self._layer_entry(op.params, names)

                logger.info("Executing: %s", op)

            # ALWAYS execute the primitive
            primitive = self.optimus.make_primitive(op, dryrun)
            new_layers = self.resolve_primitive(
                primitive,
                op.layer,
                bn_layer,
                model_transformer=self.optimus.model_transformer
            )

            if new_layers is None:
                logger.warning(f"Primitive returned None for operator {op}")
                break

            current_layer = new_layers

        # Save bitwidth data
        if bitwidth_data:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                save_json(self.bitwidth_json_path, bitwidth_data)

        return new_layers, primitive


    @staticmethod
    def resolve_primitive(primitive, layer, bn_layer, model_transformer=None):
        """
        Transform ``layer`` according to ``primitive``. ``model`` should be given if the primitive returns a
        :class:`PrimitiveModelSideEffect`.
        """
        new_layers, primitive_side_effect = primitive.transform_layer(layer, bn_layer)
        if primitive_side_effect is not None:
            if model_transformer is None:
                raise TypeError("%s failed. It returned a PrimitiveModelSideEffect but model transformer " \
                                "was not given " % (repr(primitive)) + \
                                "a model to resolve the side-effect.")
            side_effect_error = primitive_side_effect.resolve(model_transformer)
            if side_effect_error:
                logger.info("Side-effect returned a positive error code, %s is cancelled" % repr(primitive))
                return None

        return new_layers


class Optimus:
    """
    Holds a :class:`Framework` object and does the bridge between :class:`Primitives` and their applications on
    a model. All primitives should be registered on this class.
    """
    DEFAULT_EXECUTOR = OptimusExecutor
    # map of all registered optimus primitives.
    _PRIMITIVES = {}
    _PRIMITIVES_METHODS = {}

    @classmethod
    def register_primitive(cls, primitive_cls, primitive_method=True):
        """
        Register a :class:`Primitive` on Optimus.
        """
        name = primitive_cls.NAME

        if isinstance(primitive_method, PrimitiveMethod):
            method_name = primitive_method.name
        elif isinstance(primitive_method, str):
            method_name = primitive_method
            primitive_method = None
        elif primitive_method:
            method_name = name
            primitive_method = None
        else:
            method_name = ''

        if method_name[:1] == '_' or method_name[:2] == '__':
            raise ValueError("Leading underscore(s) in method name '%s' are invalid")

        if hasattr(cls, method_name):
            raise TypeError("Cannot register a reserved name '%s' belonging to Optimus")

        if name in cls._PRIMITIVES:
            logger.info("Overriding optimus primitive %s" % name)

        cls._PRIMITIVES[name] = primitive_cls
        if method_name:
            cls._PRIMITIVES_METHODS[method_name] = primitive_method

    @classmethod
    def has_primitive(cls, primitive_name):
        """
        Returns True if ``primitive_name`` is registered.
        """
        return primitive_name in cls._PRIMITIVES

    @classmethod
    def primitives(cls):
        """
        Returns a tuple of registered primitives.
        """
        return tuple(cls._PRIMITIVES)

    def __init__(self, model_transformer=None, config=None):
        self.model_transformer = model_transformer
        self.config = config or {}

    def make_primitive(self, operator, dryrun=False):
        """
        Make a :class:`Primitive` from a :class:`LayerOperator`. This goes through the primitive registry.
        """
        if operator.name not in self._PRIMITIVES:
            raise RuntimeError("Unknown primitive '%s'" % operator.name)

        primitive_cls = self._PRIMITIVES[operator.name]
        return primitive_cls(dryrun=dryrun, **operator.params)

    def estimate_size(self, operator):
        """
        Estimate the resulting size of an ``operator``.
        """
        primitive = self.make_primitive(operator, dryrun=True)
        return primitive.estimate_size(operator.layer)

    def execute(self, *args, verbose=False, **kwargs):
        """
        General function call to execute optimus-like objects.
        Now passes config to executor for dynamic path resolution.
        """
        executor = self.DEFAULT_EXECUTOR(self, config=self.config)

        if len(args) == 1:
            kwargs['operator'] = args[0]
        elif len(args) > 1:
            raise RuntimeError("Only a single positional arg is allowed to execute in operator mode")

        if 'primitive' in kwargs:
            if 'operator' in kwargs:
                raise RuntimeError("Ambiguous execute mode, operator and primitive are defined")

            primitive = kwargs.get('primitive', None)
            layer = kwargs.get('layer', None)
            if layer is None or primitive is None:
                raise RuntimeError("Wrong kwargs for primitive mode. Either primitive or layer is None")

            if verbose:
                logger.info("Optimus running execute in 'primitive' mode")
            return executor.resolve_primitive(**kwargs)

        if kwargs.get('operator', None) is None:
            raise RuntimeError("Wrong kwargs for operator mode, operator is None")

        packaged = False
        if 'layer' in kwargs:
            kwargs['operator'] = LayerOperator.factory(kwargs['operator'], kwargs.pop('layer'))
            packaged = True

        if 'fine_tuner' not in kwargs:
            new_layers, _ = executor.resolve_operator(**kwargs)
            if verbose:
                logger.info("Optimus running execute in 'operator' mode [operator={}, was_packaged={}]".format(
                    kwargs['operator'], packaged))
            return new_layers

        if 'model' not in kwargs:
            raise RuntimeError("Wrong kwargs for model mode, model is None")

        sequential = isinstance(kwargs['operator'], Collection)
        if sequential and any(not isinstance(op, LayerOperator) for op in kwargs['operator']):
            raise RuntimeError("Detected a sequence for 'operator' containing non-operator. Only valid with a layer.")

        if verbose:
            logger.info("Optimus running execute in 'model' mode [sequential_operator={}, was_packaged={}]".format(
                sequential, packaged))

        if sequential:
            return executor.execute(**kwargs)
        return executor.execute_operator(**kwargs)

    def __getattr__(self, item):
        if item not in self._PRIMITIVES_METHODS:
            if item in self._PRIMITIVES:
                raise RuntimeError("<primitive method> for '%s' was disabled" % item)
            raise AttributeError("'Optimus' object has not attribute '%s'" % item)

        primitive_method = self._PRIMITIVES_METHODS[item]
        if primitive_method is not None:
            return primitive_method

        return self._create_primitive_method(item, self._PRIMITIVES[item])

    def _create_primitive_method(self, method_name, primitive_cls):
        """
        Returns a callable :class:`PrimitiveMethod`.
        """
        def operator_factory(layer, *args, **kwargs):
            return LayerOperator.factory(primitive_cls.operator_factory(*args, **kwargs), layer)

        primitive_method = PrimitiveMethod(self.DEFAULT_EXECUTOR(self, config=self.config),
                                          operator_factory, method_name)
        return primitive_method

    def rebuild_arch(self, changelog, dryrun=False):
        """
        Rebuild transformer's model architecture with argument model
        """
        if not changelog:
            logger.info('No model transformations found in changelog')
            return self.model_transformer.get_model()

        model = self.model_transformer.get_model()
        for entry in changelog:
            if isinstance(entry.fview_idx, (tuple, list)):
                layer = get_submodule(model, entry.submodule_name)
            else:
                layer = LayersGetter.flat_view(model)[entry.fview_idx]
            layer_op = LayerOperator.factory(entry.op, layer)
            new_layer = self.execute(operator=layer_op, model=model, dryrun=dryrun)
            self.model_transformer.replace_submodule_by_name(entry.submodule_name, new_layer, layer_op)

        return model

class PrimitiveMethod:
    """
    Callable returned when accessing a primitive ``name`` directly on :class:`Optimus`'s namespace.
    It is expected to run a full stack call similar to :meth:`OptimusExecutor.execute_operator` corresponding
    to the :class:`Primitive` it is associated with.

    The default implementation is get the operator from its ``operator_factory`` (which should be a call to
    :meth:`Primitive.operator_factory`) and redirect it to its ``optimus_executor``.
    """
    __slots__ = ('optimus_executor', 'operator_factory', 'name')

    def __init__(self, optimus_executor, operator_factory, name):
        self.optimus_executor = optimus_executor
        self.operator_factory = operator_factory
        self.name = name

    def __repr__(self):
        return "<optimus primitive method '%s'>" % self.name

    def __call__(self, model, layer, *args, fine_tuner=None, dryrun=False, **kwargs):
        operator = self.operator_factory(layer, *args, **kwargs)
        new_layers = self.optimus_executor.execute_operator(model, operator, fine_tuner=fine_tuner, dryrun=dryrun)
        return new_layers



class ScalingOperation(OptimusOperation, ABC):
    def __init__(self, name, temperature, multiple=1):
        super().__init__(name)
        self.temperature = temperature
        self.multiple = multiple

    @abstractmethod
    def compute_op_params(self, layer):
        raise NotImplementedError

    def make_layer_operator(self, layer):
        assert self.temperature is not None
        op_params = self.compute_op_params(layer)
        return LayerOperator(layer, self.name, op_params)


class RankSlicingOperation(ScalingOperation):
    def __init__(self, *args, **kwargs):
        super().__init__('slicing', *args, **kwargs)

    # pylint: disable=arguments-renamed
    def compute_op_params(self, layer_group):
        if isinstance(self.temperature, tuple):
            t1, t2 = self.temperature
        else:
            t1 = t2 = self.temperature
        new_ranks = (scale_rank(layer_group[0].weight.shape[0], t1, self.multiple),
                     scale_rank(layer_group[-1].weight.shape[1], t2, self.multiple),)
        return {'rank': new_ranks}

    @classmethod
    def factory(cls, op_params):
        # name is hardcoded to slicing
        if isinstance(op_params, dict) and 'name' in op_params:
            name = op_params.pop('name')
            assert name == 'slicing'
        return super().factory(op_params)


def scale_rank(r, t, m=1):
    r = max(1, floor(r * t))
    return multiple_of(r, m)


class ABOptimusApplicator(OptimusApplicator):
    """
    Simplified applicator that removes all pivot-based functionality.
    Now just applies a single operation to all layers uniformly.
    """

    def __init__(self, optimus, optimus_generator):
        """
        Initialize with optimus and optimus_generator.

        Args:
            optimus: The optimus instance
            optimus_generator: Generator that creates layer operators
        """
        super().__init__(optimus, optimus_generator)

    @staticmethod
    def make_generator(operation=None, layer_getter=None, **kwargs):
        """
        Factory method to create an OptimusSimpleGenerator instance.
        Maintains compatibility with the original interface but ignores pivot-related parameters.
        """
        _ = kwargs  # Ignore unused parameters
        return OptimusSimpleGenerator(layer_getter, operation)

    @property
    def operation(self):
        return self.optimus_generator._operation

    @operation.setter
    def operation(self, v):
        self.optimus_generator._operation = v

    def generate_layer_operators(self, layers):
        """
        Delegate to the optimus_generator.
        """
        return self.optimus_generator.generate_layer_operators(layers)

    def operations(self, filter_none=False):
        """
        Delegate to the optimus_generator.
        """
        return self.optimus_generator.operations(filter_none)



class OptimusPolicyFunctionalGenerator(OptimusGenerator):
    """
    Generator where parameters of its assigned :class:`OptimusOperation` are dynamically computed according
    to the layers it gets when generating. This responsibility is through its :attr:`function`.
    """
    def __init__(self, layer_getter, function, operation):
        super().__init__(layer_getter)
        self.function = function
        self.operation = operation

    def set_function_param(self, name, param):
        setattr(self.function, name, param)

    def operations(self, filter_none=False):
        # make it consistent with the other generators that returns python generator
        return iter((self.operation,))

    def generate_layer_operators(self, layers):
        operator_params = self.function(layers)
        operators = []
        for layer, op_params in zip(layers, operator_params):
            operators.extend(OptimusOperation.iter_over(
                self.operation.make_from_template)(layer, **op_params))
        return operators

class OptimusSimpleGenerator(OptimusGenerator):
    """
    Simple generator that applies a single operation to all layers.
    Simplified version of OptimusPolicyBinGenerator without the policy/bin logic.
    """

    def __init__(self, layer_getter, operation):
        """
        Initialize with a layer getter and a single operation.

        Args:
            layer_getter: Function to get layers from the model
            operation: Single operation to apply to all layers
        """
        super().__init__(layer_getter)
        # Don't default to NoneOperation - keep the actual operation
        self._operation = operation

    def operations(self, filter_none=False):
        """
        Returns the single operation in a generator.
        Matches the original interface that returns a generator.
        """
        ops = [self._operation]
        if filter_none:
            ops = [op for op in ops if op is not None and not isinstance(op, NoneOperation)]
        return (op for op in ops)

    def generate_layer_operators(self, layers):
        """
        Generate operators for each layer using the single operation.
        Mimics the original OptimusPolicyBinGenerator logic but applies same operation to all.
        """
        operators = []
        for layer in layers:
            # Use the actual operation instead of defaulting to NoneOperation
            operation = self._operation if self._operation is not None else NoneOperation()
            operators.extend(OptimusOperation.iter_over(operation.make_layer_operator)(layer))
        return operators
