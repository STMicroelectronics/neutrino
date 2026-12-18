###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Union, Tuple

import torch
from torch.nn import Linear, MultiheadAttention
from torch.nn.modules.conv import _ConvNd
from torch.nn import BatchNorm1d, BatchNorm2d

from neutrino.utils import cast_tuple, get_submodule_name, get_submodule, get_logger

from .graph import Graph, Node, GraphParsingError

logger = get_logger(__name__)


class LayersGetter(ABC):
    """
    Base class for getting layers of a model. A layer getter will usually consist of two parts. One will
    define how it fetches layers and second the conditions to filter the gathered list.
    """
    @staticmethod
    def factory(pattern=None,
                skip_modules: Optional[List[str]] = None,
                quant_config: Optional[Dict[str, Any]] = None,
                model_args: Optional[Union[Dict[str, Any], Tuple[Any, ...]]] = None):
        if isinstance(pattern, LayersGetter):  # already a getter
            return pattern

        if pattern is None:
            pattern = ""

        # parse flags from pattern
        include_first = "input" in pattern
        include_last = "output" in pattern
        remove_last = "output" not in pattern
        include_groups = "groups" in pattern
        include_linear = "linear" in pattern or "fc" in pattern
        include_conv = "conv" in pattern
        # parse RNN flags from pattern
        include_rnn = "rnn" in pattern or "lstm" in pattern or "gru" in pattern
        # NEW: parse attention flags from pattern
        include_attention = "attention" in pattern or "transformer" in pattern or "mha" in pattern

        # for backward compatibility: if no specific keywords, default to include conv
        if not any(p in pattern for p in ["conv", "linear", "fc", "rnn", "lstm", "gru", "attention", "transformer", "mha"]):
            include_conv = True

        if (quant_config['bn_fuse'] and not include_conv):
            if not include_groups:
                raise ValueError("bn_fuse=True requires pattern to include 'conv' or 'groups'")

        return TorchModuleFlatGetter(
            include_conv=include_conv,
            include_linear=include_linear,
            include_first=include_first,
            include_last=include_last,
            remove_last=remove_last,
            include_groups=include_groups,
            include_rnn=include_rnn,
            include_attention=include_attention,
            skip_modules=skip_modules,
            quant_config=quant_config,
            model_args=model_args
        )


    def __init__(self, condition):
        self.condition = condition

    @staticmethod
    def flat_view(model):
        layer_getter = DefaultFlatGetter(include_conv=True,
                                         include_linear=True,
                                         include_groups=True,
                                         include_pointwise=True,
                                         include_first=True,
                                         remove_last=False,
                                         include_rnn=True,
                                         include_attention=True,
                                         quant_config=None)
        return layer_getter.get_from_model(model)

    def get_from_model(self, model):
        """
        Returns a list of layers from the given ``model`` filtered with :attr:`condition`
        """
        x = [m for n, m in model.named_modules() if self.condition(n, m)]
        return x


# pylint: disable=global-statement, global-at-module-level
global bn_fuse
bn_fuse = False # pylint: disable=invalid-name

# Global flag to track MHA internal layer names during model traversal
_mha_internal_paths = set()


def _build_mha_internal_paths(model: torch.nn.Module) -> set:
    """
    Build a set of module paths that are internal to MultiheadAttention.

    These paths should be excluded from quantization when MHA is being
    quantized as a whole unit.
    """
    internal_paths = set()

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.MultiheadAttention):
            # Add paths of all children of this MHA
            mha_prefix = name + '.' if name else ''
            for child_name, _ in module.named_modules():
                if child_name:  # Skip the MHA itself
                    full_path = mha_prefix + child_name
                    internal_paths.add(full_path)

    return internal_paths


def base_condition(quant_config, include_linear=True, include_conv=True, include_groups=False,
                   include_pointwise=True, include_rnn=True, include_attention=True):
    """
    Build condition function for filtering layers.

    Args:
        quant_config: Quantization configuration dict
        include_linear: Include nn.Linear layers
        include_conv: Include Conv1d/Conv2d layers
        include_groups: Include grouped convolutions
        include_pointwise: Include pointwise (1x1) convolutions
        include_rnn: Include LSTM/GRU/RNN layers
        include_attention: Include MultiheadAttention layers
    """
    global bn_fuse
    if quant_config and isinstance(quant_config, dict):
        bn_fuse = quant_config.get('bn_fuse', False)
        # Allow overriding from config
        include_rnn = quant_config.get('include_rnn', include_rnn)
        include_attention = quant_config.get('include_attention', include_attention)

    def condition(name, layer):
        result = False

        # BatchNorm layers (for Conv+BN fusion)
        if isinstance(layer, (BatchNorm1d, BatchNorm2d)):
            result = bn_fuse

        # Linear layers
        elif isinstance(layer, Linear):
            # When include_attention is True, skip Linear layers inside MHA
            # These are internal (out_proj, etc.) and MHA is quantized as a whole
            if include_attention and name in _mha_internal_paths:
                result = False
            else:
                result = include_linear

        # Convolutional layers (Conv1d, Conv2d, Conv3d)
        elif isinstance(layer, _ConvNd):
            if include_conv:
                if include_groups or layer.groups <= 1:
                    if include_pointwise or not all(k == 1 for k in layer.kernel_size):
                        result = True

        # RNN layers (LSTM, GRU, RNN)
        elif include_rnn and isinstance(layer, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN)):
            result = True

        # MultiheadAttention layers
        elif include_attention and isinstance(layer, torch.nn.MultiheadAttention):
            result = True

        return result

    return condition


def skip_module_condition(match_modules=None, match_modules_names=None, include_matching_modules=False):
    """
    If a module (module name) is in modules (modules_names):
        include layer if include_matching_modules, exclude all others
        exclude layer if not include_matching_modules, include others
    Use case 1: Skip a set of sensitive layers - set include_matching_modules=False
    Use case 2: Include a set of large layers - set include_matching_modules=True
    """
    def condition(n, l):
        if match_modules:
            if l in match_modules:
                return include_matching_modules
        if match_modules_names:
            if n in match_modules_names:
                return include_matching_modules
        return not include_matching_modules
    return condition


def chain_conditions(conditions, and_chain=True):
    def condition(n, l):
        if and_chain:
            return all(cond(n, l) for cond in conditions)
        return any(cond(n, l) for cond in conditions)

    return condition


class DefaultFlatGetter(LayersGetter):
    def __init__(self, include_conv=True, include_linear=False, include_groups=False, include_pointwise=True,
                 include_first=False, remove_last=True, include_rnn=True, include_attention=True, quant_config=None):
        self.include_first = include_first
        self.remove_last = remove_last

        super().__init__(base_condition(quant_config, include_linear=include_linear,
                                        include_conv=include_conv,
                                        include_groups=include_groups,
                                        include_pointwise=include_pointwise,
                                        include_rnn=include_rnn,
                                        include_attention=include_attention))

    def get_from_model(self, model):
        # Build MHA internal paths for this model
        global _mha_internal_paths
        _mha_internal_paths = _build_mha_internal_paths(model)

        layers = super().get_from_model(model)

        # Clear global state
        _mha_internal_paths = set()

        # Remove output layer (last Linear) if remove_last is True
        # This corresponds to "output" not being in the pattern
        # Only remove if it's a Linear layer (classifier head)
        if self.remove_last and len(layers) > 0 and isinstance(layers[-1], Linear):
            del layers[-1]

        # Remove input layer (first layer) if include_first is False
        # This corresponds to "input" not being in the pattern
        #
        # IMPORTANT: Only remove the first layer if:
        #   1. include_first is False AND
        #   2. There are at least 2 layers remaining (don't leave empty list) AND
        #   3. First layer is Conv (traditional vision model pattern)
        #
        # RNN/Attention layers should NOT be removed as "input layer" - they are the
        # core computation, not a preprocessing step like first Conv in vision models.
        if not self.include_first and len(layers) > 1:
            first_layer = layers[0]
            # Only remove first layer if it's a Conv layer (vision model pattern)
            # Keep RNN/Linear/Attention as they are typically the main computation
            if isinstance(first_layer, _ConvNd):
                del layers[0]

        return layers

    def get_named_from_model(self, model):
        """Return selected layers together with their dotted module names."""
        global _mha_internal_paths
        _mha_internal_paths = _build_mha_internal_paths(model)

        named_layers = [(name, layer) for name, layer in model.named_modules()
                        if self.condition(name, layer)]

        _mha_internal_paths = set()

        if self.remove_last and named_layers and isinstance(named_layers[-1][1], Linear):
            del named_layers[-1]

        if not self.include_first and len(named_layers) > 1:
            first_layer = named_layers[0][1]
            if isinstance(first_layer, _ConvNd):
                del named_layers[0]

        return named_layers


class TorchModuleFlatGetter(DefaultFlatGetter):
    # pylint: disable=too-many-instance-attributes
    def __init__(
        self,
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
    ):
        # Set required attributes
        self.include_conv = include_conv
        self.skip_modules = skip_modules
        self.include_first = include_first
        self.include_last = include_last
        self.remove_last = remove_last
        self.include_linear = include_linear
        self.include_groups = include_groups
        self.include_rnn = include_rnn
        self.include_attention = include_attention
        self.quant_config = quant_config
        self.model_args = model_args

        # Construct the base condition using the provided function
        condition = base_condition(
            quant_config=self.quant_config,
            include_linear=self.include_linear,
            include_groups=self.include_groups,
            include_pointwise=True,
            include_rnn=self.include_rnn,
            include_attention=self.include_attention
        )

        # Apply skip_modules if any
        if self.skip_modules:
            condition = chain_conditions((condition, skip_module_condition(match_modules_names=self.skip_modules)))

        # Call superclass with the final condition
        super().__init__(
            include_linear=self.include_linear,
            include_groups=self.include_groups,
            include_pointwise=True,
            include_conv=True,
            include_first=self.include_first,
            remove_last=self.remove_last,
            include_rnn=self.include_rnn,
            include_attention=self.include_attention,
            quant_config=self.quant_config,
        )

        self.condition = condition  # Override DefaultFlatGetter's condition

    def get_from_model(self, model):
        # Parent class (DefaultFlatGetter) already handles:
        # - Removing last Linear (output layer) if remove_last=True
        # - Removing first layer (input layer) if include_first=False
        # No need to repeat those operations here.
        return super().get_from_model(model)


class GraphGetter(LayersGetter):
    """
    Fetching the layers of the model using its graph representation. This allows further ordering of the
    layers in various different views such as *computational* view or distance from outputs/inputs views.
    The *computational* view is the order in which an input will get propagated through the model
    **programmatically**. This is literally the order in which the flow is defined in the forward pass of
    the class.
    The distances are graph distances of nodes with respect to either inputs or outputs. This distance
    can be chosen to be as the longest or shortest path.
    """
    # CHANGED: added BatchNorm1d, RNN types, and MultiheadAttention to recognized layer types
    recognized_layer_types = (Linear, _ConvNd, BatchNorm1d, BatchNorm2d,
                              torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN,
                              torch.nn.MultiheadAttention)

    def __init__(self, strict_parsing=False, include_linear=False, include_groups=False,
                 include_pointwise=True, include_rnn=True, include_attention=True, trim_io=True,
                 view_type='computational', sub_view_type='shortest', match_modules=None,
                 match_modules_names=None, include_matching_modules=False):
        assert view_type in ('computational', 'distance_from_outputs', 'distance_from_inputs')
        assert sub_view_type in ('shortest', 'longest')
        self.view_type = view_type
        self.sub_view_type = sub_view_type

        self.strict_parsing = strict_parsing
        self.include_linear = include_linear
        self.include_groups = include_groups
        self.include_pointwise = include_pointwise
        self.include_rnn = include_rnn
        self.include_attention = include_attention
        self.trim_io = trim_io
        super().__init__(base_condition(None, include_linear, True, include_groups, include_pointwise,
                                        include_rnn, include_attention))
        module_matching_condition = skip_module_condition(match_modules, match_modules_names, include_matching_modules)
        self.condition = chain_conditions((self.condition, module_matching_condition))
        self._graph = None

    def get_from_model(self, model):
        try:
            graph = self.parse_model(model)
        except GraphParsingError as e:
            if self.strict_parsing:
                logger.error("Error in graph parsing and 'strict_parsing' is True")
                raise e
            logger.warning("Error in graph parsing and 'strict_parsing' is False, defaulting to FlatView")
            default_getter = DefaultFlatGetter(include_linear=self.include_linear,
                                               include_groups=self.include_groups,
                                               include_pointwise=self.include_pointwise,
                                               include_rnn=self.include_rnn,
                                               include_attention=self.include_attention)
            return default_getter.get_from_model(model)

        trim_io = int(self.trim_io)

        if self.view_type != 'computational':
            assert trim_io <= 1, "Not implemented trimming > 1 for non-computational view"

            shortest_path = self.sub_view_type == 'shortest'
            if self.view_type == 'distance_from_outputs':
                node_views = graph.distance_from_outputs_view(self.recognized_layer_types, grouped=True,
                                                              shortest_path=shortest_path, reverse=True,
                                                              include_output_nodes=True)
            else:
                node_views = graph.distance_from_inputs_view(self.recognized_layer_types, grouped=True,
                                                             shortest_path=shortest_path, reverse=False,
                                                             include_input_nodes=True)

            endpoints = set(n.native_depth for n in (graph.inputs() | graph.outputs() if trim_io == 1 else set()))
            new_node_views = []
            for nv in node_views:
                nnv = list(nv.filter(lambda n: n.native_depth not in endpoints).nodes_layer_filter(
                    self.condition).to_layers())
                if len(nnv) > 0:
                    new_node_views.append(nnv)

            logger.debug("Returning depth count %d" % len(new_node_views))
            return new_node_views

        sub_nodes = graph.nodes_layer_filter(lambda n, l: isinstance(l, self.recognized_layer_types))
        graph = graph.subgraph(sub_nodes, preserve_connectivity=True)

        for _ in range(trim_io):
            _node = len(graph)
            graph = graph.endpoints_trimmed_view()
            logger.debug("Trimming Graph I/O nodes: %d -> %d" % (_node, len(graph)))

        x = list(graph.computational_view().nodes_layer_filter(self.condition).to_layers())
        return x

    @abstractmethod
    def parse_model(self, model):
        """
        return a neutrino Graph object given a torch module
        """


class FixedGetter(LayersGetter):
    """
    Returns a pre-defined set of layers as given at construction. Since this is an unsafe operation,
    the :meth:`get_from_model` asserts if those layers belong to the model onto which the getter is
    applied.
    """
    def __init__(self, layers, condition=lambda l: l):
        super().__init__(condition)
        self.layers = cast_tuple(layers)

    def get_from_model(self, model):
        assert all(get_submodule_name(l, model) for l in self.layers)
        return list(filter(self.condition, self.layers))


class PrimitiveGetter(LayersGetter):
    """
    Get layers that came out of some optimus' :class:`Primitive` application (like all tucker decomposed layers).
    """
    def __init__(self, optimus, primitives): # pylint: disable=super-init-not-called
        self.optimus = optimus
        self.primitives = cast_tuple(primitives)

    def get_from_model(self, model):
        layers = []
        for entry in self.optimus.model_transformer.changelog:
            if entry.op['name'] in self.primitives:
                submodule_name = entry.submodule_name
                layer = get_submodule(model, submodule_name)
                layers.append(layer)
        return layers


class JITGraphGetter(GraphGetter):
    GETATTR_KIND = 'prim::GetAttr'
    PARAM_KIND = 'prim::Param'
    CONSUMING_OP = frozenset([
        'aten::addmm',  # Linear with bias
        'aten::matmul',  # Linear without bias
        'aten::linear',  # torch 1.10 linear
        'aten::_convolution',  # Convolution (covers both Conv1d and Conv2d)
        'aten::batch_norm',  # BatchNorm
        # RNN operations
        'aten::lstm',  # LSTM
        'aten::gru',  # GRU
        'aten::rnn_tanh',  # RNN with tanh
        'aten::rnn_relu',  # RNN with relu
        # Attention operations
        'aten::_native_multi_head_attention',  # Native MHA fast path (PyTorch 1.9+)
        'aten::scaled_dot_product_attention',  # SDPA (PyTorch 2.0+)
    ])
    FUNCTIONAL_OP = {
        'aten::add_': 'Add',
        'aten::add': 'Add',
    }
    CONV_NODES = (
        'aten::_convolution',  # Convolution (covers both Conv1d and Conv2d)
    )
    LINEAR_NODES = (
        'aten::addmm',  # Linear with bias
        'aten::linear',  # new aten linear op
        'aten::matmul',  # Linear without bias
    )
    RNN_NODES = (
        'aten::lstm',
        'aten::gru',
        'aten::rnn_tanh',
        'aten::rnn_relu',
    )
    ATTENTION_NODES = (
        'aten::_native_multi_head_attention',
        'aten::scaled_dot_product_attention',
    )

    # Default fallback shape for standard vision models (backward compatible)
    DEFAULT_IMAGE_SHAPE = (1, 3, 320, 320)

    def __init__(self, strict_parsing=False, include_linear=False, include_groups=False,
                 include_pointwise=True, include_rnn=True, include_attention=True, trim_io=True,
                 view_type='computational', sub_view_type='shortest', match_modules=None,
                 match_modules_names=None, include_matching_modules=False, model_args=None):

        self.model_args = model_args
        super().__init__(strict_parsing=strict_parsing, include_linear=include_linear, include_groups=include_groups,
                 include_pointwise=include_pointwise, include_rnn=include_rnn, include_attention=include_attention,
                 trim_io=trim_io, view_type=view_type, sub_view_type=sub_view_type,
                 match_modules=match_modules, match_modules_names=match_modules_names,
                 include_matching_modules=include_matching_modules)

    @staticmethod
    def _has_multihead_attention(model: torch.nn.Module) -> bool:
        """Check if model contains any MultiheadAttention layers."""
        for module in model.modules():
            if isinstance(module, torch.nn.MultiheadAttention):
                return True
        return False

    @staticmethod
    def _infer_model_args(model, device):
        """
        Attempt to infer a suitable dummy input shape from the model's first
        Conv, Linear, RNN, or Attention layer. Returns a tuple of tensors to be used as model_args
        for JIT tracing.

        Priority order:
          0. model._neutrino_model_args  — set by ModelAdapter when user provides model_args
          1. Conv2d(in_channels=C, ...) → (1, C, 320, 320)  [standard image]
          2. Conv1d(in_channels=C, ...) → (1, C, 320)        [1D signal / time series]
          3. RNN(input_size=I, ...)     → (1, 64, I) or (64, 1, I)  [sequence model]
          4. MultiheadAttention(embed_dim=E, ...) → (seq_len, 1, E) or (1, seq_len, E)  [transformer]
          5. Linear(in_features=F, ...) → try (1, F) first, then 3D candidates
          6. fallback                   → (1, 3, 320, 320)   [original default]
        """
        # --- Priority 0: user-provided model_args attached to model ---
        if hasattr(model, '_neutrino_model_args') and model._neutrino_model_args is not None:
            args = model._neutrino_model_args
            if isinstance(args, tuple):
                args = tuple(
                    a.to(device) if isinstance(a, torch.Tensor) else a
                    for a in args
                )
            elif isinstance(args, torch.Tensor):
                args = (args.to(device),)
            else:
                args = (args,)
            logger.debug("Using model._neutrino_model_args with shape(s): {}".format(
                [a.shape if isinstance(a, torch.Tensor) else type(a) for a in args]))
            return args

        first_conv2d = None
        first_conv1d = None
        first_linear = None
        first_rnn = None
        first_attention = None

        for m in model.modules():
            if first_conv2d is None and isinstance(m, torch.nn.Conv2d):
                first_conv2d = m
            elif first_conv1d is None and isinstance(m, torch.nn.Conv1d):
                first_conv1d = m
            elif first_linear is None and isinstance(m, Linear):
                first_linear = m
            elif first_rnn is None and isinstance(m, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN)):
                first_rnn = m
            elif first_attention is None and isinstance(m, torch.nn.MultiheadAttention):
                first_attention = m
            # Stop early once we have conv (most common case)
            if first_conv2d or first_conv1d:
                break

        # --- Priority 1: Conv2d (standard vision) ---
        if first_conv2d is not None:
            c_in = first_conv2d.in_channels
            logger.debug("Inferred input from Conv2d: channels={}".format(c_in))
            return (torch.rand((1, c_in, 320, 320)).to(device),)

        # --- Priority 2: Conv1d (1D signal / time series) ---
        if first_conv1d is not None:
            c_in = first_conv1d.in_channels
            logger.debug("Inferred input from Conv1d: channels={}".format(c_in))
            return (torch.rand((1, c_in, 320)).to(device),)

        # --- Priority 3: RNN (LSTM/GRU/RNN) ---
        if first_rnn is not None:
            input_size = first_rnn.input_size
            batch_first = getattr(first_rnn, 'batch_first', False)
            logger.debug("Inferred input from RNN: input_size={}, batch_first={}".format(
                input_size, batch_first))
            if batch_first:
                return (torch.rand((1, 64, input_size)).to(device),)
            else:
                return (torch.rand((64, 1, input_size)).to(device),)

        # --- Priority 4: MultiheadAttention (Transformer) ---
        if first_attention is not None:
            embed_dim = first_attention.embed_dim
            batch_first = getattr(first_attention, 'batch_first', False)
            seq_len = 64  # Default sequence length
            logger.debug("Inferred input from MultiheadAttention: embed_dim={}, batch_first={}".format(
                embed_dim, batch_first))
            if batch_first:
                # (batch, seq_len, embed_dim)
                dummy = torch.rand((1, seq_len, embed_dim)).to(device)
            else:
                # (seq_len, batch, embed_dim)
                dummy = torch.rand((seq_len, 1, embed_dim)).to(device)
            # MHA requires query, key, value - for self-attention they're the same
            return (dummy, dummy, dummy)

        # --- Priority 5: Linear-first model ---
        if first_linear is not None:
            in_f = first_linear.in_features
            logger.debug("Inferred input from Linear: in_features={}".format(in_f))

            candidates = [
                (1, in_f),  # Original: flat MLP input
            ]

            import math
            factors = []
            for c in range(1, int(math.isqrt(in_f)) + 1):
                if in_f % c == 0:
                    l = in_f // c
                    factors.append((c, l))
                    if c != l:
                        factors.append((l, c))
            factors.sort(key=lambda x: x[0])
            for c, l in factors:
                if 1 < c <= 256 and l >= 4:
                    candidates.append((1, c, l))

            for default_sl in [48, 64, 128, 320]:
                candidates.append((1, in_f, default_sl))

            model.eval()
            for shape in candidates:
                try:
                    dummy = torch.rand(shape).to(device)
                    with torch.no_grad():
                        model(dummy)
                    logger.debug("Linear-first model: shape {} accepted".format(shape))
                    return (dummy,)
                except Exception:
                    continue

            logger.warning("Linear-first model: no candidate shape worked, "
                           "using (1, {})".format(in_f))
            return (torch.rand((1, in_f)).to(device),)

        # Ultimate fallback — same as original hardcoded default
        logger.warning("Could not infer model input shape, using default (1, 3, 320, 320)")
        return (torch.rand(JITGraphGetter.DEFAULT_IMAGE_SHAPE).to(device),)

    def parse_model(self, model):
        """
        Parse the model into its graph representation.
        """
        if self._graph is not None and self._graph.model is model:
            return self._graph

        device = next(model.parameters()).device

        # Check if model contains MultiheadAttention
        has_mha = self._has_multihead_attention(model)

        if self.model_args is not None:
            args = self.model_args
            if isinstance(args, tuple):
                args = tuple(
                    a.to(device) if isinstance(a, torch.Tensor) else a
                    for a in args
                )
            elif isinstance(args, torch.Tensor):
                args = (args.to(device),)
            else:
                args = (args,)
            self.model_args = args
            logger.debug("Using user-provided model_args with shape(s): {}".format(
                [a.shape if isinstance(a, torch.Tensor) else type(a) for a in self.model_args]))
        else:
            self.model_args = self._infer_model_args(model, device)
            logger.debug("Auto-inferred model_args with shape(s): {}".format(
                [a.shape if isinstance(a, torch.Tensor) else type(a) for a in self.model_args]))

        try:
            if has_mha:
                # For MHA models, use FlatView-based parsing
                # JIT tracing doesn't work well with MHA (traces internal ops, not the module)
                logger.debug("Model contains MultiheadAttention, using FlatView-based parsing")
                nodes = self._parse_mha_model(model)
            else:
                # Standard JIT parsing for Conv/Linear/RNN models (unchanged behavior)
                nodes = self.parse_jit(model, self.model_args)
        except Exception as e:
            raise GraphParsingError(
                "Error was raised while parsing:\n{}".format(e)
            ) from e

        graph = Graph(nodes, model)
        self._graph = graph
        return graph

    def _parse_mha_model(self, model):
        """
        Parse a model containing MultiheadAttention using FlatView.

        JIT tracing doesn't work well with MHA because it traces internal operations
        (like out_proj) rather than the MHA module itself. This method uses FlatView
        which properly identifies MHA as a single module.

        This method is ONLY called for models containing MHA.
        """
        # Build MHA internal paths to exclude
        global _mha_internal_paths
        _mha_internal_paths = _build_mha_internal_paths(model)

        # Get layers using flat getter
        flat_getter = DefaultFlatGetter(
            include_conv=True,
            include_linear=self.include_linear,
            include_groups=self.include_groups,
            include_pointwise=self.include_pointwise,
            include_rnn=self.include_rnn,
            include_attention=self.include_attention,
            include_first=True,
            remove_last=False,
            quant_config=None
        )

        layers = flat_getter.get_from_model(model)

        # Clear global state
        _mha_internal_paths = set()

        # Create nodes
        nodes = []
        for idx, layer in enumerate(layers):
            layer_name = get_submodule_name(layer, model)
            if layer_name is None:
                logger.warning(f"Skipping layer {type(layer).__name__}: not found in model")
                continue

            node = Node(layer, native_depth=idx * 100, target=layer_name)
            nodes.append(node)

        # Connect nodes sequentially
        for i in range(1, len(nodes)):
            nodes[i].add_input(nodes[i-1])

        logger.debug(f"FlatView parsing found {len(nodes)} layers for MHA model")
        return nodes

    @staticmethod
    def _trace_with_flat_outputs(model, model_args):
        """Trace ``model`` with its (possibly nested dict/list/tuple) output flattened to a tuple of tensors."""
        def flatten(out):
            if isinstance(out, torch.Tensor):
                return [out]
            if isinstance(out, dict):
                out = out.values()
            if isinstance(out, (list, tuple)) or hasattr(out, "__iter__") and not isinstance(out, (str, bytes)):
                return [t for o in out for t in flatten(o)]
            return []

        original_forward = model.forward
        had_instance_forward = "forward" in model.__dict__
        model.forward = lambda *args, **kwargs: tuple(flatten(original_forward(*args, **kwargs)))
        try:
            return torch.jit.trace(model, example_inputs=model_args)
        finally:
            if had_instance_forward:
                model.forward = original_forward
            else:
                del model.forward

    def parse_jit(self, model, model_args):
        """
        Parse model using JIT tracing.

        This method is ONLY called for models WITHOUT MultiheadAttention.
        For MHA models, _parse_mha_model is used instead.
        """
        logger.debug("Parsing model torch graph")

        try:
            try:
                trace = torch.jit.trace(model, example_inputs=model_args)
            except RuntimeError as e:
                # Outputs such as {"boxes": Tensor, "feats": [Tensor, ...]} are not traceable; retry with the
                # output flattened to a tuple of tensors (the traced operations are unchanged).
                logger.debug("Tracing with the original outputs failed ({}); retrying with flattened outputs"
                             .format(str(e).splitlines()[-1] if str(e) else type(e).__name__))
                trace = self._trace_with_flat_outputs(model, model_args)
            graph = trace.graph
            torch._C._jit_pass_inline(graph)
        except RuntimeError as e:
            logger.info(
                "NOTE: Torch JIT Tracing Failed. Cannot perform Graph Parsing of the model. Check the I/O "
                "format here: https://pytorch.org/docs/stable/generated/torch.jit.trace.html")
            logger.warning('torch.jit error {}'.format(e))
            raise e

        w_nodes_to_scope = {}
        for node in graph.nodes():
            if node.kind() == self.GETATTR_KIND and node.s('name') == 'weight':
                n = node
                s = ''
                n = n.input().node()
                while n.kind() != self.PARAM_KIND:
                    s = n.s('name') + '.' + s
                    n = n.input().node()
                if len(s) == 0:
                    raise RuntimeError
                w_nodes_to_scope[node] = s[:-1]

        working_nodes_tape = []
        scope_nodes_tape = []
        uniques = {}

        def traverse(node):
            on_tape = False
            nk = node.kind()
            if nk in self.CONSUMING_OP or nk in self.FUNCTIONAL_OP:
                try:
                    # Handle nodes with multiple outputs (e.g., LSTM returns output, h_n, c_n)
                    # Use outputs() to get all outputs, then take the first one's unique ID
                    outputs = list(node.outputs())
                    if len(outputs) == 1:
                        uid = outputs[0].unique()
                    elif len(outputs) > 1:
                        # For multi-output nodes (like LSTM/GRU/RNN/MHA), use first output
                        uid = outputs[0].unique()
                    else:
                        raise RuntimeError(f"Node {nk} has no outputs")
                except RuntimeError as e:
                    logger.error("Error getting output unique ID for node kind: %s", nk)
                    raise e
                if uid in uniques:
                    if len(working_nodes_tape) > 0:
                        working_nodes_tape[-1].add_input(uniques[uid])
                    return

                neutrino_node = Node(None if nk in self.CONSUMING_OP else self.FUNCTIONAL_OP[nk], uid, target=None)
                assert neutrino_node.native_depth not in uniques
                uniques[neutrino_node.native_depth] = neutrino_node
                if len(working_nodes_tape) > 0:
                    working_nodes_tape[-1].add_input(neutrino_node)
                working_nodes_tape.append(neutrino_node)
                on_tape = True

                if nk in self.CONSUMING_OP:
                    scope_nodes_tape.append(neutrino_node)

            elif node in w_nodes_to_scope:
                getattr_chain = w_nodes_to_scope[node].split('.')
                layer = model
                for getter_string in getattr_chain:
                    layer = getattr(layer, getter_string)
                try:
                    scope_nodes_tape[-1].layer = layer
                    scope_nodes_tape[-1].attributes['target'] = w_nodes_to_scope[node]
                except IndexError:
                    logger.warning(
                        "Picked up a 'weight' node of torch layer {} that is not consumed".format(layer) + \
                        " by a known operator")

            for n in node.inputs():
                traverse(n.node())
            if on_tape:
                tape_node = working_nodes_tape.pop()
                assert tape_node is neutrino_node
                if nk in self.CONSUMING_OP:
                    tape_node = scope_nodes_tape.pop()
                    assert tape_node is neutrino_node

        for n in graph.outputs():
            traverse(n.node())

        neutrino_nodes = list(uniques.values())

        # Remove unconnected FUNCTIONAL_OP nodes
        for n in neutrino_nodes.copy():
            if n.layer in self.FUNCTIONAL_OP.values():
                if len(n._inputs) == 0 and len(n._outputs) == 0:
                    del neutrino_nodes[neutrino_nodes.index(n)]
        return neutrino_nodes
