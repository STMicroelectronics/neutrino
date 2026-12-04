###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Regression tests for input/output layer detection.

The old detection compared layers by type and shape, so any layer that merely looked like the
first or last layer was treated as one. These tests build models whose layers deliberately look
alike (any depth, any layer type) and check that only the real endpoints receive the
input_layer_*/output_layer_* bits.
"""

import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from neutrino import ModelAdapter
from neutrino.core.optimus import (
    LayerOperator,
    OptimusExecutor,
    compare_layers,
    layer_in_graph,
    layer_is_graph_endpoint,
)
from neutrino.primitives.quantization.algorithms.qat import QATConv2D, QATLinear
from neutrino.primitives.quantization.algorithms.qat.qat_conv1d import QATConv1D

IO_CFG = {
    'input_layer_wbits': 2, 'input_layer_abits': 3,
    'output_layer_wbits': 16, 'output_layer_abits': 12,
}
DEFAULT = (4, 4)
IN_BITS = (2, 3)
OUT_BITS = (16, 12)


class _StubPrimitive:
    def transform_layer(self, layer, bn_layer):
        return layer, None


class _StubOptimus:
    def __init__(self, config):
        self.config = config
        self.model_transformer = None

    def make_primitive(self, operator, dryrun=False):
        return _StubPrimitive()


def _node(layer):
    return SimpleNamespace(layer=layer)


def _executor(tmp_path, config):
    cfg = {
        'mapping_json_path': str(tmp_path / 'mapping.json'),
        'bitwidth_json_path': str(tmp_path / 'bitwidths.json'),
    }
    cfg.update(config)
    return OptimusExecutor(_StubOptimus(cfg))


def _bits_per_layer(tmp_path, layers, inputs=None, outputs=None, config=None):
    """Run resolve_operator on every layer; returns [(wbits, abits)] in layer order."""
    model = nn.Sequential(*layers)
    executor = _executor(tmp_path, IO_CFG if config is None else config)
    inputs = [layers[0]] if inputs is None else inputs
    outputs = [layers[-1]] if outputs is None else outputs
    result = []
    for layer in layers:
        op = LayerOperator(layer, 'qat', {'wbits': DEFAULT[0], 'abits': DEFAULT[1]})
        executor.resolve_operator(op, [_node(l) for l in inputs], [_node(l) for l in outputs], model=model)
        result.append((op.params['wbits'], op.params['abits']))
    return result


def _expected(n):
    """First layer gets input bits, last gets output bits, everything else stays default."""
    if n == 1:
        return [IN_BITS]
    return [IN_BITS] + [DEFAULT] * (n - 2) + [OUT_BITS]


# =============================================================================
# Every layer type: a lookalike must not be an endpoint
# =============================================================================

LAYER_FACTORIES = {
    'linear': lambda: nn.Linear(8, 8),
    'linear_no_bias': lambda: nn.Linear(8, 8, bias=False),
    'conv1d': lambda: nn.Conv1d(4, 4, 3, padding=1),
    'conv2d': lambda: nn.Conv2d(4, 4, 3, padding=1),
    'conv2d_strided': lambda: nn.Conv2d(4, 8, 3, stride=2),
    'lstm': lambda: nn.LSTM(4, 8),
    'gru': lambda: nn.GRU(4, 8),
    'rnn': lambda: nn.RNN(4, 8),
    'mha': lambda: nn.MultiheadAttention(8, 2),
}


class TestLookalikesAcrossLayerTypes:

    @pytest.mark.unit
    @pytest.mark.parametrize('kind', LAYER_FACTORIES)
    def test_shape_based_matching_cannot_tell_twins_apart(self, kind):
        """Documents the hazard: compare_layers (and layer_in_graph) treat twins as the same layer."""
        a, b = LAYER_FACTORIES[kind](), LAYER_FACTORIES[kind]()
        assert compare_layers(a, b)
        assert layer_in_graph(b, [_node(a)], [])

    @pytest.mark.unit
    @pytest.mark.parametrize('kind', LAYER_FACTORIES)
    def test_twin_is_not_an_endpoint(self, kind):
        a, b = LAYER_FACTORIES[kind](), LAYER_FACTORIES[kind]()
        assert not layer_is_graph_endpoint(b, [_node(a)])

    @pytest.mark.unit
    @pytest.mark.parametrize('kind', LAYER_FACTORIES)
    def test_the_real_endpoint_is_matched(self, kind):
        a = LAYER_FACTORIES[kind]()
        assert layer_is_graph_endpoint(a, [_node(a)])

    @pytest.mark.unit
    @pytest.mark.parametrize('kind', LAYER_FACTORIES)
    def test_twin_keeps_default_bits(self, kind, tmp_path):
        layers = [LAYER_FACTORIES[kind]() for _ in range(3)]
        assert _bits_per_layer(tmp_path, layers) == _expected(3)


# =============================================================================
# Any depth
# =============================================================================

class TestAnyDepth:

    @pytest.mark.unit
    @pytest.mark.parametrize('depth', [1, 2, 3, 4, 5, 8, 16])
    def test_identical_layers(self, depth, tmp_path):
        layers = [nn.Linear(8, 8) for _ in range(depth)]
        assert _bits_per_layer(tmp_path, layers) == _expected(depth)

    @pytest.mark.unit
    def test_two_layer_model_gives_each_layer_its_own_bits(self, tmp_path):
        layers = [nn.Linear(8, 8), nn.Linear(8, 8)]
        assert _bits_per_layer(tmp_path, layers) == [IN_BITS, OUT_BITS]

    @pytest.mark.unit
    @pytest.mark.parametrize('depth', [2, 3, 6])
    def test_no_config_leaves_lookalikes_at_default(self, depth, tmp_path):
        """Unset IO overrides preserve the configured default bits at every depth."""
        layers = [nn.Linear(8, 8) for _ in range(depth)]
        got = _bits_per_layer(tmp_path, layers, config={})
        assert got == [DEFAULT] * depth

    @pytest.mark.unit
    @pytest.mark.parametrize('seed', range(40))
    def test_random_mlps_with_colliding_shapes(self, seed, tmp_path):
        """Widths drawn from a tiny set force frequent shape collisions between endpoints and the middle."""
        rng = random.Random(seed)
        depth = rng.randint(1, 9)
        widths = [rng.choice([4, 8]) for _ in range(depth + 1)]
        layers = [nn.Linear(widths[i], widths[i + 1]) for i in range(depth)]
        assert _bits_per_layer(tmp_path, layers) == _expected(depth)

    @pytest.mark.unit
    @pytest.mark.parametrize('seed', range(20))
    def test_random_conv_stacks_with_colliding_shapes(self, seed, tmp_path):
        rng = random.Random(seed)
        depth = rng.randint(2, 7)
        channels = [rng.choice([4, 8]) for _ in range(depth + 1)]
        kernel = rng.choice([1, 3])
        layers = [nn.Conv2d(channels[i], channels[i + 1], kernel) for i in range(depth)]
        assert _bits_per_layer(tmp_path, layers) == _expected(depth)


# =============================================================================
# Graph topologies
# =============================================================================

class TestTopologies:

    @pytest.mark.unit
    def test_two_input_branches(self, tmp_path):
        a, b, mid, out = (nn.Linear(8, 8) for _ in range(4))
        got = _bits_per_layer(tmp_path, [a, b, mid, out], inputs=[a, b], outputs=[out])
        assert got == [IN_BITS, IN_BITS, DEFAULT, OUT_BITS]

    @pytest.mark.unit
    def test_two_output_heads(self, tmp_path):
        inp, mid, head1, head2 = (nn.Linear(8, 8) for _ in range(4))
        got = _bits_per_layer(tmp_path, [inp, mid, head1, head2], inputs=[inp], outputs=[head1, head2])
        assert got == [IN_BITS, DEFAULT, OUT_BITS, OUT_BITS]

    @pytest.mark.unit
    def test_endpoint_and_lookalike_in_different_positions(self, tmp_path):
        """Output layer is declared first in the list; positions in the operator list must not matter."""
        inp, mid, out = (nn.Linear(8, 8) for _ in range(3))
        model = nn.Sequential(inp, mid, out)
        executor = _executor(tmp_path, IO_CFG)
        got = {}
        for name, layer in (('out', out), ('mid', mid), ('inp', inp)):
            op = LayerOperator(layer, 'qat', {'wbits': 4, 'abits': 4})
            executor.resolve_operator(op, [_node(inp)], [_node(out)], model=model)
            got[name] = (op.params['wbits'], op.params['abits'])
        assert got == {'out': OUT_BITS, 'mid': DEFAULT, 'inp': IN_BITS}

    @pytest.mark.unit
    def test_graph_nodes_that_are_not_modules_are_ignored(self, tmp_path):
        inp, mid, out = (nn.Linear(8, 8) for _ in range(3))
        model = nn.Sequential(inp, mid, out)
        executor = _executor(tmp_path, IO_CFG)
        op = LayerOperator(mid, 'qat', {'wbits': 4, 'abits': 4})
        executor.resolve_operator(
            op, [SimpleNamespace(layer='add'), _node(inp)], [_node(out), SimpleNamespace(layer=None)], model=model)
        assert (op.params['wbits'], op.params['abits']) == DEFAULT

    @pytest.mark.unit
    def test_deep_copy_of_endpoint_is_not_the_endpoint(self, tmp_path):
        """A copied model must be re-parsed; stale graph nodes must not match the copy's layers."""
        import copy
        inp, out = nn.Linear(8, 8), nn.Linear(8, 8)
        stale_input = copy.deepcopy(inp)
        assert not layer_is_graph_endpoint(inp, [_node(stale_input)])


# =============================================================================
# Real quantize pipeline on models made of lookalike layers
# =============================================================================

def _qat_bits(model):
    kinds = (QATConv2D, QATConv1D, QATLinear)
    return [(m.wbits, m.abits) for m in model.modules() if isinstance(m, kinds)]


def _mlp(depth):
    layers = []
    for i in range(depth):
        layers.append(nn.Linear(8, 8))
        if i < depth - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _conv2d_stack(depth):
    layers = []
    for i in range(depth):
        layers.append(nn.Conv2d(4, 4, 3, padding=1))
        if i < depth - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _conv1d_stack(depth):
    layers = []
    for i in range(depth):
        layers.append(nn.Conv1d(4, 4, 3, padding=1))
        if i < depth - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


PIPELINE_CASES = [
    ('mlp', _mlp, (torch.rand(1, 8),)),
    ('conv2d', _conv2d_stack, (torch.rand(1, 4, 8, 8),)),
    ('conv1d', _conv1d_stack, (torch.rand(1, 4, 16),)),
]


class TestPipelineWithLookalikeLayers:

    @staticmethod
    def _cfg(tmp_path, **extra):
        cfg = {
            'pattern': 'conv|linear|input|output', 'bn_fuse': False,
            'img_size': 8, 'wbits': DEFAULT[0], 'abits': DEFAULT[1],
            'onnx_mapping_dir': str(tmp_path),
        }
        cfg.update(extra)
        return cfg

    @pytest.mark.integration
    @pytest.mark.parametrize('name,factory,model_args', PIPELINE_CASES, ids=[c[0] for c in PIPELINE_CASES])
    @pytest.mark.parametrize('depth', [2, 3, 5])
    def test_only_real_endpoints_get_io_bits(self, name, factory, model_args, depth, tmp_path):
        adapter = ModelAdapter(factory(depth), config_dict=self._cfg(tmp_path, **IO_CFG))
        qm = adapter.quantize(model_args=model_args)
        assert _qat_bits(qm) == _expected(depth)

    @pytest.mark.integration
    @pytest.mark.parametrize('name,factory,model_args', PIPELINE_CASES, ids=[c[0] for c in PIPELINE_CASES])
    def test_unset_io_bits_preserve_configured_defaults(self, name, factory, model_args, tmp_path):
        adapter = ModelAdapter(factory(4), config_dict=self._cfg(tmp_path))
        qm = adapter.quantize(model_args=model_args)
        assert _qat_bits(qm) == [DEFAULT] * 4

    @pytest.mark.integration
    def test_only_input_configured_leaves_output_lookalike_alone(self, tmp_path):
        adapter = ModelAdapter(_mlp(3), config_dict=self._cfg(
            tmp_path, input_layer_wbits=2, input_layer_abits=3))
        qm = adapter.quantize(model_args=(torch.rand(1, 8),))
        assert _qat_bits(qm) == [(2, 3), DEFAULT, DEFAULT]

    @pytest.mark.integration
    def test_only_output_configured_leaves_input_lookalike_alone(self, tmp_path):
        adapter = ModelAdapter(_mlp(3), config_dict=self._cfg(
            tmp_path, output_layer_wbits=16, output_layer_abits=12))
        qm = adapter.quantize(model_args=(torch.rand(1, 8),))
        assert _qat_bits(qm) == [DEFAULT, DEFAULT, OUT_BITS]
