###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Tests for the input/output layer bitwidth config:

    input_layer_wbits / input_layer_abits
    output_layer_wbits / output_layer_abits

Covers config resolution, IO layer detection, JSON bitwidth tracking, the full
quantize pipeline, and the ONNX override generation that consumes the result.
"""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from neutrino import ModelAdapter
from neutrino.core.optimus import (
    LayerOperator,
    OptimusExecutor,
    layer_in_graph,
    layer_is_graph_endpoint,
)
from neutrino.export.get_override_config import (
    bits_to_quant_str,
    get_override_config_dict,
    load_layer_abits,
    load_layer_map,
)
from neutrino.primitives.quantization.algorithms.qat import QATConv2D, QATLinear


# =============================================================================
# Helpers
# =============================================================================

class _StubPrimitive:
    def transform_layer(self, layer, bn_layer):
        return layer, None


class _StubOptimus:
    """Minimal Optimus stand-in that records the params each primitive was built with."""

    def __init__(self, config=None):
        self.config = config if config is not None else {}
        self.model_transformer = None
        self.made = []

    def make_primitive(self, operator, dryrun=False):
        self.made.append(dict(operator.params))
        return _StubPrimitive()


def _node(layer):
    return SimpleNamespace(layer=layer)


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _linear_stack(n=3):
    """n identical Linear(8, 8) layers; equal shapes are the point of these models."""
    layers = []
    for i in range(n):
        layers.append(nn.Linear(8, 8))
        if i < n - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _conv_model():
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(8, 4),
    )


@pytest.fixture
def executor_env(tmp_path):
    """Returns a factory building (executor, stub_optimus, model, layers, bitwidth_path)."""
    mapping_path = tmp_path / 'mapping.json'
    bitwidth_path = tmp_path / 'bitwidths.json'

    def make(config=None, mapping=None):
        cfg = {
            'mapping_json_path': str(mapping_path),
            'bitwidth_json_path': str(bitwidth_path),
        }
        cfg.update(config or {})
        model = _linear_stack(3)
        layers = [model[0], model[2], model[4]]
        mapping_path.write_text(json.dumps(
            mapping if mapping is not None else {'0': '/0/Gemm', '2': '/2/Gemm', '4': '/4/Gemm'}))
        optimus = _StubOptimus(cfg)
        executor = OptimusExecutor(optimus)
        return executor, optimus, model, layers, bitwidth_path

    return make


def _resolve(executor, layer, model, first, last, wbits=4, abits=4):
    op = LayerOperator(layer, 'qat', {'wbits': wbits, 'abits': abits})
    executor.resolve_operator(op, [_node(first)], [_node(last)], model=model)
    return op


def _qat_bits(model):
    return [(m.wbits, m.abits) for m in model.modules() if isinstance(m, (QATConv2D, QATLinear))]


def _cfg(tmp_path, **extra):
    cfg = {
        'pattern': 'conv|linear|input|output', 'bn_fuse': False,
        'img_size': 32, 'wbits': 4, 'abits': 4,
        'onnx_mapping_dir': str(tmp_path),
    }
    cfg.update(extra)
    return cfg


def _bitwidth_json(tmp_path):
    with open(tmp_path / 'onnx_bitwidths.json') as f:
        return json.load(f)


def _entry(wbits, abits, **overrides):
    entry = {
        'wbits': wbits, 'abits': abits,
        'weight_polarity': 'bipolar', 'weight_channel_quant': False,
        'act_polarity': 'bipolar', 'act_symmetric': True,
        'quantization_type': {
            'weights': 'scale_offset', 'activations': 'scale_offset', 'qmn_rounding': 'mse',
        },
    }
    entry.update(overrides)
    return entry


def _mapped_bits(mapping):
    return {
        name: (entry.get('wbits'), entry.get('abits')) if isinstance(entry, dict) else (entry, None)
        for name, entry in mapping.items()
    }


# =============================================================================
# Config resolution
# =============================================================================

class TestGetIOBits:

    @pytest.mark.unit
    @pytest.mark.parametrize('kind', ['wbits', 'abits'])
    def test_input_role_uses_input_key(self, kind):
        ex = OptimusExecutor(_StubOptimus(), config={f'input_layer_{kind}': 2, f'output_layer_{kind}': 16})
        assert ex._get_io_bits(kind, is_input=True, is_output=False) == 2

    @pytest.mark.unit
    @pytest.mark.parametrize('kind', ['wbits', 'abits'])
    def test_output_role_uses_output_key(self, kind):
        ex = OptimusExecutor(_StubOptimus(), config={f'input_layer_{kind}': 2, f'output_layer_{kind}': 16})
        assert ex._get_io_bits(kind, is_input=False, is_output=True) == 16

    @pytest.mark.unit
    def test_shared_io_keys_are_ignored(self):
        ex = OptimusExecutor(_StubOptimus(), config={'io_wbits': 8, 'io_abits': 16})
        for kind in ('wbits', 'abits'):
            assert ex._get_io_bits(kind, True, False) is None
            assert ex._get_io_bits(kind, False, True) is None

    @pytest.mark.unit
    def test_wbits_and_abits_are_independent(self):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': 2})
        assert ex._get_io_bits('wbits', True, False) == 2
        assert ex._get_io_bits('abits', True, False) is None

    @pytest.mark.unit
    def test_no_config_returns_none(self):
        ex = OptimusExecutor(_StubOptimus(), config={})
        assert ex._get_io_bits('wbits', True, True) is None

    @pytest.mark.unit
    def test_layer_that_is_both_roles_prefers_input_key(self):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': 2, 'output_layer_wbits': 8})
        assert ex._get_io_bits('wbits', True, True) == 2

    @pytest.mark.unit
    def test_both_roles_falls_through_to_output_key(self):
        ex = OptimusExecutor(_StubOptimus(), config={'output_layer_wbits': 8})
        assert ex._get_io_bits('wbits', True, True) == 8

    @pytest.mark.unit
    def test_non_io_layer_gets_no_bits(self):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': 2, 'output_layer_wbits': 8})
        assert ex._get_io_bits('wbits', False, False) is None

    @pytest.mark.unit
    def test_values_are_returned_as_int(self):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': np.int64(2)})
        value = ex._get_io_bits('wbits', True, False)
        assert value == 2 and type(value) is int

    @pytest.mark.unit
    def test_falls_back_to_optimus_config(self):
        ex = OptimusExecutor(_StubOptimus({'input_layer_wbits': 2}), config={'unrelated': 1})
        assert ex._get_io_bits('wbits', True, False) == 2

    @pytest.mark.unit
    def test_executor_config_beats_optimus_config(self):
        ex = OptimusExecutor(_StubOptimus({'input_layer_wbits': 2}), config={'input_layer_wbits': 4})
        assert ex._get_io_bits('wbits', True, False) == 4


class TestConfigInheritance:

    @pytest.mark.unit
    def test_executor_inherits_optimus_config(self):
        ex = OptimusExecutor(_StubOptimus({'input_layer_wbits': 2}))
        assert ex.config['input_layer_wbits'] == 2

    @pytest.mark.unit
    def test_explicit_config_wins_over_optimus_config(self):
        ex = OptimusExecutor(_StubOptimus({'a': 1}), config={'b': 2})
        assert 'b' in ex.config and 'a' not in ex.config

    @pytest.mark.unit
    def test_non_dict_optimus_config_is_ignored(self):
        class Odd:
            config = object()
        assert OptimusExecutor(Odd()).config == {}

    @pytest.mark.unit
    def test_optimus_without_config_attribute(self):
        assert OptimusExecutor(object()).config == {}

    @pytest.mark.unit
    def test_inherited_paths_are_used(self, tmp_path):
        cfg = {'mapping_json_path': str(tmp_path / 'm.json'), 'bitwidth_json_path': str(tmp_path / 'b.json')}
        ex = OptimusExecutor(_StubOptimus(cfg))
        assert ex.bitwidth_json_path == cfg['bitwidth_json_path']
        assert ex.mapping_json_path == cfg['mapping_json_path']


class TestConfigValidation:

    @pytest.mark.unit
    @pytest.mark.parametrize('key', OptimusExecutor.IO_BIT_KEYS)
    @pytest.mark.parametrize('bad', [0, -1, 2.5, '8', True, [8]])
    def test_invalid_values_rejected(self, key, bad):
        with pytest.raises(ValueError, match=key):
            OptimusExecutor(_StubOptimus(), config={key: bad})

    @pytest.mark.unit
    @pytest.mark.parametrize('key', OptimusExecutor.IO_BIT_KEYS)
    @pytest.mark.parametrize('good', [1, 2, 4, 8, 16, np.int32(8)])
    def test_valid_values_accepted(self, key, good):
        OptimusExecutor(_StubOptimus(), config={key: good})

    @pytest.mark.unit
    def test_none_means_unset(self):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': None})
        assert ex._get_io_bits('wbits', True, False) is None

    @pytest.mark.unit
    def test_invalid_value_in_optimus_config_rejected(self):
        with pytest.raises(ValueError):
            OptimusExecutor(_StubOptimus({'output_layer_abits': 0}))

    @pytest.mark.unit
    def test_all_four_keys_are_known(self):
        assert set(OptimusExecutor.IO_BIT_KEYS) == {
            'input_layer_wbits', 'input_layer_abits',
            'output_layer_wbits', 'output_layer_abits',
        }


# =============================================================================
# IO layer detection
# =============================================================================

class TestLayerIsGraphEndpoint:

    @pytest.mark.unit
    def test_same_instance_matches(self):
        layer = nn.Linear(8, 8)
        assert layer_is_graph_endpoint(layer, [_node(layer)])

    @pytest.mark.unit
    def test_equal_shape_different_instance_does_not_match(self):
        a, b = nn.Linear(8, 8), nn.Linear(8, 8)
        assert not layer_is_graph_endpoint(b, [_node(a)])

    @pytest.mark.unit
    def test_legacy_fuzzy_match_would_have_matched(self):
        """Documents why identity matching is used: the shape-based helper cannot tell twins apart."""
        a, b = nn.Linear(8, 8), nn.Linear(8, 8)
        assert layer_in_graph(b, [_node(a)], [])

    @pytest.mark.unit
    def test_empty_nodes(self):
        assert not layer_is_graph_endpoint(nn.Linear(8, 8), [])

    @pytest.mark.unit
    def test_nodes_without_module_are_skipped(self):
        layer = nn.Linear(8, 8)
        nodes = [SimpleNamespace(layer='add'), SimpleNamespace(layer=None), _node(layer)]
        assert layer_is_graph_endpoint(layer, nodes)
        assert not layer_is_graph_endpoint(layer, nodes[:2])

    @pytest.mark.unit
    def test_matches_any_of_multiple_nodes(self):
        a, b = nn.Linear(8, 8), nn.Linear(8, 8)
        assert layer_is_graph_endpoint(b, [_node(a), _node(b)])


# =============================================================================
# resolve_operator: params + JSON tracking
# =============================================================================

class TestResolveOperatorIOBits:

    @pytest.mark.unit
    def test_input_and_output_get_separate_bits(self, executor_env):
        ex, opt, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': 2, 'input_layer_abits': 4,
            'output_layer_wbits': 8, 'output_layer_abits': 16,
        })
        op_first = _resolve(ex, first, model, first, last)
        op_mid = _resolve(ex, mid, model, first, last)
        op_last = _resolve(ex, last, model, first, last)

        assert (op_first.params['wbits'], op_first.params['abits']) == (2, 4)
        assert (op_mid.params['wbits'], op_mid.params['abits']) == (4, 4)
        assert (op_last.params['wbits'], op_last.params['abits']) == (8, 16)

    @pytest.mark.unit
    def test_primitive_receives_adjusted_params(self, executor_env):
        ex, opt, model, (first, mid, last), _ = executor_env({'input_layer_wbits': 2})
        _resolve(ex, first, model, first, last)
        assert opt.made[-1]['wbits'] == 2

    @pytest.mark.unit
    def test_twin_of_input_layer_is_not_treated_as_io(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': 2, 'output_layer_wbits': 16})
        op_mid = _resolve(ex, mid, model, first, last)
        assert (op_mid.params['wbits'], op_mid.params['abits']) == (4, 4)

    @pytest.mark.unit
    def test_null_io_bits_preserve_target_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env()
        op = _resolve(ex, first, model, first, last, wbits=4, abits=2)
        assert (op.params['wbits'], op.params['abits']) == (4, 2)

    @pytest.mark.unit
    def test_legacy_rule_keeps_high_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env()
        op = _resolve(ex, last, model, first, last, wbits=16, abits=16)
        assert (op.params['wbits'], op.params['abits']) == (16, 16)

    @pytest.mark.unit
    def test_null_input_bits_preserve_explicit_per_layer_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': None,
            'input_layer_abits': None,
            'layer_quant_config': {'0': {'wbits': 2, 'abits': 2}},
        })
        op = _resolve(ex, first, model, first, last, wbits=2, abits=2)
        assert (op.params['wbits'], op.params['abits']) == (2, 2)

    @pytest.mark.unit
    def test_per_layer_bits_take_precedence_over_input_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': 2,
            'input_layer_abits': 2,
            'layer_quant_config': {'0': {'wbits': 4, 'abits': 4}},
        })
        op = _resolve(ex, first, model, first, last, wbits=4, abits=4)
        assert (op.params['wbits'], op.params['abits']) == (4, 4)

    @pytest.mark.unit
    def test_per_layer_bits_take_precedence_over_output_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({
            'output_layer_wbits': 2,
            'output_layer_abits': 2,
            'layer_quant_config': {'4': {'wbits': 8, 'abits': 8}},
        })
        op = _resolve(ex, last, model, first, last, wbits=8, abits=8)
        assert (op.params['wbits'], op.params['abits']) == (8, 8)

    @pytest.mark.unit
    @pytest.mark.parametrize(('entry', 'expected'), [
        ({'abits': 6}, (2, 6)),
        ({'wbits': 6}, (6, 3)),
        ({'weight_polarity': 'unipolar'}, (2, 3)),
    ])
    def test_io_bits_fill_bits_missing_from_listed_io_layer(self, executor_env, entry, expected):
        ex, _, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': 2,
            'input_layer_abits': 3,
            'layer_quant_config': {'0': entry},
        })
        op = _resolve(ex, first, model, first, last,
                      wbits=entry.get('wbits', 4), abits=entry.get('abits', 4))
        assert (op.params['wbits'], op.params['abits']) == expected

    @pytest.mark.unit
    def test_listed_middle_layer_never_gets_io_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': 2, 'output_layer_wbits': 2,
            'layer_quant_config': {'2': {'abits': 6}},
        })
        op = _resolve(ex, mid, model, first, last, wbits=4, abits=6)
        assert (op.params['wbits'], op.params['abits']) == (4, 6)

    @pytest.mark.unit
    def test_config_may_go_below_8(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'input_layer_wbits': 2, 'input_layer_abits': 2})
        op = _resolve(ex, first, model, first, last, wbits=8, abits=8)
        assert (op.params['wbits'], op.params['abits']) == (2, 2)

    @pytest.mark.unit
    def test_config_may_go_above_target(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'output_layer_wbits': 16})
        op = _resolve(ex, last, model, first, last, wbits=4, abits=4)
        assert op.params['wbits'] == 16

    @pytest.mark.unit
    def test_partial_config_preserves_target_bits_for_the_rest(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'input_layer_wbits': 2})
        op = _resolve(ex, first, model, first, last, wbits=4, abits=4)
        assert (op.params['wbits'], op.params['abits']) == (2, 4)

    @pytest.mark.unit
    def test_shared_io_keys_have_no_effect(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'io_wbits': 2, 'io_abits': 2})
        for layer in (first, last):
            op = _resolve(ex, layer, model, first, last)
            assert (op.params['wbits'], op.params['abits']) == (4, 4)

    @pytest.mark.unit
    def test_role_key_applies_to_its_own_end_only(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'input_layer_wbits': 2})
        assert _resolve(ex, first, model, first, last).params['wbits'] == 2
        assert _resolve(ex, last, model, first, last).params['wbits'] == 4

    @pytest.mark.unit
    def test_single_layer_that_is_both_ends_prefers_input_key(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({
            'input_layer_wbits': 2, 'output_layer_wbits': 8})
        op = _resolve(ex, first, model, first, first)
        assert op.params['wbits'] == 2

    @pytest.mark.unit
    def test_multiple_output_layers_all_get_output_bits(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'output_layer_wbits': 8})
        for layer in (mid, last):
            op = LayerOperator(layer, 'qat', {'wbits': 4, 'abits': 4})
            ex.resolve_operator(op, [_node(first)], [_node(mid), _node(last)], model=model)
            assert op.params['wbits'] == 8

    @pytest.mark.unit
    def test_operator_params_are_not_shared_between_layers(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'input_layer_wbits': 2})
        shared = {'wbits': 4, 'abits': 4}
        op_first = LayerOperator(first, 'qat', dict(shared))
        op_mid = LayerOperator(mid, 'qat', dict(shared))
        ex.resolve_operator(op_first, [_node(first)], [_node(last)], model=model)
        ex.resolve_operator(op_mid, [_node(first)], [_node(last)], model=model)
        assert op_mid.params['wbits'] == 4

    @pytest.mark.unit
    def test_missing_target_params_default_to_8(self, executor_env):
        ex, _, model, (first, mid, last), _ = executor_env({'input_layer_abits': 2})
        op = LayerOperator(first, 'qat', {})
        ex.resolve_operator(op, [_node(first)], [_node(last)], model=model)
        assert (op.params['wbits'], op.params['abits']) == (8, 2)

    @pytest.mark.unit
    def test_chained_operators_do_not_reapply_io_bits(self, executor_env):
        ex, opt, model, (first, mid, last), _ = executor_env({'input_layer_wbits': 2})
        op = LayerOperator(first, 'qat', {'wbits': 4, 'abits': 4})
        op.chain(('qat', {'wbits': 4, 'abits': 4}))
        ex.resolve_operator(op, [_node(first)], [_node(last)], model=model)
        assert [p['wbits'] for p in opt.made] == [2, 4]


class TestBitwidthJSONTracking:

    @pytest.mark.unit
    def test_io_layer_with_abits_config_is_written_as_dict(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({
            'input_layer_wbits': 8, 'input_layer_abits': 16})
        _resolve(ex, first, model, first, last)
        assert json.loads(path.read_text()) == {'/0/Gemm': _entry(8, 16)}

    @pytest.mark.unit
    def test_non_io_layer_is_written_as_full_entry(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({'input_layer_abits': 16})
        _resolve(ex, mid, model, first, last)
        assert json.loads(path.read_text()) == {'/2/Gemm': _entry(4, 4)}

    @pytest.mark.unit
    def test_layer_params_and_global_defaults_fill_the_entry(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({
            'weight_channel_quant': True, 'act_symmetric': False})
        op = LayerOperator(mid, 'qat', {'wbits': 2, 'abits': 2, 'weight_polarity': 'unipolar'})
        ex.resolve_operator(op, [_node(first)], [_node(last)], model=model)
        assert json.loads(path.read_text()) == {'/2/Gemm': _entry(
            2, 2, weight_polarity='unipolar', weight_channel_quant=True, act_symmetric=False)}

    @pytest.mark.unit
    def test_io_bits_override_wbits_abits_but_keep_other_layer_params(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({
            'input_layer_wbits': 8, 'input_layer_abits': 8})
        op = LayerOperator(first, 'qat', {
            'wbits': 4, 'abits': 4, 'weight_polarity': 'unipolar', 'act_polarity': 'unipolar'})
        ex.resolve_operator(op, [_node(first)], [_node(last)], model=model)
        assert json.loads(path.read_text()) == {'/0/Gemm': _entry(
            8, 8, weight_polarity='unipolar', act_polarity='unipolar')}

    @pytest.mark.unit
    def test_io_layer_without_abits_config_tracks_effective_abits(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({'input_layer_wbits': 2})
        _resolve(ex, first, model, first, last)
        assert json.loads(path.read_text()) == {'/0/Gemm': _entry(2, 4)}

    @pytest.mark.unit
    def test_io_layer_without_overrides_tracks_effective_bits(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env()
        _resolve(ex, first, model, first, last)
        assert json.loads(path.read_text()) == {'/0/Gemm': _entry(4, 4)}

    @pytest.mark.unit
    def test_unmapped_layer_writes_nothing(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({'input_layer_abits': 16}, mapping={})
        _resolve(ex, first, model, first, last)
        assert not path.exists()

    @pytest.mark.unit
    def test_entries_accumulate_across_layers(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env({
            'input_layer_wbits': 8, 'input_layer_abits': 16,
            'output_layer_wbits': 2, 'output_layer_abits': 4})
        for layer in (first, mid, last):
            _resolve(ex, layer, model, first, last)
        assert json.loads(path.read_text()) == {
            '/0/Gemm': _entry(8, 16),
            '/2/Gemm': _entry(4, 4),
            '/4/Gemm': _entry(2, 4),
        }

    @pytest.mark.unit
    def test_rerun_updates_stale_dict_entry_with_effective_bits(self, executor_env):
        ex, _, model, (first, mid, last), path = executor_env()
        path.write_text(json.dumps({'/0/Gemm': {'wbits': 2, 'abits': 2}}))
        _resolve(ex, first, model, first, last)
        assert json.loads(path.read_text()) == {'/0/Gemm': _entry(4, 4)}


class TestUnmatchedRoleWarning:

    @pytest.mark.unit
    def test_warns_when_configured_role_never_matched(self, caplog):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': 2, 'output_layer_abits': 4})
        with caplog.at_level(logging.WARNING):
            ex._warn_unmatched_io_roles()
        assert "'input_layer_*'" in caplog.text
        assert "'output_layer_*'" in caplog.text

    @pytest.mark.unit
    def test_no_warning_when_roles_matched(self, caplog):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': 2, 'output_layer_abits': 4})
        ex._matched_io_roles = {'input', 'output'}
        with caplog.at_level(logging.WARNING):
            ex._warn_unmatched_io_roles()
        assert not _warnings(caplog)

    @pytest.mark.unit
    def test_only_the_missing_role_is_reported(self, caplog):
        ex = OptimusExecutor(_StubOptimus(), config={'input_layer_wbits': 2, 'output_layer_abits': 4})
        ex._matched_io_roles = {'input'}
        with caplog.at_level(logging.WARNING):
            ex._warn_unmatched_io_roles()
        assert "'output_layer_*'" in caplog.text
        assert "'input_layer_*'" not in caplog.text

    @pytest.mark.unit
    def test_no_warning_without_role_config(self, caplog):
        ex = OptimusExecutor(_StubOptimus(), config={'wbits': 8})
        with caplog.at_level(logging.WARNING):
            ex._warn_unmatched_io_roles()
        assert not _warnings(caplog)


# =============================================================================
# Full quantize pipeline
# =============================================================================

class TestQuantizePipeline:

    @pytest.mark.integration
    @pytest.mark.parametrize(('layer_bits', 'input_bits', 'expected_bits'), [
        (2, (None, None), 2),
        (4, (2, 2), 4),
    ])
    def test_per_layer_bits_win_over_input_bits_at_input_endpoint(
            self, tmp_path, layer_bits, input_bits, expected_bits):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path,
            wbits=8,
            abits=8,
            input_layer_wbits=input_bits[0],
            input_layer_abits=input_bits[1],
            output_layer_wbits=4,
            output_layer_abits=4,
            layer_quant_config={'0': {
                'wbits': layer_bits,
                'abits': layer_bits,
                'weight_polarity': 'bipolar',
                'weight_channel_quant': False,
                'act_polarity': 'bipolar',
                'act_symmetric': True,
            }},
        ))
        qm = adapter.quantize()

        assert _qat_bits(qm) == [(expected_bits, expected_bits), (8, 8), (4, 4)]
        first_layer_mapping = adapter.onnx_bitwidth_mapping['/0/Conv']
        assert first_layer_mapping['wbits'] == expected_bits
        assert first_layer_mapping['abits'] == expected_bits

    @pytest.mark.integration
    def test_separate_input_and_output_bits(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path,
            input_layer_wbits=8, input_layer_abits=16,
            output_layer_wbits=2, output_layer_abits=4))
        qm = adapter.quantize()

        assert _qat_bits(qm) == [(8, 16), (4, 4), (2, 4)]
        assert _mapped_bits(_bitwidth_json(tmp_path)) == {
            '/0/Conv': (8, 16), '/2/Conv': (4, 4), '/6/Gemm': (2, 4),
        }

    @pytest.mark.integration
    def test_shared_io_keys_are_ignored(self, tmp_path):
        qm = ModelAdapter(_conv_model(), config_dict=_cfg(tmp_path, io_wbits=2, io_abits=2)).quantize()
        assert _qat_bits(qm) == [(4, 4), (4, 4), (4, 4)]

    @pytest.mark.integration
    def test_partial_config(self, tmp_path):
        qm = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, input_layer_wbits=2, output_layer_abits=16)).quantize()
        assert _qat_bits(qm) == [(2, 4), (4, 4), (4, 16)]
        assert _mapped_bits(_bitwidth_json(tmp_path)) == {
            '/0/Conv': (2, 4), '/2/Conv': (4, 4), '/6/Gemm': (4, 16),
        }

    @pytest.mark.integration
    def test_no_io_keys_keeps_legacy_behaviour(self, tmp_path):
        qm = ModelAdapter(_conv_model(), config_dict=_cfg(tmp_path)).quantize()
        assert _qat_bits(qm) == [(4, 4), (4, 4), (4, 4)]
        assert _mapped_bits(_bitwidth_json(tmp_path)) == {
            '/0/Conv': (4, 4), '/2/Conv': (4, 4), '/6/Gemm': (4, 4),
        }

    @pytest.mark.integration
    def test_high_default_bits_are_not_downgraded(self, tmp_path):
        qm = ModelAdapter(_conv_model(), config_dict=_cfg(tmp_path, wbits=8, abits=16)).quantize()
        assert _qat_bits(qm) == [(8, 16), (8, 16), (8, 16)]

    @pytest.mark.integration
    def test_identically_shaped_middle_layer_is_left_alone(self, tmp_path):
        adapter = ModelAdapter(_linear_stack(3), config_dict=_cfg(
            tmp_path, input_layer_wbits=2, input_layer_abits=2,
            output_layer_wbits=16, output_layer_abits=16))
        qm = adapter.quantize(model_args=(torch.rand(1, 8),))
        assert _qat_bits(qm) == [(2, 2), (4, 4), (16, 16)]

    @pytest.mark.integration
    def test_single_layer_model_uses_input_key(self, tmp_path):
        adapter = ModelAdapter(nn.Sequential(nn.Linear(8, 4)), config_dict=_cfg(
            tmp_path, input_layer_wbits=2, input_layer_abits=2,
            output_layer_wbits=8, output_layer_abits=8))
        qm = adapter.quantize(model_args=(torch.rand(1, 8),))
        assert _qat_bits(qm) == [(2, 2)]

    @pytest.mark.integration
    def test_pattern_without_input_output_ignores_keys_and_warns(self, tmp_path, caplog):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, pattern='conv|linear', input_layer_wbits=2, output_layer_wbits=2))
        with caplog.at_level(logging.WARNING):
            qm = adapter.quantize()
        assert (2, 2) not in _qat_bits(qm)
        assert "'input_layer_*'" in caplog.text
        assert "'output_layer_*'" in caplog.text

    @pytest.mark.integration
    def test_listed_layers_are_quantized_even_if_pattern_excludes_them(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, pattern='conv',
            layer_quant_config={'0': {'wbits': 2, 'abits': 2}, '6': {'wbits': 8, 'abits': 8}}))
        qm = adapter.quantize()
        assert isinstance(qm[0], QATConv2D) and isinstance(qm[6], QATLinear)
        assert _qat_bits(qm) == [(2, 2), (4, 4), (8, 8)]

    @pytest.mark.integration
    def test_listed_io_layer_excluded_by_pattern_uses_io_bits_for_missing_keys(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, pattern='conv|linear',
            input_layer_wbits=8, input_layer_abits=8,
            output_layer_wbits=2, output_layer_abits=2,
            layer_quant_config={'0': {'wbits': 4}, '6': {'weight_polarity': 'unipolar'}}))
        qm = adapter.quantize()
        assert _qat_bits(qm) == [(4, 8), (4, 4), (2, 2)]

    @pytest.mark.integration
    def test_skip_modules_wins_over_layer_quant_config(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, pattern='conv|linear', skip_modules=['0'],
            layer_quant_config={'0': {'wbits': 2, 'abits': 2}}))
        qm = adapter.quantize()
        assert not isinstance(qm[0], QATConv2D)

    @pytest.mark.integration
    @pytest.mark.parametrize('key', ['input_layer_wbits', 'output_layer_abits', 'output_layer_wbits'])
    def test_invalid_value_fails_fast(self, tmp_path, key):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(tmp_path, **{key: 0}))
        with pytest.raises(ValueError, match=key):
            adapter.quantize()

    @pytest.mark.integration
    def test_keys_survive_pass_config(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, input_layer_wbits=2, output_layer_abits=4))
        cfg = adapter.pass_config()
        assert cfg['input_layer_wbits'] == 2 and cfg['output_layer_abits'] == 4

    @pytest.mark.integration
    def test_in_memory_mapping_contains_io_entries_after_quantize(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict=_cfg(
            tmp_path, input_layer_wbits=8, input_layer_abits=16))
        adapter.quantize()
        mapping_entry = adapter.onnx_bitwidth_mapping['/0/Conv']
        assert mapping_entry['wbits'] == 8 and mapping_entry['abits'] == 16
        assert mapping_entry['weight_channel_quant'] is False

    @pytest.mark.integration
    def test_second_quantize_with_fresh_adapter_and_cached_mapping(self, tmp_path):
        """A cached mapping from an earlier run must not hide new IO settings."""
        cfg = _cfg(tmp_path, input_layer_wbits=8, input_layer_abits=16)
        ModelAdapter(_conv_model(), config_dict=cfg).quantize()

        cfg2 = _cfg(tmp_path, input_layer_wbits=2, input_layer_abits=2)
        adapter = ModelAdapter(_conv_model(), config_dict=cfg2)
        qm = adapter.quantize()

        assert _qat_bits(qm)[0] == (2, 2)
        mapping_entry = adapter.onnx_bitwidth_mapping['/0/Conv']
        assert mapping_entry['wbits'] == 2 and mapping_entry['abits'] == 2
        assert mapping_entry['weight_channel_quant'] is False


class _OutOfOrder(nn.Module):
    """Registers layers in a different order than it calls them (like YOLO's C2f)."""

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(3, 4, 1)
        self.last = nn.Conv2d(4, 4, 1)
        self.middle = nn.Conv2d(4, 4, 1)

    def forward(self, x):
        return self.last(self.middle(self.first(x)))


class TestGeneratedBitwidthMapping:

    @pytest.mark.integration
    def test_mapping_follows_call_order(self, tmp_path):
        adapter = ModelAdapter(_OutOfOrder(), config_dict=_cfg(
            tmp_path,
            layer_quant_config={
                'first': {'wbits': 8, 'abits': 8, 'weight_polarity': 'unipolar'},
                'middle': {'wbits': 2, 'abits': 2},
            }))
        pt_to_onnx, _ = adapter.generate_onnx_bitwidth_mapping(force_regenerate=True)
        mapping = adapter.onnx_bitwidth_mapping

        onnx_nodes = list(pt_to_onnx.values())
        assert pt_to_onnx['middle'] == onnx_nodes[1] and pt_to_onnx['last'] == onnx_nodes[2]
        quantization_type = {
            'weights': 'scale_offset',
            'activations': 'scale_offset',
            'qmn_rounding': 'mse',
        }
        assert mapping[pt_to_onnx['first']] == _entry(
            8, 8, weight_polarity='unipolar', quantization_type=quantization_type)
        assert mapping[pt_to_onnx['middle']] == _entry(2, 2, quantization_type=quantization_type)
        assert mapping[pt_to_onnx['last']] == _entry(4, 4, quantization_type=quantization_type)


# =============================================================================
# ONNX override generation
# =============================================================================

def _build_qdq_pair(tmp_path):
    """Float model and matching QDQ model with a single Conv named '/0/Conv'."""
    from onnx import TensorProto, helper, numpy_helper, save

    f32 = TensorProto.FLOAT

    def scalar(name, value, dtype):
        return numpy_helper.from_array(np.array(value, dtype=dtype), name)

    weight = numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), 'w')
    x_info = helper.make_tensor_value_info('x', f32, [1, 1, 2, 2])
    y_info = helper.make_tensor_value_info('y', f32, [1, 1, 2, 2])

    float_graph = helper.make_graph(
        [helper.make_node('Conv', ['x', 'w'], ['y'], name='/0/Conv')],
        'float', [x_info], [y_info], initializer=[weight])

    qdq_nodes = [
        helper.make_node('QuantizeLinear', ['x', 'sx', 'zx'], ['x_q'], name='qx'),
        helper.make_node('DequantizeLinear', ['x_q', 'sx', 'zx'], ['x_dq'], name='dqx'),
        helper.make_node('QuantizeLinear', ['w', 'sw', 'zw'], ['w_q'], name='qw'),
        helper.make_node('DequantizeLinear', ['w_q', 'sw', 'zw'], ['w_dq'], name='dqw'),
        helper.make_node('Conv', ['x_dq', 'w_dq'], ['y_raw'], name='/0/Conv'),
        helper.make_node('QuantizeLinear', ['y_raw', 'sy', 'zy'], ['y_q'], name='qy'),
        helper.make_node('DequantizeLinear', ['y_q', 'sy', 'zy'], ['y'], name='dqy'),
    ]
    qdq_inits = [
        weight,
        scalar('sx', 0.1, np.float32), scalar('zx', 0, np.int8),
        scalar('sw', 0.2, np.float32), scalar('zw', 0, np.int8),
        scalar('sy', 0.3, np.float32), scalar('zy', 0, np.int8),
    ]
    qdq_graph = helper.make_graph(qdq_nodes, 'qdq', [x_info], [y_info], initializer=qdq_inits)

    float_path = str(tmp_path / 'float.onnx')
    qdq_path = str(tmp_path / 'qdq.onnx')
    save(helper.make_model(float_graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10), float_path)
    save(helper.make_model(qdq_graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10), qdq_path)
    return float_path, qdq_path


def _write_map(tmp_path, data):
    path = tmp_path / 'layer_map.json'
    path.write_text(json.dumps(data))
    return str(path)


def _types(overrides):
    return {name: entries[0]['quant_type'] for name, entries in overrides.items()}


class TestLayerMapLoading:

    @pytest.mark.unit
    def test_load_layer_map_accepts_dict_entries(self, tmp_path):
        path = _write_map(tmp_path, {'/a/Conv': 8, '/b/Gemm': {'wbits': 16, 'abits': 4}})
        assert load_layer_map(path) == {'/a/Conv': 8, '/b/Gemm': 16}

    @pytest.mark.unit
    def test_load_layer_abits_only_returns_dict_entries(self, tmp_path):
        path = _write_map(tmp_path, {'/a/Conv': 8, '/b/Gemm': {'wbits': 16, 'abits': 4}})
        assert load_layer_abits(path) == {'/b/Gemm': 4}

    @pytest.mark.unit
    def test_dict_entry_without_abits_is_skipped(self, tmp_path):
        path = _write_map(tmp_path, {'/a/Conv': {'wbits': 8}})
        assert load_layer_abits(path) == {}
        assert load_layer_map(path) == {'/a/Conv': 8}

    @pytest.mark.unit
    def test_dict_entry_with_null_abits_is_skipped(self, tmp_path):
        path = _write_map(tmp_path, {'/a/Conv': {'wbits': 8, 'abits': None}})
        assert load_layer_abits(path) == {}

    @pytest.mark.unit
    def test_none_path(self):
        assert load_layer_map(None) == {} and load_layer_abits(None) == {}

    @pytest.mark.unit
    def test_legacy_int_map_unchanged(self, tmp_path):
        path = _write_map(tmp_path, {'/a/Conv': 8, '/b/Conv': 4})
        assert load_layer_map(path) == {'/a/Conv': 8, '/b/Conv': 4}
        assert load_layer_abits(path) == {}


class TestBitsToQuantStr:

    @pytest.mark.unit
    @pytest.mark.parametrize('bits,expected', [
        (8, 'QInt8'), (16, 'QInt16'), (4, 'QInt4'),
        (2, 'QInt8'),
    ])
    def test_mapping(self, bits, expected):
        assert bits_to_quant_str(bits) == expected

    @pytest.mark.unit
    def test_accepts_numpy_ints(self):
        assert bits_to_quant_str(np.int64(16)) == 'QInt16'

    @pytest.mark.unit
    @pytest.mark.parametrize('name', ['QInt8', 'QInt16', 'QInt4'])
    def test_result_is_a_valid_ort_quant_type(self, name):
        from onnxruntime.quantization import QuantType
        assert QuantType[name]


class TestOverrideGeneration:

    @pytest.mark.unit
    @pytest.mark.parametrize('entry,io_bits,weight_type,activation_type', [
        ({'wbits': 8, 'abits': 8}, 4, 'QInt8', 'QInt8'),
        ({}, 4, 'QInt4', 'QInt4'),
        ({'wbits': 8}, 4, 'QInt8', 'QInt4'),
        ({}, None, 'QInt8', 'QInt8'),
    ])
    def test_output_config_precedence_reaches_export(self, tmp_path, entry, io_bits,
                                                   weight_type, activation_type):
        from neutrino.model_adapter import _BitwidthMappingManager, _ConfigManager

        float_path, qdq_path = _build_qdq_pair(tmp_path)
        manager = _BitwidthMappingManager(_ConfigManager({
            'onnx_mapping_dir': str(tmp_path), 'wbits': 8, 'abits': 8,
            'output_layer_wbits': io_bits, 'output_layer_abits': io_bits,
            'layer_quant_config': {'output': entry},
        }))
        mapping = manager._build_layer_quant_mapping(
            {'output': '/0/Conv'}, 8, output_layers={'output'}
        )
        layer_map = _write_map(tmp_path, mapping)
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map)
        assert _types(overrides) == {
            'x': activation_type, 'w': weight_type, 'y': activation_type,
        }

    @pytest.mark.unit
    def test_io_layer_gets_io_activation_and_weight_types(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': {'wbits': 8, 'abits': 16}})
        overrides = get_override_config_dict(float_path, qdq_path, 4, layer_map)
        assert _types(overrides) == {'x': 'QInt16', 'w': 'QInt8', 'y': 'QInt16'}

    @pytest.mark.unit
    def test_int_entry_only_affects_weights(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': 4})
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map)
        assert _types(overrides) == {'x': 'QInt8', 'w': 'QInt4', 'y': 'QInt8'}

    @pytest.mark.unit
    def test_sixteen_bit_weights(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': 16})
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map)
        assert overrides['w'][0]['quant_type'] == 'QInt16'

    @pytest.mark.unit
    def test_two_bit_layers_use_int8_storage_but_keep_their_logical_width(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': {'wbits': 2, 'abits': 2}})
        tensor_bits = {}
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map, tensor_bits=tensor_bits)
        assert _types(overrides) == {'x': 'QInt8', 'w': 'QInt8', 'y': 'QInt8'}
        assert tensor_bits == {'x': 2, 'w': 2, 'y': 2}

    @pytest.mark.unit
    def test_layer_map_keyed_by_weight_tensor_name(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'w': {'wbits': 16, 'abits': 16}})
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map)
        assert _types(overrides) == {'x': 'QInt16', 'w': 'QInt16', 'y': 'QInt16'}

    @pytest.mark.unit
    def test_no_layer_map_uses_global_weight_bits(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        overrides = get_override_config_dict(float_path, qdq_path, 4, None)
        assert _types(overrides) == {'x': 'QInt8', 'w': 'QInt4', 'y': 'QInt8'}

    @pytest.mark.unit
    def test_output_uses_layer_activation_settings(self, tmp_path):
        float_path, _ = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': {
            'wbits': 4, 'abits': 4, 'act_polarity': 'unipolar', 'act_symmetric': False}})
        overrides = get_override_config_dict(float_path, None, 8, layer_map)
        assert overrides['y'] == [{'quant_type': 'QUInt4', 'symmetric': False}]
        assert overrides['x'] == [{'quant_type': 'QUInt4', 'symmetric': False}]

    @pytest.mark.unit
    @pytest.mark.parametrize('terminal', [True, False])
    def test_output_detection_through_relu(self, tmp_path, terminal):
        import onnx
        from onnx import helper

        float_path, _ = _build_qdq_pair(tmp_path)
        model = onnx.load(float_path)
        model.graph.node.append(helper.make_node('Relu', ['y'], ['relu_y'], name='relu'))
        if not terminal:
            model.graph.node.append(helper.make_node('Conv', ['relu_y', 'w'], ['final_y'], name='/1/Conv'))
        model.graph.output[0].name = 'relu_y' if terminal else 'final_y'
        onnx.save(model, float_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': {'wbits': 4, 'abits': 4}})
        overrides = get_override_config_dict(float_path, None, 8, layer_map)
        assert overrides['y'][0]['quant_type'] == ('QInt4' if terminal else 'QInt8')

    @pytest.mark.unit
    def test_unrelated_layer_map_entries_are_ignored(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/other/Conv': {'wbits': 16, 'abits': 16}})
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map)
        assert _types(overrides) == {'x': 'QInt8', 'w': 'QInt8', 'y': 'QInt8'}

    @pytest.mark.unit
    def test_qat_scales_are_preserved(self, tmp_path):
        float_path, qdq_path = _build_qdq_pair(tmp_path)
        layer_map = _write_map(tmp_path, {'/0/Conv': {'wbits': 8, 'abits': 16}})
        overrides = get_override_config_dict(float_path, qdq_path, 8, layer_map)
        assert overrides['x'][0]['scale'] == pytest.approx(0.1)
        assert overrides['w'][0]['scale'] == pytest.approx(0.2)
        assert overrides['y'][0]['scale'] == pytest.approx(0.3)
