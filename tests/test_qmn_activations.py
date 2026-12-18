###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests for QMN (power-of-two) ACTIVATION quantization (Phase 2)."""

import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.calibrate import CalibrationMethod, TensorData, TensorsData

from neutrino import ModelAdapter
from neutrino.export.data_reader import load_calibration_samples
from neutrino.export.get_override_config import get_override_config_dict
from neutrino.export.qmn_activations import (
    _Graph, _plan_groups, apply_qmn_activations_onnx, verify_qmn_activations,
)
from neutrino.primitives.quantization.algorithms.qat import QATConv2D
from neutrino.primitives.quantization.qmn import (
    Pow2ErrorTotals, apply_qmn_activations, is_power_of_two, pick_exponent, window_exponents,
)


def _brute_error(x, k, bits=8, signed=True):
    qmin, qmax = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
    step = 2.0 ** k
    x = np.asarray(x, dtype=np.float64)
    return float(((np.clip(np.round(x / step), qmin, qmax) * step - x) ** 2).sum())


# =============================================================================
# Error totals and exponent picking
# =============================================================================

class TestErrorTotals:

    @pytest.mark.unit
    def test_window(self):
        assert window_exponents(0.0123) == [-8, -7, -6, -5]  # log2 = -6.35
        assert window_exponents(2.0 ** -4) == [-5, -4, -3]
        assert window_exponents(0.0) == [-1, 0, 1]

    @pytest.mark.unit
    def test_totals_match_brute_force_over_batches(self):
        rng = np.random.default_rng(0)
        batches = [rng.normal(size=(2, 3, 5, 5)).astype(np.float32) * 0.5 for _ in range(3)]
        totals = Pow2ErrorTotals([-8, -7, -6, -5], bits=8, signed=True)
        for b in batches:
            totals.update(torch.from_numpy(b))
        data = np.concatenate([b.ravel() for b in batches])
        for k in (-8, -7, -6, -5):
            assert totals.errors[k] == pytest.approx(_brute_error(data, k), rel=1e-6)
        best = min((-8, -7, -6, -5), key=lambda k: (_brute_error(data, k), -k))
        assert totals.best() == best
        assert totals.count == data.size

    @pytest.mark.unit
    def test_tie_prefers_larger_scale_and_unsigned_grid(self):
        totals = Pow2ErrorTotals([-3, -2, -1], bits=8, signed=False)
        totals.update(torch.zeros(10))
        assert totals.best() == -1
        totals = Pow2ErrorTotals([-2], bits=4, signed=False)
        totals.update(torch.tensor([-1.0, 10.0]))  # unsigned: -1 clips to 0, 10 clips to 15*0.25
        assert totals.errors[-2] == pytest.approx(1.0 + (10 - 3.75) ** 2)

    @pytest.mark.unit
    def test_clamp_is_applied_before_measuring(self):
        totals = Pow2ErrorTotals([0], clamp=lambda x: x.clamp_min(0))
        totals.update(torch.tensor([-1000.0, 1.0]))
        assert totals.errors[0] == 0.0

    @pytest.mark.unit
    def test_pick_exponent(self):
        assert pick_exponent('floor', 0.0123) == -7
        assert pick_exponent('ceil', 0.0123) == -6
        assert pick_exponent('nearest', 2.0 ** -7 * 1.40) == -7
        assert pick_exponent('nearest', 2.0 ** -7 * 1.42) == -6
        totals = Pow2ErrorTotals(window_exponents(0.0123))
        totals.update(torch.zeros(4))
        assert pick_exponent('mse', 0.0123, totals) == -5
        with pytest.raises(ValueError, match='mse'):
            pick_exponent('mse', 0.0123)


# =============================================================================
# PyTorch activation pass
# =============================================================================

def _two_conv_model():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 2, 1))
    model[0] = QATConv2D(model[0], 8, 8)
    model[2] = QATConv2D(model[2], 8, 8)
    return model


class TestApplyQmnActivations:

    @pytest.mark.unit
    def test_only_qmn_layers_and_mse_uses_data(self):
        torch.manual_seed(0)
        model = _two_conv_model()
        batches = [torch.rand(1, 3, 6, 6) * 3 for _ in range(3)]
        model(batches[0])  # initialize the quantizers like training would
        with torch.no_grad():
            model[0].quan_a_fn.s.data = torch.tensor(0.0123)
            model[2].quan_a_fn.s.data = torch.tensor(0.0456)
        records = apply_qmn_activations(
            model, {'activations': 'qmn', 'qmn_rounding': 'mse'},
            {'2': {'quantization_type': {'activations': 'scale_offset'}}}, batches)

        assert [(r['kind'], r['layer']) for r in records] == [('activation', '0')]
        data = torch.cat([b.reshape(-1) for b in batches]).numpy()
        signed = not model[0].quan_a_fn.all_positive  # QATConv2D defaults to unsigned activations
        expected = min(window_exponents(0.0123), key=lambda k: (_brute_error(data, k, signed=signed), -k))
        assert model[0].quan_a_fn.s.item() == 2.0 ** expected
        assert model[2].quan_a_fn.s.item() == pytest.approx(0.0456)
        assert not model[0].quan_a_fn.s.requires_grad
        assert model._neutrino_qmn_activations_applied

    @pytest.mark.unit
    def test_untrained_quantizer_initializes_from_data_before_rounding(self):
        model = _two_conv_model()  # scale 1.0 (a power of two!) and init_state 0
        assert model[0].quan_a_fn.init_state == 0 and model[0].quan_a_fn.s.item() == 1.0
        batches = [torch.full((1, 3, 4, 4), 0.01)]
        apply_qmn_activations(model, {'activations': 'qmn', 'qmn_rounding': 'nearest'}, {}, batches)
        s = model[0].quan_a_fn.s.item()
        assert is_power_of_two([s]) and s < 0.1  # initialized from the tiny inputs, not kept at 1.0
        assert model[0].quan_a_fn.init_state == 1

    @pytest.mark.unit
    def test_needs_data_and_reports_unreached_mse_quantizer(self):
        model = _two_conv_model()
        with pytest.raises(ValueError, match='calibration data'):
            apply_qmn_activations(model, {'activations': 'qmn'}, {}, [])

        class Unused(nn.Module):
            def __init__(self):
                super().__init__()
                self.used = QATConv2D(nn.Conv2d(3, 2, 1), 8, 8)
                self.unused = QATConv2D(nn.Conv2d(3, 2, 1), 8, 8)

            def forward(self, x):
                return self.used(x)

        with pytest.raises(RuntimeError, match='did not run'):
            apply_qmn_activations(Unused(), {'activations': 'qmn', 'qmn_rounding': 'mse'}, {},
                                  [torch.rand(1, 3, 4, 4)])


# =============================================================================
# Adapter: apply_qmn, calibration data, config checks
# =============================================================================

def _cnn():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 4, 3, padding=1),
                         nn.ReLU(), nn.Conv2d(4, 2, 1))


def _npy_calib(path, shape=(4, 3, 8, 8)):
    path.mkdir(exist_ok=True)
    np.save(path / 'calib_data.npy', np.random.default_rng(0).random(shape, dtype=np.float32))
    return str(path)


class TestAdapterActivations:

    @pytest.mark.unit
    def test_apply_qmn_rounds_weights_and_activations_once(self, tmp_path):
        adapter = ModelAdapter(_cnn(), config_dict={
            'img_size': 8, 'export_img_size': 8, 'pattern': 'conv|input', 'onnx_mapping_dir': str(tmp_path),
            'calib_path': _npy_calib(tmp_path / 'calib'),
            'quantization_type': {'weights': 'qmn', 'activations': 'qmn'}})
        adapter.quantize(generate_bitwidth_mapping=False)
        records = adapter.apply_qmn()
        kinds = {(r['kind'], r['layer']) for r in records}
        assert kinds == {(k, layer) for k in ('weight', 'activation') for layer in ('0', '2', '4')}
        for layer in (0, 2, 4):
            assert is_power_of_two(adapter.model[layer].quan_a_fn.s)
        assert adapter.apply_qmn() is records

    @pytest.mark.unit
    def test_activations_qmn_after_weights_only_run(self, tmp_path):
        """A model rounded by a weights-only config still gets its activations rounded later."""
        adapter = ModelAdapter(_cnn(), config_dict={
            'img_size': 8, 'export_img_size': 8, 'pattern': 'conv|input', 'onnx_mapping_dir': str(tmp_path),
            'calib_path': _npy_calib(tmp_path / 'calib'), 'quantization_type': {'weights': 'qmn'}})
        adapter.quantize(generate_bitwidth_mapping=False)
        adapter.apply_qmn()
        adapter.update_config(quantization_type={'weights': 'qmn', 'activations': 'qmn'})
        records = adapter.apply_qmn()
        assert {r['kind'] for r in records} == {'weight', 'activation'}

    @pytest.mark.unit
    def test_missing_calibration_data_raises_before_rounding(self, tmp_path):
        adapter = ModelAdapter(_cnn(), config_dict={
            'img_size': 8, 'pattern': 'conv|input', 'onnx_mapping_dir': str(tmp_path),
            'calib_path': str(tmp_path / 'missing'), 'quantization_type': {'weights': 'qmn', 'activations': 'qmn'}})
        adapter.quantize(generate_bitwidth_mapping=False)
        before = adapter.model[0].quan_w_fn.s.detach().clone()
        with pytest.raises(ValueError, match='calib_path'):
            adapter.apply_qmn()
        assert torch.equal(adapter.model[0].quan_w_fn.s, before)  # nothing changed
        with pytest.raises(ValueError, match='calib_path'):
            adapter.export(out_dir=str(tmp_path))

    @pytest.mark.unit
    def test_smooth_quant_with_qmn_rejected(self, tmp_path):
        adapter = ModelAdapter(_cnn(), config_dict={
            'onnx_mapping_dir': str(tmp_path), 'smooth_quant': True, 'calib_path': str(tmp_path),
            'quantization_type': {'activations': 'qmn'}})
        with pytest.raises(ValueError, match='smooth_quant'):
            adapter.export(out_dir=str(tmp_path))

    @pytest.mark.unit
    def test_calibration_samples_match_onnx_preprocessing(self, tmp_path):
        from PIL import Image
        folder = tmp_path / 'imgs'
        folder.mkdir()
        Image.fromarray(np.full((10, 12, 3), 128, dtype=np.uint8)).save(folder / 'a.png')
        coco = load_calibration_samples(str(folder), 8, 8, data_source='coco')
        imagenet = load_calibration_samples(str(folder), 8, 8, data_source='imagenet')
        assert coco[0].shape == (1, 3, 8, 8)
        assert coco[0].max() == pytest.approx(128 / 255)
        assert imagenet[0][0, 0, 0, 0] == pytest.approx((128 / 255 - 0.485) / 0.229, rel=1e-5)

    @pytest.mark.unit
    def test_layer_map_has_scope_entries_for_rnn_and_attention(self, tmp_path):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(4, 8, batch_first=True)
                self.fc = nn.Linear(8, 2)

            def forward(self, x):
                return self.fc(self.lstm(x)[0][:, -1])

        adapter = ModelAdapter(Net(), config_dict={
            'img_size': 5, 'onnx_mapping_dir': str(tmp_path),
            'layer_quant_config': {'lstm': {'quantization_type': {'activations': 'qmn'}}}})
        adapter.generate_onnx_bitwidth_mapping(force_regenerate=True)
        entry = adapter.onnx_bitwidth_mapping['scope:lstm']
        assert entry['quantization_type']['activations'] == 'qmn'


# =============================================================================
# ONNX side: ownership claims, shared-scale groups, tie, constants, verification
# =============================================================================

def _save(path, nodes, inputs, outputs, inits=(), opset=17):
    graph = helper.make_graph(nodes, 'g', inputs, outputs, list(inits))
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)], ir_version=10), path)


def _vi(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


class _Reader:
    def __init__(self, samples):
        self.samples = list(samples)

    def get_next(self):
        return self.samples.pop(0) if self.samples else None


class TestOverrideClaims:

    @pytest.mark.unit
    def test_claims_follow_layer_scope_and_global(self, tmp_path):
        path = str(tmp_path / 'm.onnx')
        w = numpy_helper.from_array(np.ones((4, 4), np.float32), 'w')
        _save(path, [helper.make_node('MatMul', ['x', 'w'], ['y'], name='/attn/MatMul'),
                     helper.make_node('MatMul', ['y', 'w'], ['z'], name='/fc/MatMul')],
              [_vi('x', [4, 4])], [_vi('z', [4, 4])], [w])
        layer_map = tmp_path / 'map.json'
        layer_map.write_text(json.dumps({'scope:attn': {'wbits': 8, 'quantization_type': {
            'activations': 'qmn', 'qmn_rounding': 'floor'}}}))
        claims = {}
        get_override_config_dict(path, None, 8, layer_map_path=str(layer_map),
                                 default_quantization_type={'activations': 'scale_offset'},
                                 activation_claims=claims)
        assert [(c['node'], c['role'], c['activations'], c['rounding']) for c in claims['x']] == [
            ('/attn/MatMul', 'X', 'qmn', 'floor')]
        # 'y' is the attention output (Y) and the input of /fc (X): one QMN claim, one scale_offset.
        assert sorted((c['node'], c['activations']) for c in claims['y']) == [
            ('/attn/MatMul', 'qmn'), ('/fc/MatMul', 'scale_offset')]


class TestGraphAnalysis:

    @pytest.mark.unit
    def test_shared_scale_rejects_different_logical_widths_with_same_storage(self, tmp_path):
        path = str(tmp_path / "pool.onnx")
        _save(path, [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2])],
              [_vi("x", [1, 1, 4])], [_vi("y", [1, 1, 3])])
        graph = _Graph(onnx.load(path), ["MaxPool"], [])
        ranges = {name: (np.float32(-1), np.float32(1)) for name in ("x", "y")}
        with pytest.raises(ValueError, match=r"'x'.*2-bit root.*8-bit tensor 'y'"):
            _plan_groups(graph, ranges, {}, {}, {"activations": "qmn"}, "QInt8",
                         tensor_bits={"x": 2, "y": 8}, default_activation_bits=2)

    @staticmethod
    def _split_plan(tmp_path, bits_a, bits_b, default_bits=16):
        """Unowned root 'r' (the SiLU output) split into 'a' and 'b', read by layers of the given widths."""
        path = str(tmp_path / 'split.onnx')
        _save(path, [helper.make_node('Relu', ['x'], ['r'], name='relu'),
                     helper.make_node('Split', ['r'], ['a', 'b'], name='split', axis=1)],
              [_vi('x', [1, 4, 2, 4])], [_vi('a', None), _vi('b', None)])
        graph = _Graph(onnx.load(path), ['Relu', 'Split'], [])
        ranges = {name: (np.float32(-1), np.float32(1)) for name in ('r', 'a', 'b')}

        def claim(node, bits):
            return [{'node': node, 'role': 'X', 'activations': 'qmn', 'rounding': 'nearest',
                     'quant_type': f'QInt{bits}', 'qat_scale': 2.0 ** -4, 'qat_zero_point': None,
                     'logical_bits': bits, 'provisional': False}]

        return _plan_groups(graph, ranges, {}, {'a': claim('conv_a', bits_a), 'b': claim('conv_b', bits_b)},
                            {'activations': 'qmn'}, f'QInt{default_bits}',
                            tensor_bits={'a': bits_a, 'b': bits_b}, default_activation_bits=default_bits)

    @pytest.mark.unit
    @pytest.mark.parametrize('width', [8, 16])
    def test_unowned_root_follows_the_layers_that_read_the_group(self, tmp_path, width):
        # Mixed precision: the global width (16, or 8) must not clash with 8-bit (16-bit) readers.
        plan = self._split_plan(tmp_path, width, width, default_bits=24 - width)
        assert plan['r']['bits'] == width and plan['r']['quant_type'] == f'QInt{width}'

    @pytest.mark.unit
    def test_readers_of_different_widths_still_conflict(self, tmp_path):
        with pytest.raises(ValueError, match='require different grids'):
            self._split_plan(tmp_path, 8, 16)

    @pytest.mark.unit
    def test_unowned_member_follows_owned_root(self, tmp_path):
        # DLA: an 8-bit conv reads 'x'; MaxPool(x) -> 'y' is read only by Add/Concat (no owner),
        # so 'y' must take the root's 8-bit grid, not the 16-bit global default.
        path = str(tmp_path / 'pool.onnx')
        _save(path, [helper.make_node('MaxPool', ['x'], ['y'], kernel_shape=[2])],
              [_vi('x', [1, 1, 4])], [_vi('y', [1, 1, 3])])
        graph = _Graph(onnx.load(path), ['MaxPool'], [])
        ranges = {name: (np.float32(-1), np.float32(1)) for name in ('x', 'y')}
        claims = {'x': [{'node': 'conv', 'role': 'X', 'activations': 'qmn', 'rounding': 'nearest',
                         'quant_type': 'QInt8', 'qat_scale': 2.0 ** -4, 'qat_zero_point': None,
                         'logical_bits': 8, 'provisional': False}]}
        plan = _plan_groups(graph, ranges, {}, claims, {'activations': 'qmn'}, 'QInt16',
                            tensor_bits={'x': 8}, default_activation_bits=16)
        assert plan['x']['bits'] == 8 and plan['x']['members'] == ['x', 'y']

    @pytest.mark.unit
    def test_root_follows_shared_ops_and_constants_are_found(self, tmp_path):
        path = str(tmp_path / 'm.onnx')
        shape = numpy_helper.from_array(np.array([1, 8, 4], np.int64), 'shape')
        one = numpy_helper.from_array(np.array(1.5, np.float32), 'one')
        pads = numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), 'pads')
        _save(path, [
            helper.make_node('Relu', ['x'], ['r'], name='relu'),
            helper.make_node('Split', ['r'], ['a', 'b'], name='split', axis=1),
            helper.make_node('Reshape', ['a', 'shape'], ['a2'], name='reshape'),
            helper.make_node('Add', ['b', 'one'], ['c'], name='add'),
            helper.make_node('Pad', ['c', 'pads'], ['p'], name='pad'),
        ], [_vi('x', [1, 4, 2, 4])], [_vi('a2', None), _vi('p', None)], [shape, one, pads])
        graph = _Graph(onnx.load(path), ['Relu', 'Split', 'Reshape', 'Add', 'Pad'], [])
        assert graph.root_of('a2') == 'r' and graph.root_of('b') == 'r'
        assert graph.root_of('c') == 'c'  # Add has its own scale
        assert graph.root_of('p') == 'c'  # Pad with zeros reuses its input scale
        assert graph.constant_inputs() == {'one': ['add']}
        excluded = _Graph(onnx.load(path), ['Relu', 'Split', 'Reshape', 'Add', 'Pad'], ['split'])
        assert excluded.root_of('a2') == 'a'  # an excluded Split does not share its scale


class TestApplyQmnActivationsOnnx:

    def _graph(self, tmp_path):
        """input -> Conv -> y -> Split -> a, b (graph outputs)."""
        path = str(tmp_path / 'clean.onnx')
        rng = np.random.default_rng(0)
        w = numpy_helper.from_array(rng.normal(size=(4, 2, 1, 1)).astype(np.float32), 'w')
        _save(path, [helper.make_node('Conv', ['input', 'w'], ['y'], name='conv'),
                     helper.make_node('Split', ['y'], ['a', 'b'], name='split', axis=1)],
              [_vi('input', [1, 2, 4, 4])], [_vi('a', None), _vi('b', None)], [w])
        samples = [{'input': rng.normal(size=(1, 2, 4, 4)).astype(np.float32)} for _ in range(3)]
        session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        values = {'y': [], 'input': []}
        for s in samples:
            session_out = session.run(['a', 'b'], s)
            values['y'].append(np.concatenate(session_out, axis=1))
            values['input'].append(s['input'])
        ranges = TensorsData(CalibrationMethod.MinMax, {
            name: TensorData(lowest=np.float32(min(v.min() for v in vals)),
                             highest=np.float32(max(v.max() for v in vals)))
            for name, vals in (('input', values['input']), ('y', values['y']),
                               ('a', values['y']), ('b', values['y']))})
        return path, samples, ranges, values

    @staticmethod
    def _claim(node, scale, mode='mse', activations='qmn'):
        return {'node': node, 'role': 'X', 'activations': activations, 'rounding': mode,
                'quant_type': 'QInt8', 'qat_scale': scale, 'qat_zero_point': 0 if scale else None}

    @pytest.mark.unit
    def test_tie_on_split_root_uses_lowest_error(self, tmp_path):
        path, samples, ranges, values = self._graph(tmp_path)
        overrides = {}
        claims = {'a': [self._claim('c2', 2.0 ** -2)], 'b': [self._claim('c3', 2.0 ** -6)]}
        result = apply_qmn_activations_onnx(
            path, path, ranges, overrides, claims, {'activations': 'scale_offset', 'qmn_rounding': 'mse'},
            'QInt8', ['Conv', 'Split'], [], lambda: _Reader(samples))

        y = np.concatenate([v.ravel() for v in values['y']])
        expected = min((-6, -2), key=lambda k: (_brute_error(y, k), -k))
        group = result['groups']['y']
        assert group['tie'] and group['exponent'] == expected
        assert set(group['members']) == {'y', 'a', 'b'}
        for name in ('y', 'a', 'b'):
            assert float(overrides[name][0]['scale']) == 2.0 ** expected
            assert int(overrides[name][0]['zero_point']) == 0
        loser = {-6: 'c2', -2: 'c3'}[expected]
        assert [d['node'] for d in result['differences']] == [loser]
        assert 'input' not in overrides  # unowned and global scale_offset

    @pytest.mark.unit
    def test_global_qmn_covers_unowned_tensors(self, tmp_path):
        path, samples, ranges, _ = self._graph(tmp_path)
        overrides = {}
        result = apply_qmn_activations_onnx(
            path, path, ranges, overrides, {}, {'activations': 'qmn', 'qmn_rounding': 'ceil'},
            'QInt8', ['Conv', 'Split'], [], lambda: _Reader(samples))
        low, high = (float(ranges['input'].range_value[0]), float(ranges['input'].range_value[1]))
        base = max(abs(low), abs(high)) / 127
        assert result['groups']['input']['exponent'] == int(np.ceil(np.log2(base)))
        assert set(result['groups']) == {'input', 'y'}
        assert all(is_power_of_two([float(v[0]['scale'])]) for v in overrides.values())

    @pytest.mark.unit
    def test_scale_offset_owner_keeps_tensor_out_of_qmn(self, tmp_path):
        path, samples, ranges, _ = self._graph(tmp_path)
        overrides = {'input': [{'quant_type': 'QInt8'}]}
        claims = {'input': [self._claim('conv', None, activations='scale_offset')]}
        result = apply_qmn_activations_onnx(
            path, path, ranges, overrides, claims, {'activations': 'qmn', 'qmn_rounding': 'nearest'},
            'QInt8', ['Conv', 'Split'], [], lambda: _Reader(samples))
        assert 'input' not in result['groups']
        assert overrides['input'] == [{'quant_type': 'QInt8'}]

    @pytest.mark.unit
    def test_verify_raises_on_non_power_of_two(self, tmp_path):
        path = str(tmp_path / 'q.onnx')
        inits = [numpy_helper.from_array(np.array(0.1, np.float32), 's'),
                 numpy_helper.from_array(np.array(0, np.int8), 'zp')]
        _save(path, [helper.make_node('QuantizeLinear', ['x', 's', 'zp'], ['q']),
                     helper.make_node('DequantizeLinear', ['q', 's', 'zp'], ['y'])],
              [_vi('x', [2])], [_vi('y', [2])], inits)
        result = {'qmn_tensors': {'x'}, 'constants': {}}
        with pytest.raises(RuntimeError, match='power of two'):
            verify_qmn_activations(path, result)
        inits[0] = numpy_helper.from_array(np.array(0.125, np.float32), 's')
        _save(path, [helper.make_node('QuantizeLinear', ['x', 's', 'zp'], ['q']),
                     helper.make_node('DequantizeLinear', ['q', 's', 'zp'], ['y'])],
              [_vi('x', [2])], [_vi('y', [2])], inits)
        statuses, _, _ = verify_qmn_activations(path, result)
        assert statuses == {'x': 'ok'}


# =============================================================================
# End-to-end export
# =============================================================================

class _SplitNet(nn.Module):
    """Relu, chunk (Split), MaxPool, Upsample (Resize), Concat, a tensor read by two convs, constants."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.c2 = nn.Conv2d(4, 4, 3, padding=1)
        self.c3 = nn.Conv2d(8, 8, 1)
        self.box = nn.Conv2d(8, 4, 1)
        self.cls = nn.Conv2d(8, 2, 1)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x):
        y = torch.relu(self.c1(x))
        a, b = y.chunk(2, 1)
        y = self.c3(torch.cat([a, self.c2(b)], 1))
        y = self.up(self.pool(y * torch.sigmoid(y)))
        return torch.cat([self.box(y) + 0.5, torch.sigmoid(self.cls(y))], 1)


@pytest.mark.integration
class TestQmnActivationExport:

    @staticmethod
    def _export(tmp_path, quantization_type, layer_quant_config=None):
        torch.manual_seed(0)
        adapter = ModelAdapter(_SplitNet(), config_dict={
            'img_size': 16, 'export_img_size': 16, 'pattern': 'conv|input|output',
            'calib_path': _npy_calib(tmp_path / 'calib', (4, 3, 16, 16)), 'data_source': 'imagenet',
            'onnx_mapping_dir': str(tmp_path / 'maps'), 'per_channel': False,
            'quantization_type': quantization_type, 'layer_quant_config': layer_quant_config or {}})
        model = adapter.quantize()
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        for _ in range(2):
            model(torch.rand(2, 3, 16, 16)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        return adapter, adapter.export(out_dir=str(tmp_path / 'exp'))

    @staticmethod
    def _quantizers(path):
        model = onnx.load(path)
        inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        return model, {n.input[0]: (inits[n.input[1]], inits[n.input[2]])
                       for n in model.graph.node if n.op_type == 'QuantizeLinear'}

    def test_global_qmn_with_scale_offset_layer(self, tmp_path):
        adapter, out = self._export(tmp_path, {'weights': 'qmn', 'activations': 'qmn'},
                                    {'c3': {'quantization_type': {'activations': 'scale_offset'}}})
        model, quantizers = self._quantizers(out)
        c3 = onnx.load(out)
        c3_node = next(n for n in c3.graph.node if n.name == adapter.onnx_pytorch_mapping['c3'])
        c3_y = c3_node.output[0]
        for tensor, (scale, zp) in quantizers.items():
            qmn = is_power_of_two(scale) and not zp.any()
            if tensor in ('/Concat_output_0', c3_y):  # input and output of the scale_offset layer
                continue
            assert qmn, f'{tensor} should be QMN'
        assert any(n.op_type == 'Relu' for n in model.graph.node)  # kept for zero-point-0 tensors

        report = json.load(open(out.replace('.onnx', '_qmn_report.json')))
        assert {r['kind'] for r in report['pytorch_activations']} == {'activation'}
        act = report['onnx_static_activations']
        assert act['tensors'] and all(t['status'] in ('ok', 'not quantized') for t in act['tensors'].values())
        assert any(g['tie'] for g in act['groups'].values())
        assert report['static_dynamic_mismatches'] == []
        assert act['pure_shift_nodes']

    def test_per_layer_qmn_only(self, tmp_path):
        adapter, out = self._export(tmp_path, {'weights': 'scale_offset', 'activations': 'scale_offset'},
                                    {'c2': {'quantization_type': {'activations': 'qmn'}}})
        _, quantizers = self._quantizers(out)
        report = json.load(open(out.replace('.onnx', '_qmn_report.json')))
        act = report['onnx_static_activations']
        assert act['constants'] == {}  # constants follow the global (scale_offset) setting
        qmn_tensors = {t for t, (s, z) in quantizers.items() if is_power_of_two(s) and not z.any()}
        assert set(act['tensors']) <= set(quantizers)
        assert set(act['tensors']) & set(quantizers) <= qmn_tensors
        c2 = adapter.onnx_pytorch_mapping['c2']
        node = next(n for n in onnx.load(out).graph.node if n.name == c2)
        assert node.output[0] in act['tensors']  # the QMN layer owns its output too


# =============================================================================
# 4-bit activations and ONNX Runtime's Clip/Relu + QuantizeLinear rewrites
# =============================================================================

def _act_then_int4_q(path, act, zp_type=TensorProto.INT4):
    """input -> Clip(0, 6) or Relu -> QuantizeLinear(scale 0.25, zero point 0) -> DQ -> 1x1 identity Conv."""
    inits = [numpy_helper.from_array(np.eye(2, dtype=np.float32).reshape(2, 2, 1, 1), 'w'),
             numpy_helper.from_array(np.array(0.25, np.float32), 's'),
             helper.make_tensor('zp', zp_type, [], [0]),
             numpy_helper.from_array(np.array(0.0, np.float32), 'lo'),
             numpy_helper.from_array(np.array(6.0, np.float32), 'hi')]
    first = (helper.make_node('Clip', ['input', 'lo', 'hi'], ['c'], name='act') if act == 'Clip'
             else helper.make_node('Relu', ['input'], ['c'], name='act'))
    _save(path, [first,
                 helper.make_node('QuantizeLinear', ['c', 's', 'zp'], ['q'], name='q'),
                 helper.make_node('DequantizeLinear', ['q', 's', 'zp'], ['dq'], name='dq'),
                 helper.make_node('Conv', ['dq', 'w'], ['y'], name='conv')],
          [_vi('input', [1, 2, 2, 2])], [_vi('y', None)], inits, opset=21)


class TestInt4OrtRewrites:
    """ORT (checked up to main) crashes on Clip -> INT4 Q and silently drops Relu -> INT4 Q."""

    X = np.array([-1.0, 0.3, 2.0, 9.0] * 2, np.float32).reshape(1, 2, 2, 2)

    @pytest.mark.unit
    @pytest.mark.parametrize('act', ['Clip', 'Relu'])
    def test_hazard_detection_and_safe_session(self, tmp_path, act):
        from neutrino.export import ORT_INT4_UNSAFE_REWRITES, ort_session_kwargs
        from neutrino.export.export_onnx import int4_activation_rewrite_hazards

        int8 = str(tmp_path / 'int8.onnx')
        _act_then_int4_q(int8, act, TensorProto.INT8)
        assert int4_activation_rewrite_hazards(int8) == []
        assert ort_session_kwargs(int8) == {}

        int4 = str(tmp_path / 'int4.onnx')
        _act_then_int4_q(int4, act)
        assert int4_activation_rewrite_hazards(int4) == [(act, 'act')]
        kwargs = ort_session_kwargs(int4)
        assert kwargs == {'disabled_optimizers': list(ORT_INT4_UNSAFE_REWRITES)}
        out = ort.InferenceSession(int4, providers=['CPUExecutionProvider'], **kwargs).run(None, {'input': self.X})[0]
        # Activation applied, then 4-bit grid [-8, 7] * 0.25: -1 -> 0, 0.3 -> 0.25, 2 -> 1.75, 9 -> 1.75.
        np.testing.assert_allclose(out.ravel()[:4], [0.0, 0.25, 1.75, 1.75])

    @pytest.mark.unit
    def test_analysis_sessions_accept_int4_clip_graph(self, tmp_path):
        """The calibration-graph passes must not use ORT's default optimizations (they crash on INT4)."""
        from neutrino.export.export_onnx import _add_missing_output_ranges
        from neutrino.export.qmn_activations import collect_error_totals

        path = str(tmp_path / 'fq.onnx')
        _act_then_int4_q(path, 'Clip')
        samples = [{'input': self.X}]
        ranges = TensorsData(CalibrationMethod.MinMax, {'c': TensorData(lowest=np.float32(0), highest=np.float32(6))})
        ranges = _add_missing_output_ranges(ranges, lambda: _Reader(samples), path)
        low, high = ranges['y'].range_value
        assert (float(low), float(high)) == (0.0, 1.75)

        totals = {'dq': Pow2ErrorTotals([-2], bits=4, signed=True)}
        collect_error_totals(totals, [path], lambda: _Reader(samples))
        assert totals['dq'].count == self.X.size
