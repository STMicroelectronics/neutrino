###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests for QMN (power-of-two scale) weight quantization."""

import json
import os

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

from neutrino import ModelAdapter
from neutrino.export.export_onnx import verify_qmn_weights
from neutrino.export.get_override_config import get_override_config_dict
from neutrino.model_adapter import _QuantizationManager
from neutrino.primitives.quantization.qmn import (
    apply_qmn_to_model, is_power_of_two, qmn_format, round_scale_to_pow2,
)
from neutrino.primitives.quantization.quantize import ModelQuantize


def _fake_quant_error(x, scale, bits=8):
    q = torch.clamp(torch.round(x / scale), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return float(((q * scale - x) ** 2).sum())


# =============================================================================
# Rounding helpers
# =============================================================================

class TestRounding:

    @pytest.mark.unit
    @pytest.mark.parametrize('mode,expected', [
        ('floor', 2.0 ** -7), ('ceil', 2.0 ** -6), ('nearest', 2.0 ** -6),
    ])
    def test_simple_modes(self, mode, expected):
        # log2(0.0123) = -6.35
        assert round_scale_to_pow2(torch.tensor(0.0123), mode).item() == expected

    @pytest.mark.unit
    def test_nearest_is_in_the_log_domain(self):
        # Linear nearest would pick 2^-6 above 1.5 * 2^-7; log-domain switches at sqrt(2) * 2^-7.
        below = 2.0 ** -7 * 1.40
        above = 2.0 ** -7 * 1.42
        assert round_scale_to_pow2(torch.tensor(below), 'nearest').item() == 2.0 ** -7
        assert round_scale_to_pow2(torch.tensor(above), 'nearest').item() == 2.0 ** -6

    @pytest.mark.unit
    def test_power_of_two_is_unchanged_by_simple_modes(self):
        s = torch.tensor(2.0 ** -5)
        for mode in ('floor', 'ceil', 'nearest'):
            assert round_scale_to_pow2(s, mode).item() == 2.0 ** -5

    @pytest.mark.unit
    def test_mse_picks_best_exponent_in_window(self):
        torch.manual_seed(0)
        x = torch.randn(4096) * 0.1
        s = torch.tensor(0.0123)
        result = round_scale_to_pow2(s, 'mse', x=x).item()
        window = range(-8, -4)  # floor(-6.35) - 1 .. ceil(-6.35) + 1
        best = min(window, key=lambda k: (_fake_quant_error(x.double(), 2.0 ** k), -k))
        assert result == 2.0 ** best

    @pytest.mark.unit
    def test_mse_tie_keeps_larger_scale(self):
        # All candidates represent zeros exactly: equal error, so the largest exponent wins.
        result = round_scale_to_pow2(torch.tensor(0.0123), 'mse', x=torch.zeros(16)).item()
        assert result == 2.0 ** -5

    @pytest.mark.unit
    def test_mse_per_channel(self):
        torch.manual_seed(0)
        x = torch.randn(3, 2, 3, 3) * torch.tensor([0.01, 1.0, 10.0]).reshape(3, 1, 1, 1)
        s = x.abs().amax(dim=(1, 2, 3), keepdim=True) / 127
        result = round_scale_to_pow2(s, 'mse', x=x, axis=0)
        assert result.shape == s.shape
        assert is_power_of_two(result)
        for c in range(3):
            per_tensor = round_scale_to_pow2(s[c].reshape(()), 'mse', x=x[c])
            assert result[c].item() == per_tensor.item()

    @pytest.mark.unit
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("per_channel", [False, True])
    def test_mse_cuda_matches_cpu(self, per_channel):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(3, 2, 3, 3, generator=generator)
        scale = torch.tensor([0.0123, 0.3, 0.05]) if per_channel else torch.tensor(0.0123)
        axis = 0 if per_channel else None
        expected = round_scale_to_pow2(scale, 'mse', x=x, axis=axis)
        actual = round_scale_to_pow2(scale.cuda(), 'mse', x=x.cuda(), axis=axis)
        assert actual.device == scale.cuda().device
        assert actual.dtype == scale.dtype
        assert actual.shape == scale.shape
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    @pytest.mark.unit
    def test_numpy_in_numpy_out(self):
        out = round_scale_to_pow2(np.array([0.0123, 0.3], dtype=np.float32), 'nearest')
        assert isinstance(out, np.ndarray) and out.dtype == np.float32
        assert out.tolist() == [2.0 ** -6, 2.0 ** -2]

    @pytest.mark.unit
    def test_negative_scale_uses_magnitude(self):
        assert round_scale_to_pow2(torch.tensor(-0.0123), 'ceil').item() == 2.0 ** -6

    @pytest.mark.unit
    def test_invalid_mode_and_missing_tensor(self):
        with pytest.raises(ValueError, match='qmn_rounding'):
            round_scale_to_pow2(torch.tensor(0.1), 'round')
        with pytest.raises(ValueError, match='mse'):
            round_scale_to_pow2(torch.tensor(0.1), 'mse')

    @pytest.mark.unit
    def test_is_power_of_two_and_format(self):
        assert is_power_of_two([0.25, 2.0 ** -10, 8.0])
        assert not is_power_of_two([0.25, 0.3])
        assert not is_power_of_two([0.0])
        assert not is_power_of_two([-0.25])
        assert qmn_format([2.0 ** -6], 8, True) == ([6], [1])
        assert qmn_format([2.0 ** -6], 8, False) == ([6], [2])


# =============================================================================
# PyTorch pass
# =============================================================================

def _quantized(model, config, img=8):
    adapter = ModelAdapter(model, config_dict={'img_size': img, 'pattern': 'conv|input', **config})
    adapter.quantize(generate_bitwidth_mapping=False)
    return adapter


def _conv_model(bn=False):
    layers = [nn.Conv2d(3, 4, 3, padding=1)]
    if bn:
        layers.append(nn.BatchNorm2d(4))
    layers += [nn.ReLU(), nn.Conv2d(4, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 2, 1)]
    return nn.Sequential(*layers)


class TestApplyQmn:

    @pytest.mark.unit
    def test_only_qmn_layers_are_rounded(self, tmp_path):
        torch.manual_seed(0)
        adapter = _quantized(_conv_model(), {
            'onnx_mapping_dir': str(tmp_path),
            'quantization_type': {'weights': 'qmn', 'qmn_rounding': 'ceil'},
            'layer_quant_config': {
                '2': {'quantization_type': {'weights': 'scale_offset'}},
                '4': {'quantization_type': {'qmn_rounding': 'floor'}},
            },
        })
        model = adapter.model
        before = {n: m.quan_w_fn.s.detach().clone() for n, m in model.named_modules() if hasattr(m, 'quan_w_fn')}
        records = adapter.apply_qmn()

        assert {r['layer'] for r in records} == {'0', '4'}
        assert {r['layer']: r['rounding'] for r in records} == {'0': 'ceil', '4': 'floor'}
        assert model[0].quan_w_fn.s.item() == round_scale_to_pow2(before['0'], 'ceil').item()
        assert model[4].quan_w_fn.s.item() == round_scale_to_pow2(before['4'], 'floor').item()
        assert torch.equal(model[2].quan_w_fn.s, before['2'])
        assert not model[0].quan_w_fn.s.requires_grad
        assert model[2].quan_w_fn.s.requires_grad
        assert model[0].quan_w_fn.init_state == 1

    @pytest.mark.unit
    @pytest.mark.parametrize("device", [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA required")),
    ])
    def test_mse_uses_bn_folded_weight(self, tmp_path, device):
        torch.manual_seed(0)
        model = _conv_model(bn=True)
        with torch.no_grad():
            model[1].weight.fill_(20.0)  # folded weight is far larger than the raw conv weight
        adapter = _quantized(model, {
            'onnx_mapping_dir': str(tmp_path), 'bn_fuse': True,
            'quantization_type': {'weights': 'qmn'},
        })
        qconv = adapter.model[0]
        qconv.quan_w_fn.init_state = 1
        with torch.no_grad():
            qconv.quan_w_fn.s.data = torch.tensor(0.0123)
        bn = qconv.bn
        folded = qconv.weight * (bn.weight / (bn.running_var + bn.eps).sqrt()).reshape(-1, 1, 1, 1)
        expected = round_scale_to_pow2(torch.tensor(0.0123), 'mse', x=folded.detach())
        adapter.model.to(device)
        adapter.apply_qmn()
        assert qconv.quan_w_fn.s.item() == expected.item()
        assert qconv.quan_w_fn.s.device.type == device

    @pytest.mark.unit
    def test_per_channel_and_idempotent(self, tmp_path):
        adapter = _quantized(_conv_model(), {
            'onnx_mapping_dir': str(tmp_path), 'weight_channel_quant': True,
            'quantization_type': {'weights': 'qmn'},
        })
        records = adapter.apply_qmn()
        s = adapter.model[0].quan_w_fn.s
        assert s.numel() == 4 and is_power_of_two(s)
        assert records[0]['per_channel'] and len(records[0]['frac_bits']) == 4
        snapshot = s.detach().clone()
        assert adapter.apply_qmn() is records
        assert torch.equal(adapter.model[0].quan_w_fn.s, snapshot)

    @pytest.mark.unit
    def test_rounded_scale_survives_forward_and_training_step(self, tmp_path):
        adapter = _quantized(_conv_model(), {
            'onnx_mapping_dir': str(tmp_path), 'quantization_type': {'weights': 'qmn'},
        })
        adapter.apply_qmn()
        model = adapter.model
        snapshot = model[0].quan_w_fn.s.detach().clone()
        model.train()
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
        model(torch.rand(2, 3, 8, 8)).sum().backward()
        opt.step()
        assert torch.equal(model[0].quan_w_fn.s, snapshot)

    @pytest.mark.unit
    def test_mse_on_quantizer_that_never_runs_raises(self):
        class Unused(nn.Module):
            def __init__(self):
                super().__init__()
                self.used = nn.Conv2d(3, 2, 1)
                self.unused = nn.Conv2d(3, 2, 1)

            def forward(self, x):
                return self.used(x)

        from neutrino.primitives.quantization.algorithms.qat import QATConv2D
        model = Unused()
        model.used = QATConv2D(model.used, 8, 8)
        model.unused = QATConv2D(model.unused, 8, 8)
        with pytest.raises(RuntimeError, match='did not run'):
            apply_qmn_to_model(model, {'weights': 'qmn', 'qmn_rounding': 'mse'}, {},
                               (torch.rand(1, 3, 4, 4),))

    @pytest.mark.unit
    def test_apply_qmn_needs_quantized_model(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict={'onnx_mapping_dir': str(tmp_path)})
        with pytest.raises(RuntimeError, match='quantize'):
            adapter.apply_qmn()


class TestCheckpointReload:

    @pytest.mark.unit
    def test_loaded_scales_are_not_reinitialized(self, tmp_path):
        torch.manual_seed(0)
        adapter = _quantized(_conv_model(), {'onnx_mapping_dir': str(tmp_path)})
        trained = adapter.model
        trained(torch.rand(2, 3, 8, 8))
        with torch.no_grad():
            trained[0].quan_w_fn.s.data = torch.tensor(0.5)
            trained[0].quan_a_fn.s.data = torch.tensor(0.25)
        state = trained.state_dict()

        fresh = _quantized(_conv_model(), {'onnx_mapping_dir': str(tmp_path / 'b')}).model
        # Quantization's dummy forward normally initializes the quantizers; emulate it failing.
        for module in fresh.modules():
            if hasattr(module, 'init_state'):
                module.init_state = 0
        _QuantizationManager.load_weights(fresh, {'state_dict': state})
        fresh.eval()
        fresh(torch.rand(2, 3, 8, 8))
        assert fresh[0].quan_w_fn.s.item() == 0.5
        assert fresh[0].quan_a_fn.s.item() == 0.25


# =============================================================================
# Config validation
# =============================================================================

class TestQmnConfig:

    @pytest.mark.unit
    def test_global_asymmetric_qmn_activations_rejected(self, tmp_path):
        with pytest.raises(ValueError, match='act_symmetric'):
            ModelAdapter(_conv_model(), config_dict={
                'onnx_mapping_dir': str(tmp_path), 'act_symmetric': False,
                'quantization_type': {'activations': 'qmn'},
            })

    @pytest.mark.unit
    def test_layer_asymmetric_qmn_activations_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="layer_quant_config.2"):
            ModelAdapter(_conv_model(), config_dict={
                'onnx_mapping_dir': str(tmp_path),
                'layer_quant_config': {'2': {'act_symmetric': False,
                                             'quantization_type': {'activations': 'qmn'}}},
            })

    @pytest.mark.unit
    def test_asymmetric_global_but_symmetric_qmn_layer_is_valid(self, tmp_path):
        ModelAdapter(_conv_model(), config_dict={
            'onnx_mapping_dir': str(tmp_path), 'act_symmetric': False,
            'layer_quant_config': {'2': {'act_symmetric': True,
                                         'quantization_type': {'activations': 'qmn'}}},
        })

    @pytest.mark.unit
    def test_update_config_rejects_asymmetric_qmn(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict={
            'onnx_mapping_dir': str(tmp_path), 'quantization_type': {'activations': 'qmn'}})
        with pytest.raises(ValueError, match='act_symmetric'):
            adapter.update_config(act_symmetric=False)

    @pytest.mark.unit
    def test_qmn_activations_do_not_warn_unsupported(self, tmp_path, caplog):
        with caplog.at_level('WARNING'):
            _quantized(_conv_model(), {'onnx_mapping_dir': str(tmp_path),
                                       'quantization_type': {'activations': 'qmn'}})
        assert 'not implemented' not in caplog.text

    @pytest.mark.unit
    def test_class_default_quantization_type_is_not_mutated(self, simple_conv2d_model):
        ModelQuantize(simple_conv2d_model, (torch.rand(1, 3, 8, 8),), None, None,
                      {'quantization_type': {'weights': 'qmn'}})
        assert ModelQuantize.default_quant_config['quantization_type']['weights'] == 'scale_offset'

    @pytest.mark.unit
    def test_ptq_export_rejects_qmn(self, tmp_path):
        adapter = ModelAdapter(_conv_model(), config_dict={
            'onnx_mapping_dir': str(tmp_path), 'quantization_type': {'weights': 'qmn'}})
        with pytest.raises(NotImplementedError, match='PTQ'):
            adapter.ptq_export(out_dir=str(tmp_path))

    @pytest.mark.unit
    @pytest.mark.parametrize('flags', [{'WeightSymmetric': False}, {'reduce_range': True}])
    def test_export_rejects_conflicting_flags(self, tmp_path, flags):
        adapter = ModelAdapter(_conv_model(), config_dict={
            'onnx_mapping_dir': str(tmp_path), 'quantization_type': {'weights': 'qmn'}, **flags})
        with pytest.raises(ValueError, match=next(iter(flags))):
            adapter.export(out_dir=str(tmp_path))


# =============================================================================
# ONNX overrides
# =============================================================================

def _conv_onnx(path, weight, extra_nodes=()):
    init = numpy_helper.from_array(weight.astype(np.float32), name='weight')
    out_ch = weight.shape[0]
    graph = helper.make_graph(
        [helper.make_node('Conv', ['input', 'weight'], ['output'], name='conv'), *extra_nodes],
        'qmn_test',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, weight.shape[1], 4, 4])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, out_ch, 4, 4])],
        [init],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10), path)


class TestQmnOverrides:

    @pytest.mark.unit
    @pytest.mark.parametrize('per_channel', [False, True])
    def test_weights_without_qat_scale_get_computed_power_of_two(self, tmp_path, per_channel):
        rng = np.random.default_rng(0)
        weight = rng.normal(size=(3, 2, 1, 1)) * np.array([0.01, 1.0, 5.0]).reshape(3, 1, 1, 1)
        path = str(tmp_path / 'model.onnx')
        _conv_onnx(path, weight)
        qmn = {}
        overrides = get_override_config_dict(
            path, None, 8, default_weight_channel_quant=per_channel,
            default_quantization_type={'weights': 'qmn', 'qmn_rounding': 'ceil'}, qmn_tensors=qmn)

        entries = overrides['weight']
        assert len(entries) == (3 if per_channel else 1)
        assert all(e['zero_point'] == 0 and is_power_of_two([e['scale']]) for e in entries)
        absmax = np.abs(weight).reshape(3, -1).max(axis=1) if per_channel else np.abs(weight).max()
        expected = 2.0 ** np.ceil(np.log2(np.atleast_1d(absmax).astype(np.float32) / 127))
        assert [e['scale'] for e in entries] == expected.tolist()
        assert qmn['weight']['source'] == 'onnx_weight'
        assert qmn['weight']['node'] == 'conv' and qmn['weight']['input_index'] == 1
        # Activations stay scale_offset (calibrated).
        assert 'scale' not in overrides['input'][0]

    @pytest.mark.unit
    def test_layer_map_scale_offset_wins_over_global_qmn(self, tmp_path):
        path = str(tmp_path / 'model.onnx')
        _conv_onnx(path, np.ones((2, 3, 1, 1)))
        layer_map = tmp_path / 'layers.json'
        layer_map.write_text(json.dumps({'conv': {
            'wbits': 8, 'quantization_type': {'weights': 'scale_offset'}}}))
        qmn = {}
        overrides = get_override_config_dict(
            path, None, 8, layer_map_path=str(layer_map),
            default_quantization_type={'weights': 'qmn'}, qmn_tensors=qmn)
        assert overrides['weight'] == [{'quant_type': 'QInt8'}]
        assert qmn == {}

    @pytest.mark.unit
    def test_non_power_of_two_qat_scale_is_rounded(self, tmp_path):
        """A fake-quant graph with a non-power-of-two weight scale (apply_qmn not run)."""
        weight = np.full((2, 3, 1, 1), 0.5, dtype=np.float32)
        clean = str(tmp_path / 'clean.onnx')
        _conv_onnx(clean, weight)
        fake = str(tmp_path / 'fake.onnx')
        inits = [
            numpy_helper.from_array(weight, name='w_float'),
            numpy_helper.from_array(np.array(0.0123, dtype=np.float32), name='w_scale'),
            numpy_helper.from_array(np.array(0, dtype=np.int8), name='w_zp'),
        ]
        graph = helper.make_graph(
            [helper.make_node('QuantizeLinear', ['w_float', 'w_scale', 'w_zp'], ['w_q']),
             helper.make_node('DequantizeLinear', ['w_q', 'w_scale', 'w_zp'], ['w_dq']),
             helper.make_node('Conv', ['input', 'w_dq'], ['output'], name='conv')],
            'fake', [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 4, 4])],
            [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 2, 4, 4])], inits)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10), fake)
        qmn = {}
        overrides = get_override_config_dict(
            clean, fake, 8, default_quantization_type={'weights': 'qmn', 'qmn_rounding': 'nearest'},
            qmn_tensors=qmn)
        assert overrides['weight'] == [{'quant_type': 'QInt8', 'scale': 2.0 ** -6, 'zero_point': 0}]
        assert qmn['weight']['source'] == 'qat'


class TestVerifyQmnWeights:

    def _qdq_model(self, path, scale, zero_point):
        inits = [
            numpy_helper.from_array(np.ones((2, 3, 1, 1), dtype=np.int8), name='weight_quantized'),
            numpy_helper.from_array(np.array(scale, dtype=np.float32), name='scale'),
            numpy_helper.from_array(np.array(zero_point, dtype=np.int8), name='zp'),
        ]
        graph = helper.make_graph(
            [helper.make_node('DequantizeLinear', ['weight_quantized', 'scale', 'zp'], ['w_dq']),
             helper.make_node('Conv', ['input', 'w_dq'], ['output'], name='conv')],
            'qdq', [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 4, 4])],
            [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 2, 4, 4])], inits)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10), path)

    _INFO = {'weight': {'node': 'conv', 'input_index': 1, 'bits': 8, 'signed': True}}

    @pytest.mark.unit
    def test_passes_for_power_of_two(self, tmp_path):
        path = str(tmp_path / 'm.onnx')
        self._qdq_model(path, 0.125, 0)
        result = verify_qmn_weights(path, self._INFO)
        assert result['weight']['status'] == 'ok' and result['weight']['frac_bits'] == [3]

    @pytest.mark.unit
    @pytest.mark.parametrize('scale,zp,match', [(0.1, 0, 'power of two'), (0.125, 3, 'zero point')])
    def test_raises_on_violation(self, tmp_path, scale, zp, match):
        path = str(tmp_path / 'm.onnx')
        self._qdq_model(path, scale, zp)
        with pytest.raises(RuntimeError, match=match):
            verify_qmn_weights(path, self._INFO)


# =============================================================================
# End-to-end export
# =============================================================================

@pytest.mark.integration
class TestQmnExport:

    def _export(self, tmp_path, config, train_steps=2):
        torch.manual_seed(0)
        calib = tmp_path / 'calib'
        calib.mkdir()
        np.save(calib / 'calib_data.npy', np.random.default_rng(0).random((4, 3, 8, 8), dtype=np.float32))
        adapter = ModelAdapter(_conv_model(), config_dict={
            'img_size': 8, 'export_img_size': 8, 'pattern': 'conv|input',
            'calib_path': str(calib), 'data_source': 'imagenet',
            'onnx_mapping_dir': str(tmp_path / 'maps'), 'per_channel': False, **config})
        model = adapter.quantize()
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        for _ in range(train_steps):
            model(torch.rand(2, 3, 8, 8)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        out = adapter.export(out_dir=str(tmp_path / 'exp'))
        return adapter, out

    @staticmethod
    def _weight_scales(path):
        model = onnx.load(path)
        inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        producers = {o: n for n in model.graph.node for o in n.output}
        scales = {}
        for node in model.graph.node:
            if node.op_type == 'Conv':
                dq = producers[node.input[1]]
                scales[node.name] = (inits[dq.input[1]].reshape(-1), inits[dq.input[2]].reshape(-1))
        return model, scales

    def test_mixed_layers_and_report(self, tmp_path):
        adapter, out = self._export(tmp_path, {
            'quantization_type': {'weights': 'qmn'},
            'layer_quant_config': {
                '2': {'quantization_type': {'weights': 'scale_offset'}},
                '4': {'weight_channel_quant': True, 'quantization_type': {'qmn_rounding': 'nearest'}},
            },
        })
        model, scales = self._weight_scales(out)
        mapping = adapter.onnx_pytorch_mapping
        pt = adapter.model
        for layer in ('0', '4'):
            scale, zp = scales[mapping[layer]]
            assert is_power_of_two(scale) and not zp.any()
            np.testing.assert_array_equal(scale, pt[int(layer)].quan_w_fn.s.detach().reshape(-1).numpy())
        assert scales[mapping['4']][0].size == 2
        assert not is_power_of_two(scales[mapping['2']][0])

        report_path = out.replace('.onnx', '_qmn_report.json')
        assert os.path.exists(report_path)
        report = json.load(open(report_path))
        assert {r['layer'] for r in report['pytorch_weights']} == {'0', '4'}
        assert {r['node'] for r in report['onnx_static'].values()} == {mapping['0'], mapping['4']}
        assert all(r['status'] == 'ok' for r in report['onnx_static'].values())

    def test_global_qmn_covers_layers_not_quantized_in_pytorch(self, tmp_path):
        # Without 'input' in pattern the first conv stays float in PyTorch but ORT still quantizes it.
        adapter, out = self._export(tmp_path, {
            'pattern': 'conv', 'quantization_type': {'weights': 'qmn', 'qmn_rounding': 'floor'}})
        _, scales = self._weight_scales(out)
        assert all(is_power_of_two(s) and not zp.any() for s, zp in scales.values())
        report = json.load(open(out.replace('.onnx', '_qmn_report.json')))
        assert 'onnx_weight' in {r['source'] for r in report['onnx_static'].values()}

    def test_scale_offset_export_has_no_report(self, tmp_path):
        _, out = self._export(tmp_path, {})
        assert not os.path.exists(out.replace('.onnx', '_qmn_report.json'))
