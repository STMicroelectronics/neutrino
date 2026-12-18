###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests for the AdaRound / AdaQuant reconstruction that follows QMN rounding."""

import copy
import json
import os

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import numpy_helper
from PIL import Image

from neutrino import ModelAdapter
from neutrino.primitives.quantization.qmn import is_power_of_two
from neutrino.primitives.quantization.qmn_reconstruction import (
    reconstruct_qmn, validate_reconstruction_config,
)

IMG = 16


def _images(folder, n, seed):
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (IMG, IMG, 3), dtype=np.uint8)).save(folder / f'{i}.png')


def _adapter(tmp_path, per_channel=False, **extra):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                          nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                          nn.Conv2d(8, 4, 1))
    for bn in (model[1], model[4]):
        bn.weight.data = torch.rand(8) * 3 + 0.2
        bn.running_var.data = torch.rand(8) * 2 + 0.1
    _images(tmp_path / 'calib', 24, seed=1)
    adapter = ModelAdapter(model, config_dict={
        'img_size': IMG, 'export_img_size': IMG, 'pattern': 'conv|input', 'bn_fuse': True,
        'onnx_mapping_dir': str(tmp_path), 'calib_path': str(tmp_path / 'calib'),
        'weight_channel_quant': per_channel, 'act_symmetric': True, 'act_polarity': 'bipolar',
        'quantization_type': {'weights': 'qmn', 'activations': 'qmn', 'qmn_rounding': 'nearest'},
        **extra,
    })
    qat = adapter.quantize(generate_bitwidth_mapping=False)
    qat.eval()
    with torch.no_grad():
        qat(torch.rand(16, 3, IMG, IMG))  # initialize the free scales, standing in for QAT
    return adapter, qat


def _reconstruct(tmp_path, method, per_channel=False, **cfg):
    adapter, qat = _adapter(tmp_path, per_channel)
    student = copy.deepcopy(qat)
    config = {'method': method, 'iters': 80, 'batch_size': 8, 'device': 'cpu', **cfg}
    records = adapter.apply_qmn(student, reconstruction=config)
    return qat, student, records


class TestConfig:

    @pytest.mark.unit
    def test_defaults_depend_on_method(self):
        assert validate_reconstruction_config({})['search_scales'] is False
        assert validate_reconstruction_config({'method': 'adaquant'})['search_scales'] is True
        assert validate_reconstruction_config({'method': 'adaquant', 'search_scales': False})['search_scales'] is False

    @pytest.mark.unit
    @pytest.mark.parametrize('bad', [{'method': 'gptq'}, {'iters': 0}, {'typo': 1}, {'input_source': 'x'},
                                     {'beta_range': [20]}, {'warmup': 1.0}, {'skip_layers': ['(']}])
    def test_invalid_fields_are_rejected(self, bad):
        with pytest.raises((ValueError, TypeError)):
            validate_reconstruction_config(bad)

    @pytest.mark.unit
    def test_needs_data(self, tmp_path):
        adapter, qat = _adapter(tmp_path)
        with pytest.raises(ValueError, match='calibration data'):
            reconstruct_qmn(qat, copy.deepcopy(qat), [], {})


class TestReconstruction:

    @pytest.mark.unit
    @pytest.mark.parametrize('method', ['adaround', 'adaquant'])
    @pytest.mark.parametrize('per_channel', [False, True])
    def test_error_to_teacher_decreases_and_scales_stay_power_of_two(self, tmp_path, method, per_channel):
        qat, student, _ = _reconstruct(tmp_path, method, per_channel)
        report = student._neutrino_qmn_reconstruction
        assert [r['layer'] for r in report] == ['0', '3', '6']
        assert all(r['error_after'] <= r['error_before'] for r in report)
        assert any(not r['reverted'] for r in report)
        for module in student.modules():
            if hasattr(module, 'quan_w_fn'):
                assert is_power_of_two(module.quan_w_fn.s) and is_power_of_two(module.quan_a_fn.s)
                assert not module.quan_w_fn.s.requires_grad

    @pytest.mark.unit
    def test_adaround_keeps_scales_and_lands_on_the_grid(self, tmp_path):
        adapter, qat = _adapter(tmp_path)
        rounded = copy.deepcopy(qat)
        adapter.apply_qmn(rounded)
        student = copy.deepcopy(qat)
        adapter.apply_qmn(student, reconstruction={'method': 'adaround', 'iters': 80, 'device': 'cpu'})
        conv = student[0]
        assert torch.equal(conv.quan_w_fn.s, rounded[0].quan_w_fn.s)
        assert torch.equal(conv.quan_a_fn.s, rounded[0].quan_a_fn.s)
        bn = conv.bn
        folded = conv.weight * (bn.weight / (bn.running_var + bn.eps).sqrt()).reshape(-1, 1, 1, 1)
        grid = folded.detach() / conv.quan_w_fn.s.detach()
        assert torch.allclose(grid, grid.round(), atol=1e-3)
        # Re-quantizing the written weight is a no-op.
        assert torch.allclose(conv.quan_w_fn(folded).detach(), folded.detach(), atol=1e-6)

    @pytest.mark.unit
    def test_search_scales_updates_records(self, tmp_path):
        _, student, records = _reconstruct(tmp_path, 'adaquant', search_scales=True)
        changed = [r for r in records if r.get('reconstructed')]
        assert changed, "expected at least one moved scale"
        for r in changed:
            assert is_power_of_two(r['new_scale']) and r['new_scale'] != r['old_scale']
            layer = student[int(r['layer'])]
            q = getattr(layer, r['quantizer'])
            assert q.s.detach().reshape(-1).tolist() == r['new_scale']

    @pytest.mark.unit
    def test_layer_that_does_not_improve_is_restored(self, tmp_path):
        adapter, qat = _adapter(tmp_path)
        rounded = copy.deepcopy(qat)
        adapter.apply_qmn(rounded)
        # A vanishing learning rate hardens to plain rounding: no improvement, so the layer is restored.
        student = copy.deepcopy(qat)
        adapter.apply_qmn(student, reconstruction={'method': 'adaround', 'iters': 5, 'lr': 1e-12,
                                                   'device': 'cpu'})
        assert all(r['reverted'] for r in student._neutrino_qmn_reconstruction)
        for a, b in zip(student.parameters(), rounded.parameters()):
            assert torch.equal(a, b)

    @pytest.mark.unit
    def test_skip_layers(self, tmp_path):
        _, student, _ = _reconstruct(tmp_path, 'adaround', skip_layers=['^0$'])
        assert [r['layer'] for r in student._neutrino_qmn_reconstruction] == ['3', '6']

    @pytest.mark.unit
    def test_adaquant_tunes_bias(self, tmp_path):
        adapter, qat = _adapter(tmp_path)
        rounded = copy.deepcopy(qat)
        adapter.apply_qmn(rounded)
        _, student, _ = _reconstruct(tmp_path, 'adaquant', search_scales=False)
        assert not torch.equal(student[0].bn.bias, rounded[0].bn.bias)


class TestApplyQmnIntegration:

    @pytest.mark.unit
    def test_reconstruction_must_be_requested_on_first_call(self, tmp_path):
        adapter, qat = _adapter(tmp_path)
        adapter.apply_qmn(qat)
        with pytest.raises(ValueError, match='before rounding'):
            adapter.apply_qmn(qat, reconstruction={'method': 'adaround'})

    @pytest.mark.unit
    def test_runs_once_and_needs_calib_path(self, tmp_path):
        adapter, qat = _adapter(tmp_path)
        records = adapter.apply_qmn(qat, reconstruction={'method': 'adaround', 'iters': 5, 'device': 'cpu'})
        report = qat._neutrino_qmn_reconstruction
        assert adapter.apply_qmn(qat, reconstruction={'method': 'adaround'}) is records
        assert qat._neutrino_qmn_reconstruction is report

    @pytest.mark.unit
    def test_missing_calibration_folder_fails_before_touching_the_model(self, tmp_path):
        adapter, qat = _adapter(tmp_path, calib_path=str(tmp_path / 'missing'), quantization_type={'weights': 'qmn'})
        before = qat[0].quan_w_fn.s.detach().clone()
        with pytest.raises(ValueError, match='qmn_reconstruction'):
            adapter.apply_qmn(qat, reconstruction={'method': 'adaround'})
        assert torch.equal(qat[0].quan_w_fn.s, before)


@pytest.mark.integration
class TestExport:

    @pytest.mark.parametrize('method', ['adaround', 'adaquant'])
    def test_reconstructed_model_exports_with_power_of_two_scales(self, tmp_path, method):
        torch.manual_seed(0)
        calib = tmp_path / 'calib'
        calib.mkdir()
        np.save(calib / 'calib_data.npy', np.random.default_rng(0).random((8, 3, IMG, IMG), dtype=np.float32))
        model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                              nn.Conv2d(8, 4, 1))
        adapter = ModelAdapter(model, config_dict={
            'img_size': IMG, 'export_img_size': IMG, 'pattern': 'conv|input', 'bn_fuse': True,
            'calib_path': str(calib), 'data_source': 'imagenet', 'onnx_mapping_dir': str(tmp_path / 'maps'),
            'act_symmetric': True, 'act_polarity': 'bipolar', 'per_channel': False,
            'quantization_type': {'weights': 'qmn', 'activations': 'qmn'},
            'qmn_reconstruction': {'method': method, 'iters': 30, 'batch_size': 4, 'device': 'cpu',
                                   'search_scales': True},
        })
        qat = adapter.quantize()
        qat.train()
        opt = torch.optim.SGD(qat.parameters(), lr=1e-3)
        for _ in range(2):
            qat(torch.rand(2, 3, IMG, IMG)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()

        out = adapter.export(out_dir=str(tmp_path / 'exp'))

        assert qat._neutrino_qmn_reconstruction
        report = json.load(open(out.replace('.onnx', '_qmn_report.json')))
        assert all(r['status'] == 'ok' for r in report['onnx_static'].values())
        onnx_model = onnx.load(out)
        inits = {i.name: numpy_helper.to_array(i) for i in onnx_model.graph.initializer}
        producers = {o: n for n in onnx_model.graph.node for o in n.output}
        conv = next(n for n in onnx_model.graph.node if n.op_type == 'Conv')
        scale = inits[producers[conv.input[1]].input[1]].reshape(-1)
        assert is_power_of_two(scale)
        np.testing.assert_array_equal(scale, adapter.model[0].quan_w_fn.s.detach().reshape(-1).numpy())
