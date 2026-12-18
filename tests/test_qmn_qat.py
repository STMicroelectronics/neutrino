###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests for QMN-aware training (power-of-two scales in the QAT forward pass)."""

import copy
import json

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import numpy_helper

from neutrino import ModelAdapter
from neutrino.primitives.quantization.algorithms.qat.qat_base import (
    QATQuan_a_sym, QATQuan_w, pow2_pass,
)
from neutrino.primitives.quantization.qmn import is_power_of_two, round_scale_to_pow2

IMG = 8


def _adapter(tmp_path, per_channel=False, mapping=False, **extra):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                          nn.Conv2d(8, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 4, 1))
    adapter = ModelAdapter(model, config_dict={
        'img_size': IMG, 'export_img_size': IMG, 'pattern': 'conv|input', 'bn_fuse': True,
        'onnx_mapping_dir': str(tmp_path), 'weight_channel_quant': per_channel,
        'act_symmetric': True, 'act_polarity': 'bipolar', 'qmn_aware_training': True,
        'quantization_type': {'weights': 'qmn', 'activations': 'qmn', 'qmn_rounding': 'mse'},
        **extra,
    })
    qat = adapter.quantize(generate_bitwidth_mapping=mapping)
    return adapter, qat


class TestPow2Pass:

    @pytest.mark.unit
    def test_matches_nearest_rounding_and_is_a_power_of_two(self):
        s = torch.rand(1000) * 2 + 1e-4
        out = pow2_pass(s)
        assert is_power_of_two(out)
        assert torch.equal(out, round_scale_to_pow2(s, 'nearest'))

    @pytest.mark.unit
    def test_gradient_is_straight_through(self):
        s = torch.tensor([0.3, 0.07], requires_grad=True)
        pow2_pass(s).sum().backward()
        assert torch.allclose(s.grad, pow2_pass(s.detach()) / s.detach())


class TestRobustness:
    """Scales pushed through zero by an optimizer step must neither die nor turn into NaN in fp16."""

    @pytest.mark.unit
    @pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
    @pytest.mark.parametrize('value', [0.0, 1e-9, -3e-3])
    def test_pow2_pass_is_finite_for_non_positive_scales(self, dtype, value):
        out = pow2_pass(torch.tensor([value, 0.02], dtype=dtype))
        assert torch.isfinite(out).all() and (out > 0).all()

    @pytest.mark.unit
    def test_negative_scale_acts_as_its_magnitude_and_keeps_its_gradient(self):
        x = torch.randn(32, 6)
        pos, neg = QATQuan_w(8, False, True), QATQuan_w(8, False, True)
        for q, sign in ((pos, 1), (neg, -1)):
            q.s = nn.Parameter(sign * torch.full((32, 1), 0.021))
            q.init_state, q.pow2 = 1, True
        assert torch.equal(pos(x), neg(x))
        neg(x).pow(2).sum().backward()
        assert neg.s.grad is not None and neg.s.grad.abs().sum() > 0

    @pytest.mark.unit
    @pytest.mark.parametrize('per_channel', [False, True])
    def test_half_precision_forward_is_finite_with_collapsed_scales(self, per_channel):
        q = QATQuan_w(8, False, per_channel)
        q.s = nn.Parameter(torch.tensor([1e-9, -2e-3, 0.0, 0.03]).reshape(-1, 1) if per_channel
                           else torch.tensor(-1e-9))
        q.init_state, q.pow2 = 1, True
        q = q.half()
        assert torch.isfinite(q(torch.randn(4, 16).half())).all()

    @pytest.mark.unit
    def test_apply_qmn_stores_a_positive_scale(self, tmp_path):
        _, qat = _adapter(tmp_path)
        with torch.no_grad():
            qat[0].quan_w_fn.s.copy_(-qat[0].quan_w_fn.s.abs())
        qat.eval()
        x = torch.rand(2, 3, IMG, IMG)
        with torch.no_grad():
            before = qat(x)
        adapter = ModelAdapter(qat, config_dict={
            'img_size': IMG, 'export_img_size': IMG, 'onnx_mapping_dir': str(tmp_path),
            'quantization_type': {'weights': 'qmn'}})
        adapter.apply_qmn(qat)
        assert qat[0].quan_w_fn.s.item() > 0 and is_power_of_two(qat[0].quan_w_fn.s)
        with torch.no_grad():
            assert torch.equal(before, qat(x))


class TestHalfPrecisionTraining:

    @pytest.mark.unit
    @pytest.mark.parametrize('pow2', [False, True])
    @pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
    def test_16_bit_activations_are_computed_in_fp32(self, dtype, pow2):
        """Under AMP a 16-bit grid must not be evaluated, or differentiated, in half precision."""
        x16 = (torch.randn(8, 4, 16, 16) * 40).to(dtype)
        grads = []
        for x in (x16, x16.float()):
            q = QATQuan_a_sym(16, False, False)
            q.s = nn.Parameter(torch.tensor(0.01))
            q.init_state, q.pow2 = 1, pow2
            out = q(x)
            out.float().pow(2).sum().backward()
            grads.append((out, q.s.grad))
        (half_out, half_grad), (ref_out, ref_grad) = grads
        assert half_out.dtype == dtype
        assert torch.equal(half_out, ref_out.to(dtype))
        assert torch.isfinite(half_grad) and half_grad.dtype == torch.float32
        assert half_grad.item() == pytest.approx(ref_grad.item(), rel=1e-5)

    @pytest.mark.unit
    def test_8_bit_activations_keep_their_dtype_path(self):
        q = QATQuan_a_sym(8, False, False)
        q.s = nn.Parameter(torch.tensor(0.1))
        q.init_state = 1
        x = torch.randn(4, 8).bfloat16()
        assert q(x).dtype == torch.bfloat16


class TestQuantizers:

    @pytest.mark.unit
    @pytest.mark.parametrize('cls', [QATQuan_w, QATQuan_a_sym])
    def test_forward_uses_the_power_of_two_scale_and_s_learns(self, cls):
        x = torch.randn(16, 4) * 3
        free, qmn = cls(8, False, False), cls(8, False, False)
        for q in (free, qmn):
            q.s = nn.Parameter(torch.tensor(0.0371))
            q.init_state = 1
        qmn.pow2 = True
        step = 2.0 ** round(torch.log2(torch.tensor(0.0371)).item())
        expected = torch.clamp(torch.round(x / step), -128, 127) * step
        assert torch.equal(qmn(x), expected)
        assert not torch.equal(free(x), expected)
        qmn(x).pow(2).sum().backward()
        assert qmn.s.grad is not None and qmn.s.grad.abs().item() > 0
        assert qmn.s.item() == pytest.approx(0.0371)  # the learned value itself is not rounded

    @pytest.mark.unit
    def test_per_channel_weights(self):
        q = QATQuan_w(8, False, True)
        q.init_from(torch.randn(6, 3, 3, 3))
        q.init_state, q.pow2 = 1, True
        assert is_power_of_two(q.learned_scale())
        assert q.learned_scale().shape == q.s.shape


class TestAdapter:

    @pytest.mark.unit
    def test_only_qmn_quantizers_of_qmn_layers_are_switched(self, tmp_path):
        _, qat = _adapter(tmp_path, layer_quant_config={
            '3': {'quantization_type': {'weights': 'scale_offset'}},
            '5': {'quantization_type': {'weights': 'scale_offset', 'activations': 'scale_offset'}},
        })
        assert qat[0].quan_w_fn.pow2 and qat[0].quan_a_fn.pow2 and qat[0].quan_a_out_fn.pow2
        assert not qat[3].quan_w_fn.pow2 and qat[3].quan_a_fn.pow2
        assert not qat[5].quan_w_fn.pow2 and not qat[5].quan_a_fn.pow2

    @pytest.mark.unit
    def test_off_by_default(self, tmp_path):
        _, qat = _adapter(tmp_path, qmn_aware_training=False)
        assert not any(getattr(m, 'pow2', False) for m in qat.modules())

    @pytest.mark.unit
    def test_flag_survives_deepcopy(self, tmp_path):
        _, qat = _adapter(tmp_path)
        assert copy.deepcopy(qat)[0].quan_w_fn.pow2

    @pytest.mark.unit
    def test_training_step_moves_scales_and_keeps_effective_scales_power_of_two(self, tmp_path):
        _, qat = _adapter(tmp_path)
        qat.train()
        opt = torch.optim.SGD(qat.parameters(), lr=0.5)
        before = qat[0].quan_a_fn.s.detach().clone()
        for _ in range(3):
            qat(torch.rand(4, 3, IMG, IMG)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        assert not torch.equal(qat[0].quan_a_fn.s, before)
        for module in qat.modules():
            if isinstance(module, (QATQuan_w, QATQuan_a_sym)):
                assert is_power_of_two(module.learned_scale())


class TestApplyQmnMatchesTraining:

    @pytest.mark.unit
    @pytest.mark.parametrize('per_channel', [False, True])
    def test_rounding_after_training_changes_nothing(self, tmp_path, per_channel):
        """The model trained with power-of-two scales gives the same outputs after ``apply_qmn``."""
        _, qat = _adapter(tmp_path, per_channel)
        qat.train()
        opt = torch.optim.SGD(qat.parameters(), lr=0.1)
        for _ in range(3):
            qat(torch.rand(4, 3, IMG, IMG)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        qat.eval()
        x = torch.rand(4, 3, IMG, IMG)
        with torch.no_grad():
            before = qat(x)

        # 'mse' is configured, but quantizers trained with power-of-two scales are rounded 'nearest'.
        adapter = ModelAdapter(qat, config_dict={
            'img_size': IMG, 'export_img_size': IMG, 'onnx_mapping_dir': str(tmp_path),
            'calib_path': str(tmp_path / 'calib'),
            'quantization_type': {'weights': 'qmn', 'activations': 'qmn', 'qmn_rounding': 'mse'}})
        calib = [torch.rand(1, 3, IMG, IMG) for _ in range(4)]
        adapter._load_qmn_calibration_batches = lambda *a, **k: calib
        records = adapter.apply_qmn(qat)

        assert {r['rounding'] for r in records} == {'nearest'}
        with torch.no_grad():
            after = qat(x)
        assert torch.equal(before, after)
        for module in qat.modules():
            if isinstance(module, (QATQuan_w, QATQuan_a_sym)):
                assert is_power_of_two(module.s)


@pytest.mark.integration
class TestExport:

    def test_onnx_scales_are_the_trained_effective_scales(self, tmp_path):
        calib = tmp_path / 'calib'
        calib.mkdir()
        np.save(calib / 'calib_data.npy', np.random.default_rng(0).random((8, 3, IMG, IMG), dtype=np.float32))
        adapter, qat = _adapter(tmp_path, per_channel=False, mapping=True,
                                calib_path=str(calib), data_source='imagenet')
        qat.train()
        opt = torch.optim.SGD(qat.parameters(), lr=0.1)
        for _ in range(3):
            qat(torch.rand(4, 3, IMG, IMG)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        effective = {n: m.quan_w_fn.learned_scale().detach().reshape(-1).numpy().copy()
                     for n, m in qat.named_modules() if hasattr(m, 'quan_w_fn')}

        out = adapter.export(out_dir=str(tmp_path / 'exp'))

        report = json.load(open(out.replace('.onnx', '_qmn_report.json')))
        assert all(r['status'] == 'ok' for r in report['onnx_static'].values())
        model = onnx.load(out)
        inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        producers = {o: n for n in model.graph.node for o in n.output}
        mapping = adapter.onnx_pytorch_mapping
        for layer, scale in effective.items():
            node = next(n for n in model.graph.node if n.name == mapping[layer])
            onnx_scale = inits[producers[node.input[1]].input[1]].reshape(-1)
            np.testing.assert_array_equal(onnx_scale, scale)
