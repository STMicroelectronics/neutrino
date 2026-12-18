###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests for sharing one input scale between layers that read the same tensor."""

import copy

import pytest
import torch
import torch.nn as nn

from neutrino import ModelAdapter
from neutrino.primitives.quantization.qmn import is_power_of_two
from neutrino.primitives.quantization.scale_sharing import find_shared_inputs, share_activation_scales

IMG = 8


class Branches(nn.Module):
    """``a`` and ``b`` read the same tensor, like the box and class branches of a detection head."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.act = nn.SiLU()
        self.a = nn.Conv2d(8, 4, 1)
        self.b = nn.Conv2d(8, 6, 1)
        self.c = nn.Conv2d(10, 2, 1)

    def forward(self, x):
        h = self.act(self.bn(self.stem(x)))
        return self.c(torch.cat([self.a(h), self.b(h)], 1))


def _adapter(tmp_path, **extra):
    torch.manual_seed(0)
    adapter = ModelAdapter(Branches(), config_dict={
        'img_size': IMG, 'export_img_size': IMG, 'pattern': 'conv|input', 'onnx_mapping_dir': str(tmp_path),
        'act_symmetric': True, 'act_polarity': 'bipolar', 'share_activation_scales': True,
        'quantization_type': {'weights': 'qmn', 'activations': 'qmn'}, **extra})
    return adapter, adapter.quantize(generate_bitwidth_mapping=False)


class TestSharing:

    @pytest.mark.unit
    def test_layers_reading_the_same_tensor_share_a_quantizer(self, tmp_path):
        _, model = _adapter(tmp_path)
        assert model.a.quan_a_fn is model.b.quan_a_fn
        assert model.c.quan_a_fn is not model.a.quan_a_fn and model.stem.quan_a_fn is not model.a.quan_a_fn
        assert model.a.quan_a_fn.shared_by == ['a', 'b']
        assert model.a.quan_w_fn is not model.b.quan_w_fn

    @pytest.mark.unit
    def test_off_by_default(self, tmp_path):
        _, model = _adapter(tmp_path, share_activation_scales=False)
        assert model.a.quan_a_fn is not model.b.quan_a_fn

    @pytest.mark.unit
    def test_one_parameter_gets_the_gradients_of_both_readers(self, tmp_path):
        _, model = _adapter(tmp_path)
        params = list(model.parameters())
        assert len({id(p) for p in params}) == len(params)
        model.train()
        model(torch.rand(4, 3, IMG, IMG)).pow(2).sum().backward()
        assert model.a.quan_a_fn.s.grad is not None and model.a.quan_a_fn.s.grad.abs().item() > 0

    @pytest.mark.unit
    def test_state_dict_and_deepcopy_keep_the_tie(self, tmp_path):
        _, model = _adapter(tmp_path)
        state = model.state_dict()
        assert state['a.quan_a_fn.s'].data_ptr() == state['b.quan_a_fn.s'].data_ptr()
        copied = copy.deepcopy(model)
        assert copied.a.quan_a_fn is copied.b.quan_a_fn and copied.a.quan_a_fn is not model.a.quan_a_fn
        # An untied checkpoint loads: both keys write into the one parameter.
        model.load_state_dict(state)

    @pytest.mark.unit
    def test_probe_changes_nothing(self, tmp_path):
        _, model = _adapter(tmp_path, share_activation_scales=False)
        model.train()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        init = {n: m.init_state for n, m in model.named_modules() if hasattr(m, 'init_state')}
        groups = find_shared_inputs(model, (torch.rand(2, 3, IMG, IMG),))
        assert [[n for n, _ in g] for g in groups] == [['a', 'b']]
        assert model.training
        # includes the BatchNorm running statistics and counters
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        assert init == {n: m.init_state for n, m in model.named_modules() if hasattr(m, 'init_state')}

    @pytest.mark.unit
    def test_largest_learned_scale_is_kept(self, tmp_path):
        _, model = _adapter(tmp_path, share_activation_scales=False)
        for layer, value in ((model.a, 0.02), (model.b, 0.05)):
            with torch.no_grad():
                layer.quan_a_fn.s.fill_(value)
            layer.quan_a_fn.init_state = 1
        share_activation_scales(model, (torch.rand(2, 3, IMG, IMG),))
        assert model.a.quan_a_fn.s.item() == pytest.approx(0.05)

    @pytest.mark.unit
    def test_layers_with_different_activation_settings_are_not_tied(self, tmp_path):
        _, model = _adapter(tmp_path, layer_quant_config={
            'b': {'quantization_type': {'activations': 'scale_offset'}}})
        assert model.a.quan_a_fn is not model.b.quan_a_fn

    @pytest.mark.unit
    def test_different_bit_widths_are_not_tied(self, tmp_path):
        _, model = _adapter(tmp_path, layer_quant_config={'b': {'abits': 4}})
        assert model.a.quan_a_fn is not model.b.quan_a_fn


class TestApplyQmn:

    @pytest.mark.unit
    def test_shared_scale_is_rounded_once_and_reported_for_both_layers(self, tmp_path):
        adapter, model = _adapter(tmp_path, qmn_aware_training=True, calib_path=str(tmp_path))
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(3):
            model(torch.rand(4, 3, IMG, IMG)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        model.eval()
        x = torch.rand(4, 3, IMG, IMG)
        with torch.no_grad():
            before = model(x)
        calib = [torch.rand(1, 3, IMG, IMG) for _ in range(4)]
        adapter._load_qmn_calibration_batches = lambda *a, **k: calib
        records = adapter.apply_qmn(model)

        shared = [r for r in records if r['kind'] == 'activation' and r['layer'] in ('a', 'b')
                  and r['quantizer'] == 'quan_a_fn']
        assert len(shared) == 2 and shared[0]['new_scale'] == shared[1]['new_scale']
        assert shared[0]['old_scale'] == shared[1]['old_scale']
        assert is_power_of_two(model.a.quan_a_fn.s)
        with torch.no_grad():
            assert torch.equal(before, model(x))
