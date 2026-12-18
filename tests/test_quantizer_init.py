###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Quantizers of layers that only run in eval mode are initialized by quantize()."""

import pytest
import torch
import torch.nn as nn

from neutrino import ModelAdapter

IMG = 8


class EvalHead(nn.Module):
    """Like a YOLO head: ``post`` (the DFL conv) is bypassed while training."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU())
        self.pre = nn.Conv2d(8, 4, 1)
        self.post = nn.Conv2d(4, 2, 1)

    def forward(self, x):
        h = self.pre(self.body(x))
        if self.training:
            return h
        return self.post(h.softmax(1))


def _quantize(tmp_path):
    torch.manual_seed(0)
    adapter = ModelAdapter(EvalHead(), config_dict={
        'img_size': IMG, 'export_img_size': IMG, 'pattern': 'conv|input', 'onnx_mapping_dir': str(tmp_path)})
    return adapter.quantize(generate_bitwidth_mapping=False)


@pytest.mark.unit
def test_eval_only_layer_is_initialized(tmp_path):
    model = _quantize(tmp_path)
    post = model.post
    assert post.quan_a_fn.init_state == 1 and post.quan_w_fn.init_state == 1
    assert post.quan_a_fn.s.item() != 1.0  # the constructor value would be averaged into an EMA copy
    assert model.training


@pytest.mark.unit
def test_only_eval_only_quantizers_are_touched(tmp_path):
    from neutrino.primitives.quantization.quantizer_init import init_eval_only_quantizers
    model = _quantize(tmp_path)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    flags = {n: m.init_state for n, m in model.named_modules() if hasattr(m, 'init_state')}
    assert init_eval_only_quantizers(model, (torch.rand(2, 3, IMG, IMG),)) == []  # nothing left to do
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    assert flags == {n: m.init_state for n, m in model.named_modules() if hasattr(m, 'init_state')}


@pytest.mark.unit
def test_training_quantizers_and_batchnorm_are_unchanged(tmp_path):
    from neutrino.primitives.quantization.quantizer_init import init_eval_only_quantizers
    torch.manual_seed(0)
    net = EvalHead()
    adapter = ModelAdapter(net, config_dict={
        'img_size': IMG, 'export_img_size': IMG, 'pattern': 'conv|input', 'onnx_mapping_dir': str(tmp_path)})
    model = adapter.quantize(generate_bitwidth_mapping=False)
    # Reset the eval-only layer as if quantize() had not initialized it, then call the function directly.
    for q in (model.post.quan_a_fn, model.post.quan_w_fn):
        q.init_state = 0
    with torch.no_grad():
        model.post.quan_a_fn.s.fill_(1.0)
    stats = {k: v.clone() for k, v in model.state_dict().items() if 'bn' in k or 'running' in k or 'tracked' in k}
    others = {k: v.clone() for k, v in model.state_dict().items() if 'post' not in k}
    assert set(init_eval_only_quantizers(model, (torch.rand(2, 3, IMG, IMG),))) == {'post.quan_w_fn', 'post.quan_a_fn'}
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in others.items())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in stats.items())
    assert model.post.quan_a_fn.s.item() != 1.0
