###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Fake-quant export of quantizers trained with fewer than 8 bits.

``torch.onnx`` exports fake quantization only with 8-bit ranges, so the fake-quant export uses the
8-bit range. The quantizers clamp to the trained range first, so that the exported graph still
clips what the trained quantizer clips.
"""

import io

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from neutrino.export.model_exporter import _finalize_fakequant16
from neutrino.primitives.quantization.algorithms.qat.qat_base import (
    QATQuan_a_asym,
    QATQuan_a_sym,
    QATQuan_w,
)


def _quantizer(kind, bit):
    if kind == "w_tensor":
        q = QATQuan_w(bit, all_positive=False, per_channel=False)
        q.s.data = torch.tensor(0.05)
        axis = None
    elif kind == "w_channel":
        q = QATQuan_w(bit, all_positive=False, per_channel=True)
        q.s = torch.nn.Parameter(torch.linspace(0.03, 0.08, 6).reshape(6, 1, 1, 1))
        axis = 0
    elif kind == "a_sym":
        q = QATQuan_a_sym(bit, all_positive=False, per_channel=False)
        q.s.data = torch.tensor(0.05)
        axis = None
    elif kind == "a_sym_unsigned":
        q = QATQuan_a_sym(bit, all_positive=True, per_channel=False)
        q.s.data = torch.tensor(0.05)
        axis = None
    else:
        q = QATQuan_a_asym(bit, all_positive=False, per_channel=False)
        q.s.data = torch.tensor(0.05)
        q.z.data = torch.tensor([3.0])
        axis = None
    q.init_state = 1
    return q, axis


def _data(kind):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(6, 4, 3, 3, generator=gen)
    return x.abs() if kind == "a_sym_unsigned" else x


KINDS = ["w_tensor", "w_channel", "a_sym", "a_sym_unsigned", "a_asym"]


class _Export(torch.nn.Module):
    def __init__(self, quantizer):
        super().__init__()
        self.quantizer = quantizer

    def forward(self, x):
        return self.quantizer.forward_export_fakequant(x)


def _trained(quantizer, x):
    quantizer.set_thresholds()
    return quantizer(x).detach()


def _consumers_of_input(onnx_bytes):
    graph = onnx.load_from_string(onnx_bytes).graph
    return {node.op_type for node in graph.node if "x" in node.input}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bit", [2, 4, 6])
def test_export_matches_the_trained_quantizer(kind, bit):
    quantizer, _ = _quantizer(kind, bit)
    x = _data(kind)
    expected = _trained(quantizer, x)
    out = quantizer.forward_export_fakequant(x)
    assert torch.allclose(out, expected, atol=1e-6)
    # The scale is small enough that the trained range clips: the check is not trivial.
    assert (x - expected).abs().max() > 0.1


@pytest.mark.parametrize("kind", KINDS)
def test_without_the_clamp_the_8_bit_range_would_not_clip(kind):
    quantizer, _ = _quantizer(kind, 4)
    x = _data(kind)
    quantizer.set_thresholds(8)
    s = quantizer.s.detach()
    unclamped = (torch.fake_quantize_per_channel_affine(
        x, s.flatten(), torch.zeros(s.numel(), dtype=torch.int32), 0, quantizer.thd_neg, quantizer.thd_pos)
        if kind == "w_channel" else torch.fake_quantize_per_tensor_affine(
            x, float(s), int(quantizer.z.item()) if kind == "a_asym" else 0, quantizer.thd_neg, quantizer.thd_pos))
    assert not torch.allclose(unclamped, _trained(quantizer, x), atol=1e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_8_bit_is_unchanged(kind):
    quantizer, _ = _quantizer(kind, 8)
    x = _data(kind)
    buffer = io.BytesIO()
    torch.onnx.export(_Export(quantizer), x, buffer, opset_version=15, input_names=["x"], dynamo=False)
    # The input goes straight to the quantizer, with no clamp before it.
    assert _consumers_of_input(buffer.getvalue()) == {"QuantizeLinear"}
    assert torch.allclose(quantizer.forward_export_fakequant(x), _trained(quantizer, x), atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bit", [2, 4, 16])
def test_onnx_export_and_runtime_match_the_trained_quantizer(kind, bit):
    quantizer, _ = _quantizer(kind, bit)
    x = _data(kind)
    expected = _trained(quantizer, x).numpy()
    buffer = io.BytesIO()
    torch.onnx.export(_Export(quantizer), x, buffer, opset_version=15, input_names=["x"], dynamo=False)
    data = buffer.getvalue()
    if bit == 16:
        model = _finalize_fakequant16(data)
        assert any(n.domain == "com.microsoft" and n.op_type == "QuantizeLinear" for n in model.graph.node)
        data = model.SerializeToString()
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    out = session.run(None, {"x": x.numpy()})[0]
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_wider_than_8_bit_is_not_clamped():
    quantizer, _ = _quantizer("w_tensor", 12)
    x = _data("w_tensor")
    buffer = io.BytesIO()
    torch.onnx.export(_Export(quantizer), x, buffer, opset_version=15, input_names=["x"], dynamo=False)
    assert _consumers_of_input(buffer.getvalue()) == {"QuantizeLinear"}


def test_two_bit_asymmetric_halfway_rounding_with_odd_zero_point():
    quantizer = QATQuan_a_asym(2, all_positive=True, per_channel=False)
    quantizer.s.data = torch.tensor(0.25)
    quantizer.z.data = torch.tensor([1.25])
    quantizer.init_state = 1
    x = torch.tensor([-1.0, 0.125, 0.375, 1.0])
    expected = torch.tensor([-0.25, 0.0, 0.5, 0.5])
    torch.testing.assert_close(_trained(quantizer, x), expected)
    torch.testing.assert_close(quantizer.forward_export_fakequant(x), expected)


@pytest.mark.parametrize("kind", ["w_tensor", "w_channel"])
def test_4_bit_graph_clamps_the_input_before_the_quantizer(kind):
    quantizer, _ = _quantizer(kind, 4)
    buffer = io.BytesIO()
    torch.onnx.export(_Export(quantizer), _data(kind), buffer, opset_version=15, input_names=["x"], dynamo=False)
    assert _consumers_of_input(buffer.getvalue()) <= {"Clip", "Max"}
