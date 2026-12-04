"""Compatibility fixtures captured from the legacy exporter on ONNX 1.16.1 / ORT 1.20.1."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from neutrino.export.export_onnx import (
    export_quantized_onnx,
    int4_activation_rewrite_hazards,
    ort_session_kwargs,
)


FIXTURE = Path(__file__).parent / "fixtures" / "legacy_qdq_exports.json"
CASES = [(w, a, qat, dynamic) for w in (4, 8) for a in (8,)
         for qat in (False, True) for dynamic in (False, True)]
CASES.append((4, 4, False, False))


def case_name(wbits, abits, qat, dynamic):
    return f"W{wbits}A{abits}-{'qat' if qat else 'ptq'}-{'dynamic' if dynamic else 'static'}"


def export_case(directory, wbits, abits, qat, dynamic):
    shape = ["batch" if dynamic else 1, 1, 4]
    samples = np.array([[[-1.0, -0.5, 0.125, 0.25]], [[-0.25, 0.5, 1.0, 0.0]]], dtype=np.float32)
    weights = np.array([[[-0.625, 0.375, 0.25]]], dtype=np.float32)

    def save(name, nodes, initializers):
        graph = helper.make_graph(
            nodes, name,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
            initializers,
        )
        path = str(directory / f"{name}.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
        return path

    # Relu is intentionally before Conv so A4 exercises the optimizer workaround.
    relu = helper.make_node("Relu", ["x"], ["positive"], name="relu")
    conv = helper.make_node("Conv", ["positive", "w"], ["y"], name="conv", pads=[1, 1])
    initializers = [numpy_helper.from_array(weights, "w")]
    original = save("float", [relu, conv], initializers)
    learned = None
    if qat:
        nodes = [relu]
        params = list(initializers)
        for name, scale in (("positive", 0.03125), ("w", 0.125 if wbits == 4 else 0.0078125)):
            params.extend([
                numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{name}_s"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), f"{name}_z"),
            ])
            nodes.extend([
                helper.make_node("QuantizeLinear", [name, f"{name}_s", f"{name}_z"], [f"{name}_q"]),
                helper.make_node("DequantizeLinear", [f"{name}_q", f"{name}_s", f"{name}_z"], [f"{name}_dq"]),
            ])
        nodes.append(helper.make_node("Conv", ["positive_dq", "w_dq"], ["y"], name="conv", pads=[1, 1]))
        learned = save("learned", nodes, params)
    np.save(directory / "calib_data.npy", samples)
    output = str(directory / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(
            original, model_with_qdq=learned, output_path=output, calib_dataset_path=str(directory),
            w_quant_bits=wbits, a_quant_bits=abits, fakequant_calibration=qat,
        )

    model = onnx.load(output)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(output, options, providers=["CPUExecutionProvider"], **ort_session_kwargs(output))
    values = session.run(None, {"x": samples if dynamic else samples[:1]})
    return {
        "ir": model.ir_version,
        "opsets": {entry.domain: entry.version for entry in model.opset_import},
        "initializers": {entry.name: TensorProto.DataType.Name(entry.data_type) for entry in model.graph.initializer},
        "inputs": {entry.name: entry.shape for entry in session.get_inputs()},
        "outputs": {entry.name: entry.shape for entry in session.get_outputs()},
        "hazards": [list(pair) for pair in int4_activation_rewrite_hazards(output)],
        "values": [array.tolist() for array in values],
    }


@pytest.mark.integration
@pytest.mark.parametrize("case", CASES, ids=[case_name(*case) for case in CASES])
def test_legacy_qdq_export_matches_baseline(tmp_path, case):
    baseline = json.loads(FIXTURE.read_text())
    if (onnx.__version__, ort.__version__, ort.get_device()) != (
        baseline["onnx"], baseline["ort"], baseline["device"],
    ):
        pytest.skip("Exact export baselines are for the pinned CPU stack")
    expected = baseline["cases"][case_name(*case)].copy()
    actual = export_case(tmp_path, *case)
    np.testing.assert_allclose(actual.pop("values"), expected.pop("values"), rtol=0, atol=1e-6)
    assert actual == expected
