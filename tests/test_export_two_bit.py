import json
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import quant_pre_process

from neutrino.export.export_onnx import export_quantized_onnx
from neutrino.export.get_override_config import get_override_config_dict
from neutrino.export.model_exporter import ModelExporter
from neutrino.debug import analyze_onnx
from neutrino.primitives.quantization.algorithms import ExportMode
from neutrino.primitives.quantization.algorithms.qat.qat_convbn_fused import QATConv2DBN
from neutrino.primitives.quantization.algorithms.qat.qat_linear import QATLinear


def _conv_fixture(tmp_path, *, qat=False, unsigned=False, invalid_scale=False, dynamic=False):
    shape = ["batch" if dynamic else 1, 1, 5]
    weights = numpy_helper.from_array(np.ones((1, 1, 1), dtype=np.float32), "w")
    values = np.array([[[1., -1., 0.1, 0.125, 0.375]]], dtype=np.float32)
    if unsigned:
        values = np.array([[[2., -1., 0.1, 0.125, 0.375]]], dtype=np.float32)
    np.save(tmp_path / "calib_data.npy", values)

    def save(name, nodes, inits):
        graph = helper.make_graph(nodes, name, [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
        ], [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)], inits)
        path = str(tmp_path / f"{name}.onnx")
        onnx.save_model(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path)
        return path

    original = save("float", [helper.make_node("Conv", ["x", "w"], ["y"], name="conv")], [weights])
    learned = None
    if qat:
        dtype = np.uint8 if unsigned else np.int8
        scale = np.float32(0 if invalid_scale else 0.25)
        zp = np.asarray(1 if unsigned else 0, dtype=dtype)
        # Also provide a learned output scale so output requantization does not mask error.
        nodes = [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "s", "z"], ["x_dq"]),
            helper.make_node("Conv", ["x_dq", "w"], ["y_float"], name="conv"),
            helper.make_node("QuantizeLinear", ["y_float", "s", "z"], ["y_q"]),
            helper.make_node("DequantizeLinear", ["y_q", "s", "z"], ["y"]),
        ]
        learned = save("learned", nodes, [weights, numpy_helper.from_array(scale, "s"),
                                         numpy_helper.from_array(zp, "z")])
    return original, learned, values


def _session(path, level, optimized=None):
    options = ort.SessionOptions()
    options.graph_optimization_level = level
    options.intra_op_num_threads = 1
    if optimized is not None:
        options.optimized_model_filepath = str(optimized)
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@pytest.mark.integration
@pytest.mark.parametrize("unsigned", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_qat_two_bit_activations_use_learned_parameters(tmp_path, unsigned, dynamic):
    original, learned, values = _conv_fixture(tmp_path, qat=True, unsigned=unsigned, dynamic=dynamic)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {"abits": 2, "act_polarity": "unipolar" if unsigned else "bipolar"}}))
    output = str(tmp_path / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(
            original, learned, output, calib_dataset_path=str(tmp_path), layer_map_path=str(layer_map),
            fakequant_calibration=True,
        )
    expected = [0.5, -0.25, 0., 0., 0.5] if unsigned else [0.25, -0.5, 0., 0., 0.25]
    for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        session = _session(output, level)
        quant = json.loads(session.get_modelmeta().custom_metadata_map["neutrino.quant_layout"])
        assert quant["x"]["logical_bits"] == 2
        assert quant["x"]["storage"] == ("UINT8" if unsigned else "INT8")
        assert quant["x"]["scale"] == 0.25
        assert quant["x"]["zero_point"] == (1 if unsigned else 0)
        actual = session.run(None, {"x": values})[0]
        np.testing.assert_array_equal(actual.flatten(), expected)

    preprocessed = onnx.load(tmp_path / "float_preprocessed.onnx")
    expected_imports = {op.domain: op.version for op in preprocessed.opset_import}
    expected_imports["com.microsoft"] = 1
    for path in (output, tmp_path / "float_preprocessed_fqcalib.onnx"):
        model = onnx.load(path)
        assert model.ir_version == 8
        assert expected_imports[""] == 17
        assert {op.domain: op.version for op in model.opset_import} == expected_imports
        clip = next(node for node in model.graph.node if node.op_type == "Clip" and node.input[0] == "x")
        quantize = next(node for node in model.graph.node
                        if node.op_type == "QuantizeLinear" and node.input[0] == clip.output[0])
        assert quantize.domain == ""

    if not unsigned and not dynamic:
        report = analyze_onnx(fp32=original, qat=output, calib_data=values, comparisons=["qat_vs_fp32"])
        quant = report.layer("conv")["quant"]["qat"]
        assert quant["bits"] == 2 and quant["storage_bits"] == 8
        assert quant["representable_range"] == 0.75
        assert quant["clip_frac"] == 0.0
        assert report.data["run_meta"]["quant_width_sources"]["qat"] == ["metadata"]

        model = onnx.load(output)
        input_clip = next(node for node in model.graph.node if node.op_type == "Clip" and node.input[0] == "x")
        input_q = next(node for node in model.graph.node if input_clip.output[0] in node.input)
        input_q.input[0] = "x"
        model.graph.node.remove(input_clip)
        onnx.save(model, output)
        report = analyze_onnx(fp32=original, qat=output, calib_data=values, comparisons=["qat_vs_fp32"])
        assert report.layer("conv")["quant"]["qat"]["clip_frac"] == 0.6
        assert "export_mismatch" in {flag["rule"] for flag in report.layer("conv")["flags"]}


@pytest.mark.integration
@pytest.mark.parametrize("all_zero", [False, True])
def test_ptq_two_bit_activation_scale_comes_from_calibration(tmp_path, all_zero):
    original, _, values = _conv_fixture(tmp_path)
    if all_zero:
        np.save(tmp_path / "calib_data.npy", np.zeros_like(values))
    output = str(tmp_path / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(
            original, output_path=output, calib_dataset_path=str(tmp_path), a_quant_bits=2,
            activation_symmetric=False,
        )
    session = _session(output, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    info = json.loads(session.get_modelmeta().custom_metadata_map["neutrino.quant_layout"])["x"]
    assert info["scale"] == pytest.approx((1e-8 if all_zero else 2) / 3)
    assert info["zero_point"] == (-2 if all_zero else 0)
    if all_zero:
        np.testing.assert_array_equal(session.run(None, {"x": np.zeros_like(values)})[0], np.zeros_like(values))


@pytest.mark.integration
@pytest.mark.parametrize("unsigned", [False, True])
def test_ptq_two_bit_weights_are_clamped_per_channel(tmp_path, unsigned):
    original, _, _ = _conv_fixture(tmp_path)
    model = onnx.load(original)
    weights = np.array([[[-4., -1., 1.]], [[0., 0.25, 1.]]], dtype=np.float32)
    model.graph.initializer[0].CopyFrom(numpy_helper.from_array(weights, "w"))
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 2
    model.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 3
    onnx.save_model(model, original)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {"weight_polarity": "unipolar" if unsigned else "bipolar"}}))
    output = str(tmp_path / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(
            original, output_path=output, calib_dataset_path=str(tmp_path), layer_map_path=str(layer_map),
            w_quant_bits=2, per_channel=True,
        )
    quantized = onnx.load(output)
    layout = json.loads({p.key: p.value for p in quantized.metadata_props}["neutrino.quant_layout"])
    info = layout["w"]
    assert info["logical_bits"] == 2
    assert info["storage"] == ("UINT8" if unsigned else "INT8")
    assert len(info["scale"]) == 2
    params = next(entry for entry in quantized.graph.initializer if entry.name == info["quantized_tensor"])
    codes = numpy_helper.to_array(params)
    qmin, qmax = (0, 3) if unsigned else (-2, 1)
    expected = np.clip(np.rint(weights / np.asarray(info["scale"])[:, None, None]), qmin, qmax)
    np.testing.assert_array_equal(codes, expected)


@pytest.mark.integration
@pytest.mark.parametrize("folded,wbits,abits", [(False, 2, 8), (True, 2, 8), (True, 16, 16)])
def test_qat_weights_match_trained_linear_and_folded_conv(tmp_path, folded, wbits, abits):
    if folded:
        # A nontrivial BN scale guards against quantizing the unfused Conv weight.
        conv = torch.nn.Conv2d(1, 2, 1)
        bn = torch.nn.BatchNorm2d(2)
        bn.weight.data.copy_(torch.tensor([2., 0.5]))
        model = QATConv2DBN(conv, bn, wbits=wbits, abits=abits, act_bipolar=True, channel_quant=True)
        values = torch.tensor([[[[1., -1., 0., 0.5]]]])
    else:
        model = QATLinear(torch.nn.Linear(4, 2), wbits=wbits, abits=abits, act_bipolar=True, channel_quant=True)
        values = torch.tensor([[1., -1., 0., 0.5]])
    model.eval()
    model.weight.data.fill_(1)
    model.bias.data.zero_()
    model.quan_w_fn.s.data.fill_(0.25)
    model.quan_a_fn.s.data.fill_(0.015625)
    model.quan_a_fn.init_state = model.quan_w_fn.init_state = 1
    if folded:
        model.quan_a_out_fn.s.data.fill_(0.015625)
        model.quan_a_out_fn.init_state = 1
    with torch.no_grad():
        expected = model(values).numpy()

    exporter = ModelExporter(model)
    for mode in (ExportMode.MANUAL_EXPORT, ExportMode.FAKE_QUANT_EXPORT):
        source = str(tmp_path / f"{mode.value}.onnx")
        assert exporter.export_to_onnx(values, source, mode, opset_version=17)
        quant_pre_process(source, str(tmp_path / f"{mode.value}_processed.onnx"), skip_symbolic_shape=True)
    np.save(tmp_path / "calib_data.npy", values.numpy())
    output = str(tmp_path / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(
            str(tmp_path / "manual_processed.onnx"), str(tmp_path / "fake_processed.onnx"), output,
            w_quant_bits=wbits, a_quant_bits=abits, per_channel=True,
            calib_dataset_path=str(tmp_path), fakequant_calibration=True,
        )
    session = _session(output, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    info = json.loads(session.get_modelmeta().custom_metadata_map["neutrino.quant_layout"])
    weights = next(value for value in info.values() if value["logical_bits"] == wbits and isinstance(value["scale"], list))
    assert weights["scale"] == [0.25, 0.25]
    assert onnx.load(output).ir_version == onnx.load(tmp_path / "manual.onnx").ir_version == 8
    np.testing.assert_allclose(session.run(None, {"input": values.numpy()})[0], expected, atol=0.015625)


@pytest.mark.unit
def test_two_bit_qat_rejects_invalid_scale(tmp_path):
    original, learned, _ = _conv_fixture(tmp_path, qat=True, invalid_scale=True)
    with pytest.raises(ValueError, match="Invalid 2-bit scale for 'x'"):
        export_quantized_onnx(original, learned, calib_dataset_path=str(tmp_path), a_quant_bits=2)


@pytest.mark.unit
def test_two_bit_qat_does_not_replace_missing_learned_weights_with_ptq(tmp_path):
    original, learned, _ = _conv_fixture(tmp_path, qat=True)
    with pytest.raises(ValueError, match="No learned 2-bit QAT parameters for 'w'.*'conv'") as error:
        export_quantized_onnx(original, learned, calib_dataset_path=str(tmp_path), w_quant_bits=2)
    assert "check that this tensor has a 2-bit quantizer in the checkpoint" in str(error.value)


@pytest.mark.integration
@pytest.mark.parametrize("fakequant_calibration", [False, True])
def test_qat_excluded_matmul_needs_no_learned_inputs(tmp_path, fakequant_calibration):
    original, learned, _ = _conv_fixture(tmp_path, qat=True)
    for path in (original, learned):
        model = onnx.load(path)
        model.graph.node.extend([
            helper.make_node("Transpose", ["x"], ["x_t"], perm=[0, 2, 1]),
            helper.make_node("MatMul", ["x_t", "x"], ["attn"], name="attention"),
        ])
        model.graph.output.append(helper.make_tensor_value_info("attn", TensorProto.FLOAT, [1, 5, 5]))
        onnx.save(model, path)

    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {"abits": 2}, "attention": {"abits": 16}}))
    output = str(tmp_path / "quantized.onnx")
    kwargs = dict(
        calib_dataset_path=str(tmp_path), layer_map_path=str(layer_map),
        op_types_to_quantize=["Conv", "MatMul"], fakequant_calibration=fakequant_calibration,
    )
    with pytest.raises(ValueError, match="No learned 16-bit QAT parameters for 'x_t'.*'attention'") as error:
        export_quantized_onnx(original, learned, output, **kwargs)
    assert "add its ONNX node name to 'nodes_to_exclude'" in str(error.value)
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(original, learned, output, nodes_to_exclude=["attention"], **kwargs)

    paths = [output]
    if fakequant_calibration:
        paths.append(tmp_path / "float_preprocessed_fqcalib.onnx")
    for path in paths:
        model = onnx.load(path)
        attention = next(node for node in model.graph.node if node.name == "attention")
        assert attention.op_type == "MatMul"
        assert attention.input[0] == "x_t"
        assert list(attention.output) == ["attn"]
    layout = json.loads({p.key: p.value for p in onnx.load(output).metadata_props}["neutrino.quant_layout"])
    assert layout["x"]["logical_bits"] == 2
    assert layout["x"]["scale"] == 0.25


@pytest.mark.unit
def test_two_bit_override_build_failure_does_not_fall_back(tmp_path):
    original, _, _ = _conv_fixture(tmp_path)
    with patch("neutrino.export.export_onnx.get_override_config_dict", side_effect=RuntimeError("test layer")):
        with pytest.raises(ValueError, match="Could not build 2-bit.*test layer"):
            export_quantized_onnx(original, calib_dataset_path=str(tmp_path), w_quant_bits=2)


@pytest.mark.integration
def test_layer_width_can_override_two_bit_weight_default(tmp_path):
    original, _, _ = _conv_fixture(tmp_path)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {"wbits": 8}}))
    output = str(tmp_path / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(original, output_path=output, calib_dataset_path=str(tmp_path),
                              w_quant_bits=2, layer_map_path=str(layer_map))
    model = onnx.load(output)
    codes = next(initializer for initializer in model.graph.initializer if initializer.name == "w_quantized")
    assert numpy_helper.to_array(codes).item() > 1


@pytest.mark.unit
def test_two_bit_override_rejects_conflicting_consumers(tmp_path):
    original, _, _ = _conv_fixture(tmp_path)
    model = onnx.load(original)
    model.graph.node.append(helper.make_node("Conv", ["x", "w"], ["other"], name="second"))
    onnx.save_model(model, original)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {"abits": 2}, "second": {"abits": 8}}))
    with pytest.raises(ValueError, match=r"'x'.*2-bit.*'conv'.*8-bit.*'second'"):
        get_override_config_dict(original, None, 8, layer_map)


@pytest.mark.unit
@pytest.mark.parametrize("layer_abits,default_bits,expected_bits,expected_type", [
    (8, 16, 8, "QInt8"),
    (16, 8, 16, "QInt16"),
    (None, 16, 16, "QInt16"),
])
def test_hidden_conv_output_follows_layer_width(tmp_path, layer_abits, default_bits, expected_bits, expected_type):
    original, _, _ = _conv_fixture(tmp_path)
    model = onnx.load(original)
    # conv -> Sigmoid -> second: the first conv's output is hidden and has no Conv consumer.
    model.graph.node[0].output[0] = "hidden"
    model.graph.node.extend([
        helper.make_node("Sigmoid", ["hidden"], ["act"]),
        helper.make_node("Conv", ["act", "w"], ["y"], name="second"),
    ])
    onnx.save_model(model, original)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {} if layer_abits is None else {"abits": layer_abits}}))
    tensor_bits = {}
    overrides = get_override_config_dict(original, None, 8, layer_map,
                                         default_activation_bits=default_bits, tensor_bits=tensor_bits)
    assert tensor_bits["hidden"] == expected_bits
    assert overrides["hidden"][0]["quant_type"] == expected_type


@pytest.mark.unit
@pytest.mark.parametrize("act_symmetric", [True, False, None])
def test_hidden_conv_output_follows_layer_act_symmetric(tmp_path, act_symmetric):
    original, _, _ = _conv_fixture(tmp_path)
    model = onnx.load(original)
    model.graph.node[0].output[0] = "hidden"
    model.graph.node.extend([
        helper.make_node("Sigmoid", ["hidden"], ["act"]),
        helper.make_node("Conv", ["act", "w"], ["y"], name="second"),
    ])
    onnx.save_model(model, original)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {} if act_symmetric is None else {"act_symmetric": act_symmetric}}))
    overrides = get_override_config_dict(original, None, 8, layer_map)
    # Without a layer setting, ONNX Runtime's export-wide ActivationSymmetric applies.
    assert overrides["hidden"][0].get("symmetric") == act_symmetric


@pytest.mark.integration
@pytest.mark.parametrize("wbits,abits,qat,unsigned,dynamic", [
    (16, 8, False, False, False),
    (8, 16, False, True, True),
    (16, 8, True, True, False),
    (8, 16, True, False, True),
    (16, 16, True, True, False),
    (2, 16, True, False, True),
])
def test_cpu_16bit_linear_export(tmp_path, wbits, abits, qat, unsigned, dynamic):
    weight = torch.nn.Linear(4, 2)
    weight.weight.data.copy_(torch.tensor([[0.5, 0.125, 0.25, 0.5], [0.25, 0.5, 0.125, 0.25]]))
    weight.bias.data.copy_(torch.tensor([0.125, 0.25]))
    x = torch.tensor([[1.0, 0.25, 0.5, 0.125]])
    model = QATLinear(weight, wbits, abits, act_bipolar=not unsigned,
                      polarity="unipolar" if unsigned else "bipolar", channel_quant=True)
    model.eval()
    model.quan_w_fn.s.data.fill_(0.25 if wbits == 2 else 1 / 1024 if wbits == 16 else 1 / 64)
    model.quan_a_fn.s.data.fill_(1 / 1024 if abits == 16 else 1 / 64)
    model.quan_w_fn.init_state = model.quan_a_fn.init_state = 1
    with torch.no_grad():
        expected = (model if qat else weight)(x).numpy()
    exporter = ModelExporter(model)
    original, fake = str(tmp_path / "manual.onnx"), str(tmp_path / "fake.onnx")
    assert exporter.export_to_onnx(x, original, ExportMode.MANUAL_EXPORT, opset_version=19)
    if qat:
        assert exporter.export_to_onnx(x, fake, ExportMode.FAKE_QUANT_EXPORT, opset_version=19)
    source = str(tmp_path / "dynamic_manual.onnx") if dynamic else original
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"/Gemm": {"wbits": wbits, "abits": abits,
                                              "act_polarity": "unipolar" if unsigned else "bipolar",
                                              "weight_polarity": "unipolar" if unsigned else "bipolar"}}))
    np.save(tmp_path / "calib_data.npy", x.numpy())
    output = str(tmp_path / "quantized.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        export_quantized_onnx(source, fake if qat else None, output, w_quant_bits=wbits, a_quant_bits=abits,
                              per_channel=True, calib_dataset_path=str(tmp_path), layer_map_path=str(layer_map),
                              fakequant_calibration=qat)
    model_onnx = onnx.load(output)
    assert model_onnx.ir_version == onnx.load(source).ir_version == 9  # torch's opset-19 artifact
    assert {"": 19, "com.microsoft": 1}.items() <= {o.domain: o.version for o in model_onnx.opset_import}.items()
    model_layout = json.loads({p.key: p.value for p in model_onnx.metadata_props}["neutrino.quant_layout"])
    option = "UINT16" if unsigned else "INT16"
    data_dtypes = {i.name: TensorProto.DataType.Name(i.data_type) for i in model_onnx.graph.initializer}
    for name in (("weight",) if wbits == 16 else ()) + (("input", "output") if abits == 16 else ()):
        info = model_layout[name]
        assert info["logical_bits"] == 16 and info["storage"] == option
        matching = [n for n in model_onnx.graph.node if info["quantized_tensor"] in n.input or
                    info["quantized_tensor"] in n.output]
        assert any(n.domain == "com.microsoft" and data_dtypes.get(n.input[2]) == option for n in matching)
    if qat:
        if wbits == 16:
            assert model_layout["weight"]["scale"] == [1 / 1024, 1 / 1024]
        if abits == 16:
            assert model_layout["input"]["scale"] == 1 / 1024
    optimized = tmp_path / "optimized.onnx"
    for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        session = _session(output, level, optimized if level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL else None)
        values = x.repeat(2, 1).numpy() if dynamic else x.numpy()
        np.testing.assert_allclose(session.run(None, {"input": values})[0],
                                   np.repeat(expected, values.shape[0], axis=0), atol=0.012)
    assert not any(n.op_type in {"QLinearConv", "QGemm", "QLinearMatMul", "MatMulInteger"}
                   for n in onnx.load(optimized).graph.node)
    if qat:
        report = analyze_onnx(fp32=source, qat=output, qat_fakequant=fake, calib_data=x.numpy())
        layer = report.layer("/Gemm")
        if wbits == 16:
            assert layer["quant"]["qat"]["weight"]["storage_bits"] == 16
        assert layer["comparisons"]["qat_vs_fakequant"]["sqnr_db"] > 35
        assert "export_mismatch" not in {flag["rule"] for flag in layer["flags"]}


@pytest.mark.integration
@pytest.mark.parametrize("wbits,abits,dynamic,bias_overflow", [
    (2, 8, False, False), (8, 2, True, False), (2, 2, True, False),
    (16, 16, False, False), (16, 16, False, True),
])
def test_cpu_low_bit_qmn_export(tmp_path, capsys, wbits, abits, dynamic, bias_overflow):
    model = QATLinear(torch.nn.Linear(4, 1), wbits, abits, act_bipolar=True)
    model.eval()
    model.weight.data.fill_(0.25)
    model.bias.data.fill_(0.5 if bias_overflow else 0)
    model.quan_w_fn.s.data.fill_(2 ** -18 if bias_overflow else 0.25)
    model.quan_a_fn.s.data.fill_(2 ** -18 if bias_overflow else 0.25)
    model.quan_w_fn.init_state = model.quan_a_fn.init_state = 1
    x = torch.tensor([[1., -1., 0.125, 0.375]])
    exporter = ModelExporter(model)
    original, fake = str(tmp_path / "manual.onnx"), str(tmp_path / "fake.onnx")
    assert exporter.export_to_onnx(x, original, ExportMode.MANUAL_EXPORT, opset_version=17)
    assert exporter.export_to_onnx(x, fake, ExportMode.FAKE_QUANT_EXPORT, opset_version=17)
    if dynamic:
        original = str(tmp_path / "dynamic_manual.onnx")
    np.save(tmp_path / "calib_data.npy", x.numpy())
    output = tmp_path / "quantized.onnx"
    kwargs = dict(w_quant_bits=wbits, a_quant_bits=abits, calib_dataset_path=str(tmp_path),
                  activation_symmetric=bias_overflow,
                  quantization_type={"weights": "qmn", "activations": "qmn", "qmn_rounding": "nearest"})
    with patch("neutrino.export.export_onnx.benchmark"):
        info = export_quantized_onnx(original, fake, str(output), **kwargs)
    if bias_overflow:
        warning = "bias 'bias' overflows int32 and was clipped"
        assert warning in capsys.readouterr().out
        assert any(warning in message for message in info["qmn_activations"]["warnings"])
        initializers = {tensor.name: numpy_helper.to_array(tensor)
                        for tensor in onnx.load(output).graph.initializer}
        assert initializers["bias_quantized"].item() == np.iinfo(np.int32).max
        return
    assert "WARNING: ActivationSymmetric = false; QMN activation overrides still use zero point 0" in (
        capsys.readouterr().out
    )
    metadata = {p.key: p.value for p in onnx.load(output).metadata_props}
    assert json.loads(metadata["neutrino.quant_layout"])["input"]["zero_point"] == 0
    if wbits in (2, 16):
        weights = info["qmn_tensors"]["weight"]
        assert weights["bits"] == wbits and weights["storage"] == ("INT8" if wbits == 2 else "INT16")
        assert weights["int_bits"] == [wbits - 3]
        assert weights["scale"] == [0.25]
    if abits in (2, 16):
        activation = info["qmn_activations"]["tensors"]["input"]
        assert activation["bits"] == abits and activation["status"] == "ok"
        assert activation["int_bits"] == abits - 3
    for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        actual = _session(output, level).run(None, {"input": x.numpy()})[0]
        assert np.isfinite(actual).all()


@pytest.mark.integration
def test_two_bit_qmn_preserves_asymmetric_export_default(tmp_path):
    original, learned, _ = _conv_fixture(tmp_path, qat=True)
    for path in (original, learned):
        model = onnx.load(path)
        model.graph.initializer.append(numpy_helper.from_array(np.float32(2), "offset"))
        model.graph.node.append(helper.make_node("Add", ["y", "offset"], ["result"], name="offset_add"))
        model.graph.output[0].name = "result"
        onnx.save(model, path)
    layer_map = tmp_path / "layers.json"
    layer_map.write_text(json.dumps({"conv": {"abits": 2, "quantization_type": {
        "activations": "qmn", "qmn_rounding": "nearest",
    }}}))
    output = tmp_path / "out.onnx"
    with patch("neutrino.export.export_onnx.benchmark"):
        result = export_quantized_onnx(
            original, learned, str(output), calib_dataset_path=str(tmp_path),
            layer_map_path=str(layer_map), activation_symmetric=False,
        )
    model = onnx.load(output)
    layout = json.loads({p.key: p.value for p in model.metadata_props}["neutrino.quant_layout"])
    assert result["qmn_activations"]["tensors"]["x"]["status"] == "ok"
    assert layout["x"]["logical_bits"] == 2
    assert layout["x"]["scale"] == 0.25
    assert layout["x"]["zero_point"] == 0
    assert "result" not in result["qmn_activations"]["tensors"]
    assert layout["result"]["zero_point"] == -128


@pytest.mark.integration
def test_two_bit_qmn_keeps_relu_and_quantizes_global_activation_constant(tmp_path):
    original, learned, values = _conv_fixture(tmp_path, qat=True)
    for path in (original, learned):
        model = onnx.load(path)
        relu = helper.make_node("Relu", ["x"], ["positive"], name="relu")
        model.graph.node[0].input[0] = "positive"
        model.graph.node.insert(0, relu)
        model.graph.initializer.append(numpy_helper.from_array(np.float32(0.75), "offset"))
        model.graph.node.append(helper.make_node("Add", ["y", "offset"], ["result"], name="offset_add"))
        model.graph.output[0].name = "result"
        onnx.save(model, path)

    output = str(tmp_path / "out.onnx")
    with patch("neutrino.export.export_onnx.benchmark"):
        result = export_quantized_onnx(
            original, learned, output, a_quant_bits=2, calib_dataset_path=str(tmp_path),
            quantization_type={"activations": "qmn", "qmn_rounding": "mse"},
        )
    assert result["qmn_activations"]["constants"]["offset"]["bits"] == 2
    assert result["qmn_activations"]["constants"]["offset"]["storage"] == "INT8"
    model = onnx.load(output)
    nodes = {node.output[0]: node for node in model.graph.node}
    for node in nodes.values():
        if node.op_type == "Clip" and node.input[0] == "positive":
            assert nodes[node.input[0]].op_type == "Relu"
            break
    else:
        pytest.fail("The added 2-bit clamp should follow the original Relu")
    expected = _session(output, ort.GraphOptimizationLevel.ORT_DISABLE_ALL).run(None, {"x": values})
    optimized = _session(output, ort.GraphOptimizationLevel.ORT_ENABLE_ALL).run(None, {"x": values})
    np.testing.assert_array_equal(optimized, expected)
