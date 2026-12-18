###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests of the ONNX analysis of ``neutrino.debug`` on small synthetic graphs."""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T
from onnx import helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from neutrino.debug import COMPARISONS, AnalysisReport, DebugThresholds, analyze_onnx
from neutrino.debug.alignment import align, list_layers
from neutrino.debug.analyzer import lookup_layer_config, prepare_samples
from neutrino.debug.graph_utils import GraphIndex

RNG = np.random.RandomState(0)


def _init(name, array, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(array).astype(dtype), name)


def _weights():
    rng = np.random.RandomState(0)
    return {
        "w1": rng.randn(4, 3, 3, 3) * 0.3, "b1": rng.randn(4) * 0.1,
        "w2": rng.randn(4, 4, 3, 3) * 0.3, "b2": rng.randn(4) * 0.1,
        "wg": rng.randn(5, 4) * 0.5, "bg": rng.randn(5) * 0.1,
    }


def _finish(nodes, outputs, initializers):
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("input", T.FLOAT, [1, 3, 8, 8])],
                              outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def build_fp32():
    """input -> Conv -> Relu -> Conv -> Add(residual) -> GAP -> Flatten -> Gemm -> ArgMax."""
    w = _weights()
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], name="conv2", pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["r1", "c2"], ["a1"], name="add1"),
        helper.make_node("GlobalAveragePool", ["a1"], ["gap"], name="gap"),
        helper.make_node("Flatten", ["gap"], ["flat"], name="flat", axis=1),
        helper.make_node("Gemm", ["flat", "wg", "bg"], ["output"], name="gemm", transB=1),
        helper.make_node("ArgMax", ["output"], ["cls"], name="argmax", axis=1),
    ]
    outputs = [helper.make_tensor_value_info("output", T.FLOAT, [1, 5]),
               helper.make_tensor_value_info("cls", T.INT64, [1, 1])]
    return _finish(nodes, outputs, [_init(k, v) for k, v in w.items()])


def build_fakequant():
    """
    A fake-quant graph shaped like the QAT export with BatchNorm folded: the first Conv has no bias, a
    separate Add adds it, and every node and tensor name differs from the float graph except for the
    ones after the first Relu.
    """
    w = _weights()
    inits = [_init(k, v) for k, v in w.items() if k not in ("b1",)]
    inits.append(_init("fb1", w["b1"].reshape(1, 4, 1, 1)))

    def qdq(tensor, scale, prefix):
        inits.append(_init(f"{prefix}_s", [scale]))
        inits.append(_init(f"{prefix}_z", [0], np.int8))
        return [helper.make_node("QuantizeLinear", [tensor, f"{prefix}_s", f"{prefix}_z"], [f"{prefix}_q"],
                                 name=f"{prefix}_Q"),
                helper.make_node("DequantizeLinear", [f"{prefix}_q", f"{prefix}_s", f"{prefix}_z"], [f"{prefix}_dq"],
                                 name=f"{prefix}_DQ")]

    nodes = []
    nodes += qdq("input", 0.05, "qin")
    nodes += qdq("w1", 0.01, "qw1")
    nodes.append(helper.make_node("Conv", ["qin_dq", "qw1_dq"], ["f_c1"], name="conv1_fq", pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Add", ["f_c1", "fb1"], ["f_a1"], name="bias_add"))
    nodes += qdq("f_a1", 0.05, "qa1")
    nodes.append(helper.make_node("Relu", ["qa1_dq"], ["r1"], name="relu_fq"))
    nodes += qdq("r1", 0.05, "qr1")
    nodes += qdq("w2", 0.01, "qw2")
    nodes.append(helper.make_node("Conv", ["qr1_dq", "qw2_dq", "b2"], ["c2"], name="conv2_fq", pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Add", ["r1", "c2"], ["a1"], name="add_fq"))
    nodes.append(helper.make_node("GlobalAveragePool", ["a1"], ["gap"], name="gap_fq"))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], name="flat_fq", axis=1))
    nodes += qdq("wg", 0.01, "qwg")
    nodes.append(helper.make_node("Gemm", ["flat", "qwg_dq", "bg"], ["output"], name="gemm_fq", transB=1))
    return _finish(nodes, [helper.make_tensor_value_info("output", T.FLOAT, [1, 5])], inits)


class _Reader(CalibrationDataReader):
    def __init__(self, seed):
        rng = np.random.RandomState(seed)
        self._data = iter([{"input": rng.randn(1, 3, 8, 8).astype(np.float32)} for _ in range(16)])

    def get_next(self):
        return next(self._data, None)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("debug_models")
    paths = {name: str(folder / f"{name}.onnx") for name in ("fp32", "ptq", "qat", "fakequant")}
    onnx.save(build_fp32(), paths["fp32"])
    onnx.save(build_fakequant(), paths["fakequant"])
    quantize_static(paths["fp32"], paths["ptq"], _Reader(1), quant_format=QuantFormat.QDQ,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
    # Stands in for the QAT final model: the same float graph quantized with other calibration data.
    quantize_static(paths["fp32"], paths["qat"], _Reader(2), quant_format=QuantFormat.QDQ,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
    return paths


@pytest.fixture(scope="module")
def samples():
    return np.random.RandomState(5).randn(6, 3, 8, 8).astype(np.float32)


@pytest.fixture(scope="module")
def full_report(models, samples):
    return analyze_onnx(models["fp32"], models["ptq"], models["qat"], models["fakequant"], calib_data=samples)


class TestGraphIndex:
    def test_tap_of_a_quantized_tensor(self, models):
        index = GraphIndex(onnx.load(models["ptq"]))
        tap = index.resolve_tap("c2")
        assert tap.post == "c2_DequantizeLinear_Output" and tap.pre == "c2"
        assert tap.quant.bits == 8 and tap.quant.per_tensor
        assert tap.quant.qmin == -128 and tap.quant.qmax == 127

    def test_layer_map_is_a_fallback_for_logical_width(self, models, samples, tmp_path):
        layer_map = tmp_path / "widths.json"
        layer_map.write_text(json.dumps({"conv2": {"abits": 2, "wbits": 2}}))
        report = analyze_onnx(fp32=models["fp32"], ptq=models["ptq"], calib_data=samples,
                             layer_map_path=layer_map, num_samples=1)
        quant = report.layer("conv2")["quant"]["ptq"]
        assert quant["bits"] == quant["weight"]["bits"] == 2
        assert quant["storage_bits"] == quant["weight"]["storage_bits"] == 8
        assert quant["representable_range"] == 3 * quant["scale"]
        assert report.data["run_meta"]["quant_width_sources"]["ptq"] == ["dtype", "layer_map"]

    def test_tap_of_a_renamed_model_output(self, models):
        # The quantizer gives the graph output name to the Dequantize node.
        index = GraphIndex(onnx.load(models["ptq"]))
        tap = index.resolve_tap("output")
        assert tap.post == "output" and tap.pre == "output_QuantizeLinear_Input"
        assert tap.quant is not None

    def test_tap_without_quantizer(self, models):
        index = GraphIndex(onnx.load(models["ptq"]))
        tap = index.resolve_tap("cls")
        assert tap.post == "cls" and tap.pre is None and tap.quant is None

    def test_unknown_tensor(self, models):
        assert GraphIndex(onnx.load(models["ptq"])).resolve_tap("nope") is None

    def test_underlying_looks_through_quantizers(self, models):
        index = GraphIndex(onnx.load(models["ptq"]))
        node, _ = index.underlying("output")
        assert node.op_type == "Gemm"

    def test_dequantized_weight(self, models):
        fp32, ptq = GraphIndex(onnx.load(models["fp32"])), GraphIndex(onnx.load(models["ptq"]))
        weight = ptq.dequantized_weight("w2_DequantizeLinear_Output")
        assert weight.bits == 8 and not weight.per_channel
        np.testing.assert_allclose(weight.values, fp32.float_initializer("w2"), atol=weight.scale.max())
        assert ptq.dequantized_weight("c2") is None


class TestAlignment:
    def test_list_layers_skips_constants_and_shape_ops(self):
        nodes = [
            helper.make_node("Constant", [], ["k"], value=numpy_helper.from_array(np.float32(1.0))),
            helper.make_node("Shape", ["input"], ["s"]),
            helper.make_node("Relu", ["input"], ["r"], name="relu"),
        ]
        index = GraphIndex(_finish(nodes, [helper.make_tensor_value_info("r", T.FLOAT, [1, 3, 8, 8])], []))
        assert [layer.key for layer in list_layers(index)] == ["relu"]

    def test_multi_output_node_keys(self):
        nodes = [helper.make_node("Split", ["input"], ["a", "b", "c"], name="split", axis=1)]
        outputs = [helper.make_tensor_value_info(n, T.FLOAT, [1, 1, 8, 8]) for n in "abc"]
        layers = list_layers(GraphIndex(_finish(nodes, outputs, [])))
        assert [layer.key for layer in layers] == ["split", "split:1", "split:2"]
        assert [layer.tensor for layer in layers] == ["a", "b", "c"]

    def test_op_type_filters(self, models):
        index = GraphIndex(onnx.load(models["fp32"]))
        assert {layer.op_type for layer in list_layers(index, include_op_types=["Conv"])} == {"Conv"}
        assert "Conv" not in {layer.op_type for layer in list_layers(index, exclude_op_types=["Conv"])}

    def test_qdq_graph_matches_by_name_and_folds_relu(self, models):
        fp32, ptq = GraphIndex(onnx.load(models["fp32"])), GraphIndex(onnx.load(models["ptq"]))
        matched = align(ptq, list_layers(fp32))
        assert matched["conv2"] == "c2" and matched["add1"] == "a1" and matched["gemm"] == "output"
        # The quantizer folded Relu into conv1: the Relu output is read from conv1; conv1's own output is gone.
        assert matched["relu1"] == "r1"
        assert "conv1" not in matched

    def test_fakequant_graph_matches_by_position_and_bias_add(self, models):
        fp32, fake = GraphIndex(onnx.load(models["fp32"])), GraphIndex(onnx.load(models["fakequant"]))
        matched = align(fake, list_layers(fp32))
        # conv1 pairs with the only unmatched Conv and takes the bias Add that follows it.
        assert matched["conv1"] == "f_a1"
        assert matched["relu1"] == "r1" and matched["conv2"] == "c2" and matched["gemm"] == "output"

    def test_unequal_counts_are_left_unmatched(self, models):
        fp32 = GraphIndex(onnx.load(models["fp32"]))
        other = onnx.load(models["fakequant"])
        # Remove the second Conv: one pending Conv in the reference now has no candidate pair.
        other.graph.node.remove(next(n for n in other.graph.node if n.name == "conv2_fq"))
        other.graph.node.remove(next(n for n in other.graph.node if n.name == "conv1_fq"))
        matched = align(GraphIndex(other), list_layers(fp32))
        assert "conv1" not in matched and "conv2" not in matched


def build_unfolded(tail="batchnorm"):
    """
    The float graph with ``conv1``'s bias Add / BatchNorm kept as separate nodes, as in a fake-quant
    export with ``bn_fuse: false``. Node and tensor names are the float graph's, and the values after
    the tail are the same: only ``conv1``'s own output differs.
    """
    w = _weights()
    rng = np.random.RandomState(3)
    inits = {k: v for k, v in w.items() if k not in ("w1", "b1")}
    if tail == "batchnorm":
        gamma, mean, var, eps = rng.rand(4) + 0.5, rng.randn(4), rng.rand(4) + 0.5, 1e-5
        k = gamma / np.sqrt(var + eps)
        inits.update(w1=w["w1"] / k[:, None, None, None], bn_g=gamma, bn_b=w["b1"] + mean * k, bn_m=mean, bn_v=var)
        tail_nodes = [helper.make_node("BatchNormalization", ["c1", "bn_g", "bn_b", "bn_m", "bn_v"], ["bn1"],
                                       name="bn1", epsilon=eps)]
    else:
        inits.update(w1=w["w1"], b1r=w["b1"].reshape(1, 4, 1, 1))
        tail_nodes = [helper.make_node("Add", ["c1", "b1r"], ["bn1"], name="bias1")]
    nodes = [helper.make_node("Conv", ["input", "w1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]), *tail_nodes,
             helper.make_node("Relu", ["bn1"], ["r1"], name="relu1"),
             helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], name="conv2", pads=[1, 1, 1, 1]),
             helper.make_node("Add", ["r1", "c2"], ["a1"], name="add1"),
             helper.make_node("GlobalAveragePool", ["a1"], ["gap"], name="gap"),
             helper.make_node("Flatten", ["gap"], ["flat"], name="flat", axis=1),
             helper.make_node("Gemm", ["flat", "wg", "bg"], ["output"], name="gemm", transB=1)]
    return _finish(nodes, [helper.make_tensor_value_info("output", T.FLOAT, [1, 5])],
                   [_init(k, v) for k, v in inits.items()])


class TestAffineTails:
    """A Conv whose bias Add / BatchNorm is folded in one graph and separate in the other."""

    @pytest.fixture(scope="class")
    def unfolded(self, tmp_path_factory):
        folder = tmp_path_factory.mktemp("unfolded")
        paths = {tail: str(folder / f"{tail}.onnx") for tail in ("batchnorm", "add")}
        for tail, path in paths.items():
            onnx.save(build_unfolded(tail), path)
        return paths

    def test_conv_is_read_after_the_tail_of_the_other_graph(self, models, unfolded):
        fp32 = GraphIndex(onnx.load(models["fp32"]))
        for tail in ("batchnorm", "add"):
            matched = align(GraphIndex(onnx.load(unfolded[tail])), list_layers(fp32), fp32)
            assert matched["conv1"] == "bn1", tail
            assert matched["relu1"] == "r1" and matched["conv2"] == "c2"

    @pytest.mark.parametrize("tail", ["batchnorm", "add"])
    def test_equal_graphs_give_a_perfect_sqnr(self, models, unfolded, samples, tail):
        report = analyze_onnx(fp32=models["fp32"], qat_fakequant=unfolded[tail], calib_data=samples,
                              comparisons=["fakequant_vs_fp32"])
        sqnr = {key: layer["comparisons"]["fakequant_vs_fp32"]["sqnr_db"] for key, layer in report.layers()}
        assert sqnr["conv1"] > 60.0 and sqnr["relu1"] > 60.0
        assert report.data["unmatched"] == {}

    def test_reference_with_the_tail_reads_after_it(self, models, unfolded):
        # The fake-quant graph is the reference (no fp32 model) and the QDQ graph folded the BatchNorm.
        base = GraphIndex(onnx.load(unfolded["batchnorm"]))
        other = GraphIndex(onnx.load(models["fp32"]))
        matched = align(other, list_layers(base), base)
        assert "conv1" not in matched  # the value before the BatchNorm does not exist in the folded graph
        assert matched["bn1"] == "c1"
        report = analyze_onnx(qat=models["fp32"], qat_fakequant=unfolded["batchnorm"],
                              calib_data=np.random.RandomState(0).randn(4, 3, 8, 8).astype(np.float32))
        assert report.layer("bn1")["comparisons"]["qat_vs_fakequant"]["sqnr_db"] > 60.0
        assert report.layer("conv1")["unmatched"] == ["qat"]

    def test_same_tail_in_both_graphs_matches_one_to_one(self, unfolded):
        index = GraphIndex(onnx.load(unfolded["batchnorm"]))
        matched = align(index, list_layers(index), index)
        assert matched["conv1"] == "c1" and matched["bn1"] == "bn1"

    def test_no_weight_sqnr_when_only_one_graph_folded_batchnorm(self, models, unfolded, samples):
        report = analyze_onnx(fp32=unfolded["batchnorm"], ptq=models["ptq"], calib_data=samples)
        assert "ptq" not in report.layer("conv1").get("weight_sqnr_db", {})
        assert "ptq" in report.layer("conv2")["weight_sqnr_db"]


class TestAnalyzeOnnx:
    def test_saves_exact_runtime_graph_for_each_model_and_chunk(self, models, samples, tmp_path):
        output_dir = tmp_path / "runtime_models"
        analyze_onnx(
            models["fp32"], models["ptq"], calib_data=samples,
            max_taps_per_run=2, save_runtime_models_dir=output_dir,
        )

        saved = sorted(output_dir.glob("*.onnx"))
        assert saved
        assert {path.name.split("_chunk_")[0] for path in saved} == {"fp32", "ptq"}
        originals = {name: onnx.load(path) for name, path in models.items()}
        for path in saved:
            model_key = path.name.split("_chunk_")[0]
            model = onnx.load(path)
            original_outputs = {output.name for output in originals[model_key].graph.output}
            runtime_outputs = {output.name for output in model.graph.output}
            assert original_outputs < runtime_outputs
            onnx.checker.check_model(model)

    def test_all_comparisons_run(self, full_report):
        meta = full_report.data["run_meta"]
        assert meta["comparisons_run"] == list(COMPARISONS) and meta["comparisons_skipped"] == {}
        assert meta["reference_graph"] == "fp32" and meta["num_samples"] == 6
        assert full_report.data["schema_version"] == 1

    def test_layers_and_order(self, full_report):
        assert full_report.data["order"] == ["conv1", "relu1", "conv2", "add1", "gap", "flat", "gemm"]
        assert full_report.data["skipped_layers"] == {"argmax": "non-float output"}
        assert full_report.layer("conv2")["op_type"] == "Conv"
        assert full_report.layer("conv2")["output_tensor"] == "c2"

    def test_metrics_are_sensible(self, full_report):
        for key in ("conv2", "add1", "gemm"):
            layer = full_report.layer(key)
            for name in ("ptq_vs_fp32", "qat_vs_fp32", "fakequant_vs_fp32"):
                metrics = layer["comparisons"][name]
                assert metrics["sqnr_db"] > 15, (key, name, metrics)
                assert metrics["mse"] >= 0 and metrics["max_err"] >= 0
                assert 0.9 < metrics["cos"] <= 1.0

    def test_ranges_of_every_model(self, full_report):
        rng = full_report.layer("relu1")["range"]
        assert set(rng) == {"fp32", "ptq", "qat", "fakequant"}
        assert rng["fp32"]["min"] >= 0.0  # after Relu

    def test_unmatched_layers_are_reported(self, full_report):
        assert full_report.data["unmatched"] == {"ptq": ["conv1"], "qat": ["conv1"]}
        assert full_report.layer("conv1")["unmatched"] == ["ptq", "qat"]
        assert "ptq_vs_fp32" not in full_report.layer("conv1")["comparisons"]
        assert "fakequant_vs_fp32" in full_report.layer("conv1")["comparisons"]

    def test_quantization_parameters(self, full_report):
        quant = full_report.layer("conv2")["quant"]["ptq"]
        assert quant["bits"] == 8 and quant["scale"] > 0 and isinstance(quant["zero_point"], int)
        assert 0.0 <= quant["clip_frac"] <= 1.0
        assert quant["representable_range"] == pytest.approx(quant["scale"] * 255)
        assert quant["observed_range"]["min"] < quant["observed_range"]["max"]
        assert quant["weight"]["bits"] == 8 and quant["weight"]["scale"] > 0
        assert full_report.layer("conv2")["quantized_output"] == {"ptq": True, "qat": True, "fakequant": False}

    def test_weight_sqnr(self, full_report):
        for key in ("conv1", "conv2", "gemm"):  # conv1 is found by name although its output was folded
            weights = full_report.layer(key)["weight_sqnr_db"]
            assert weights["ptq"] > 30 and weights["qat"] > 30
        assert "weight_sqnr_db" not in full_report.layer("add1")

    def test_summary(self, full_report):
        summary = full_report.summary()
        assert set(summary["mean_sqnr_db"]) == set(COMPARISONS)
        assert "Conv" in summary["by_op_type"] and summary["by_op_type"]["Conv"]["count"] == 2
        assert all(len(v) <= 5 for v in summary["worst_layers"].values())

    def test_comparison_subset_and_skip_reasons(self, models, samples):
        report = analyze_onnx(fp32=models["fp32"], ptq=models["ptq"], calib_data=samples,
                              comparisons=["ptq_vs_fp32", "qat_vs_fp32"])
        meta = report.data["run_meta"]
        assert meta["comparisons_run"] == ["ptq_vs_fp32"]
        assert meta["comparisons_skipped"] == {"qat_vs_fp32": "missing model(s): qat"}
        assert "qat" not in report.layer("conv2")["range"]

    def test_default_runs_what_is_available(self, models, samples):
        report = analyze_onnx(fp32=models["fp32"], qat=models["qat"], qat_fakequant=models["fakequant"],
                              calib_data=samples)
        assert report.data["run_meta"]["comparisons_run"] == ["qat_vs_fp32", "qat_vs_fakequant", "fakequant_vs_fp32"]
        assert list(report.data["run_meta"]["comparisons_skipped"]) == ["ptq_vs_fp32"]

    def test_without_float_model_the_fakequant_graph_defines_the_layers(self, models, samples):
        report = analyze_onnx(qat=models["qat"], qat_fakequant=models["fakequant"], calib_data=samples)
        assert report.data["run_meta"]["reference_graph"] == "fakequant"
        assert report.data["run_meta"]["comparisons_run"] == ["qat_vs_fakequant"]
        assert "conv1_fq" in report.data["layers"]
        assert report.layer("conv2_fq")["comparisons"]["qat_vs_fakequant"]["sqnr_db"] > 10

    def test_no_runnable_comparison(self, models, samples):
        with pytest.raises(ValueError, match="No comparison can run"):
            analyze_onnx(fp32=models["fp32"], calib_data=samples)

    def test_unknown_comparison(self, models, samples):
        with pytest.raises(ValueError, match="Unknown comparison"):
            analyze_onnx(fp32=models["fp32"], ptq=models["ptq"], calib_data=samples, comparisons=["x"])

    def test_missing_file(self, models, samples, tmp_path):
        with pytest.raises(FileNotFoundError):
            analyze_onnx(fp32=models["fp32"], ptq=str(tmp_path / "nope.onnx"), calib_data=samples)

    def test_chunked_run_gives_the_same_result(self, models, samples, full_report):
        chunked = analyze_onnx(models["fp32"], models["ptq"], models["qat"], models["fakequant"],
                               calib_data=samples, max_taps_per_run=1)
        for key, layer in full_report.layers():
            for name, metrics in layer["comparisons"].items():
                assert chunked.layer(key)["comparisons"][name]["sqnr_db"] == pytest.approx(metrics["sqnr_db"])
                assert chunked.layer(key)["range"] == layer["range"]

    def test_op_type_filter(self, models, samples):
        report = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples, include_op_types=["Conv"])
        assert {layer["op_type"] for _, layer in report.layers()} == {"Conv"}

    def test_sample_selection_is_seeded(self, models):
        data = np.random.RandomState(9).randn(10, 3, 8, 8).astype(np.float32)
        a = analyze_onnx(models["fp32"], models["ptq"], calib_data=data, num_samples=3, seed=1)
        b = analyze_onnx(models["fp32"], models["ptq"], calib_data=data, num_samples=3, seed=1)
        c = analyze_onnx(models["fp32"], models["ptq"], calib_data=data, num_samples=3, seed=2)
        assert a.data["run_meta"]["num_samples"] == 3
        assert a.layer("gemm")["comparisons"] == b.layer("gemm")["comparisons"]
        assert a.layer("gemm")["comparisons"] != c.layer("gemm")["comparisons"]

    def test_layer_config_is_copied(self, models, samples):
        configs = {"conv2": {"wbits": 8, "abits": 8, "act_symmetric": True},
                   "scope:gem": {"wbits": 4}}
        report = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples, layer_configs=configs)
        assert report.layer("conv2")["config"] == configs["conv2"]
        assert report.layer("conv2")["config"] is not configs["conv2"]
        assert "config" not in report.layer("add1")

    def test_layer_map_file(self, models, samples, tmp_path):
        path = tmp_path / "layer_bitwidths.json"
        path.write_text(json.dumps({"conv2": {"wbits": 8, "abits": 4}, "gemm": 8}))
        report = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples, layer_map_path=path)
        assert report.layer("conv2")["config"]["abits"] == 4
        assert report.layer("gemm")["config"] == {"wbits": 8}  # legacy integer entry
        assert report.data["run_meta"]["layer_map"] == str(path)

    def test_thresholds_change_the_flags(self, models, samples):
        strict = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples,
                              thresholds={"min_sqnr_db": {"8": 60.0}})
        assert strict.summary()["flag_counts"]["low_sqnr"] >= 5
        assert strict.data["run_meta"]["thresholds"]["min_sqnr_db"]["8"] == 60.0
        lax = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples,
                           thresholds=DebugThresholds(min_sqnr_db={8: 0.0}))
        assert "low_sqnr" not in lax.summary()["flag_counts"]

    def test_report_is_written(self, models, samples, tmp_path):
        out = tmp_path / "out" / "per_layer_metrics.json"
        report = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples, output_path=out)
        assert report.path == str(out)
        loaded = AnalysisReport.load(out)
        assert loaded.data["order"] == report.data["order"]
        with open(out, encoding="utf-8") as f:
            json.load(f, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))

    def test_compare_two_runs(self, models, samples):
        old = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples[:3])
        new = analyze_onnx(models["fp32"], models["ptq"], calib_data=samples)
        result = new.compare(old, tolerance_db=0.0)
        comparison = result["comparisons"]["ptq_vs_fp32"]
        assert set(comparison["layers"]) == {"relu1", "conv2", "add1", "gap", "flat", "gemm"}
        assert isinstance(comparison["mean_delta_db"], float)
        assert result["added_layers"] == [] and result["removed_layers"] == []
        same = new.compare(new)
        assert all(v["delta"] == 0 for v in same["comparisons"]["ptq_vs_fp32"]["layers"].values())

    def test_wrong_sample_shape(self, models):
        with pytest.raises(ValueError, match="does not match the model input"):
            analyze_onnx(models["fp32"], models["ptq"], calib_data=np.zeros((2, 3, 4, 4), np.float32))

    def test_mismatched_model_inputs(self, models, tmp_path, samples):
        other = build_fp32()
        other.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 16
        path = str(tmp_path / "other.onnx")
        onnx.save(other, path)
        with pytest.raises(ValueError, match="Input shape"):
            analyze_onnx(models["fp32"], path, calib_data=samples)


class TestPrepareSamples:
    SHAPE = [1, 3, 8, 8]

    def test_array_is_split_into_samples(self):
        out = prepare_samples(np.zeros((4, 3, 8, 8)), self.SHAPE, 10, 0)
        assert len(out) == 4 and out[0].shape == (1, 3, 8, 8) and out[0].dtype == np.float32

    def test_single_sample_without_batch_axis(self):
        assert prepare_samples(np.zeros((3, 8, 8)), self.SHAPE, 10, 0)[0].shape == (1, 3, 8, 8)

    def test_list_of_samples(self):
        out = prepare_samples([np.zeros((3, 8, 8)), np.ones((1, 3, 8, 8))], self.SHAPE, 10, 0)
        assert [s.shape for s in out] == [(1, 3, 8, 8)] * 2

    def test_numpy_folder(self, tmp_path):
        np.save(tmp_path / "calib_data.npy", np.random.randn(5, 3, 8, 8).astype(np.float32))
        assert len(prepare_samples(str(tmp_path), self.SHAPE, 10, 0)) == 5

    def test_folder_needs_a_static_input(self, tmp_path):
        with pytest.raises(ValueError, match="static"):
            prepare_samples(str(tmp_path), [1, 3, None, None], 10, 0)

    def test_empty(self):
        with pytest.raises(ValueError, match="No calibration samples"):
            prepare_samples([], self.SHAPE, 10, 0)

    def test_subsampling_is_sorted_and_seeded(self):
        data = np.arange(10, dtype=np.float32).reshape(10, 1, 1, 1) * np.ones((1, 3, 8, 8), np.float32)
        a = prepare_samples(data, self.SHAPE, 4, 7)
        b = prepare_samples(data, self.SHAPE, 4, 7)
        values = [float(s[0, 0, 0, 0]) for s in a]
        assert values == [float(s[0, 0, 0, 0]) for s in b] == sorted(values) and len(set(values)) == 4

    @staticmethod
    def _picked_from_all(all_samples, num_samples, seed):
        """The samples the earlier load-everything-then-pick code kept."""
        return prepare_samples(all_samples, TestPrepareSamples.SHAPE, num_samples, seed)

    def test_folder_reads_only_the_picked_numpy_files(self, tmp_path, monkeypatch):
        from neutrino.export import data_reader
        for i in range(10):
            np.save(tmp_path / f"{i:02d}.npy", np.full((1, 3, 8, 8), i, np.float32))
        everything = data_reader.load_calibration_samples(str(tmp_path), 8, 8)
        loaded = []
        real_load = np.load
        monkeypatch.setattr(data_reader.np, "load", lambda path, *a, **k: loaded.append(path) or real_load(path, *a, **k))
        out = prepare_samples(str(tmp_path), self.SHAPE, 3, 5)
        assert len(loaded) == 3
        assert [s[0, 0, 0, 0] for s in out] == [s[0, 0, 0, 0] for s in self._picked_from_all(everything, 3, 5)]

    def test_folder_picks_rows_of_a_single_numpy_file(self, tmp_path):
        data = np.arange(10, dtype=np.float32).reshape(10, 1, 1, 1) * np.ones((1, 3, 8, 8), np.float32)
        np.save(tmp_path / "calib_data.npy", data)
        out = prepare_samples(str(tmp_path), self.SHAPE, 4, 2)
        expected = self._picked_from_all(data, 4, 2)
        assert len(out) == 4 and all(np.array_equal(a, b) and a.dtype == np.float32 for a, b in zip(out, expected))

    def test_folder_reads_only_the_picked_images(self, tmp_path, monkeypatch):
        image = pytest.importorskip("PIL.Image")
        from neutrino.export import data_reader
        rng = np.random.RandomState(0)
        for i in range(10):
            image.fromarray((rng.rand(8, 8, 3) * 255).astype(np.uint8)).save(tmp_path / f"{i}.png")
        everything = data_reader.load_calibration_samples(str(tmp_path), 8, 8, data_source="imagenet")
        opened = []
        real = data_reader._process_single_image
        monkeypatch.setattr(data_reader, "_process_single_image",
                            lambda path, *a: opened.append(path) or real(path, *a))
        out = prepare_samples(str(tmp_path), self.SHAPE, 3, 1)
        assert len(opened) == 3
        assert all(np.array_equal(a, b) for a, b in zip(out, self._picked_from_all(everything, 3, 1)))


class TestLookupLayerConfig:
    NODE = helper.make_node("Conv", ["x", "model.w"], ["y"], name="/encoder/layer/Conv")

    def test_exact_node_name(self):
        assert lookup_layer_config({"/encoder/layer/Conv": {"wbits": 4}}, self.NODE) == ({"wbits": 4}, None)

    def test_leading_slash_is_optional(self):
        node = helper.make_node("Conv", ["x", "w"], ["y"], name="node_Conv_15")
        assert lookup_layer_config({"/node_Conv_15": {"wbits": 4}}, node) == ({"wbits": 4}, None)
        assert lookup_layer_config({"node_Conv_15": {"wbits": 4}}, self.NODE) == (None, None)
        assert lookup_layer_config({"encoder/layer/Conv": {"wbits": 2}}, self.NODE) == ({"wbits": 2}, None)

    def test_weight_tensor_name(self):
        assert lookup_layer_config({"model.w": {"wbits": 2}}, self.NODE) == ({"wbits": 2}, None)

    def test_most_specific_scope_wins(self):
        configs = {"scope:encoder": {"wbits": 8}, "scope:encoder.layer": {"wbits": 4}, "scope:other": {"wbits": 2}}
        assert lookup_layer_config(configs, self.NODE) == ({"wbits": 4}, "encoder.layer")

    def test_scope_must_match_whole_path_components(self):
        assert lookup_layer_config({"scope:enc": {"wbits": 8}}, self.NODE) == (None, None)

    def test_no_config(self):
        assert lookup_layer_config({}, self.NODE) == (None, None)
