###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests for the streaming metrics, the outlier rules and the report of ``neutrino.debug``."""

import json
import math

import numpy as np
import pytest

from neutrino.debug.metrics import (
    SQNR_CAP_DB, ClipAccumulator, ErrorAccumulator, RangeAccumulator, dequantize, sqnr_db, weight_sqnr,
)
from neutrino.debug.outliers import DebugThresholds, detect_outliers
from neutrino.debug.report import AnalysisReport, build_summary


class TestSqnr:
    def test_known_value(self):
        # Noise energy is 1/100 of the signal energy: 20 dB.
        assert sqnr_db(100.0, 1.0) == pytest.approx(20.0)

    def test_no_noise_is_capped(self):
        assert sqnr_db(5.0, 0.0) == SQNR_CAP_DB

    def test_no_signal_is_none(self):
        assert sqnr_db(0.0, 1.0) is None

    def test_cap(self):
        assert sqnr_db(1e30, 1e-30) == SQNR_CAP_DB


class TestErrorAccumulator:
    def test_matches_numpy(self):
        rng = np.random.RandomState(0)
        ref = rng.randn(4, 3, 8, 8).astype(np.float32)
        test = ref + 0.05 * rng.randn(*ref.shape).astype(np.float32)
        acc = ErrorAccumulator()
        for i in range(ref.shape[0]):  # streamed one sample at a time
            acc.update(ref[i:i + 1], test[i:i + 1])
        result = acc.result()
        err = (test - ref).astype(np.float64)
        assert result["mse"] == pytest.approx(np.mean(err ** 2), rel=1e-5)
        assert result["max_err"] == pytest.approx(np.max(np.abs(err)), rel=1e-5)
        assert result["sqnr_db"] == pytest.approx(
            10 * math.log10(np.sum(ref.astype(np.float64) ** 2) / np.sum(err ** 2)), rel=1e-5)
        flat_ref, flat_test = ref.reshape(4, -1), test.reshape(4, -1)
        cos = np.mean([np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                       for a, b in zip(flat_ref, flat_test)])
        assert result["cos"] == pytest.approx(cos, rel=1e-5)

    def test_identical_tensors(self):
        x = np.random.RandomState(1).randn(2, 5).astype(np.float32)
        acc = ErrorAccumulator()
        acc.update(x, x.copy())
        result = acc.result()
        assert result["sqnr_db"] == SQNR_CAP_DB
        assert result["mse"] == 0.0 and result["max_err"] == 0.0
        assert result["cos"] == pytest.approx(1.0)

    def test_all_zero_tensors_are_identical(self):
        acc = ErrorAccumulator()
        acc.update(np.zeros((1, 4), np.float32), np.zeros((1, 4), np.float32))
        assert acc.result()["cos"] == 1.0
        assert acc.result()["sqnr_db"] is None  # no signal

    def test_empty(self):
        assert ErrorAccumulator().result() is None

    def test_scalar_output(self):
        acc = ErrorAccumulator()
        acc.update(np.float32(2.0), np.float32(2.0))
        assert acc.result()["mse"] == 0.0


class TestRangeAndClip:
    def test_range(self):
        acc = RangeAccumulator()
        assert acc.result() is None
        acc.update(np.array([1.0, -2.0], np.float32))
        acc.update(np.array([5.0], np.float32))
        assert acc.result() == {"min": -2.0, "max": 5.0}

    def test_clip_fraction(self):
        # scale 1, int8: values with |x| > 127.5 clip. Two of the four do.
        acc = ClipAccumulator(1.0, 0, -128, 127)
        acc.update(np.array([0.0, 100.0, 200.0, -300.0], np.float32))
        assert acc.result() == pytest.approx(0.5)

    def test_clip_with_zero_point(self):
        acc = ClipAccumulator(0.5, 128, 0, 255)
        acc.update(np.array([0.0, 63.0, 64.0], np.float32))  # 128, 254, 256 -> one clipped
        assert acc.result() == pytest.approx(1 / 3)

    def test_clip_no_data(self):
        assert ClipAccumulator(1.0, 0, -128, 127).result() is None


class TestDequantizeAndWeights:
    def test_per_tensor(self):
        out = dequantize(np.array([10, -5], np.int8), np.float32(0.1), np.int8(0))
        np.testing.assert_allclose(out, [1.0, -0.5], rtol=1e-6)

    def test_per_channel_axis(self):
        values = np.ones((2, 3), np.int8)
        out = dequantize(values, np.array([1.0, 2.0], np.float32), np.zeros(2, np.int8), axis=0)
        np.testing.assert_allclose(out, [[1, 1, 1], [2, 2, 2]])

    def test_weight_sqnr_per_tensor(self):
        w = np.random.RandomState(0).randn(8, 4).astype(np.float32)
        scale = np.abs(w).max() / 127
        deq = np.round(w / scale) * scale
        result = weight_sqnr(w, deq)
        assert result["sqnr_db"] > 30
        assert result["worst_channel_sqnr_db"] is None

    def test_weight_sqnr_worst_channel(self):
        rng = np.random.RandomState(0)
        w = rng.randn(4, 16).astype(np.float32)
        w[0] *= 100  # one channel with a much larger range
        scale = np.abs(w).max() / 127  # per-tensor scale
        deq = np.round(w / scale) * scale
        result = weight_sqnr(w, deq, axis=0)
        assert result["worst_channel_sqnr_db"] < result["sqnr_db"]


def _layer(op="Conv", comparisons=None, rng=None, quant=None, config=None, quantized_output=None):
    layer = {"op_type": op, "output_tensor": "t", "comparisons": comparisons or {},
             "range": rng or {}, "quant": quant or {}, "flags": []}
    if config is not None:
        layer["config"] = config
    if quantized_output is not None:
        layer["quantized_output"] = quantized_output
    return layer


def _cmp(sqnr):
    return {"sqnr_db": sqnr, "mse": 0.0, "max_err": 0.0, "cos": 1.0}


def _rules(layer):
    return {f["rule"] for f in layer["flags"]}


class TestOutliers:
    def test_defaults_and_overrides(self):
        assert DebugThresholds.from_any(None).clip_fraction == 0.01
        assert DebugThresholds.from_any({"clip_fraction": 0.5, "min_sqnr_db": {"8": 30}}).min_sqnr_db == {8: 30.0}
        with pytest.raises(ValueError):
            DebugThresholds.from_any({"bogus": 1})
        with pytest.raises(TypeError):
            DebugThresholds.from_any(3)

    def test_range_outlier(self):
        layers = {f"l{i}": _layer(rng={"fp32": {"min": -1.0, "max": 1.0}}) for i in range(5)}
        layers["big"] = _layer(rng={"fp32": {"min": -500.0, "max": 3.0}})
        detect_outliers(layers, {}, DebugThresholds())
        assert _rules(layers["big"]) == {"range_outlier"}
        assert all(not layers[f"l{i}"]["flags"] for i in range(5))

    def test_clipping_and_scale_rules(self):
        quant = {"ptq": {"scale": 0.01, "bits": 8, "clip_frac": 0.2,
                         "observed_range": {"min": -10.0, "max": 10.0}, "representable_range": 2.55}}
        layers = {"a": _layer(quant=quant)}
        detect_outliers(layers, {}, DebugThresholds())
        assert {"heavy_clipping", "scale_too_small"} <= _rules(layers["a"])

    def test_scale_too_large(self):
        quant = {"qat": {"scale": 1.0, "bits": 8, "clip_frac": 0.0,
                         "observed_range": {"min": -1.0, "max": 1.0}, "representable_range": 255.0}}
        layers = {"a": _layer(quant=quant)}
        detect_outliers(layers, {}, DebugThresholds())
        assert _rules(layers["a"]) == {"scale_too_large"}

    def test_tiny_scale(self):
        layers = {"a": _layer(quant={"ptq": {"scale": 1e-12, "bits": 8, "clip_frac": 0.0}})}
        detect_outliers(layers, {}, DebugThresholds())
        assert _rules(layers["a"]) == {"scale_too_small"}

    def test_low_sqnr_depends_on_bits(self):
        layers = {
            "eight": _layer(comparisons={"ptq_vs_fp32": _cmp(15.0)}, quant={"ptq": {"bits": 8}}),
            "four": _layer(comparisons={"ptq_vs_fp32": _cmp(15.0)}, quant={"ptq": {"bits": 4}}),
        }
        detect_outliers(layers, {}, DebugThresholds())
        assert _rules(layers["eight"]) == {"low_sqnr"}
        assert not layers["four"]["flags"]

    def test_bits_fall_back_to_the_layer_config(self):
        layers = {"a": _layer(comparisons={"ptq_vs_fp32": _cmp(15.0)}, config={"abits": 4})}
        detect_outliers(layers, {}, DebugThresholds())
        assert not layers["a"]["flags"]

    def test_sqnr_drop_uses_the_worst_predecessor(self):
        layers = {"a": _layer(comparisons={"qat_vs_fp32": _cmp(50.0)}),
                  "b": _layer(comparisons={"qat_vs_fp32": _cmp(45.0)}),
                  "c": _layer(comparisons={"qat_vs_fp32": _cmp(30.0)})}
        detect_outliers(layers, {"c": ["a", "b"], "b": ["a"]}, DebugThresholds())
        assert _rules(layers["c"]) == {"sqnr_drop"}
        assert not layers["b"]["flags"]  # a drop of 5 dB is below the limit

    def test_export_mismatch_only_where_fakequant_quantizes(self):
        cmp = {"qat_vs_fakequant": _cmp(25.0)}
        layers = {"q": _layer(comparisons=cmp, quantized_output={"fakequant": True}),
                  "n": _layer(comparisons=cmp, quantized_output={"fakequant": False})}
        detect_outliers(layers, {}, DebugThresholds())
        assert _rules(layers["q"]) == {"export_mismatch"}
        assert not layers["n"]["flags"]


def _report(sqnr_by_layer, run=("ptq_vs_fp32",)):
    layers = {key: _layer(op=op, comparisons={run[0]: _cmp(value)}) for key, (op, value) in sqnr_by_layer.items()}
    data = {"schema_version": 1, "run_meta": {"comparisons_run": list(run)}, "order": list(layers),
            "layers": layers, "unmatched": {}, "skipped_layers": {},
            "summary": build_summary(layers, list(run))}
    return AnalysisReport(data)


class TestReport:
    def test_summary(self):
        report = _report({"a": ("Conv", 40.0), "b": ("Add", 20.0), "c": ("Conv", 30.0)})
        summary = report.summary()
        assert summary["mean_sqnr_db"]["ptq_vs_fp32"] == pytest.approx(30.0)
        assert summary["worst_layers"]["ptq_vs_fp32"] == ["b", "c", "a"]
        assert summary["by_op_type"]["Conv"]["count"] == 2
        assert summary["by_op_type"]["Conv"]["mean_sqnr_db"]["ptq_vs_fp32"] == pytest.approx(35.0)

    def test_worst_layers_filter(self):
        report = _report({"a": ("Conv", 40.0), "b": ("Add", 20.0), "c": ("Conv", 30.0)})
        assert [w["layer"] for w in report.worst_layers("ptq_vs_fp32", n=1, op_types=["Conv"])] == ["c"]

    def test_flags(self):
        report = _report({"a": ("Conv", 40.0)})
        report.layer("a")["flags"].append({"rule": "x", "variant": "ptq", "value": 1, "threshold": 2})
        assert report.flags == [{"layer": "a", "op_type": "Conv", "rule": "x", "variant": "ptq",
                                 "value": 1, "threshold": 2}]

    def test_json_is_strict(self, tmp_path):
        report = _report({"a": ("Conv", float("inf")), "b": ("Conv", float("nan"))})
        path = report.save(tmp_path / "sub" / "r.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)  # NaN/inf must have been replaced by null
        assert data["layers"]["a"]["comparisons"]["ptq_vs_fp32"]["sqnr_db"] is None
        assert AnalysisReport.load(path).data == report.data

    def test_numpy_values_are_converted(self):
        report = AnalysisReport({"x": np.float32(1.5), "y": np.arange(2)})
        assert report.data == {"x": 1.5, "y": [0, 1]}

    def test_compare(self):
        old = _report({"a": ("Conv", 40.0), "b": ("Conv", 30.0), "gone": ("Add", 10.0)})
        new = _report({"a": ("Conv", 35.0), "b": ("Conv", 32.0), "new": ("Add", 10.0)})
        result = new.compare(old, tolerance_db=1.0)
        comp = result["comparisons"]["ptq_vs_fp32"]
        assert comp["layers"]["a"]["delta"] == pytest.approx(-5.0)
        assert comp["regressions"] == ["a"]
        assert comp["improvements"] == ["b"]
        assert result["added_layers"] == ["new"] and result["removed_layers"] == ["gone"]
