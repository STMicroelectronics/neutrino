###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Tests of ``ModelAdapter.analyze`` and of the ``keep_intermediates`` export option (full export flow)."""

import copy
import json
import os

import numpy as np
import pytest
import torch
from torch import nn

from neutrino import ModelAdapter
from neutrino.debug import COMPARISONS

pytestmark = [pytest.mark.integration, pytest.mark.timeout(900)]


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = x + self.conv2(x)
        return self.fc(self.pool(x).flatten(1))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    PIL = pytest.importorskip("PIL.Image")
    root = tmp_path_factory.mktemp("analyze")
    calib = root / "calib"
    calib.mkdir()
    rng = np.random.RandomState(0)
    for i in range(8):
        PIL.fromarray((rng.rand(32, 32, 3) * 255).astype(np.uint8)).save(calib / f"{i}.png")
    config = dict(pattern="conv|linear|input|output", bn_fuse=True, img_size=32, wbits=8, abits=8,
                  method="qat", export_img_size=32, w_quant_bits=8, a_quant_bits=8, calib_path=str(calib),
                  per_channel=False, ActivationSymmetric=True, WeightSymmetric=True, data_source="imagenet",
                  opset_version=17, onnx_mapping_dir=str(root / "onnx_mappings"))
    torch.manual_seed(0)
    model = _Net().eval()
    state = copy.deepcopy(model.state_dict())
    adapter = ModelAdapter(model, config_dict=config)
    qat_model = adapter.quantize()
    float_model = _Net().eval()
    float_model.load_state_dict(state)
    return {"adapter": adapter, "qat": qat_model, "fp32": float_model, "root": root, "config": config}


@pytest.fixture(scope="module")
def full(setup):
    """One analysis of all three PyTorch models, with the exported files kept."""
    adapter = setup["adapter"]
    before = copy.deepcopy(setup["qat"].state_dict())
    report = adapter.analyze(fp32=setup["fp32"], ptq=setup["fp32"], qat=setup["qat"],
                             out_dir=str(setup["root"] / "full"), keep_artifacts=True)
    return {"report": report, "qat_state_before": before}


class TestAnalyzeFromModels:
    def test_all_comparisons_run(self, full):
        meta = full["report"].data["run_meta"]
        assert meta["comparisons_run"] == list(COMPARISONS)
        assert meta["comparisons_skipped"] == {}

    def test_report_file(self, full, setup):
        path = full["report"].path
        assert path == str(setup["root"] / "full" / "analysis_1" / "per_layer_metrics.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["order"] and set(data["layers"]) == set(full["report"].data["layers"])

    def test_sources_are_recorded(self, full):
        sources = full["report"].data["run_meta"]["sources"]
        assert sources["ptq"]["source"] == "exported_from_model"
        assert sources["qat"]["source"] == "exported_from_model"
        assert sources["fakequant"]["source"] == "exported_from_model"
        # The same float model is both fp32 and ptq: one export gives the float graph.
        assert sources["fp32"]["source"] == "ptq_export_float_graph"

    def test_ptq_error_is_small_against_the_original_model(self, full):
        for key, layer in full["report"].layers():
            if "ptq_vs_fp32" in layer["comparisons"]:
                assert layer["comparisons"]["ptq_vs_fp32"]["sqnr_db"] > 25, key

    def test_every_layer_has_ranges_and_op_type(self, full):
        for _, layer in full["report"].layers():
            assert layer["op_type"] and layer["range"]["fp32"]["min"] <= layer["range"]["fp32"]["max"]

    def test_layer_config_comes_from_the_adapter_mapping(self, full):
        configs = [layer["config"] for _, layer in full["report"].layers() if "config" in layer]
        assert configs and all("wbits" in c for c in configs)

    def test_models_are_left_unchanged(self, full, setup):
        assert setup["adapter"].model is setup["qat"]
        after = setup["qat"].state_dict()
        for name, tensor in full["qat_state_before"].items():
            assert torch.equal(tensor, after[name]), name

    def test_artifacts_kept(self, full):
        for key in ("fp32", "ptq", "qat", "fakequant"):
            assert os.path.isfile(full["report"].data["run_meta"]["models"][key])
        artifacts_dir = full["report"].data["run_meta"]["sources"]["artifacts_dir"]
        assert os.path.isdir(artifacts_dir)
        runtime_models = os.path.join(artifacts_dir, "runtime_models")
        assert any(name.endswith(".onnx") for name in os.listdir(runtime_models))


class TestAnalyzeInputs:
    def test_onnx_paths_only_does_not_export(self, full, setup):
        models = full["report"].data["run_meta"]["models"]
        out = setup["root"] / "onnx_only"
        report = setup["adapter"].analyze(fp32=models["fp32"], ptq=models["ptq"], qat=models["qat"],
                                          qat_fakequant=models["fakequant"], out_dir=str(out))
        assert report.data["run_meta"]["comparisons_run"] == list(COMPARISONS)
        assert report.data["run_meta"]["sources"]["fp32"]["source"] == "onnx_path"
        assert sorted(os.listdir(out / "analysis_1")) == ["per_layer_metrics.json"]  # no artifacts folder content
        assert not any(name.startswith("experiment") for name in os.listdir(out / "analysis_1"))

    def test_ptq_only_from_a_model(self, setup):
        report = setup["adapter"].analyze(ptq=setup["fp32"], out_dir=str(setup["root"] / "ptq_only"))
        assert report.data["run_meta"]["comparisons_run"] == ["ptq_vs_fp32"]
        assert "qat" not in next(iter(report.data["layers"].values()))["range"]

    def test_qat_model_with_onnx_reference(self, full, setup):
        fp32_onnx = full["report"].data["run_meta"]["models"]["fp32"]
        report = setup["adapter"].analyze(fp32=fp32_onnx, qat=setup["qat"], out_dir=str(setup["root"] / "qat_only"),
                                          comparisons=["qat_vs_fp32", "qat_vs_fakequant"])
        assert report.data["run_meta"]["comparisons_run"] == ["qat_vs_fp32", "qat_vs_fakequant"]

    def test_qat_model_without_reference_uses_its_float_graph(self, setup):
        report = setup["adapter"].analyze(qat=setup["qat"], out_dir=str(setup["root"] / "qat_noref"))
        assert report.data["run_meta"]["sources"]["fp32"]["source"] == "qat_export_float_graph"

    def test_calibration_samples_can_be_given(self, full, setup):
        models = full["report"].data["run_meta"]["models"]
        data = np.random.RandomState(1).randn(3, 3, 32, 32).astype(np.float32)
        report = setup["adapter"].analyze(fp32=models["fp32"], ptq=models["ptq"], calib_data=data,
                                          out_dir=str(setup["root"] / "own_data"))
        assert report.data["run_meta"]["num_samples"] == 3

    def test_artifacts_are_removed_by_default(self, setup):
        out = setup["root"] / "cleanup"
        setup["adapter"].analyze(ptq=setup["fp32"], out_dir=str(out))
        assert not (out / "analysis_1" / "artifacts").exists()

    def test_a_float_model_is_not_a_qat_model(self, setup):
        with pytest.raises(ValueError, match="quantized"):
            setup["adapter"].analyze(qat=setup["fp32"], out_dir=str(setup["root"] / "e1"))

    def test_a_qat_model_is_not_a_float_model(self, setup):
        with pytest.raises(ValueError, match="float model"):
            setup["adapter"].analyze(ptq=setup["qat"], out_dir=str(setup["root"] / "e2"))

    def test_nothing_to_compare(self, full, setup):
        models = full["report"].data["run_meta"]["models"]
        with pytest.raises(ValueError, match="Nothing to analyze"):
            setup["adapter"].analyze(ptq=models["ptq"], out_dir=str(setup["root"] / "e3"))

    def test_bad_types(self, setup):
        with pytest.raises(TypeError):
            setup["adapter"].analyze(ptq=3, out_dir=str(setup["root"] / "e4"))
        with pytest.raises(TypeError):
            setup["adapter"].analyze(qat_fakequant=setup["qat"], out_dir=str(setup["root"] / "e5"))

    def test_export_artifacts_of_the_adapter_are_kept(self, setup):
        adapter = setup["adapter"]
        adapter.ptq_export(model=copy.deepcopy(setup["fp32"]), out_dir=str(setup["root"] / "own_export"),
                           keep_intermediates=True)
        before = adapter.export_artifacts
        adapter.analyze(ptq=setup["fp32"], qat=setup["qat"], out_dir=str(setup["root"] / "state"))
        assert adapter.export_artifacts == before
        assert all(os.path.isfile(path) for path in adapter.export_artifacts.values())
        with pytest.raises(ValueError):
            adapter.analyze(ptq=setup["fp32"], comparisons=["nope"], out_dir=str(setup["root"] / "state_err"))
        assert adapter.export_artifacts == before


class TestAnalyzeWithQmn:
    """PTQ export does not support QMN: a ``ptq`` model is skipped, the other comparisons still run."""

    @pytest.fixture(scope="class")
    def qmn_adapter(self, setup):
        config = {**setup["config"], "quantization_type": {"weights": "qmn", "activations": "qmn"}}
        return ModelAdapter(copy.deepcopy(setup["fp32"]), config_dict=config)

    def test_ptq_is_skipped_with_the_reason(self, qmn_adapter, full, setup):
        models = full["report"].data["run_meta"]["models"]
        report = qmn_adapter.analyze(fp32=models["fp32"], ptq=setup["fp32"], qat=models["qat"],
                                     out_dir=str(setup["root"] / "qmn"))
        meta = report.data["run_meta"]
        assert meta["comparisons_run"] == ["qat_vs_fp32"]
        assert "qmn" in meta["comparisons_skipped"]["ptq_vs_fp32"]
        assert meta["comparisons_skipped"]["qat_vs_fakequant"] == "missing model(s): fakequant"
        with open(report.path, encoding="utf-8") as f:
            assert "qmn" in json.load(f)["run_meta"]["comparisons_skipped"]["ptq_vs_fp32"]

    def test_only_ptq_raises_with_the_reason(self, qmn_adapter, setup):
        with pytest.raises(ValueError, match="Nothing to analyze.*qmn"):
            qmn_adapter.analyze(ptq=setup["fp32"], out_dir=str(setup["root"] / "qmn_only"))


class TestKeepIntermediates:
    def test_ptq_export(self, setup):
        adapter = setup["adapter"]
        out = str(setup["root"] / "keep_ptq")
        adapter.ptq_export(model=copy.deepcopy(setup["fp32"]), out_dir=out, keep_intermediates=True)
        artifacts = adapter.export_artifacts
        assert os.path.isfile(artifacts["fp32"]) and os.path.isfile(artifacts["final"])

        adapter.ptq_export(model=copy.deepcopy(setup["fp32"]), out_dir=out)
        assert set(adapter.export_artifacts) == {"final"}
        assert os.path.isfile(adapter.export_artifacts["final"])

    def test_qat_export(self, setup):
        adapter = setup["adapter"]
        out = str(setup["root"] / "keep_qat")
        adapter.export(model=copy.deepcopy(setup["qat"]), out_dir=out, keep_intermediates=True)
        artifacts = adapter.export_artifacts
        assert all(os.path.isfile(artifacts[k]) for k in ("fp32", "fakequant", "final"))

        adapter.export(model=copy.deepcopy(setup["qat"]), out_dir=out)
        assert set(adapter.export_artifacts) == {"final"}
        folder = os.path.dirname(adapter.export_artifacts["final"])
        assert not os.path.exists(os.path.join(folder, "proc_fake.onnx"))
