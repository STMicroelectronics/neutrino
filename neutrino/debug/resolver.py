###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
``ModelAdapter.analyze``: turn PyTorch models or ONNX files into the four ONNX models that
``analyze_onnx`` compares.

Each of ``fp32``, ``ptq`` and ``qat`` is an ONNX path or a loaded ``nn.Module``; ``True`` means the
adapter's own model. Modules are exported on copies with the adapter's export methods
(``ptq_export`` and ``export``), so the user's models and the adapter are left unchanged::

    fp32 module -> float ONNX graph
    ptq module  -> PTQ QDQ model (+ the float graph it was quantized from)
    qat module  -> QAT final QDQ model + QAT fake-quant model (+ the float graph of the QAT model)

When ``fp32`` is not given, the float graph of the PTQ export is the reference, else the float graph
of the QAT export.
"""

import contextlib
import io
import logging
import os
import shutil
from copy import deepcopy
from typing import Any, Dict, Iterable, Optional

import torch
from torch import nn

from neutrino.export import export_with_validation
from neutrino.export.data_reader import load_calibration_samples
from neutrino.export.get_override_config import load_layer_configs
from neutrino.primitives.quantization.algorithms import ExportMode
from neutrino.primitives.quantization.algorithms.qat.qat_base import QuantizedModule

from .analyzer import COMPARISONS, analyze_onnx
from .report import AnalysisReport

logger = logging.getLogger(__name__)

_EXPORT_KEYS = ["export_img_size", "w_quant_bits", "a_quant_bits", "per_channel", "calib_path",
                "data_source", "ActivationSymmetric", "WeightSymmetric"]


def is_qat_model(model: nn.Module) -> bool:
    return any(isinstance(m, QuantizedModule) for m in model.modules())


@contextlib.contextmanager
def _quiet(verbose: bool):
    """Hide the export code's console output unless ``verbose``; show it if the export fails."""
    if verbose:
        yield
        return
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            yield
    except Exception:
        logger.error("Export output:\n%s", buffer.getvalue()[-4000:])
        raise


def _classify(value: Any, name: str):
    """``None`` | ``("path", str)`` | ``("model", nn.Module)`` | ``("adapter", None)``."""
    if value is None or value is False:
        return None
    if value is True:
        return ("adapter", None)
    if isinstance(value, (str, os.PathLike)):
        return ("path", os.fspath(value))
    if isinstance(value, nn.Module):
        return ("model", value)
    raise TypeError(f"{name} must be an ONNX path, a torch module, True or None, not {type(value).__name__}")


def _export_float_graph(adapter, model: nn.Module, directory: str) -> str:
    """Export ``model`` (a float model) to a float ONNX graph, preprocessed as the quantizer does."""
    from neutrino.model_adapter import _infer_dummy_input  # pylint: disable=import-outside-toplevel

    folder = adapter._exporter._next_folder(directory, prefix="float")  # pylint: disable=protected-access
    path = os.path.join(folder, "model_fp32.onnx")
    model = deepcopy(model).eval()
    device = next(model.parameters(), torch.empty(0, device=adapter.device)).device
    dummy = _infer_dummy_input(model, device, int(adapter._config['export_img_size']))  # pylint: disable=protected-access
    export_with_validation(model=model, dummy_input=dummy, export_path=path,
                           export_mode=ExportMode.MANUAL_EXPORT, device=device, validate=False)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Failed to export the float model to {path}")
    try:
        from onnxruntime.quantization import quant_pre_process  # pylint: disable=import-outside-toplevel
        processed = os.path.join(folder, "model_fp32_preprocessed.onnx")
        quant_pre_process(path, processed)
        return processed
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Preprocessing the float graph failed (%s); using the raw export", exc)
        return path


def _calibration_samples(adapter, mean, std, num_samples, seed):
    config = adapter._config  # pylint: disable=protected-access
    calib_path = config.get('calib_path')
    size = config.get('export_img_size')
    if not calib_path or size is None:
        raise ValueError("calib_data is required unless the configuration sets calib_path and export_img_size")
    return load_calibration_samples(calib_path, int(size), int(size),
                                    data_source=config.get('data_source', 'imagenet'), mean=mean, std=std,
                                    max_samples=num_samples, seed=seed)


def analyze_with_adapter(adapter, **kwargs) -> AnalysisReport:
    """See ``ModelAdapter.analyze``. The adapter's ``export_artifacts`` are left as they were."""
    exporter = adapter._exporter  # pylint: disable=protected-access
    saved_artifacts = dict(exporter.last_artifacts)
    try:
        return _analyze_with_adapter(adapter, **kwargs)
    finally:
        exporter.last_artifacts = saved_artifacts


def _analyze_with_adapter(adapter, *, fp32=None, ptq=None, qat=None, qat_fakequant=None,
                          calib_data=None, out_dir: str = "debug_outputs/",
                          layer_map_path: Optional[str] = None,
                          comparisons: Optional[Iterable[str]] = None,
                          thresholds=None, num_samples: int = 64, seed: int = 0,
                          keep_artifacts: bool = False, mean=None, std=None,
                          max_taps_per_run: int = 64,
                          include_op_types: Optional[Iterable[str]] = None,
                          exclude_op_types: Optional[Iterable[str]] = None,
                          verbose: bool = False) -> AnalysisReport:
    # pylint: disable=protected-access
    inputs = {"fp32": _classify(fp32, "fp32"), "ptq": _classify(ptq, "ptq"), "qat": _classify(qat, "qat")}
    fakequant_input = _classify(qat_fakequant, "qat_fakequant")
    if fakequant_input is not None and fakequant_input[0] != "path":
        raise TypeError("qat_fakequant must be an ONNX path")

    # Resolve the models to export and check their kind.
    modules: Dict[str, nn.Module] = {}
    for key, entry in inputs.items():
        if entry is None:
            continue
        if entry[0] == "model":
            modules[key] = entry[1]
        elif entry[0] == "adapter":
            if key == "ptq" and "fp32" in modules:
                modules[key] = modules["fp32"]
            else:
                modules[key] = adapter.model
    for key, module in modules.items():
        if key == "qat" and not is_qat_model(module):
            raise ValueError("qat must be a quantized (QAT) model; call adapter.quantize() first")
        if key != "qat" and is_qat_model(module):
            raise ValueError(f"{key} must be a float model, but it contains QAT layers; "
                             f"pass the original float model")

    # A model that cannot be exported is dropped, with the reason kept for the report.
    from neutrino.model_adapter import _ptq_unsupported_reason  # pylint: disable=import-outside-toplevel
    unavailable: Dict[str, str] = {}
    if "ptq" in modules:
        reason = _ptq_unsupported_reason(adapter._config)
        if reason:
            del modules["ptq"]
            unavailable["ptq"] = reason

    provided = {
        "ptq": inputs["ptq"] is not None and "ptq" not in unavailable,
        "qat": inputs["qat"] is not None,
        "fakequant": fakequant_input is not None or "qat" in modules,
        "fp32": inputs["fp32"] is not None or "ptq" in modules or "qat" in modules,
    }
    requested = list(comparisons) if comparisons else list(COMPARISONS)
    unknown = [name for name in requested if name not in COMPARISONS]
    if unknown:
        raise ValueError(f"Unknown comparison(s) {unknown}; choose from {list(COMPARISONS)}")
    runnable = [name for name in requested if all(provided[m] for m in COMPARISONS[name])]
    skipped: Dict[str, str] = {}
    for name in requested:
        missing = [m for m in COMPARISONS[name] if not provided[m]]
        if missing:
            skipped[name] = "missing model(s): " + ", ".join(
                f"{m} ({unavailable[m]})" if m in unavailable else m for m in missing)
    if not runnable:
        raise ValueError("Nothing to analyze: " + "; ".join(f"{n}: {r}" for n, r in skipped.items()))
    for key, reason in unavailable.items():
        logger.warning("The %s model is not analyzed: %s", key, reason)
    need = {m for name in runnable for m in COMPARISONS[name]}

    work_root = adapter._exporter._next_folder(out_dir, prefix="analysis")
    artifacts_dir = os.path.join(work_root, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    needs_export = (("ptq" in need and "ptq" in modules) or ({"qat", "fakequant"} & need and "qat" in modules)
                    or ("fp32" in need and inputs["fp32"] is not None and inputs["fp32"][0] != "path"))
    if needs_export:
        adapter._config.validate_keys(_EXPORT_KEYS)

    paths: Dict[str, Optional[str]] = {"fp32": None, "ptq": None, "qat": None, "fakequant": None}
    sources: Dict[str, Any] = {}

    def record(key: str, path: str, source: str):
        paths[key] = path
        sources[key] = {"source": source, "path": path}

    for key in ("ptq", "qat"):
        if inputs[key] is not None and inputs[key][0] == "path":
            record(key, inputs[key][1], "onnx_path")
    if fakequant_input is not None:
        record("fakequant", fakequant_input[1], "onnx_path")
    if inputs["fp32"] is not None and inputs["fp32"][0] == "path":
        record("fp32", inputs["fp32"][1], "onnx_path")

    ptq_artifacts: Dict[str, str] = {}
    qat_artifacts: Dict[str, str] = {}
    with _quiet(verbose):
        if "ptq" in need and "ptq" in modules:
            adapter.ptq_export(model=deepcopy(modules["ptq"]), out_dir=artifacts_dir,
                               layer_map_path=layer_map_path, keep_intermediates=True)
            ptq_artifacts = adapter.export_artifacts
            record("ptq", ptq_artifacts["final"], "exported_from_model")
        if ({"qat", "fakequant"} & need) and "qat" in modules:
            adapter.export(model=deepcopy(modules["qat"]), out_dir=artifacts_dir,
                           layer_map_path=layer_map_path, mean=mean, std=std, keep_intermediates=True)
            qat_artifacts = adapter.export_artifacts
            if paths["qat"] is None:
                record("qat", qat_artifacts["final"], "exported_from_model")
            if paths["fakequant"] is None:
                record("fakequant", qat_artifacts["fakequant"], "exported_from_model")
        if "fp32" in need and paths["fp32"] is None:
            if inputs["fp32"] is not None:
                if "ptq" in modules and modules["ptq"] is modules["fp32"] and ptq_artifacts:
                    record("fp32", ptq_artifacts["fp32"], "ptq_export_float_graph")
                else:
                    record("fp32", _export_float_graph(adapter, modules["fp32"], artifacts_dir),
                           "exported_from_model")
            elif ptq_artifacts:
                record("fp32", ptq_artifacts["fp32"], "ptq_export_float_graph")
            elif qat_artifacts:
                record("fp32", qat_artifacts["fp32"], "qat_export_float_graph")
                logger.warning("No fp32 reference given: using the float graph of the QAT model, "
                               "which has the QAT weights; pass fp32= to compare with the original model")

    layer_map = layer_map_path or adapter._exporter._get_layer_map_path(artifacts_dir)
    layer_configs = load_layer_configs(layer_map) if layer_map and os.path.exists(layer_map) else {}
    if calib_data is not None:
        samples = calib_data
    else:
        with _quiet(verbose):
            samples = _calibration_samples(adapter, mean, std, num_samples, seed)

    sources["artifacts_dir"] = artifacts_dir if keep_artifacts else None
    report = analyze_onnx(
        fp32=paths["fp32"], ptq=paths["ptq"], qat=paths["qat"], qat_fakequant=paths["fakequant"],
        calib_data=samples, layer_configs=layer_configs, layer_map_path=layer_map,
        output_path=os.path.join(work_root, "per_layer_metrics.json"),
        thresholds=thresholds, comparisons=runnable, num_samples=num_samples, seed=seed,
        max_taps_per_run=max_taps_per_run, include_op_types=include_op_types,
        exclude_op_types=exclude_op_types, data_source=adapter._config.get('data_source', 'imagenet'),
        mean=mean, std=std, sources=sources,
        save_runtime_models_dir=os.path.join(artifacts_dir, "runtime_models") if keep_artifacts else None,
    )
    if skipped:
        meta = report.data["run_meta"]
        meta["comparisons_skipped"] = {**skipped, **meta.get("comparisons_skipped", {})}
        report.save(report.path)
    if not keep_artifacts:
        shutil.rmtree(artifacts_dir, ignore_errors=True)
    return report
