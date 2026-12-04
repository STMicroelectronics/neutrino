###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Per-layer comparison of quantized ONNX models against the float model, using ONNX files only.

Models and comparisons (``test`` vs ``reference``)::

    ptq_vs_fp32         PTQ QDQ model vs float model
    qat_vs_fp32         QAT final QDQ model vs float model
    qat_vs_fakequant    QAT final QDQ model vs QAT fake-quant model (export fidelity)
    fakequant_vs_fp32   QAT fake-quant model vs float model

Every comparison runs when its two files are given and is skipped, with the reason recorded in the
report, otherwise.
"""

import copy
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from neutrino.export.data_reader import load_calibration_samples, sample_indices
from neutrino.export.get_override_config import load_layer_configs

from .alignment import BIAS_OPS, Layer, affine_tail, align, list_layers
from .metrics import weight_sqnr
from .outliers import DebugThresholds, detect_outliers
from .report import SCHEMA_VERSION, AnalysisReport, build_summary
from .runner import CLIP_VARIANTS, LayerPlan, ModelHandle, run_analysis

logger = logging.getLogger(__name__)

# Comparison name -> (test model, reference model)
COMPARISONS: Dict[str, Tuple[str, str]] = {
    "ptq_vs_fp32": ("ptq", "fp32"),
    "qat_vs_fp32": ("qat", "fp32"),
    "qat_vs_fakequant": ("qat", "fakequant"),
    "fakequant_vs_fp32": ("fakequant", "fp32"),
}
# The model whose graph defines the layers: the first one available.
BASE_PREFERENCE = ("fp32", "fakequant", "qat", "ptq")
PathLike = Union[str, "os.PathLike[str]"]


@dataclass
class ModelPaths:
    """ONNX files to analyze. Any of them may be ``None``."""
    fp32: Optional[str] = None
    ptq: Optional[str] = None
    qat: Optional[str] = None
    fakequant: Optional[str] = None
    sources: Dict[str, Any] = field(default_factory=dict)

    def available(self) -> Dict[str, str]:
        return {key: str(path) for key, path in
                (("fp32", self.fp32), ("ptq", self.ptq), ("qat", self.qat), ("fakequant", self.fakequant))
                if path is not None}


def lookup_layer_config(layer_configs: Mapping[str, dict], node) -> Tuple[Optional[dict], Optional[str]]:
    """
    Settings of the layer that owns ``node``, with the same rules as the export code: an entry named
    after the node (with or without a leading slash) or its weight tensor, else the most specific ``scope:<module path>`` entry whose
    path prefixes the node name. Returns ``(settings, scope)``; ``scope`` is set for scope entries.
    """
    if not layer_configs:
        return None, None
    name = node.name if node.name else node.output[0]
    weight = node.input[1] if len(node.input) > 1 else None
    # The layer map may name a node with or without its leading slash, depending on the exporter.
    for candidate in (name, "/" + name.lstrip("/"), name.lstrip("/"), weight):
        if candidate and candidate in layer_configs and not candidate.startswith("scope:"):
            return layer_configs[candidate], None
    dotted = name.strip("/").replace("/", ".") + "."
    best, best_len = None, -1
    for key in layer_configs:
        if key.startswith("scope:"):
            module_path = key[len("scope:"):]
            if dotted.startswith(module_path + ".") and len(module_path) > best_len:
                best, best_len = key, len(module_path)
    return (layer_configs[best], best[len("scope:"):]) if best is not None else (None, None)


def prepare_samples(calib_data: Any, input_shape: Sequence[Optional[int]], num_samples: int, seed: int,
                    data_source: str = "imagenet", mean=None, std=None) -> List[np.ndarray]:
    """
    Turn ``calib_data`` into a list of float32 samples that each carry a batch dimension.

    ``calib_data`` is a folder of images or ``.npy`` files (preprocessed like the export
    calibration), an array whose first axis indexes the samples, or an iterable of samples.
    At most ``num_samples`` samples are kept, chosen with ``seed``; from a folder, only those are read.
    """
    rank = len(input_shape)
    if isinstance(calib_data, (str, os.PathLike)):
        if rank != 4 or input_shape[2] is None or input_shape[3] is None:
            raise ValueError("A calibration folder needs a model with a static (N, C, H, W) input; "
                             "pass the samples as arrays instead")
        samples = load_calibration_samples(str(calib_data), int(input_shape[2]), int(input_shape[3]),
                                           data_source=data_source, mean=mean, std=std,
                                           max_samples=num_samples, seed=seed)
    elif isinstance(calib_data, np.ndarray):
        if calib_data.ndim == rank:
            samples = [calib_data[i:i + 1] for i in range(calib_data.shape[0])]
        else:
            samples = [calib_data[None]]
    else:
        samples = list(calib_data)
    samples = [np.asarray(s, dtype=np.float32) for s in samples]
    samples = [s[None] if s.ndim == rank - 1 else s for s in samples]
    if not samples:
        raise ValueError("No calibration samples")
    for sample in samples:
        if sample.ndim != rank or any(d is not None and d != s for d, s in zip(input_shape[1:], sample.shape[1:])):
            raise ValueError(f"Calibration sample shape {sample.shape} does not match the model input "
                             f"{list(input_shape)}")
    keep = sample_indices(len(samples), num_samples, seed)
    if keep is not None:
        samples = [samples[i] for i in keep]
    return samples


def _scale_summary(scale: np.ndarray) -> Dict[str, Any]:
    scale = np.asarray(scale, dtype=np.float64).reshape(-1)
    if scale.size == 1:
        return {"scale": float(scale[0])}
    return {"scale_min": float(scale.min()), "scale_max": float(scale.max()),
            "scale_mean": float(scale.mean()), "num_channels": int(scale.size)}


def _tail_start(index, node):
    """The Conv-like node a bias Add / BatchNorm tail hangs from (``node`` itself otherwise)."""
    while node is not None and node.op_type in ("BatchNormalization", "Add"):
        source = next((i for i in node.input if i and i not in index.initializers), None)
        entry = index.producer.get(source) if source else None
        node = entry[0] if entry is not None else None
    return node


def _has_batchnorm(index, tensor: str) -> bool:
    return any(n.op_type == "BatchNormalization" for n in affine_tail(index, tensor))


def _weight_metrics(base: ModelHandle, other: ModelHandle, layer: Layer,
                    tensor: Optional[str], layer_bits=None) -> Optional[Dict[str, Any]]:
    """
    SQNR and scales of the weight of ``layer`` in the quantized model ``other``.

    The node is the producer of the matched ``tensor`` (the Conv, when the tensor is the output of
    the bias Add or BatchNorm after it); for a layer without a matched tensor (like a Conv whose Relu
    was folded into it) it is the node with the same name and op type. Nothing is returned when
    BatchNorm is folded into the weight in only one of the two graphs: the weights then differ.
    """
    node = layer.node
    if layer.out_index != 0 or len(node.input) < 2:
        return None
    other_node = None
    if tensor is not None:
        entry = other.index.underlying(tensor)
        if entry is not None:
            other_node = _tail_start(other.index, entry[0]) if layer.op_type in BIAS_OPS else entry[0]
    if other_node is None:
        candidate = other.index.by_name.get(layer.node_key)
        other_node = candidate if candidate is not None and candidate.op_type == layer.op_type else None
    weight = base.index.float_initializer(node.input[1])
    if weight is None or other_node is None or len(other_node.input) < 2:
        return None
    if _has_batchnorm(base.index, layer.tensor) != _has_batchnorm(other.index, other_node.output[0]):
        return None
    deq = other.index.dequantized_weight(other_node.input[1], layer_bits)
    if deq is None or deq.values.shape != weight.shape:
        return None
    metrics = weight_sqnr(weight, deq.values, deq.axis if deq.per_channel else None)
    block = {"bits": deq.bits, "storage_bits": deq.storage_bits, **_scale_summary(deq.scale)}
    if metrics["worst_channel_sqnr_db"] is not None:
        block["worst_channel_sqnr_db"] = metrics["worst_channel_sqnr_db"]
    return {"sqnr_db": metrics["sqnr_db"], "block": block, "width_source": deq.width_source}


def analyze_onnx(fp32: Optional[PathLike] = None, ptq: Optional[PathLike] = None,
                 qat: Optional[PathLike] = None, qat_fakequant: Optional[PathLike] = None, *,
                 calib_data: Any,
                 layer_configs: Optional[Mapping[str, dict]] = None,
                 layer_map_path: Optional[PathLike] = None,
                 output_path: Optional[PathLike] = None,
                 thresholds: Optional[Union[DebugThresholds, Mapping[str, Any]]] = None,
                 comparisons: Optional[Iterable[str]] = None,
                 num_samples: int = 64, seed: int = 0, max_taps_per_run: int = 64,
                 save_runtime_models_dir: Optional[PathLike] = None,
                 include_op_types: Optional[Iterable[str]] = None,
                 exclude_op_types: Optional[Iterable[str]] = None,
                 data_source: str = "imagenet", mean=None, std=None,
                 sources: Optional[Dict[str, Any]] = None) -> AnalysisReport:
    """
    Compute per-layer metrics for the given ONNX models.

    Args:
        fp32, ptq, qat, qat_fakequant: Paths of the float model, the PTQ QDQ model, the QAT final QDQ
            model and the QAT fake-quant model. Give the ones you have.
        calib_data: Samples to run: a folder, an array of samples, or an iterable of arrays.
        layer_configs: Per-layer settings keyed by ONNX node name, as in ``layer_bitwidths.json``
            (``scope:<module>`` keys are supported). Copied into each layer's ``config``.
        layer_map_path: A ``layer_bitwidths.json`` file to read ``layer_configs`` from.
        output_path: Where to write ``per_layer_metrics.json``. Nothing is written when ``None``.
        thresholds: ``DebugThresholds`` or a dict of overrides for the outlier rules.
        comparisons: Names to run (default: all of ``COMPARISONS`` whose two files are available).
        num_samples, seed: Number of samples used and the seed that picks them.
        max_taps_per_run: Layers read per ONNX Runtime pass; lower it to save memory.
        save_runtime_models_dir: Optional directory for the exact ONNX models passed to ONNX Runtime,
            saved once per model and layer chunk.
        include_op_types, exclude_op_types: Restrict the layers by op type.
        data_source, mean, std: Preprocessing when ``calib_data`` is an image folder.
        sources: Free-form record of where each model came from, stored in ``run_meta``.

    Returns:
        The ``AnalysisReport``.

    Raises:
        ValueError: when no comparison can run, or the calibration data does not fit the models.
        FileNotFoundError: when a model file does not exist.
    """
    paths = ModelPaths(fp32=fp32, ptq=ptq, qat=qat, fakequant=qat_fakequant, sources=dict(sources or {}))
    available = paths.available()
    for key, path in available.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{key} model not found: {path}")

    requested = list(comparisons) if comparisons else list(COMPARISONS)
    unknown = [name for name in requested if name not in COMPARISONS]
    if unknown:
        raise ValueError(f"Unknown comparison(s) {unknown}; choose from {list(COMPARISONS)}")
    run_names, skipped_comparisons = [], {}
    for name in requested:
        missing = [m for m in COMPARISONS[name] if m not in available]
        if missing:
            skipped_comparisons[name] = "missing model(s): " + ", ".join(missing)
        else:
            run_names.append(name)
    if not run_names:
        raise ValueError("No comparison can run. " + "; ".join(f"{n}: {r}" for n, r in skipped_comparisons.items()))
    comparison_models = {name: COMPARISONS[name] for name in run_names}
    needed = sorted({m for pair in comparison_models.values() for m in pair})

    thresholds = DebugThresholds.from_any(thresholds)
    if layer_configs is None:
        layer_configs = load_layer_configs(str(layer_map_path)) if layer_map_path else {}

    handles = {key: ModelHandle(key, available[key]) for key in needed}
    base_key = next(key for key in BASE_PREFERENCE if key in handles)
    base = handles[base_key]
    layers = list_layers(base.index, include_op_types, exclude_op_types)

    input_shape = base.input_shape()
    for key, handle in handles.items():
        other_shape = handle.input_shape()
        if len(other_shape) != len(input_shape) or any(
                a is not None and b is not None and a != b for a, b in zip(input_shape[1:], other_shape[1:])):
            raise ValueError(f"Input shape of the {key} model {other_shape} differs from the {base_key} "
                             f"model {input_shape}")
    samples = prepare_samples(calib_data, input_shape, int(num_samples), int(seed), data_source, mean, std)

    plans: List[LayerPlan] = []
    configs = {layer.key: lookup_layer_config(layer_configs, layer.node) for layer in layers}
    matched: Dict[str, Dict[str, str]] = {}
    taps: Dict[str, Dict[str, Any]] = {key: {} for key in handles}
    for key, handle in handles.items():
        if key == base_key:
            mapping = {layer.key: layer.tensor for layer in layers}
        else:
            mapping = align(handle.index, layers, base.index)
        matched[key] = mapping
        for layer in layers:
            tensor = mapping.get(layer.key)
            config = configs[layer.key][0] or {}
            tap = handle.index.resolve_tap(tensor, config.get("abits")) if tensor else None
            if tap is not None:
                taps[key][layer.key] = tap
    for layer in layers:
        plans.append(LayerPlan(layer, {key: taps[key][layer.key] for key in handles if layer.key in taps[key]}))

    result = run_analysis(handles, plans, comparison_models, samples, max_taps_per_run,
                          save_runtime_models_dir=save_runtime_models_dir)

    report_layers: Dict[str, Dict[str, Any]] = {}
    width_sources = {key: set() for key in CLIP_VARIANTS if key in handles}
    for plan in plans:
        layer = plan.layer
        if layer.key in result.skipped:
            continue
        entry: Dict[str, Any] = {"op_type": layer.op_type, "output_tensor": layer.tensor}
        if layer.out_index > 0:
            entry["node"] = layer.node_key
        config, scope = configs[layer.key]
        if config is not None:
            entry["config"] = copy.deepcopy(config)
            if scope is not None:
                entry["config_scope"] = scope
        entry["quantized_output"] = {key: tap.pre is not None for key, tap in plan.taps.items() if key != "fp32"}
        entry["comparisons"] = {name: result.errors[(name, layer.key)] for name in run_names
                                if (name, layer.key) in result.errors}
        entry["range"] = {key: result.ranges[(key, layer.key)] for key in handles
                          if (key, layer.key) in result.ranges}

        weight_sqnr_db: Dict[str, Any] = {}
        quant: Dict[str, Any] = {}
        for key in CLIP_VARIANTS:
            tap = plan.taps.get(key)
            if key not in handles:
                continue
            block: Dict[str, Any] = {}
            if tap is not None and tap.quant is not None:
                info = tap.quant
                block.update(_scale_summary(info.scale))
                block["zero_point"] = int(info.zero_point.reshape(-1)[0]) if info.per_tensor else None
                block["bits"] = info.bits
                block["storage_bits"] = info.storage_bits
                width_sources[key].add(info.width_source)
                if info.clip_missing:
                    block["clip_missing"] = True
                block["clip_frac"] = result.clip.get((key, layer.key))
                observed = result.pre_ranges.get((key, layer.key))
                if observed is not None:
                    block["observed_range"] = observed
                if info.per_tensor:
                    block["representable_range"] = float(info.scale.reshape(-1)[0]) * (info.qmax - info.qmin)
            if base_key == "fp32":
                weight = _weight_metrics(base, handles[key], layer, matched[key].get(layer.key),
                                         (config or {}).get("wbits"))
                if weight is not None:
                    weight_sqnr_db[key] = weight["sqnr_db"]
                    block["weight"] = weight["block"]
                    width_sources[key].add(weight["width_source"])
            if key == "qat":
                index = handles[key].index
                candidate = index.underlying(matched[key].get(layer.key, ""))
                if candidate is not None and index.missing_two_bit_input_clip(candidate[0]):
                    block["clip_missing"] = True
            if block:
                quant[key] = block
        if weight_sqnr_db:
            entry["weight_sqnr_db"] = weight_sqnr_db
        entry["quant"] = quant
        entry["flags"] = []
        report_layers[layer.key] = entry

    by_tensor = {layer.tensor: layer.key for layer in layers}
    predecessors = {layer.key: [by_tensor[i] for i in layer.node.input if i in by_tensor] for layer in layers}
    detect_outliers(report_layers, predecessors, thresholds)

    mismatched = {(model, key) for model, key in result.shape_mismatch}
    unmatched: Dict[str, List[str]] = {}
    for key in handles:
        if key == base_key:
            continue
        names = [k for k in report_layers if k not in taps[key] or (key, k) in mismatched]
        if names:
            unmatched[key] = names
            for name in names:
                report_layers[name].setdefault("unmatched", []).append(key)

    import neutrino  # local import: neutrino/__init__ imports the adapter that imports this package
    run_meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "neutrino_version": getattr(neutrino, "__version__", None),
        "num_samples": len(samples),
        "seed": int(seed),
        "models": dict(available),
        "reference_graph": base_key,
        "sources": paths.sources,
        "layer_map": str(layer_map_path) if layer_map_path else None,
        "quant_width_sources": {key: sorted(sources) for key, sources in width_sources.items()},
        "comparisons_run": run_names,
        "comparisons_skipped": skipped_comparisons,
        "max_taps_per_run": int(max_taps_per_run),
        "thresholds": thresholds.to_dict(),
    }
    data = {
        "schema_version": SCHEMA_VERSION,
        "run_meta": run_meta,
        "order": list(report_layers),
        "layers": report_layers,
        "unmatched": unmatched,
        "skipped_layers": dict(result.skipped),
        "summary": build_summary(report_layers, run_names),
    }
    report = AnalysisReport(data)
    if output_path:
        report.save(output_path)
        logger.info("Per-layer metrics written to %s", report.path)
    return report
