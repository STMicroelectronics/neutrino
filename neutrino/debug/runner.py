###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Run the models with ONNX Runtime and accumulate the per-layer metrics."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
import onnxruntime as ort

from neutrino.export import ort_session_kwargs

from .alignment import Layer
from .graph_utils import GraphIndex, Tap
from .metrics import ClipAccumulator, ErrorAccumulator, RangeAccumulator

# Variants whose quantizer input is read to measure clipping.
CLIP_VARIANTS = ("ptq", "qat")


class ModelHandle:
    """An ONNX model loaded once, from which sessions exposing extra tensors are created."""

    def __init__(self, key: str, path: str):
        self.key = key
        self.path = str(path)
        self.proto = onnx.load(self.path)
        self.index = GraphIndex(self.proto)
        if len(self.index.input_names) != 1:
            raise ValueError(f"{self.path}: only single-input models are supported, "
                             f"found inputs {self.index.input_names}")
        self.input_name = self.index.input_names[0]
        self._session_kwargs = ort_session_kwargs(self.path)

    def input_shape(self) -> List:
        for value in self.proto.graph.input:
            if value.name == self.input_name:
                return [d.dim_value if d.HasField("dim_value") else None
                        for d in value.type.tensor_type.shape.dim]
        return []

    def create_session(self, tensors: Sequence[str],
                       save_path: Optional[Union[str, Path]] = None) -> ort.InferenceSession:
        """A session whose outputs include ``tensors``. ORT graph optimizations are off, so QDQ nodes stay."""
        existing = set(self.index.output_names)
        added = [t for t in dict.fromkeys(tensors) if t not in existing]
        outputs = self.proto.graph.output
        start = len(outputs)
        for name in added:
            outputs.add().name = name
        try:
            data = self.proto.SerializeToString()
        finally:
            del outputs[start:]
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.log_severity_level = 3
        if save_path is not None and added:
            metadata_session = ort.InferenceSession(
                data, options, providers=["CPUExecutionProvider"], **self._session_kwargs
            )
            model = onnx.load_model_from_string(data)
            output_metadata = {output.name: output for output in metadata_session.get_outputs()}
            for output in model.graph.output:
                if output.name not in added or output.HasField("type"):
                    continue
                metadata = output_metadata.get(output.name)
                if metadata is None or not metadata.type.startswith("tensor("):
                    raise ValueError(f"Could not determine tensor metadata for runtime output {output.name!r}")
                type_name = metadata.type[len("tensor("):-1].upper()
                try:
                    elem_type = onnx.TensorProto.DataType.Value(type_name)
                except ValueError as exc:
                    raise ValueError(
                        f"Unsupported ONNX Runtime output type {metadata.type!r} for {output.name!r}"
                    ) from exc
                output.CopyFrom(onnx.helper.make_tensor_value_info(output.name, elem_type, metadata.shape))
            data = model.SerializeToString()
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_bytes(data)
        return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"], **self._session_kwargs)


@dataclass
class LayerPlan:
    """A layer and where to read it in each model that has it."""
    layer: Layer
    taps: Dict[str, Tap]


@dataclass
class RunResult:
    errors: Dict[Tuple[str, str], dict] = field(default_factory=dict)      # (comparison, layer) -> metrics
    ranges: Dict[Tuple[str, str], dict] = field(default_factory=dict)      # (model, layer) -> min/max
    pre_ranges: Dict[Tuple[str, str], dict] = field(default_factory=dict)  # range at the quantizer input
    clip: Dict[Tuple[str, str], float] = field(default_factory=dict)       # (model, layer) -> clipped fraction
    skipped: Dict[str, str] = field(default_factory=dict)                  # layer -> reason
    shape_mismatch: List[Tuple[str, str]] = field(default_factory=list)    # (model, layer)


def _chunks(items: List, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def run_analysis(handles: Dict[str, ModelHandle], plans: List[LayerPlan],
                 comparisons: Dict[str, Tuple[str, str]], samples: List[np.ndarray],
                 max_taps_per_run: int = 64,
                 save_runtime_models_dir: Optional[Union[str, Path]] = None) -> RunResult:
    """
    Feed every sample to every model and accumulate, per layer, the error of each comparison
    (``{name: (test model, reference model)}``), the activation range of each model and the clipping
    of the quantized models.

    Layers are processed in chunks of ``max_taps_per_run`` so that only a bounded number of
    intermediate tensors is kept by ONNX Runtime. When ``save_runtime_models_dir`` is set, the exact
    ONNX bytes passed to each ONNX Runtime session are saved there, one file per model and chunk.
    """
    result = RunResult()
    for chunk_index, chunk in enumerate(_chunks(plans, max(1, int(max_taps_per_run)))):
        wanted: Dict[str, List[str]] = {key: [] for key in handles}
        for plan in chunk:
            for model_key, tap in plan.taps.items():
                wanted[model_key].append(tap.post)
                if model_key in CLIP_VARIANTS and tap.pre and tap.quant is not None:
                    wanted[model_key].append(tap.pre)
        names = {key: list(dict.fromkeys(tensors)) for key, tensors in wanted.items() if tensors}
        sessions = {
            key: handles[key].create_session(
                tensors,
                save_path=(Path(save_runtime_models_dir) / f"{key}_chunk_{chunk_index:03d}.onnx"
                           if save_runtime_models_dir is not None else None),
            )
            for key, tensors in names.items()
        }

        errors: Dict[Tuple[str, str], ErrorAccumulator] = {}
        ranges: Dict[Tuple[str, str], RangeAccumulator] = {}
        pre_ranges: Dict[Tuple[str, str], RangeAccumulator] = {}
        clips: Dict[Tuple[str, str], ClipAccumulator] = {}
        broken = set()

        for sample in samples:
            values = {key: dict(zip(names[key], sessions[key].run(names[key], {handles[key].input_name: sample})))
                      for key in sessions}
            for plan in chunk:
                key = plan.layer.key
                if key in result.skipped:
                    continue
                posts = {m: values[m][tap.post] for m, tap in plan.taps.items() if m in values}
                if any(arr.dtype.kind != "f" for arr in posts.values()):
                    result.skipped[key] = "non-float output"
                    continue
                for model_key, arr in posts.items():
                    ranges.setdefault((model_key, key), RangeAccumulator()).update(arr)
                for name, (test, ref) in comparisons.items():
                    if test not in posts or ref not in posts or (name, key) in broken:
                        continue
                    if posts[test].shape != posts[ref].shape:
                        broken.add((name, key))
                        result.shape_mismatch.append((test, key))
                        continue
                    errors.setdefault((name, key), ErrorAccumulator()).update(posts[ref], posts[test])
                for model_key in CLIP_VARIANTS:
                    tap = plan.taps.get(model_key)
                    if tap is None or not tap.pre or tap.quant is None or not tap.quant.per_tensor:
                        continue
                    pre = values[model_key][tap.pre]
                    pre_ranges.setdefault((model_key, key), RangeAccumulator()).update(pre)
                    acc = clips.get((model_key, key))
                    if acc is None:
                        quant = tap.quant
                        acc = clips[(model_key, key)] = ClipAccumulator(
                            float(quant.scale.reshape(-1)[0]), float(quant.zero_point.reshape(-1)[0]),
                            quant.qmin, quant.qmax)
                    acc.update(pre)

        for k, acc in errors.items():
            if k not in broken and k[1] not in result.skipped:
                result.errors[k] = acc.result()
        for k, acc in ranges.items():
            if k[1] not in result.skipped:
                result.ranges[k] = acc.result()
        for k, acc in pre_ranges.items():
            if k[1] not in result.skipped:
                result.pre_ranges[k] = acc.result()
        for k, acc in clips.items():
            if k[1] not in result.skipped:
                result.clip[k] = acc.result()
    return result
