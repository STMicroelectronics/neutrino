###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""The per-layer metrics report: build the summary, write and read the JSON file, compare two runs."""

import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np

SCHEMA_VERSION = 1


def _json_safe(value: Any) -> Any:
    """Convert numpy values and replace NaN/inf by ``None`` so the output is strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _finite(values: Iterable[Optional[float]]) -> List[float]:
    return [v for v in values if v is not None and math.isfinite(v)]


def build_summary(layers: Dict[str, Dict[str, Any]], comparisons: List[str], worst: int = 5) -> Dict[str, Any]:
    """Mean SQNR, worst layers, per op type statistics and flag counts."""
    mean_sqnr: Dict[str, Optional[float]] = {}
    worst_layers: Dict[str, List[str]] = {}
    by_type: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "_values": defaultdict(list)})
    for name in comparisons:
        scored = [(key, layer["comparisons"][name]["sqnr_db"]) for key, layer in layers.items()
                  if (layer.get("comparisons", {}).get(name) or {}).get("sqnr_db") is not None]
        mean_sqnr[name] = float(np.mean([s for _, s in scored])) if scored else None
        worst_layers[name] = [key for key, _ in sorted(scored, key=lambda item: item[1])[:worst]]
        for key, sqnr in scored:
            by_type[layers[key]["op_type"]]["_values"][name].append(sqnr)
    for layer in layers.values():
        by_type[layer["op_type"]]["count"] += 1

    by_op_type = {}
    for op_type, entry in sorted(by_type.items()):
        by_op_type[op_type] = {
            "count": entry["count"],
            "mean_sqnr_db": {n: float(np.mean(v)) for n, v in entry["_values"].items()},
            "min_sqnr_db": {n: float(np.min(v)) for n, v in entry["_values"].items()},
        }

    flag_counts: Dict[str, int] = defaultdict(int)
    for layer in layers.values():
        for flag in layer.get("flags", []):
            flag_counts[flag["rule"]] += 1
    return {
        "mean_sqnr_db": mean_sqnr,
        "worst_layers": worst_layers,
        "by_op_type": by_op_type,
        "flag_counts": dict(sorted(flag_counts.items())),
    }


class AnalysisReport:
    """
    Result of an analysis: the content of ``per_layer_metrics.json``.

    ``data`` has ``schema_version``, ``run_meta``, ``order`` (layer keys in execution order),
    ``layers``, ``unmatched``, ``skipped_layers`` and ``summary``. ``path`` is the file the report
    was written to, if any.
    """

    def __init__(self, data: Dict[str, Any], path: Optional[str] = None):
        self.data = _json_safe(data)
        self.path = path

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "AnalysisReport":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f), path=str(path))

    def summary(self) -> Dict[str, Any]:
        return self.data["summary"]

    def layers(self) -> List[tuple]:
        """``(key, layer)`` pairs of all layers, in execution order."""
        return [(key, self.data["layers"][key]) for key in self.data["order"] if key in self.data["layers"]]

    def layer(self, name: str) -> Dict[str, Any]:
        return self.data["layers"][name]

    @property
    def flags(self) -> List[Dict[str, Any]]:
        """Every outlier flag, with the layer it belongs to."""
        return [{"layer": key, "op_type": layer["op_type"], **flag}
                for key, layer in self.layers() for flag in layer.get("flags", [])]

    def worst_layers(self, comparison: str, n: int = 5,
                     op_types: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        """The ``n`` layers with the lowest SQNR in ``comparison``, optionally limited to some op types."""
        wanted = set(op_types) if op_types else None
        scored = [(key, layer["op_type"], layer["comparisons"][comparison]["sqnr_db"])
                  for key, layer in self.layers()
                  if (layer.get("comparisons", {}).get(comparison) or {}).get("sqnr_db") is not None
                  and (wanted is None or layer["op_type"] in wanted)]
        scored.sort(key=lambda item: item[2])
        return [{"layer": key, "op_type": op, "sqnr_db": sqnr} for key, op, sqnr in scored[:n]]

    def save(self, path: Union[str, os.PathLike]) -> str:
        path = str(path)
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, allow_nan=False)
        self.path = path
        return path

    def compare(self, other: Union["AnalysisReport", Dict[str, Any], str, os.PathLike],
                tolerance_db: float = 1.0) -> Dict[str, Any]:
        """
        SQNR change of every layer from ``other`` (the older report) to this one.

        Per comparison: the delta of each common layer, the ``regressions`` (SQNR dropped by more than
        ``tolerance_db``) and the ``improvements``. Also lists the layers added or removed.
        """
        if isinstance(other, AnalysisReport):
            old = other.data
        elif isinstance(other, dict):
            old = other
        else:
            old = AnalysisReport.load(other).data
        new = self.data
        old_layers, new_layers = old["layers"], new["layers"]
        names = [n for n in new["run_meta"]["comparisons_run"] if n in old["run_meta"]["comparisons_run"]]
        out: Dict[str, Any] = {"comparisons": {}}
        for name in names:
            deltas: Dict[str, Dict[str, float]] = {}
            for key in new["order"]:
                if key not in old_layers or key not in new_layers:
                    continue
                before = (old_layers[key].get("comparisons", {}).get(name) or {}).get("sqnr_db")
                after = (new_layers[key].get("comparisons", {}).get(name) or {}).get("sqnr_db")
                if before is not None and after is not None:
                    deltas[key] = {"old": before, "new": after, "delta": after - before}
            out["comparisons"][name] = {
                "layers": deltas,
                "mean_delta_db": float(np.mean([d["delta"] for d in deltas.values()])) if deltas else None,
                "regressions": [k for k, d in deltas.items() if d["delta"] < -tolerance_db],
                "improvements": [k for k, d in deltas.items() if d["delta"] > tolerance_db],
            }
        out["added_layers"] = [k for k in new_layers if k not in old_layers]
        out["removed_layers"] = [k for k in old_layers if k not in new_layers]
        return out
