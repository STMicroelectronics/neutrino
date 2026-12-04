###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""Outlier rules: flag layers with unusual activation ranges, bad quantization scales or low SQNR."""

import statistics
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional

RANGE_VARIANTS = ("fp32", "ptq", "qat", "fakequant")
QUANT_VARIANTS = ("ptq", "qat")
# Comparison -> variant whose bit width sets the SQNR threshold.
SQNR_COMPARISONS = {"ptq_vs_fp32": "ptq", "qat_vs_fp32": "qat", "fakequant_vs_fp32": "fakequant"}


@dataclass
class DebugThresholds:
    """Thresholds of the outlier rules. Every value can be overridden."""

    # A layer whose max |activation| exceeds this many times the median over all layers.
    range_outlier_factor: float = 10.0
    # Scale below this value, or a quantizer range (scale * integer range) below this fraction of the
    # range observed at its input.
    min_scale: float = 1e-8
    scale_small_ratio: float = 0.25
    # Quantizer range above this multiple of the observed range: resolution is wasted.
    scale_large_ratio: float = 4.0
    # Fraction of values outside the integer range of the quantizer.
    clip_fraction: float = 0.01
    # Minimum SQNR in dB, by activation bit width. Other widths use ``default_min_sqnr_db``.
    min_sqnr_db: Dict[int, float] = field(default_factory=lambda: {2: 3.0, 4: 10.0, 8: 20.0, 16: 40.0})
    default_min_sqnr_db: float = 20.0
    # SQNR drop in dB, compared with the worst producer of the layer's inputs.
    sqnr_drop_db: float = 10.0
    # The QAT final model must reproduce the fake-quant model with at least this SQNR (dB) at the
    # layers the fake-quant graph quantizes.
    export_fidelity_sqnr_db: float = 40.0

    @classmethod
    def from_any(cls, value: Optional[Any]) -> "DebugThresholds":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = set(value) - {f.name for f in fields(cls)}
            if unknown:
                raise ValueError(f"Unknown threshold(s): {sorted(unknown)}")
            values = dict(value)
            if "min_sqnr_db" in values:
                values["min_sqnr_db"] = {int(k): float(v) for k, v in values["min_sqnr_db"].items()}
            return cls(**values)
        raise TypeError("thresholds must be None, a dict or a DebugThresholds")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def sqnr_threshold(self, bits: Optional[int]) -> float:
        return self.min_sqnr_db.get(bits, self.default_min_sqnr_db) if bits is not None else self.default_min_sqnr_db


def _flag(rule: str, variant: str, value: float | str, threshold: float | str) -> Dict[str, Any]:
    return {"rule": rule, "variant": variant, "value": value, "threshold": threshold}


def _abs_max(rng: Optional[Mapping[str, float]]) -> Optional[float]:
    if not rng:
        return None
    return max(abs(rng["min"]), abs(rng["max"]))


def _range_outliers(layers: Dict[str, Dict[str, Any]], thresholds: DebugThresholds) -> None:
    for variant in RANGE_VARIANTS:
        values = {key: _abs_max(layer.get("range", {}).get(variant)) for key, layer in layers.items()}
        values = {key: v for key, v in values.items() if v is not None}
        positive = [v for v in values.values() if v > 0.0]
        if len(positive) < 3:
            continue
        median = statistics.median(positive)
        limit = thresholds.range_outlier_factor * median
        for key, value in values.items():
            if value > limit:
                layers[key]["flags"].append(_flag("range_outlier", variant, value, limit))


def _scale_rules(layer: Dict[str, Any], thresholds: DebugThresholds) -> None:
    for variant in QUANT_VARIANTS:
        quant = layer.get("quant", {}).get(variant)
        if not quant:
            continue
        scale = quant.get("scale")
        if scale is not None and scale < thresholds.min_scale:
            layer["flags"].append(_flag("scale_too_small", variant, scale, thresholds.min_scale))
        clip = quant.get("clip_frac")
        if clip is not None and clip > thresholds.clip_fraction:
            layer["flags"].append(_flag("heavy_clipping", variant, clip, thresholds.clip_fraction))
        observed = quant.get("observed_range")
        representable = quant.get("representable_range")
        if not observed or representable is None:
            continue
        span = observed["max"] - observed["min"]
        if span <= 0.0:
            continue
        ratio = representable / span
        if ratio < thresholds.scale_small_ratio:
            layer["flags"].append(_flag("scale_too_small", variant, ratio, thresholds.scale_small_ratio))
        elif ratio > thresholds.scale_large_ratio:
            layer["flags"].append(_flag("scale_too_large", variant, ratio, thresholds.scale_large_ratio))


def _sqnr_rules(key: str, layer: Dict[str, Any], layers: Dict[str, Dict[str, Any]],
                predecessors: Mapping[str, List[str]], thresholds: DebugThresholds,
                config_abits: Optional[int]) -> None:
    comparisons = layer.get("comparisons", {})
    for comparison, variant in SQNR_COMPARISONS.items():
        sqnr = (comparisons.get(comparison) or {}).get("sqnr_db")
        if sqnr is None:
            continue
        bits = (layer.get("quant", {}).get(variant) or {}).get("bits") or config_abits
        limit = thresholds.sqnr_threshold(bits)
        if sqnr < limit:
            layer["flags"].append(_flag("low_sqnr", variant, sqnr, limit))
        previous = [(layers[p].get("comparisons", {}).get(comparison) or {}).get("sqnr_db")
                    for p in predecessors.get(key, []) if p in layers]
        previous = [p for p in previous if p is not None]
        if previous and min(previous) - sqnr > thresholds.sqnr_drop_db:
            layer["flags"].append(_flag("sqnr_drop", variant, min(previous) - sqnr, thresholds.sqnr_drop_db))

    fidelity = (comparisons.get("qat_vs_fakequant") or {}).get("sqnr_db")
    if layer.get("quant", {}).get("qat", {}).get("clip_missing"):
        layer["flags"].append(_flag("export_mismatch", "qat", "missing 2-bit Clip", "2-bit Clip before Q"))
    elif (fidelity is not None and layer.get("quantized_output", {}).get("fakequant")
            and fidelity < thresholds.export_fidelity_sqnr_db):
        layer["flags"].append(_flag("export_mismatch", "qat", fidelity, thresholds.export_fidelity_sqnr_db))


def detect_outliers(layers: Dict[str, Dict[str, Any]], predecessors: Mapping[str, List[str]],
                    thresholds: DebugThresholds) -> None:
    """Append the flags of every rule to ``layers[key]["flags"]`` (in place)."""
    for layer in layers.values():
        layer.setdefault("flags", [])
    _range_outliers(layers, thresholds)
    for key, layer in layers.items():
        _scale_rules(layer, thresholds)
        abits = (layer.get("config") or {}).get("abits")
        _sqnr_rules(key, layer, layers, predecessors, thresholds, int(abits) if abits is not None else None)
