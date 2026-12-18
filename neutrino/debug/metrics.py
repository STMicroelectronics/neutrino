###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Streaming error metrics used by the per-layer analysis.

Accumulators keep running sums, so a layer's activations are never stored for more than one
sample at a time. All sums use float64.
"""

import math
from typing import Dict, Optional

import numpy as np

SQNR_CAP_DB = 100.0


def sqnr_db(signal_energy: float, noise_energy: float) -> Optional[float]:
    """
    Signal-to-quantization-noise ratio in dB: ``10 * log10(signal / noise)``.

    Returns ``SQNR_CAP_DB`` when there is no noise, and ``None`` when there is no signal.
    The result is capped at ``SQNR_CAP_DB``.
    """
    if signal_energy <= 0.0:
        return None
    if noise_energy <= 0.0:
        return SQNR_CAP_DB
    return min(10.0 * math.log10(signal_energy / noise_energy), SQNR_CAP_DB)


def _per_sample(x: np.ndarray) -> np.ndarray:
    """View ``x`` as (batch, features), using axis 0 as the batch axis."""
    if x.ndim == 0:
        return x.reshape(1, 1)
    return x.reshape(x.shape[0], -1)


def _cosine_per_sample(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    a, b = _per_sample(ref), _per_sample(test)
    dot = np.einsum("ij,ij->i", a, b, dtype=np.float64)
    norm_a = np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64))
    norm_b = np.sqrt(np.einsum("ij,ij->i", b, b, dtype=np.float64))
    denom = norm_a * norm_b
    cos = np.where(denom > 0.0, dot / np.where(denom > 0.0, denom, 1.0), 0.0)
    # Two all-zero tensors are identical.
    both_zero = (norm_a == 0.0) & (norm_b == 0.0)
    return np.where(both_zero, 1.0, cos)


class ErrorAccumulator:
    """SQNR, MSE, max absolute error and mean per-sample cosine similarity of ``test`` vs ``ref``."""

    def __init__(self):
        self.count = 0
        self.ref_energy = 0.0
        self.err_energy = 0.0
        self.max_err = 0.0
        self.cos_sum = 0.0
        self.cos_count = 0

    def update(self, ref: np.ndarray, test: np.ndarray) -> None:
        ref = np.asarray(ref, dtype=np.float32)
        test = np.asarray(test, dtype=np.float32)
        err = test - ref
        self.count += ref.size
        self.ref_energy += float(np.sum(np.square(ref), dtype=np.float64))
        self.err_energy += float(np.sum(np.square(err), dtype=np.float64))
        if err.size:
            self.max_err = max(self.max_err, float(np.max(np.abs(err))))
        cos = _cosine_per_sample(ref, test)
        self.cos_sum += float(np.sum(cos))
        self.cos_count += cos.size

    def result(self) -> Optional[Dict[str, Optional[float]]]:
        if self.count == 0:
            return None
        return {
            "sqnr_db": sqnr_db(self.ref_energy, self.err_energy),
            "mse": self.err_energy / self.count,
            "max_err": self.max_err,
            "cos": self.cos_sum / self.cos_count if self.cos_count else None,
        }


class RangeAccumulator:
    """Running minimum and maximum."""

    def __init__(self):
        self.min = math.inf
        self.max = -math.inf

    def update(self, x: np.ndarray) -> None:
        if x.size:
            self.min = min(self.min, float(np.min(x)))
            self.max = max(self.max, float(np.max(x)))

    def result(self) -> Optional[Dict[str, float]]:
        if self.min > self.max:
            return None
        return {"min": self.min, "max": self.max}


class ClipAccumulator:
    """Fraction of values that fall outside the integer range of a quantizer."""

    def __init__(self, scale: float, zero_point: float, qmin: int, qmax: int):
        self.scale = float(scale)
        self.zero_point = float(zero_point)
        self.qmin = qmin
        self.qmax = qmax
        self.clipped = 0
        self.total = 0

    def update(self, x: np.ndarray) -> None:
        if self.scale <= 0.0:
            return
        q = np.round(np.asarray(x, dtype=np.float32) / np.float32(self.scale)) + np.float32(self.zero_point)
        self.clipped += int(np.count_nonzero((q < self.qmin) | (q > self.qmax)))
        self.total += q.size

    def result(self) -> Optional[float]:
        return self.clipped / self.total if self.total else None


def dequantize(values: np.ndarray, scale: np.ndarray, zero_point: np.ndarray,
               axis: int = 1) -> np.ndarray:
    """ONNX ``DequantizeLinear``: ``(values - zero_point) * scale``, per tensor or along ``axis``."""
    values = np.asarray(values).astype(np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    zero_point = np.asarray(zero_point).astype(np.float32)
    if scale.ndim == 1 and scale.size > 1 and values.ndim > 0:
        shape = [1] * values.ndim
        shape[axis % values.ndim] = -1
        scale = scale.reshape(shape)
        zero_point = zero_point.reshape(shape) if zero_point.size > 1 else zero_point
    return (values - zero_point) * scale


def weight_sqnr(weight: np.ndarray, dequantized: np.ndarray,
                axis: Optional[int] = None) -> Dict[str, Optional[float]]:
    """
    SQNR of a dequantized weight against its float weight.

    ``axis`` is the per-channel axis (``None`` for per-tensor). With per-channel weights the result
    also holds the SQNR of the worst channel.
    """
    weight = np.asarray(weight, dtype=np.float32)
    dequantized = np.asarray(dequantized, dtype=np.float32)
    err = dequantized - weight
    result = {
        "sqnr_db": sqnr_db(float(np.sum(weight.astype(np.float64) ** 2)),
                           float(np.sum(err.astype(np.float64) ** 2))),
        "worst_channel_sqnr_db": None,
    }
    if axis is not None and weight.ndim > 0:
        axis = axis % weight.ndim
        w = np.moveaxis(weight, axis, 0).reshape(weight.shape[axis], -1)
        e = np.moveaxis(err, axis, 0).reshape(w.shape[0], -1)
        channel = [sqnr_db(float(np.sum(w[i].astype(np.float64) ** 2)),
                           float(np.sum(e[i].astype(np.float64) ** 2))) for i in range(w.shape[0])]
        channel = [c for c in channel if c is not None]
        if channel:
            result["worst_channel_sqnr_db"] = min(channel)
    return result
