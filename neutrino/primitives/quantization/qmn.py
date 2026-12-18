###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
QMN (Qm.n fixed-point) quantization: scales restricted to powers of two.

A QMN tensor is stored as integers ``q`` with ``real = q * 2^-n`` (zero point 0), so every
rescaling on the target is a bit shift instead of a multiplication.

This module holds everything that works on PyTorch tensors and is shared with the ONNX export:
  * rounding a scale to a power of two (``round_scale_to_pow2``, ``pick_exponent``);
  * running squared-error totals over calibration data (``Pow2ErrorTotals``), used by ``mse``;
  * the PyTorch passes run after QAT: ``apply_qmn_to_model`` (weights) and
    ``apply_qmn_activations`` (activations).
"""

import math

import numpy as np
import torch

from neutrino.primitives.quantization.algorithms.qat.qat_base import (
    QATQuan_a_asym, QATQuan_a_sym, QATQuan_w, QuantizedModule,
)
from neutrino.utils import get_logger

logger = get_logger(__name__)

QMN_ROUNDING_MODES = ('mse', 'nearest', 'ceil', 'floor')
_TINY = float(np.finfo(np.float32).tiny)


def quant_range(bits, signed):
    """Integer range used by the QAT quantizers for ``bits`` (signed: two's complement)."""
    bits = int(bits)
    if signed:
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return 0, 2 ** bits - 1


def is_power_of_two(scale):
    """True when every element of ``scale`` is a positive, finite power of two."""
    s = np.asarray(scale.detach().cpu() if torch.is_tensor(scale) else scale, dtype=np.float64)
    if s.size == 0 or not np.all(np.isfinite(s)) or np.any(s <= 0):
        return False
    mantissa, _ = np.frexp(s)
    return bool(np.all(mantissa == 0.5))


def qmn_format(scale, bits, signed):
    """Fractional bits ``n = -log2(scale)`` and integer bits ``m`` (Qm.n) for power-of-two scales."""
    s = np.asarray(scale.detach().cpu() if torch.is_tensor(scale) else scale, dtype=np.float64).reshape(-1)
    frac_bits = [int(-np.log2(v)) for v in s]
    int_bits = [int(bits) - (1 if signed else 0) - n for n in frac_bits]
    return frac_bits, int_bits


def round_scale_to_pow2(scale, mode, x=None, bits=8, signed=True, axis=None):
    """
    Round a positive quantization scale to a power of two.

    Args:
        scale: scalar (per-tensor) or one value per channel of ``x`` along ``axis``.
        mode: ``nearest`` (in the log2 domain), ``ceil``, ``floor`` or ``mse``.
        x: tensor quantized with this scale; required for ``mse``.
        bits, signed: integer grid used for the ``mse`` search.
        axis: channel axis of ``x`` for per-channel scales, None for per-tensor.

    ``mse`` tries every exponent from ``floor(log2 s) - 1`` to ``ceil(log2 s) + 1`` and keeps the one
    with the smallest quantization error on ``x``; ties go to the larger scale (less clipping).

    Returns a tensor (or numpy array if ``scale`` is numpy) with the shape and dtype of ``scale``.
    """
    if mode not in QMN_ROUNDING_MODES:
        raise ValueError(f"Invalid qmn_rounding {mode!r}; expected one of {QMN_ROUNDING_MODES}")
    as_numpy = not torch.is_tensor(scale)
    s = torch.as_tensor(np.asarray(scale) if as_numpy else scale.detach())
    shape, dtype = s.shape, s.dtype if s.is_floating_point() else torch.float32
    flat = s.reshape(-1).to(torch.float64).abs().clamp_min(_TINY)
    exp = torch.log2(flat)
    lo, hi = torch.floor(exp), torch.ceil(exp)

    if mode == 'floor':
        best = lo
    elif mode == 'ceil':
        best = hi
    elif mode == 'nearest':
        best = torch.floor(exp + 0.5)
    else:
        if x is None:
            raise ValueError("qmn_rounding 'mse' needs the quantized tensor")
        best = _mse_exponent(flat, lo, hi, torch.as_tensor(x), bits, signed, axis)

    result = torch.pow(2.0, best).to(dtype).reshape(shape)
    if as_numpy:
        return result.numpy()
    return result.to(scale.device)


def _mse_exponent(flat, lo, hi, x, bits, signed, axis):
    device = flat.device
    flat, lo, hi = flat.cpu(), lo.cpu(), hi.cpu()
    x = x.detach().to(torch.float64).cpu()
    if axis is None:
        if flat.numel() != 1:
            raise ValueError(f"Per-tensor rounding got {flat.numel()} scales")
        rows = x.reshape(1, -1)
    else:
        rows = x.movedim(axis, 0).reshape(x.shape[axis], -1)
        if rows.shape[0] != flat.numel():
            raise ValueError(f"{flat.numel()} scales for {rows.shape[0]} channels along axis {axis}")
    qmin, qmax = quant_range(bits, signed)
    best = hi + 1
    best_err = torch.full_like(flat, float('inf'))
    # Largest candidate first, so ties keep the larger scale.
    for offset in range(2, -2, -1):
        k = lo + offset
        valid = k <= hi + 1
        step = torch.pow(2.0, k).unsqueeze(1)
        err = ((torch.clamp(torch.round(rows / step), qmin, qmax) * step - rows) ** 2).sum(dim=1)
        better = valid & (err < best_err)
        best = torch.where(better, k, best)
        best_err = torch.where(better, err, best_err)
    return best.to(device)


def resolve_quantization_type(global_type, layer_quant_config, name):
    """Layer ``quantization_type`` fields win; omitted fields (or unlisted layers) use the global ones."""
    entry = (layer_quant_config or {}).get(name) or {}
    return {**global_type, **(entry.get('quantization_type') or {})}


def any_qmn(global_type, layer_quant_config, kind='weights'):
    """True when ``kind`` (weights/activations) is qmn globally or for any layer."""
    if (global_type or {}).get(kind) == 'qmn':
        return True
    return any(((entry or {}).get('quantization_type') or {}).get(kind) == 'qmn'
               for entry in (layer_quant_config or {}).values())


# ---------------------------------------------------------------------------------------------
# Candidate exponents and running error totals (the 'mse' rounding mode)
# ---------------------------------------------------------------------------------------------
#
# A power-of-two scale is written as 2^k, so "choosing a scale" means choosing the integer k.
# For a trained (or calibrated) scale s, the candidates are the exponents around log2(s):
#
#       floor(log2 s) - 1,  floor(log2 s),  ceil(log2 s),  ceil(log2 s) + 1
#
# 'mse' quantizes the real data with every candidate and keeps the one with the smallest squared
# error. Activations are too large to keep in memory over a whole calibration set, so instead of
# storing the data we keep one running total of squared error per candidate and add each batch to
# it ("running error totals"). The result is exactly the error over all the data, with almost no
# memory: a handful of numbers per tensor.

def window_exponents(scale):
    """
    Candidate exponents for ``scale``: ``floor(log2 s) - 1`` .. ``ceil(log2 s) + 1``.

    If ``scale`` is already a power of two, floor == ceil, so the window is ``k-1, k, k+1``.
    A zero / non-finite scale (e.g. a tensor that is always 0) gets the window around 2^0.
    """
    s = float(abs(scale))
    if not math.isfinite(s) or s <= 0:
        s = 1.0
    e = math.log2(max(s, _TINY))
    return list(range(math.floor(e) - 1, math.ceil(e) + 2))


def pick_exponent(mode, scale, totals=None):
    """
    Exponent ``k`` (scale = 2^k) chosen for a per-tensor ``scale`` with rounding ``mode``.

    ``nearest`` rounds log2(s) to the nearest integer (in the log domain: the switch happens at
    sqrt(2) * 2^floor, not at 1.5 * 2^floor). ``mse`` needs ``totals`` (a ``Pow2ErrorTotals``
    whose candidates include this scale's window) and keeps the lowest-error candidate.
    """
    if mode not in QMN_ROUNDING_MODES:
        raise ValueError(f"Invalid qmn_rounding {mode!r}; expected one of {QMN_ROUNDING_MODES}")
    s = float(abs(scale))
    if not math.isfinite(s) or s <= 0:
        # Nothing sensible to round (all-zero tensor): any scale represents 0 exactly.
        return 0
    e = math.log2(max(s, _TINY))
    if mode == 'floor':
        return math.floor(e)
    if mode == 'ceil':
        return math.ceil(e)
    if mode == 'nearest':
        return math.floor(e + 0.5)
    if totals is None:
        raise ValueError("qmn_rounding 'mse' needs error totals over calibration data")
    return totals.best(window_exponents(s))


class Pow2ErrorTotals:
    """
    Running sum of squared quantization error for a fixed set of candidate exponents.

    Usage::

        totals = Pow2ErrorTotals([-7, -6, -5, -4], bits=8, signed=True)
        for batch in data:
            totals.update(batch)          # adds sum((Q(x; 2^k) - x)^2) for every k
        k = totals.best()                 # lowest total error, ties -> larger scale

    ``Q(x; 2^k)`` is the same fake quantization the QAT quantizers use: divide by the scale,
    round, clamp to the integer range of ``bits`` (signed or unsigned), multiply back.

    ``clamp`` optionally replaces the data before measuring (e.g. ``lambda x: x.clamp_min(0)`` for a
    tensor that only feeds a Relu: values the Relu removes anyway should not count as error).
    """

    def __init__(self, exponents, bits=8, signed=True, clamp=None):
        self.exponents = sorted({int(k) for k in exponents})
        self.bits, self.signed = int(bits), bool(signed)
        self.qmin, self.qmax = quant_range(self.bits, self.signed)
        self.clamp = clamp
        # One float64 accumulator per candidate exponent.
        self.errors = {k: 0.0 for k in self.exponents}
        self.count = 0  # number of values seen, only used for reporting

    def update(self, x):
        """Add the squared error of every candidate on one batch ``x`` (torch tensor or numpy array)."""
        x = torch.as_tensor(x).detach()
        if self.clamp is not None:
            x = self.clamp(x)
        x = x.to(torch.float32).reshape(-1)
        if x.numel() == 0:
            return
        for k in self.exponents:
            step = 2.0 ** k
            q = torch.clamp(torch.round(x / step), self.qmin, self.qmax) * step
            # Sum in float64: activations can have millions of values per batch.
            self.errors[k] += float(((q - x) ** 2).sum(dtype=torch.float64))
        self.count += x.numel()

    def best(self, candidates=None):
        """
        Lowest-error exponent among ``candidates`` (default: all tracked exponents).

        Ties go to the larger exponent, i.e. the larger scale: with equal error, fewer values are
        clipped. Candidates that were never measured are ignored.
        """
        pool = [int(k) for k in (candidates if candidates is not None else self.exponents)
                if int(k) in self.errors]
        if not pool:
            raise ValueError("No measured candidate exponent to choose from")
        # max() over (-error, k): smallest error first, then largest k on a tie.
        return max(pool, key=lambda k: (-self.errors[k], k))


def enable_pow2_training(model, quantization_type, layer_quant_config=None):
    """
    Make QAT train with power-of-two scales for every quantizer that ``apply_qmn`` will round.

    Quantizers of layers with ``weights: qmn`` (weight quantizers) or ``activations: qmn`` (symmetric
    activation quantizers) get ``pow2 = True``: their forward pass uses the learned scale rounded to
    a power of two (straight-through gradient), so the weights and the other scales adapt to the
    constraint. The learned ``s`` is unchanged, so checkpoints stay compatible. ``apply_qmn`` then
    uses ``nearest`` rounding for these quantizers, which gives exactly the scales trained with.

    Returns the number of quantizers switched.
    """
    count = 0
    for name, module in model.named_modules():
        if not isinstance(module, QuantizedModule):
            continue
        qtype = resolve_quantization_type(quantization_type, layer_quant_config, name)
        for _, quantizer in module.named_modules():
            if isinstance(quantizer, QATQuan_w):
                kind = 'weights'
            elif isinstance(quantizer, QATQuan_a_sym):
                kind = 'activations'
            else:
                continue
            if qtype.get(kind) == 'qmn' and not quantizer.pow2:
                quantizer.pow2 = True
                count += 1
    return count


def _capture_weight_inputs(model, quantizers, model_args):
    """Run one eval forward pass and record the tensor each weight quantizer receives."""
    captured, hooks = {}, []

    def make_hook(quantizer):
        def hook(module, args):
            captured.setdefault(quantizer, args[0].detach())
        return hook

    for quantizer in quantizers:
        hooks.append(quantizer.register_forward_pre_hook(make_hook(quantizer)))
    # Restore the exact per-module training flags; some QAT modules override train().
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            model(*model_args)
    finally:
        for h in hooks:
            h.remove()
        for module, training in modes.items():
            module.training = training
    return captured


def _rounding_mode(quantizer, qtype):
    """Rounding mode of a quantizer: ``nearest`` when it was trained with power-of-two scales."""
    if quantizer.pow2:
        return 'nearest'
    return qtype.get('qmn_rounding', 'mse')


def apply_qmn_to_model(model, quantization_type, layer_quant_config=None, model_args=None):
    """
    Round the weight scales of every QMN layer to powers of two, in place.

    For ``mse`` the error is measured on the tensor the quantizer actually receives (e.g. the
    BatchNorm-folded weight of fused Conv+BN layers), captured with one eval forward pass on
    ``model_args``. Rounded scales are frozen (``requires_grad=False``) and their quantizers marked
    initialized so a later forward pass cannot re-initialize them.

    Returns one record per weight quantizer of a QMN layer.
    """
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, QuantizedModule):
            continue
        qtype = resolve_quantization_type(quantization_type, layer_quant_config, name)
        if qtype.get('weights') != 'qmn':
            continue
        for qname, quantizer in module.named_modules():
            if isinstance(quantizer, QATQuan_w):
                targets.append((name, qname, quantizer, _rounding_mode(quantizer, qtype)))

    pending = [t for t in targets if t[2].init_state == 0 or not is_power_of_two(t[2].s)]
    captured = {}
    if any(t[2].init_state == 0 or t[3] == 'mse' for t in pending):
        if model_args is None:
            raise ValueError("apply_qmn needs model_args to run a forward pass")
        captured = _capture_weight_inputs(model, [t[2] for t in pending], model_args)

    records = []
    for name, qname, quantizer, mode in targets:
        old = quantizer.s.detach().abs().clone()
        signed = not quantizer.all_positive
        per_channel = bool(quantizer.per_channel) and old.numel() > 1
        if not is_power_of_two(old):
            x = captured.get(quantizer)
            if mode == 'mse' and x is None:
                raise RuntimeError(f"Weight quantizer '{name}.{qname}' did not run during the forward pass, "
                                   f"so its 'mse' QMN scale cannot be computed")
            new = round_scale_to_pow2(old, mode, x=x, bits=quantizer.bit, signed=signed,
                                      axis=0 if per_channel else None)
            with torch.no_grad():
                quantizer.s.data = new.reshape(quantizer.s.shape).to(quantizer.s.dtype)
        with torch.no_grad():
            quantizer.s.data = quantizer.s.data.abs()  # trained as |s| with pow2 training
        quantizer.s.requires_grad_(False)
        quantizer.init_state = 1
        quantizer.quantization_type = 'qmn'
        quantizer.qmn_rounding = mode
        frac_bits, int_bits = qmn_format(quantizer.s, quantizer.bit, signed)
        records.append({
            'kind': 'weight',
            'layer': name,
            'quantizer': qname,
            'bits': int(quantizer.bit),
            'signed': signed,
            'per_channel': per_channel,
            'rounding': mode,
            'old_scale': old.reshape(-1).tolist(),
            'new_scale': quantizer.s.detach().reshape(-1).tolist(),
            'frac_bits': frac_bits,
            'int_bits': int_bits,
        })
        logger.debug(f"QMN {name}.{qname}: {mode} -> frac_bits {frac_bits}")

    # Separate flags for weights and activations: a model rounded by an older (weights-only)
    # call must still get its activations rounded later. The adapter combines both flags.
    model._neutrino_qmn_weights_applied = True
    logger.info(f"QMN: rounded weight scales of {len({r['layer'] for r in records})} layer(s) to powers of two")
    return records


# ---------------------------------------------------------------------------------------------
# Activations (Phase 2)
# ---------------------------------------------------------------------------------------------
#
# Every quantized layer owns one or more activation quantizers (QATQuan_a_sym), each with one
# learned scale ``s`` (activations are always per-tensor):
#   * quan_a_fn        - input of Conv / Linear / RNN layers;
#   * quan_a_out_fn    - output of fused Conv+BN layers;
#   * quan_a_out_fns   - per-layer outputs of LSTM / GRU / RNN;
#   * quan_a_input / quan_a_attn / quan_a_out - MultiheadAttention.
# They are found by class, so all layer types are covered without listing attribute names.
#
# Rounding an activation scale needs real data for two reasons:
#   1. 'mse' compares the candidates on the values the quantizer actually sees;
#   2. a quantizer that never ran during training still holds its constructor value 1.0 (which is
#      already a power of two!) and must first initialize itself from real data.
# The data is the export calibration set (``calib_path``), preprocessed exactly like ONNX
# calibration. Everything is measured in ONE pass over the data ("one-shot"): every quantizer is
# measured while all the others still use their old (trained) scales.

def _run_in_eval_mode(model, batches):
    """Feed every batch through ``model`` in eval mode without gradients, then restore the modes."""
    # Remember each module's own flag: some QAT modules override train() (e.g. frozen BN), so a
    # plain model.train(previous) would not restore the exact state.
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                model(*batch) if isinstance(batch, (tuple, list)) else model(batch)
    finally:
        for module, training in modes.items():
            module.training = training


def apply_qmn_activations(model, quantization_type, layer_quant_config=None, batches=None):
    """
    Round the activation scales of every layer whose activations are QMN to powers of two, in place.

    Args:
        model: quantized model (after QAT).
        quantization_type: global ``quantization_type`` dict.
        layer_quant_config: per-layer config; a layer's ``quantization_type`` fields win.
        batches: calibration inputs (list of tensors on the model's device, or tuples of
            positional arguments). Required whenever at least one layer has QMN activations.

    Each quantizer gets the power of two picked by its layer's ``qmn_rounding``:
      * nearest / ceil / floor: from the trained scale alone;
      * mse: the candidate with the lowest squared error over all ``batches``.
    The rounded scale is frozen and the quantizer marked initialized, so later forward passes
    (validation, ONNX export) cannot change it.

    Returns one record per rounded activation quantizer (``kind='activation'``).
    """
    # 1. Collect the activation quantizers of every layer whose activations are QMN.
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, QuantizedModule):
            continue
        qtype = resolve_quantization_type(quantization_type, layer_quant_config, name)
        if qtype.get('activations') != 'qmn':
            continue
        for qname, quantizer in module.named_modules():
            if isinstance(quantizer, QATQuan_a_asym):
                # Config validation already rejects this; kept as a safety net because an
                # asymmetric quantizer has a learned zero point, which QMN cannot represent.
                raise ValueError(f"Layer '{name}' has QMN activations but an asymmetric quantizer "
                                 f"'{qname}'; set act_symmetric: true")
            if isinstance(quantizer, QATQuan_a_sym):
                targets.append((name, qname, quantizer, _rounding_mode(quantizer, qtype)))

    model._neutrino_qmn_activations_applied = True
    if not targets:
        return []
    if not batches:
        raise ValueError("QMN activations need calibration data (calib_path) to round their scales")

    # 2. One pass over the calibration data. A forward *post*-hook is used on purpose: a quantizer
    #    that was never initialized sets its scale from the first batch inside its own forward,
    #    so the scale (and therefore the candidate window) is only known after the forward ran.
    state = {quantizer: {'totals': None, 'seen': False} for _, _, quantizer, _ in targets}
    modes = {quantizer: mode for _, _, quantizer, mode in targets}

    def make_hook(quantizer):
        def hook(module, args, output):
            entry = state[quantizer]
            entry['seen'] = True
            if modes[quantizer] != 'mse':
                return  # nearest / ceil / floor only need the (initialized) scale, not the data
            if entry['totals'] is None:
                scale = float(module.s.detach().abs().reshape(-1)[0])
                entry['totals'] = Pow2ErrorTotals(window_exponents(scale), bits=module.bit,
                                                  signed=not module.all_positive)
            entry['totals'].update(args[0])
        return hook

    # A quantizer shared by several layers (share_activation_scales) is hooked once.
    hooks = [quantizer.register_forward_hook(make_hook(quantizer)) for quantizer in state]
    try:
        _run_in_eval_mode(model, batches)
    finally:
        for h in hooks:
            h.remove()

    # 3. Decide and write the new scales.
    records = []
    learned = {}  # scale before rounding, so every layer sharing a quantizer reports the same old value
    for name, qname, quantizer, mode in targets:
        entry = state[quantizer]
        old = learned.setdefault(quantizer, quantizer.s.detach().abs().clone())
        signed = not quantizer.all_positive
        if not entry['seen']:
            # The calibration data never reaches this quantizer (e.g. a branch unused in eval mode).
            if mode == 'mse':
                raise RuntimeError(f"Activation quantizer '{name}.{qname}' did not run on the calibration "
                                   f"data, so its 'mse' QMN scale cannot be computed")
            if quantizer.init_state == 0:
                logger.warning(f"QMN: activation quantizer '{name}.{qname}' never ran (not in training nor "
                               f"on the calibration data); its scale is left unchanged")
                continue
        if not is_power_of_two(old):
            k = pick_exponent(mode, float(old.reshape(-1)[0]), entry['totals'])
            with torch.no_grad():
                quantizer.s.data = torch.full_like(quantizer.s.data, 2.0 ** k)
        with torch.no_grad():
            quantizer.s.data = quantizer.s.data.abs()  # trained as |s| with pow2 training
        # Freeze and protect the (now power-of-two) scale.
        quantizer.s.requires_grad_(False)
        quantizer.init_state = 1
        quantizer.quantization_type = 'qmn'
        quantizer.qmn_rounding = mode
        frac_bits, int_bits = qmn_format(quantizer.s, quantizer.bit, signed)
        records.append({
            'kind': 'activation',
            'layer': name,
            'quantizer': qname,
            'bits': int(quantizer.bit),
            'signed': signed,
            'per_channel': False,
            'rounding': mode,
            'old_scale': old.reshape(-1).tolist(),
            'new_scale': quantizer.s.detach().reshape(-1).tolist(),
            'frac_bits': frac_bits,
            'int_bits': int_bits,
        })
        logger.debug(f"QMN activation {name}.{qname}: {mode} -> frac_bits {frac_bits}")

    logger.info(f"QMN: rounded {len(records)} activation scale(s) of "
                f"{len({r['layer'] for r in records})} layer(s) to powers of two")
    return records
