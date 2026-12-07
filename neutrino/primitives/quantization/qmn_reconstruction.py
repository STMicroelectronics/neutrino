###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Layer-wise reconstruction after QMN rounding: AdaRound and AdaQuant.

``apply_qmn`` rounds every learned scale to a power of two without letting the weights adapt, which
costs accuracy. This pass recovers part of it on a small calibration set, layer by layer:

  * the *teacher* is the QAT model with its free (learned) scales, i.e. the accuracy to recover;
  * the *student* is the same model after ``apply_qmn`` (power-of-two scales, frozen);
  * for each layer in execution order, the student layer is optimized so that, fed with the
    student's own input, it reproduces the output the teacher layer gives on the teacher input
    (sequential reconstruction: later layers see and correct the error of earlier ones).

Two methods, both working on the weight the quantizer sees (the BatchNorm-folded weight for fused
Conv+BN layers) and keeping every power-of-two scale fixed:

  * ``adaround`` (Nagel et al., 2020): learns, per weight, whether to round up or down on the fixed
    grid, with a rectified sigmoid and an annealed regularizer that drives it to 0/1.
  * ``adaquant`` (Hubara et al., 2021): learns a continuous correction of the weights and of the
    bias through the straight-through quantizer. ``search_scales`` additionally lets every QMN
    scale move by one power of two when that lowers the layer error.

The result is written back into the layer parameters (for fused Conv+BN layers the raw conv
weight is divided by the BatchNorm factor), so the normal forward pass, the ONNX export and the
export checks need no change. A layer whose error did not improve is restored.
"""

import math
import re

import torch
from torch import nn

from neutrino.primitives.quantization.algorithms.qat import (
    QATConv1D, QATConv1DBN, QATConv2D, QATConv2DBN, QATLinear,
)
from neutrino.primitives.quantization.algorithms.qat.qat_base import QATQuan_a_sym, QATQuan_w
from neutrino.primitives.quantization.qmn import qmn_format
from neutrino.utils import get_logger

logger = get_logger(__name__)

RECONSTRUCTION_METHODS = ('adaround', 'adaquant')
INPUT_SOURCES = ('student', 'teacher')

_DEFAULTS = {
    'method': 'adaround',
    'iters': 2000,            # optimization steps per layer
    'batch_size': 32,         # samples per step
    'lr': 1e-2,               # adaround: lr of the rounding variables; adaquant: lr in quantization steps
    'reg_weight': 1e-2,       # adaround: weight of the 0/1 regularizer
    'beta_range': (20.0, 2.0),  # adaround: regularizer sharpness, annealed from first to second
    'warmup': 0.2,            # adaround: fraction of steps without the regularizer
    'search_scales': None,    # try +-1 power of two per QMN scale; default: on for adaquant only
    'input_source': 'student',
    'skip_layers': (),        # layer-name regexes left untouched
    'device': 'auto',         # 'auto' = cuda when available, else the model's device
    'cache_on_cpu': False,    # keep the captured layer inputs/outputs on the CPU (less GPU memory)
    'revert_if_worse': True,  # restore a layer whose error did not decrease
    'seed': 0,
}

_ZETA, _GAMMA = 1.1, -0.1  # rectified sigmoid stretch of AdaRound
_CONV_TYPES = (QATConv2D, QATConv2DBN, QATConv1D, QATConv1DBN)
_LAYER_TYPES = _CONV_TYPES + (QATLinear,)


def validate_reconstruction_config(config):
    """Return ``config`` completed with the defaults; raise ``ValueError`` on unknown or invalid fields."""
    if not isinstance(config, dict):
        raise TypeError(f"qmn_reconstruction must be a dictionary, got {type(config).__name__}")
    unknown = set(config) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown qmn_reconstruction field(s) {sorted(unknown)}; expected {sorted(_DEFAULTS)}")
    cfg = {**_DEFAULTS, **config}
    if cfg['method'] not in RECONSTRUCTION_METHODS:
        raise ValueError(f"Invalid qmn_reconstruction.method {cfg['method']!r}; expected {RECONSTRUCTION_METHODS}")
    if cfg['input_source'] not in INPUT_SOURCES:
        raise ValueError(f"Invalid qmn_reconstruction.input_source {cfg['input_source']!r}; "
                         f"expected {INPUT_SOURCES}")
    for key in ('iters', 'batch_size'):
        if int(cfg[key]) < 1:
            raise ValueError(f"qmn_reconstruction.{key} must be >= 1")
        cfg[key] = int(cfg[key])
    if float(cfg['lr']) <= 0:
        raise ValueError("qmn_reconstruction.lr must be > 0")
    if not 0.0 <= float(cfg['warmup']) < 1.0:
        raise ValueError("qmn_reconstruction.warmup must be in [0, 1)")
    beta = tuple(float(b) for b in cfg['beta_range'])
    if len(beta) != 2 or min(beta) <= 0:
        raise ValueError("qmn_reconstruction.beta_range must be two positive numbers (start, end)")
    cfg['beta_range'] = beta
    skip = cfg['skip_layers'] or ()
    cfg['skip_layers'] = tuple([skip] if isinstance(skip, str) else skip)
    for pattern in cfg['skip_layers']:
        try:
            re.compile(pattern)
        except re.error as e:
            raise ValueError(f"Invalid qmn_reconstruction.skip_layers pattern {pattern!r}: {e}") from e
    if cfg['search_scales'] is None:
        cfg['search_scales'] = cfg['method'] == 'adaquant'
    return cfg


# ---------------------------------------------------------------------------------------------
# Weight quantizer proxies
# ---------------------------------------------------------------------------------------------
#
# A proxy replaces ``layer.quan_w_fn`` while a layer is optimized. It receives the same tensor as
# the quantizer (the BatchNorm-folded weight for fused layers), captures it on the first call and
# from then on ignores the incoming value, so the layer code does not need to know about it.

class _AdaRoundProxy(nn.Module):
    """Learned rounding ``w = s * clamp(floor(w0 / s) + h(alpha))`` on the fixed grid of ``quantizer``."""

    def __init__(self, quantizer):
        super().__init__()
        self.quantizer = quantizer
        self.alpha = None
        self.floor = None
        self.base = None
        self.soft = True

    def _step(self):
        s = self.quantizer.s.detach()
        return s.clamp_min(1e-8) if self.quantizer.per_channel else s

    def _init(self, x):
        self.base = x.detach()
        scaled = self.base / self._step()
        self.floor = torch.floor(scaled)
        rest = (scaled - self.floor).clamp(0.0, 1.0 - 1e-6)
        # Start at the soft value equal to the fractional part, so the initial output is the plain float weight.
        self.alpha = nn.Parameter(-torch.log((_ZETA - _GAMMA) / (rest - _GAMMA) - 1.0))

    def rounding(self):
        if self.soft:
            return torch.clamp(torch.sigmoid(self.alpha) * (_ZETA - _GAMMA) + _GAMMA, 0.0, 1.0)
        return (self.alpha >= 0).to(self.alpha.dtype)

    def regularizer(self, beta):
        return (1.0 - (2.0 * self.rounding() - 1.0).abs().pow(beta)).sum()

    def forward(self, x):
        if self.alpha is None:
            self._init(x)
        q = self.quantizer
        return torch.clamp(self.floor + self.rounding(), q.thd_neg, q.thd_pos) * self._step()

    def parameters_to_train(self):
        return [self.alpha]

    def hard_weight(self):
        self.soft = False
        with torch.no_grad():
            return self.forward(None)


class _AdaQuantProxy(nn.Module):
    """Continuous weight correction ``w = Q(w0 + u * s)`` through the straight-through quantizer."""

    def __init__(self, quantizer):
        super().__init__()
        self.quantizer = quantizer
        self.base = None
        self.u = None

    def _step(self):
        s = self.quantizer.s.detach()
        return s.clamp_min(1e-8) if self.quantizer.per_channel else s

    def forward(self, x):
        if self.u is None:
            self.base = x.detach()
            self.u = nn.Parameter(torch.zeros_like(self.base))
        return self.quantizer(self.base + self.u * self._step())

    def parameters_to_train(self):
        return [self.u]

    def hard_weight(self):
        with torch.no_grad():
            return self.base + self.u * self._step()


# ---------------------------------------------------------------------------------------------
# Layer helpers
# ---------------------------------------------------------------------------------------------

class _Stop(Exception):
    """Raised by a capture hook to skip the rest of the forward pass."""


def _qmn_quantizers(module):
    """Name -> quantizer of the module's quantizers rounded by ``apply_qmn``, in input/weight/output order."""
    found = {name: q for name, q in module.named_modules()
             if isinstance(q, (QATQuan_w, QATQuan_a_sym)) and getattr(q, 'quantization_type', None) == 'qmn'}
    order = ['quan_a_fn', 'quan_w_fn', 'quan_a_out_fn']
    return {n: found[n] for n in order if n in found} | {n: q for n, q in found.items() if n not in order}


def _fold_factor(module):
    """Per-output-channel factor of the BatchNorm fold (None without BatchNorm), shaped like the weight."""
    bn = getattr(module, 'bn', None)
    if bn is None:
        return None
    shape = [1] * module.weight.ndim
    shape[0] = -1
    run_std = (bn.running_var + bn.eps).sqrt()
    return (bn.weight / run_std).detach().reshape(shape)


def _write_weight(module, folded):
    """Set the layer weight so that the folded weight the quantizer sees equals ``folded``."""
    factor = _fold_factor(module)
    with torch.no_grad():
        if factor is None:
            module.weight.copy_(folded)
        else:
            usable = factor.abs() > 1e-12
            module.weight.copy_(torch.where(usable, folded / torch.where(usable, factor, torch.ones_like(factor)),
                                            module.weight))


def _bias_parameter(module):
    """The additive bias to tune: the BatchNorm shift of fused layers, else the layer bias (may be None)."""
    bn = getattr(module, 'bn', None)
    return bn.bias if bn is not None else getattr(module, 'bias', None)


def _channel_dim(module):
    return 1 if isinstance(module, _CONV_TYPES) else -1


def _reconstruction_loss(pred, target, channel_dim):
    """Squared error summed over channels, averaged over the rest (AdaRound's output loss)."""
    d = (pred - target).pow(2)
    return d.sum(channel_dim).mean()


def _per_channel_error(pred, target, channel_dim):
    d = (pred - target).pow(2).movedim(channel_dim, 0)
    return d.reshape(d.shape[0], -1).mean(dim=1)


class _Modes:
    """Put a model in eval mode and restore the exact per-module training flags on exit."""

    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.saved = [{m: m.training for m in model.modules()} for model in self.models]
        for model in self.models:
            model.eval()

    def __exit__(self, *exc):
        for flags in self.saved:
            for module, training in flags.items():
                module.training = training


@torch.no_grad()
def _capture(model, module, data, chunk, store_device, want_output):
    """Inputs (and outputs) of ``module`` over ``data``; the forward pass stops right after the module."""
    inputs, outputs = [], []

    def hook(_, args, output):
        inputs.append(args[0].detach().to(store_device))
        if want_output:
            outputs.append(output.detach().to(store_device))
        raise _Stop

    handle = module.register_forward_hook(hook)
    try:
        for i in range(0, len(data), chunk):
            try:
                model(data[i:i + chunk])
            except _Stop:
                pass
    finally:
        handle.remove()
    return torch.cat(inputs), (torch.cat(outputs) if want_output else None)


@torch.no_grad()
def _layer_errors(module, x, y, chunk, channel_dim, per_channel=False):
    """Mean reconstruction loss of ``module`` on (x, y), or the per-output-channel error."""
    total, count = 0.0, 0
    per = None
    device = next(module.parameters()).device
    for i in range(0, len(x), chunk):
        xb, yb = x[i:i + chunk].to(device), y[i:i + chunk].to(device)
        out = module(xb)
        if per_channel:
            e = _per_channel_error(out, yb, channel_dim) * len(xb)
            per = e if per is None else per + e
        else:
            total += float(_reconstruction_loss(out, yb, channel_dim)) * len(xb)
        count += len(xb)
    return per / count if per_channel else total / count


def _execution_order(model, layers, sample):
    order = []
    handles = [m.register_forward_pre_hook(lambda mod, args, n=n: order.append(n) if n not in order else None)
               for n, m in layers.items()]
    try:
        with torch.no_grad():
            model(sample)
    finally:
        for h in handles:
            h.remove()
    return order


def _search_scales(module, x, y, chunk, channel_dim, n_eval):
    """
    Move each QMN scale of the layer by -1/0/+1 power of two when that lowers the layer error.

    Weight scales are decided per output channel (each channel's error is independent); activation
    scales are per tensor. Quantizers are visited input, weight, output and each is decided with the
    others at their current scale. Returns ``{quantizer name: (old, new)}`` for the changed ones.
    """
    x, y = x[:n_eval], y[:n_eval]
    changes = {}
    for name, q in _qmn_quantizers(module).items():
        if getattr(q, 'shared_by', None):
            continue  # one scale for several layers: no single layer error decides it
        old = q.s.detach().clone()
        exps = torch.log2(old.double())
        per_channel = isinstance(q, QATQuan_w) and q.per_channel and old.numel() > 1
        errors = []
        for shift in (-1, 0, 1):
            with torch.no_grad():
                q.s.data = torch.pow(2.0, exps + shift).to(old.dtype)
            errors.append(_layer_errors(module, x, y, chunk, channel_dim, per_channel))
        # A move must beat the current scale by a margin; ties keep the trained choice.
        err = torch.stack([torch.as_tensor(e, dtype=torch.float64).reshape(-1) for e in errors])
        best = err[1] * (1.0 - 1e-3)
        pick = torch.zeros_like(best, dtype=torch.long) + 1
        for idx in (0, 2):
            better = err[idx] < best
            pick = torch.where(better, torch.full_like(pick, idx), pick)
            best = torch.where(better, err[idx], best)
        new_exps = exps + (pick.to(exps.device).reshape(exps.shape) - 1)
        with torch.no_grad():
            q.s.data = torch.pow(2.0, new_exps).to(old.dtype)
        if not torch.equal(q.s.detach(), old):
            changes[name] = (old.reshape(-1).tolist(), q.s.detach().reshape(-1).tolist())
    return changes


def _snapshot(module):
    quantizers = _qmn_quantizers(module)
    bias = _bias_parameter(module)
    return {
        'weight': module.weight.detach().clone(),
        'bias': None if bias is None else bias.detach().clone(),
        'scales': {n: q.s.detach().clone() for n, q in quantizers.items()},
    }


def _restore(module, snap):
    with torch.no_grad():
        module.weight.copy_(snap['weight'])
        bias = _bias_parameter(module)
        if bias is not None and snap['bias'] is not None:
            bias.copy_(snap['bias'])
        for n, q in _qmn_quantizers(module).items():
            q.s.data = snap['scales'][n].clone()


def _optimize_layer(module, x, y, cfg, generator):
    """
    Run AdaRound / AdaQuant on one layer and write the result into its parameters.

    Returns the share of weights whose grid point differs from plain rounding of the original weight.
    """
    quantizer = module.quan_w_fn
    method = cfg['method']
    proxy = (_AdaRoundProxy if method == 'adaround' else _AdaQuantProxy)(quantizer)
    channel_dim = _channel_dim(module)
    device = next(module.parameters()).device
    proxy.to(device)

    # Only the proxy variables (and the bias for AdaQuant) are trained; restore the flags afterwards.
    flags = {p: p.requires_grad for p in module.parameters()}
    for p in flags:
        p.requires_grad_(False)
    bias = _bias_parameter(module) if method == 'adaquant' else None
    module.quan_w_fn = proxy
    try:
        with torch.no_grad():
            module(x[:1].to(device))  # lets the proxy capture the weight the quantizer sees

        groups = [{'params': proxy.parameters_to_train(), 'lr': cfg['lr']}]
        if bias is not None:
            out_q = getattr(module, 'quan_a_out_fn', None)
            # The bias moves in units of the output quantization step.
            step = float(out_q.s.detach().abs().mean()) if out_q is not None else float(y[:cfg['batch_size']].std()) / 128
            bias.requires_grad_(True)
            groups.append({'params': [bias], 'lr': cfg['lr'] * step})
        optimizer = torch.optim.Adam(groups)

        warmup = int(cfg['warmup'] * cfg['iters'])
        beta_start, beta_end = cfg['beta_range']
        for it in range(cfg['iters']):
            idx = torch.randint(0, len(x), (min(cfg['batch_size'], len(x)),), generator=generator)
            xb, yb = x[idx.to(x.device)].to(device), y[idx.to(y.device)].to(device)
            loss = _reconstruction_loss(module(xb), yb, channel_dim)
            if method == 'adaround' and it >= warmup:
                progress = (it - warmup) / max(1, cfg['iters'] - warmup)
                beta = beta_end + (beta_start - beta_end) * 0.5 * (1.0 + math.cos(math.pi * progress))
                loss = loss + cfg['reg_weight'] * proxy.regularizer(beta)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        folded = proxy.hard_weight()
    finally:
        module.quan_w_fn = quantizer
        for p, flag in flags.items():
            p.requires_grad_(flag)

    with torch.no_grad():
        step = proxy._step()
        grid = torch.clamp(torch.round(folded / step), quantizer.thd_neg, quantizer.thd_pos)
        plain = torch.clamp(torch.round(proxy.base / step), quantizer.thd_neg, quantizer.thd_pos)
        flipped = float((grid != plain).float().mean())
    _write_weight(module, folded)
    return flipped


def reconstruct_qmn(student, teacher, batches, config=None, records=None):
    """
    Reconstruct the QMN layers of ``student`` against ``teacher``, in place.

    Args:
        student: quantized model after ``apply_qmn`` (power-of-two scales, frozen).
        teacher: copy of the same model taken *before* ``apply_qmn`` (free scales).
        batches: calibration inputs, a list of tensors with a leading batch dimension.
        config: ``qmn_reconstruction`` dictionary (see ``validate_reconstruction_config``).
        records: records returned by ``apply_qmn``; the scales changed by ``search_scales`` are
            updated in them.

    Layers are processed in execution order. A layer is restored when its output error against the
    teacher did not decrease (``revert_if_worse``). Returns one report dictionary per layer.
    """
    cfg = validate_reconstruction_config(config or {})
    if not batches:
        raise ValueError("QMN reconstruction needs calibration data (calib_path)")
    skip = [re.compile(p) for p in cfg['skip_layers']]
    layers = {name: m for name, m in student.named_modules()
              if isinstance(m, _LAYER_TYPES) and _qmn_quantizers(m) and not any(p.search(name) for p in skip)}
    if not layers:
        logger.warning("QMN reconstruction: no QMN layer to reconstruct")
        return []
    teacher_layers = dict(teacher.named_modules())
    missing = [n for n in layers if n not in teacher_layers]
    if missing:
        raise ValueError(f"The teacher has no layer {missing[:3]}; it must be a copy of the student")

    original_device = next(student.parameters()).device
    device = original_device
    if cfg['device'] == 'auto':
        device = torch.device('cuda') if torch.cuda.is_available() else original_device
    elif cfg['device']:
        device = torch.device(cfg['device'])
    store = torch.device('cpu') if cfg['cache_on_cpu'] else device
    data = torch.cat([b if b.dim() > 3 else b.unsqueeze(0) for b in batches]).to(device)
    chunk = cfg['batch_size']
    generator = torch.Generator().manual_seed(cfg['seed'])
    by_key = {(r['layer'], r['quantizer'], r['kind']): r for r in (records or [])}

    logger.info(f"QMN reconstruction ({cfg['method']}): {len(layers)} layer(s), {len(data)} sample(s), "
                f"{cfg['iters']} iteration(s) per layer on {device}")
    report = []
    student.to(device)
    teacher.to(device)
    try:
        with _Modes(student, teacher), torch.enable_grad():
            for name in _execution_order(student, layers, data[:1]):
                module, teacher_module = layers[name], teacher_layers[name]
                x_student, _ = _capture(student, module, data, chunk, store, want_output=False)
                x_teacher, target = _capture(teacher, teacher_module, data, chunk, store, want_output=True)
                x = x_student if cfg['input_source'] == 'student' else x_teacher
                del x_student, x_teacher
                channel_dim = _channel_dim(module)

                snapshot = _snapshot(module)
                before = _layer_errors(module, x, target, chunk, channel_dim)
                changes = {}
                if cfg['search_scales']:
                    changes = _search_scales(module, x, target, chunk, channel_dim, n_eval=min(len(x), 64))
                flipped = _optimize_layer(module, x, target, cfg, generator)
                after = _layer_errors(module, x, target, chunk, channel_dim)

                reverted = bool(cfg['revert_if_worse'] and after >= before)
                if reverted:
                    _restore(module, snapshot)
                    changes, flipped, after = {}, 0.0, before
                for qname, (_, new) in changes.items():
                    q = _qmn_quantizers(module)[qname]
                    record = by_key.get((name, qname, 'weight' if isinstance(q, QATQuan_w) else 'activation'))
                    if record is not None:
                        frac, ints = qmn_format(q.s, q.bit, not q.all_positive)
                        record.update(new_scale=new, frac_bits=frac, int_bits=ints, reconstructed=True)
                report.append({'layer': name, 'method': cfg['method'], 'error_before': before,
                               'error_after': after, 'reverted': reverted, 'rounding_changed': flipped,
                               'scales_changed': sorted(changes)})
                logger.info(f"QMN reconstruction {name}: error {before:.4g} -> {after:.4g}"
                            f"{' (reverted)' if reverted else ''}, weights re-rounded {flipped:.1%}, "
                            f"scales changed {sorted(changes)}")
                del x, target
    finally:
        student.to(original_device)
        teacher.to(original_device)
    return report
