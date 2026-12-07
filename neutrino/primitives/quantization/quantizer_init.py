###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Initialize the quantizers of layers that do not run in training mode.

Quantizers initialize their scale lazily from the first tensor they see. A layer that only runs in
eval mode (for example the DFL convolution of a YOLO head, which the detection head bypasses while
training) is therefore never initialized in the training model, and keeps the constructor value 1.0.
Validation initializes the EMA copy correctly, but every EMA update then averages that scale toward
the training model's 1.0, so validation accuracy degrades while the training loss looks fine.

``init_eval_only_quantizers`` initializes those quantizers once, at ``quantize()``, so the training
model, its EMA copy and the checkpoint agree.
"""

import copy

import torch

from neutrino.primitives.quantization.algorithms.qat.qat_base import (
    QATQuan_a_asym, QATQuan_a_sym, QATQuan_w,
)
from neutrino.utils import get_logger

logger = get_logger(__name__)

_QUANTIZERS = (QATQuan_w, QATQuan_a_sym, QATQuan_a_asym)


def _quantizers_run(model, model_args, training):
    """Names of the quantizers that run in one no-grad forward pass in the given mode."""
    ran, handles = set(), []
    for name, module in model.named_modules():
        if isinstance(module, _QUANTIZERS):
            handles.append(module.register_forward_pre_hook(lambda *_, n=name: ran.add(n)))
    try:
        model.train(training)
        with torch.no_grad():
            model(*model_args)
    finally:
        for h in handles:
            h.remove()
    return ran


def init_eval_only_quantizers(model, model_args):
    """
    Initialize, in place, the not yet initialized quantizers that run in eval mode but not in
    training mode. Returns their names.

    The quantizers that do run in training mode are passed through unchanged during the probe, so the
    eval-only ones see float activations; nothing else (scales, BatchNorm statistics, flags) changes.
    """
    pending = {n: m for n, m in model.named_modules() if isinstance(m, _QUANTIZERS) and m.init_state == 0}
    if not pending:
        return []
    modes = {m: m.training for m in model.modules()}
    try:
        # BatchNorm statistics change in a training pass, so probe a copy.
        trained = _quantizers_run(copy.deepcopy(model), model_args, training=True)
        eval_only = [n for n in _quantizers_run(copy.deepcopy(model), model_args, training=False)
                     if n in pending and n not in trained]
        if not eval_only:
            return []
        handles, held = [], {}
        for name, module in pending.items():
            if name in eval_only:
                continue
            held[name] = module.init_state
            module.init_state = 1  # keep the quantizers that train unchanged ...
            handles.append(module.register_forward_hook(lambda _, args, out: args[0]))  # ... and see-through
        try:
            model.eval()
            with torch.no_grad():
                model(*model_args)
        finally:
            for h in handles:
                h.remove()
            for name, state in held.items():
                pending[name].init_state = state
    finally:
        for module, training in modes.items():
            module.training = training
    logger.info(f"Initialized {len(eval_only)} quantizer(s) that only run in eval mode: {eval_only[:4]}")
    return eval_only
