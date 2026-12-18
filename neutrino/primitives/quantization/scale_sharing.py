###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
One input scale for layers that read the same tensor.

Every quantized layer owns an input quantizer, so a tensor read by several layers (for example the
feature map that feeds both the box and the class branch of a detection head) is quantized once per
reader, each time with its own learned scale. A deployed graph quantizes a tensor only once, so the
export has to keep one of the scales and the other readers see a differently rounded input.

``share_activation_scales`` removes the mismatch at the source: the layers that read the same tensor
use the same input quantizer module during QAT, so there is one learned scale and the gradients of
all readers add up.
"""

import torch

from neutrino.primitives.quantization.algorithms.qat.qat_base import QATQuan_a_sym, QuantizedModule
from neutrino.primitives.quantization.qmn import resolve_quantization_type
from neutrino.utils import get_logger

logger = get_logger(__name__)


def _tensor_key(x):
    return (x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype)


def find_shared_inputs(model, model_args):
    """
    Groups of layers whose input quantizers receive the very same tensor in one forward pass.

    The pass runs in eval mode without gradients, with every quantizer marked initialized, so no
    scale, running statistic or training flag is changed. Returns lists of ``(layer name, layer)``.
    """
    layers = {name: m for name, m in model.named_modules()
              if isinstance(m, QuantizedModule) and isinstance(getattr(m, 'quan_a_fn', None), QATQuan_a_sym)}
    seen, alive, handles = {}, [], []

    def make_hook(name):
        def hook(_, args):
            seen.setdefault(_tensor_key(args[0]), []).append(name)
            alive.append(args[0])  # a freed tensor's memory could be reused and look like a shared one
        return hook

    for name, layer in layers.items():
        handles.append(layer.quan_a_fn.register_forward_pre_hook(make_hook(name)))
    quantizers = [layer.quan_a_fn for layer in layers.values()]
    init_states = [q.init_state for q in quantizers]
    modes = {m: m.training for m in model.modules()}
    try:
        for q in quantizers:
            q.init_state = 1  # a probe must not initialize the scales from its own data
        model.eval()
        with torch.no_grad():
            model(*model_args)
    finally:
        for h in handles:
            h.remove()
        for q, state in zip(quantizers, init_states):
            q.init_state = state
        for module, training in modes.items():
            module.training = training
    # A layer name can repeat when a layer runs several times; keep one entry per layer.
    return [[(n, layers[n]) for n in dict.fromkeys(names)] for names in seen.values()
            if len(set(names)) > 1]


def share_activation_scales(model, model_args, quantization_type=None, layer_quant_config=None):
    """
    Make layers that read the same tensor share one input quantizer, in place.

    Layers are only tied when their input quantizers agree on bit width, sign and ``activations``
    quantization type. The shared scale is the largest learned scale of the group (no extra clipping;
    identical scales stay unchanged, which is the case for a model trained with sharing).

    Returns the groups as lists of layer names.
    """
    shared = []
    for group in find_shared_inputs(model, model_args):
        first_name, first = group[0]
        qtype = resolve_quantization_type(quantization_type or {}, layer_quant_config, first_name)
        members = [(n, m) for n, m in group
                   if m.quan_a_fn.bit == first.quan_a_fn.bit
                   and m.quan_a_fn.all_positive == first.quan_a_fn.all_positive
                   and resolve_quantization_type(quantization_type or {}, layer_quant_config, n).get('activations')
                   == qtype.get('activations')]
        if len(members) < 2:
            continue
        keeper = first.quan_a_fn
        initialized = [m.quan_a_fn for _, m in members if m.quan_a_fn.init_state]
        if initialized:
            with torch.no_grad():
                keeper.s.data = torch.stack([q.s.detach().abs().reshape(()) for q in initialized]).max() \
                    .reshape(keeper.s.shape).to(keeper.s.dtype)
            keeper.init_state = 1
        for _, layer in members[1:]:
            layer.quan_a_fn = keeper  # the same module: one parameter, gradients add up
        keeper.shared_by = [n for n, _ in members]
        shared.append(keeper.shared_by)
        logger.debug(f"Shared input scale of {keeper.shared_by}")
    if shared:
        logger.info(f"Shared activation scales: {len(shared)} group(s) of layers reading the same tensor")
    return shared
