###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

'''
Extract QAT scales from ONNX model with QDQ nodes and build tensor overrides.
Supports: Conv, Gemm, MatMul, LSTM, GRU, RNN
'''
import logging
import onnx
from onnx import numpy_helper
import json
import re
import tempfile
from pathlib import Path
import numpy as np
from onnxruntime.quantization import quant_pre_process
from onnxruntime.quantization.quant_utils import model_has_pre_process_metadata

from neutrino.primitives.quantization.qmn import (
    is_power_of_two, qmn_format, quant_range, round_scale_to_pow2,
)
from .precision import ExportPrecisionError, logical_width, quant_type

logger = logging.getLogger(__name__)

def get_initializer_tensor(model, name):
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None

def build_output_to_node(model):
    output_to_node = {}
    for node in model.graph.node:
        for output in node.output:
            output_to_node[output] = node
    return output_to_node

def build_tensor_consumers(model):
    tensor_consumers = {}
    for node in model.graph.node:
        for inp in node.input:
            tensor_consumers.setdefault(inp, []).append(node)
    return tensor_consumers

def get_qparams(model, qdq_node, *, include_constants=False):
    """
    Extracts scale and zero_point from a QDQ node.
    Supports asymmetric (extracts ZP) and per-channel (returns arrays).
    """
    if qdq_node is None or qdq_node.op_type not in ["QuantizeLinear", "DequantizeLinear"]:
        return None, None

    read_tensor = _constant_array if include_constants else get_initializer_tensor
    scale_name = qdq_node.input[1]
    scale_val = read_tensor(model, scale_name)

    zp_val = None
    if len(qdq_node.input) > 2:
        zp_name = qdq_node.input[2]
        zp_val = read_tensor(model, zp_name)

    if zp_val is None and scale_val is not None:
        zp_val = np.zeros_like(scale_val, dtype=np.int32)
    elif zp_val is not None and not include_constants:
        zp_val = zp_val.astype(np.int32)

    return scale_val, zp_val

def _read_layer_map(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_layer_configs(path):
    """Load complete per-layer settings, accepting legacy integer weight-bit entries."""
    if path is None: return {}
    data = _read_layer_map(path)
    return {
        key: value.copy() if isinstance(value, dict) else {"wbits": int(value)}
        for key, value in data.items()
    }

def load_layer_map(path):
    """Per-layer weight bits. Entries are either an int or {"wbits": int, "abits": int}."""
    return {key: int(value["wbits"]) for key, value in load_layer_configs(path).items()}

def load_layer_abits(path):
    """Per-layer activation bits, only for entries that carry an explicit "abits"."""
    return {key: int(value["abits"]) for key, value in load_layer_configs(path).items()
            if value.get("abits") is not None}

def bits_to_quant_str(bits, polarity="bipolar", *, owner="ONNX export"):
    return quant_type(bits, polarity, owner=owner).name

def _settings_only(entries):
    return [{k: v for k, v in e.items() if k not in ("scale", "zero_point")} for e in entries]

def _overrides_differ(a, b):
    if len(a) != len(b) or _settings_only(a) != _settings_only(b):
        return True
    for x, y in zip(a, b):
        if ("scale" in x) != ("scale" in y) or x.get("zero_point") != y.get("zero_point"):
            return True
        if "scale" in x and not np.isclose(x["scale"], y["scale"], rtol=1e-3):
            return True
    return False

def _describe_override(entries):
    first = entries[0]
    parts = [str(first["quant_type"])]
    if "scale" in first:
        parts.append(f"scale={first['scale']:.5g}" if len(entries) == 1 else f"{len(entries)} scales")
    else:
        parts.append("calibrated scale")
    if "symmetric" in first:
        parts.append(f"symmetric={first['symmetric']}")
    return ", ".join(parts)

def _constant_array(model, name):
    """Value of an initializer or Constant-node output, or None."""
    value = get_initializer_tensor(model, name)
    if value is not None:
        return value
    for node in model.graph.node:
        if node.op_type == "Constant" and name in node.output:
            for attr in node.attribute:
                if attr.name == "value":
                    return numpy_helper.to_array(attr.t)
    return None


def _quant_type_bits(type_str):
    match = re.fullmatch(r"Q(U?)Int(\d+)", type_str)
    if match is None:
        raise ValueError(f"Unsupported quantization type for QMN: {type_str}")
    return int(match.group(2)), match.group(1) == ""


def _qmn_weight_entries(model, name, type_str, qat_params, per_channel, axis, rounding, *, logical_bits=None):
    """
    Power-of-two (zero point 0) override entries for weight tensor ``name``.

    Uses the QAT scale when the fake-quant graph has one (rounding it if it is not already a power
    of two), otherwise computes a symmetric scale from the stored weight and rounds it.
    """
    bits, signed = _quant_type_bits(type_str)
    bits = logical_bits if logical_bits is not None else bits
    weight = _constant_array(model, name)
    if qat_params is not None:
        scales = np.atleast_1d(np.asarray(qat_params["scale"], dtype=np.float32)).reshape(-1)
        zero_points = np.atleast_1d(np.asarray(qat_params["zp"])).reshape(-1)
        if np.any(zero_points != 0):
            raise ValueError(f"QMN weight '{name}' has a non-zero QAT zero point")
        source = "qat"
        if not is_power_of_two(scales):
            logger.warning("QAT weight scale of '%s' is not a power of two; rounding it with '%s'",
                           name, rounding)
            if rounding == "mse" and weight is None:
                raise ValueError(f"Cannot apply 'mse' QMN rounding to '{name}': weight value not found")
            channel_axis = axis if scales.size > 1 else None
            scales = round_scale_to_pow2(scales if scales.size > 1 else scales.reshape(()), rounding,
                                         x=weight, bits=bits, signed=signed, axis=channel_axis).reshape(-1)
    else:
        if weight is None:
            raise ValueError(f"Cannot compute the QMN scale of '{name}': weight value not found")
        source = "onnx_weight"
        _, qmax = quant_range(bits, signed)
        w = np.abs(np.asarray(weight, dtype=np.float32))
        if per_channel:
            absmax = np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1).max(axis=1)
            base = absmax / qmax
        else:
            base = np.asarray(w.max() / qmax, dtype=np.float32)
        base = np.maximum(base, np.finfo(np.float32).tiny).astype(np.float32)
        scales = round_scale_to_pow2(base, rounding, x=weight, bits=bits, signed=signed,
                                     axis=axis if per_channel else None).reshape(-1)

    entries = []
    for scale in scales:
        entry = {"quant_type": type_str, "scale": float(scale), "zero_point": 0}
        if per_channel or scales.size > 1:
            entry["axis"] = axis
        entries.append(entry)
    frac_bits, int_bits = qmn_format(scales, bits, signed)
    info = {
        "quant_type": type_str, "bits": bits, "signed": signed,
        "per_channel": bool(per_channel or scales.size > 1), "rounding": rounding, "source": source,
        "scale": [float(v) for v in scales], "frac_bits": frac_bits, "int_bits": int_bits,
    }
    if bits in (2, 16):
        info["storage"] = onnx.TensorProto.DataType.Name(quant_type(bits, "bipolar" if signed else "unipolar").tensor_type)
    return entries, info


def _trace_weight_scales_through_unsqueeze_concat(model2, tensor_name, output_to_node, include_constants=False):
    """
    Traces back: RNN W/R input → Unsqueeze → Concat → Slice → DequantizeLinear → QuantizeLinear

    Also handles the pattern without Slice (previous graph topology):
        RNN W/R input → Unsqueeze → Concat → DequantizeLinear → QuantizeLinear

    Shared by LSTM and GRU — both produce identical weight graph topology.

    Takes the scale from the FIRST valid QDQ branch of the Concat only,
    since all branches share the same quantization parameters.

    Returns (scale, zp) or (None, None) if the pattern is not found.
    """
    if tensor_name not in output_to_node:
        return None, None

    node = output_to_node[tensor_name]

    #  Step 1: skip through Unsqueeze
    if node.op_type == "Unsqueeze":
        upstream = node.input[0]
        if upstream not in output_to_node:
            return None, None
        node = output_to_node[upstream]

    #  Step 2: must land on Concat
    if node.op_type != "Concat":
        return None, None

    #  Step 3: take the FIRST valid branch
    for inp in node.input:
        if not inp or inp not in output_to_node:
            continue

        candidate = output_to_node[inp]

        #  Step 3a: skip through Slice if present
        if candidate.op_type == "Slice":
            slice_inp = candidate.input[0]
            if not slice_inp or slice_inp not in output_to_node:
                continue
            candidate = output_to_node[slice_inp]

        #  Step 3b: must be DequantizeLinear
        if candidate.op_type != "DequantizeLinear":
            continue

        q_inp = candidate.input[0]
        if not q_inp or q_inp not in output_to_node:
            continue
        q_node = output_to_node[q_inp]
        if q_node.op_type != "QuantizeLinear":
            continue

        s, zp = get_qparams(model2, q_node, include_constants=include_constants)
        if s is not None:
            return s, zp  # ← return immediately on first valid branch

    return None, None


def _extract_rnn_scales(model2, node, output_to_node, tensor_consumers, output_keys, include_constants=False):
    """
    Extract QDQ scale/zp for RNN inputs (X, W, R) and outputs.

    Shared implementation for LSTM and GRU — the only difference is the set
    of named outputs passed in via `output_keys`:
        LSTM: ["Y", "Y_h", "Y_c"]
        GRU:  ["Y", "Y_h"]

    W / R follow the pattern:
        RNN.input[W|R] → Unsqueeze → Concat → DequantizeLinear → QuantizeLinear
    X follows the standard direct QDQ pattern.

    ONNX RNN inputs (LSTM and GRU share this prefix):
        [0] X, [1] W, [2] R, [3] B (opt), [4] seq_lens (opt),
        [5] initial_h (opt), [6] initial_c (opt, LSTM only), [7] P (opt, LSTM only)
    """
    rnn_name = node.name if node.name != "" else node.output[0]
    params = {}

    #  Input activation X (direct QDQ just before the RNN node)
    if len(node.input) > 0 and node.input[0] in output_to_node:
        producer = output_to_node.get(node.input[0])
        if producer and producer.op_type == "DequantizeLinear":
            # Direct DequantizeLinear → QuantizeLinear path
            q_inp = producer.input[0]
            if q_inp in output_to_node:
                q_node = output_to_node[q_inp]
                if q_node.op_type == "QuantizeLinear":
                    s, zp = get_qparams(model2, q_node, include_constants=include_constants)
                    if s is not None:
                        params["X"] = {"scale": s, "zp": zp}
        else:
            # Fallback: the input tensor itself is produced by a QuantizeLinear
            s, zp = get_qparams(model2, output_to_node[node.input[0]], include_constants=include_constants)
            if s is not None:
                params["X"] = {"scale": s, "zp": zp}

    #  Weight W: trace back through Unsqueeze → Concat → QDQ
    if len(node.input) > 1 and node.input[1]:
        s, zp = _trace_weight_scales_through_unsqueeze_concat(
            model2, node.input[1], output_to_node, include_constants
        )
        if s is not None:
            params["W"] = {"scale": s, "zp": zp}

    #  Recurrent weight R: same pattern
    if len(node.input) > 2 and node.input[2]:
        s, zp = _trace_weight_scales_through_unsqueeze_concat(
            model2, node.input[2], output_to_node, include_constants
        )
        if s is not None:
            params["R"] = {"scale": s, "zp": zp}

    #  Outputs (caller specifies which keys to look for)
    for idx, key in enumerate(output_keys):
        if idx >= len(node.output) or not node.output[idx]:
            continue
        for consumer in tensor_consumers.get(node.output[idx], []):
            if consumer.op_type == "QuantizeLinear":
                s, zp = get_qparams(model2, consumer, include_constants=include_constants)
                if s is not None:
                    params[key] = {"scale": s, "zp": zp}
                break

    return rnn_name, params


def _extract_lstm_scales(model2, node, output_to_node, tensor_consumers, include_constants=False):
    """
    Extract QDQ scales for an LSTM node.
    ONNX LSTM outputs: [0] Y, [1] Y_h, [2] Y_c
    """
    return _extract_rnn_scales(
        model2, node, output_to_node, tensor_consumers,
        output_keys=["Y", "Y_h", "Y_c"], include_constants=include_constants,
    )


def _extract_gru_scales(model2, node, output_to_node, tensor_consumers, include_constants=False):
    """
    Extract QDQ scales for a GRU node.
    ONNX GRU outputs: [0] Y, [1] Y_h  (no Y_c)
    """
    return _extract_rnn_scales(
        model2, node, output_to_node, tensor_consumers,
        output_keys=["Y", "Y_h"], include_constants=include_constants,
    )


def _extract_vanilla_rnn_scales(model2, node, output_to_node, tensor_consumers, include_constants=False):
    """
    Extract QDQ scale/zp for a vanilla RNN node.
    ONNX RNN outputs: [0] Y, [1] Y_h  (no Y_c)

    Unlike LSTM and GRU, the vanilla RNN weight graph does NOT use the
    Unsqueeze → Concat → QDQ pattern.  Instead W and R arrive via a plain
    direct QDQ path identical to the input activation X:

        QuantizeLinear → DequantizeLinear → RNN

    All three inputs (X, W, R) are therefore extracted with the same
    direct DequantizeLinear → QuantizeLinear look-up.
    """
    rnn_name = node.name if node.name != "" else node.output[0]
    params = {}

    def _extract_direct_qdq(tensor_name):
        """
        Extracts (scale, zp) for a tensor that is produced by a
        DequantizeLinear whose own input is a QuantizeLinear.
        Returns (None, None) if the pattern is not found.
        """
        if not tensor_name or tensor_name not in output_to_node:
            return None, None
        producer = output_to_node[tensor_name]
        if producer.op_type != "DequantizeLinear":
            return None, None
        q_inp = producer.input[0]
        if not q_inp or q_inp not in output_to_node:
            return None, None
        q_node = output_to_node[q_inp]
        if q_node.op_type != "QuantizeLinear":
            return None, None
        return get_qparams(model2, q_node, include_constants=include_constants)

    #  Input activation X
    if len(node.input) > 0:
        s, zp = _extract_direct_qdq(node.input[0])
        if s is not None:
            params["X"] = {"scale": s, "zp": zp}

    #  Weight W (direct QDQ, no Unsqueeze → Concat)
    if len(node.input) > 1 and node.input[1]:
        s, zp = _extract_direct_qdq(node.input[1])
        if s is not None:
            params["W"] = {"scale": s, "zp": zp}

    #  Recurrent weight R (direct QDQ, no Unsqueeze → Concat)
    if len(node.input) > 2 and node.input[2]:
        s, zp = _extract_direct_qdq(node.input[2])
        if s is not None:
            params["R"] = {"scale": s, "zp": zp}

    #  Outputs Y, Y_h
    for idx, key in enumerate(["Y", "Y_h"]):
        if idx >= len(node.output) or not node.output[idx]:
            continue
        for consumer in tensor_consumers.get(node.output[idx], []):
            if consumer.op_type == "QuantizeLinear":
                s, zp = get_qparams(model2, consumer, include_constants=include_constants)
                if s is not None:
                    params[key] = {"scale": s, "zp": zp}
                break

    return rnn_name, params


# ONNX Runtime quantizes the output of these ops with their input's parameters (QDQDirect8BitOp,
# QDQGather, QDQSplit, QDQPad, ...): an override on the output alone is replaced by the input's.
SHARED_QPARAM_OPS = frozenset({
    "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Slice", "AveragePool", "MaxPool",
    "Resize", "Gather", "GatherElements", "Split", "Pad",
})


def _in_scopes(node_name, scopes):
    """True when an ONNX node name ('/rnn/Sigmoid_3') lies inside one of the module paths."""
    dotted = str(node_name).strip('/').replace('/', '.') + '.'
    return any(dotted.startswith(scope + '.') for scope in scopes)


def _apply_scope_activation_scales(model1, model2, fake_producers, activation_scopes, skipped,
                                   tensor_overrides, resolve_config, create_entry, claim,
                                   default_activation_bits, strict_low_bit=False):
    """
    Give every activation inside ``activation_scopes`` (unrolled RNN layers) the scale the layer
    learned for it, read from the QuantizeLinear on the same-named tensor of the fake-quant graph.

    Tensors are matched by name, which both graphs share because torch names nodes after the module
    scope and op type. As a safeguard, a tensor is only matched when its producer has the same name
    and op type in both graphs.
    """
    scopes = [str(scope).strip('.') for scope in activation_scopes]

    def direct_nodes(model, prefix):
        # Ops of the cell itself: the quantizers' own ops sit in deeper scopes and are skipped.
        return {n.name: n.op_type for n in model.graph.node
                if n.name.startswith(prefix) and '/' not in n.name[len(prefix):]
                and n.op_type not in ("QuantizeLinear", "DequantizeLinear", "Constant")}

    aligned = []
    for scope in scopes:
        prefix = '/' + scope.replace('.', '/') + '/'
        if direct_nodes(model1, prefix) == direct_nodes(model2, prefix):
            aligned.append(scope)
        else:
            logger.warning("The float and fake-quant ONNX graphs name the ops of unrolled RNN layer '%s' "
                           "differently; its activations get calibrated scales instead of the learned ones",
                           scope)
    if not aligned:
        return
    scopes = aligned
    constants = {init.name for init in model2.graph.initializer}
    constants.update(out for node in model2.graph.node if node.op_type == "Constant" for out in node.output)
    learned = {}
    for node in model2.graph.node:
        if node.op_type == "QuantizeLinear" and node.input[0] not in constants:
            # With strict_low_bit the zero point keeps its stored dtype (int16 for 16-bit tensors).
            scale, zero_point = get_qparams(model2, node, include_constants=strict_low_bit)
            if scale is not None and np.size(scale) == 1:
                stored_zp = _constant_array(model2, node.input[2]) if len(node.input) > 2 else None
                unsigned = stored_zp is not None and stored_zp.dtype in (np.uint8, np.uint16)
                learned.setdefault(node.input[0], (scale, zero_point, unsigned))

    mismatched = []
    for node in model1.graph.node:
        if node.name in skipped or not _in_scopes(node.name, scopes):
            continue
        for tensor in node.output:
            if tensor not in learned or "scale" in (tensor_overrides.get(tensor) or [{}])[0]:
                continue
            fake_node = fake_producers.get(tensor)
            if fake_node is None or fake_node.name != node.name or fake_node.op_type != node.op_type:
                mismatched.append(tensor)
                continue
            scale, zero_point, unsigned = learned[tensor]
            layer_config = resolve_config(node.name)
            bits = logical_width(layer_config.get("abits", default_activation_bits), owner=node.name)
            type_str = bits_to_quant_str(bits, "unipolar" if unsigned else "bipolar")
            q_params = {"Y": {"scale": scale, "zp": zero_point}}
            create_entry(tensor, "Y", type_str, bits, q_params, layer_config, axis=1, owner=node.name)
            claim(tensor, "Y", node.name, layer_config, type_str, q_params, bits)
    if mismatched:
        logger.warning("%d activation(s) of unrolled RNN layers do not match between the float and "
                       "fake-quant ONNX graphs (e.g. '%s'); they get calibrated scales instead of the "
                       "learned ones", len(mismatched), mismatched[0])


def _propagate_through_shared_qparam_ops(float_producers, constant_tensors, skipped, tensor_overrides,
                                         tensor_owner, resolved_bits, set_override):
    """
    Make learned per-tensor activation scales survive ops that ONNX Runtime quantizes with their
    input's parameters (Transpose / Reshape / Gather / Slice / ..., see SHARED_QPARAM_OPS).

    Backwards: a learned scale on such an op's output also goes to its input, up the chain, unless
    that input already has a learned scale. Otherwise ONNX Runtime silently replaces the learned
    scale with the calibrated one of the input, e.g. for an RNN input reached through a Transpose.
    Forwards: the op's output gets its input's learned scale when it has none of its own.
    """
    for tensor, entries in list(tensor_overrides.items()):
        if len(entries) != 1 or "scale" not in entries[0]:
            continue
        owner = tensor_owner.get(tensor, tensor)
        bits = resolved_bits.get(tensor, 8)
        chain = [tensor]
        producer = float_producers.get(tensor)
        while (producer is not None and producer.op_type in SHARED_QPARAM_OPS
               and producer.name not in skipped and producer.input and producer.input[0]):
            source = producer.input[0]
            if source in constant_tensors or resolved_bits.get(source, bits) != bits:
                break
            existing = tensor_overrides.get(source)
            if existing and "scale" in existing[0]:
                # Two layers learned different scales on both sides of the chain; ONNX Runtime uses
                # the source's for the whole chain, so request that one (a 2/16-bit export would
                # otherwise reject the model).
                if len(existing) == 1 and _overrides_differ(existing, tensor_overrides[tensor]):
                    for name in chain:
                        set_override(name, [dict(existing[0])], f"{tensor_owner.get(source, source)} "
                                     f"(through {producer.name})", bits)
                break
            set_override(source, [dict(entries[0])], f"{owner} (through {producer.name})", bits)
            chain.append(source)
            producer = float_producers.get(source)

    # And forwards: ONNX Runtime only reuses the input's parameters if it registered the input
    # first; otherwise it calibrates the output separately and requantizes, which QAT never did.
    consumers = {}
    for node in float_producers.values():
        if node.op_type in SHARED_QPARAM_OPS and node.input and node.input[0] and node.name not in skipped:
            consumers.setdefault(node.input[0], []).append(node)
    pending = [t for t, e in tensor_overrides.items() if len(e) == 1 and "scale" in e[0]]
    while pending:
        tensor = pending.pop()
        for node in consumers.get(tensor, []):
            for output in node.output:
                existing = tensor_overrides.get(output)
                if (not output or (existing and "scale" in existing[0])
                        or resolved_bits.get(output, resolved_bits.get(tensor, 8)) != resolved_bits.get(tensor, 8)):
                    continue
                set_override(output, [dict(tensor_overrides[tensor][0])],
                             f"{tensor_owner.get(tensor, tensor)} (through {node.name})",
                             resolved_bits.get(tensor, 8))
                pending.append(output)


def get_override_config_dict(
    model1_path, model2_path, w_quant_bits, layer_map_path=None,
    default_weight_channel_quant=False, default_quantization_type=None, qmn_tensors=None,
    activation_claims=None, *, default_activation_bits=8, tensor_bits=None, strict_low_bit=False,
    nodes_to_exclude=None, skip_override_nodes=None, activation_scopes=None,
):
    """
    Build ONNX Runtime ``TensorQuantOverrides`` for ``model1_path`` (float graph) from the QAT
    scales in ``model2_path`` (fake-quant graph) and the per-layer settings in ``layer_map_path``.

    Weights whose layer (or, for layers without an entry, ``default_quantization_type``) uses
    ``weights: qmn`` get power-of-two scales with zero point 0. If ``qmn_tensors`` is a dict, it is
    filled with one record per QMN weight tensor (owner node, input index, Qm.n format).

    If ``activation_claims`` is a dict, it is filled with the activation "ownership" of the graph:
    ``{tensor name: [claim, ...]}``, one claim per layer node that reads (X) or produces (Y) the
    tensor. A claim says what that layer wants for the tensor::

        {"node": "/model.2/cv1/conv/Conv", "role": "X",
         "activations": "qmn" | "scale_offset", "rounding": "mse",
         "quant_type": "QInt8", "qat_scale": 0.03125 | None, "qat_zero_point": 0 | None}

    ``qat_scale`` is the scale the layer learned in QAT (from the fake-quant graph), if any.
    Activations are not rounded here: the QMN activation step decides after calibration, because
    tensors without a learned scale only get a range from calibration.

    ``tensor_bits``, when provided, records the logical width separately from
    the storage type in each ORT override. ``strict_low_bit`` requires learned
    parameters for 2/16-bit QAT weights and inputs, not for untrained graph outputs.
    Nodes in ``nodes_to_exclude`` do not claim or require quantization parameters. Nodes in
    ``skip_override_nodes`` (the ONNX nodes of ``skip_modules``, not quantized in QAT) get no
    override, claim no tensor and require no QAT parameters: ORT quantizes them with calibrated PTQ scales.

    ``activation_scopes`` lists module paths (e.g. ``'rnn'``) of unrolled RNN layers. Their cells are
    exported as plain element-wise ops; every activation the layer fake-quantizes there gets the
    learned scale of the fake-quant graph's QuantizeLinear on the tensor of the same name.

    A learned scale on the output of an op that ONNX Runtime quantizes with its input's parameters
    (Transpose, Reshape, Gather, ...) is also given to that input, so ONNX Runtime keeps it.
    """
    global_qtype = {"weights": "scale_offset", "activations": "scale_offset", "qmn_rounding": "mse",
                    **(default_quantization_type or {})}
    model2 = onnx.load(model2_path) if model2_path is not None else None
    if strict_low_bit and model2 is not None and not model_has_pre_process_metadata(model2):
        # Fold the Torch scale expressions before extracting their constant values.
        with tempfile.TemporaryDirectory(prefix="neutrino-qat-params-") as directory:
            path = str(Path(directory) / "reference.onnx")
            quant_pre_process(model2_path, path, skip_symbolic_shape=True)
            model2 = onnx.load(path)
    output_to_node = build_output_to_node(model2) if model2 is not None else {}
    tensor_consumers = build_tensor_consumers(model2) if model2 is not None else {}

    conv_scale_mapping = {}   # Conv / Gemm
    lstm_scale_mapping = {}   # LSTM
    gru_scale_mapping  = {}   # GRU
    rnn_scale_mapping  = {}   # vanilla RNN

    #  Pass 1 – walk model2 (QDQ model) to collect all scale/zp params
    for node in model2.graph.node if model2 is not None else []:

        #  Conv / Gemm (unchanged logic)
        if node.op_type in ["Conv", "Gemm", "MatMul"]:
            conv_name = node.name if node.name != "" else node.output[0]
            conv_scale_mapping[conv_name] = {}

            x_input = node.input[0]
            if x_input in output_to_node:
                s, zp = get_qparams(model2, output_to_node[x_input], include_constants=strict_low_bit)
                if s is not None:
                    conv_scale_mapping[conv_name]["X"] = {"scale": s, "zp": zp}

            w_input = node.input[1]
            if w_input in output_to_node:
                s, zp = get_qparams(model2, output_to_node[w_input], include_constants=strict_low_bit)
                if s is not None:
                    conv_scale_mapping[conv_name]["W"] = {"scale": s, "zp": zp}

            conv_out = node.output[0]
            target_node = None
            for c in tensor_consumers.get(conv_out, []):
                if c.op_type == "QuantizeLinear":
                    target_node = c
                    break
                if c.op_type == "Add":
                    for post_c in tensor_consumers.get(c.output[0], []):
                        if post_c.op_type == "QuantizeLinear":
                            target_node = post_c
                            break

            if target_node:
                s, zp = get_qparams(model2, target_node, include_constants=strict_low_bit)
                if s is not None:
                    conv_scale_mapping[conv_name]["Y"] = {"scale": s, "zp": zp}

        #  LSTM
        elif node.op_type == "LSTM":
            lstm_name, params = _extract_lstm_scales(
                model2, node, output_to_node, tensor_consumers, include_constants=strict_low_bit
            )
            lstm_scale_mapping[lstm_name] = params

        #  GRU
        elif node.op_type == "GRU":
            gru_name, params = _extract_gru_scales(
                model2, node, output_to_node, tensor_consumers, include_constants=strict_low_bit
            )
            gru_scale_mapping[gru_name] = params

        #  vanilla RNN
        elif node.op_type == "RNN":
            rnn_name, params = _extract_vanilla_rnn_scales(
                model2, node, output_to_node, tensor_consumers, include_constants=strict_low_bit
            )
            rnn_scale_mapping[rnn_name] = params

    #  Pass 2 – walk model1 (float model) and build tensor_overrides
    model1 = onnx.load(model1_path)
    tensor_overrides = {}
    tensor_owner = {}
    layer_configs = load_layer_configs(layer_map_path)
    # "scope:<module path>" entries (LSTM/GRU/RNN/attention) are looked up by node-name prefix.
    scoped_configs = {key[len("scope:"):]: value for key, value in layer_configs.items()
                      if key.startswith("scope:")}
    float_producers = build_output_to_node(model1)
    # Tensors holding stored constants. Only these can use per-channel weight quantization;
    # e.g. both MatMul inputs in an attention block (Q @ K^T) are runtime activations.
    constant_tensors = {init.name for init in model1.graph.initializer}
    for node in model1.graph.node:
        if node.op_type == "Constant":
            constant_tensors.update(node.output)
    output_nodes = set()
    pending = [output.name for output in model1.graph.output]
    visited = set()
    while pending:
        tensor = pending.pop()
        if tensor in visited:
            continue
        visited.add(tensor)
        producer = float_producers.get(tensor)
        if producer is None:
            continue
        if producer.op_type in ("Conv", "Gemm", "MatMul", "LSTM", "GRU", "RNN"):
            output_nodes.add(producer.name or producer.output[0])
        else:
            pending.extend(producer.input)

    qmn_found = {}

    resolved_bits = {}
    provisional_outputs = set()

    def set_override(name, entries, owner, bits, qmn_info=None, provisional=False):
        previous_bits = resolved_bits.get(name)
        if previous_bits is not None and previous_bits != bits and {2, 16} & {previous_bits, bits}:
            # A hidden producer supplies only a default width, not a consumer requirement.
            if provisional:
                return
            if name not in provisional_outputs:
                raise ExportPrecisionError(
                    f"Tensor {name!r} has incompatible widths: {previous_bits}-bit for "
                    f"{tensor_owner[name]!r} and {bits}-bit for {owner!r}"
                )
        if bits in (2, 16) and previous_bits == bits and not provisional and name not in provisional_outputs:
            if tensor_overrides[name][0]["quant_type"] != entries[0]["quant_type"]:
                raise ExportPrecisionError(
                    f"{bits}-bit tensor {name!r} has incompatible signedness for {tensor_owner[name]!r} and {owner!r}"
                )
        if qmn_info is None and name in qmn_found:
            logger.warning("ONNX tensor '%s' is QMN for '%s' but scale_offset for '%s'; keeping QMN",
                           name, tensor_owner[name], owner)
            return
        previous = tensor_overrides.get(name)
        # Replacing a hidden output's default with a consumer's settings is not a conflict.
        if previous is not None and name not in provisional_outputs and _overrides_differ(previous, entries):
            if _settings_only(previous) != _settings_only(entries):
                hint = "Give layers that share an input the same abits, act_polarity and act_symmetric."
            else:
                hint = "QAT learned a different scale for each layer; the others will see differently rounded inputs."
            logger.warning(
                "ONNX tensor '%s' is used by '%s' (%s) and '%s' (%s) with different quantization "
                "settings, but a tensor can only be quantized one way; using '%s'. %s",
                name, tensor_owner[name], _describe_override(previous),
                owner, _describe_override(entries), owner, hint,
            )
        tensor_overrides[name] = entries
        tensor_owner[name] = owner
        resolved_bits[name] = bits
        if provisional:
            provisional_outputs.add(name)
        else:
            provisional_outputs.discard(name)
        if qmn_info is not None:
            qmn_found[name] = qmn_info

    def resolve_config(*names):
        """
        Settings of the layer that owns an ONNX node / weight.

        1. exact key (Conv/Gemm/MatMul node name or weight tensor name);
        2. otherwise a ``scope:<module path>`` entry whose module contains the node, matched by
           node-name prefix: torch names nodes after the module call path, e.g. '/lstm/LSTM' or
           '/encoder/attn/MatMul_1'. Turning '/' into '.' gives 'lstm.LSTM', which starts with the
           module path 'lstm' + '.'. The longest (most specific) matching module wins.
        """
        for name in names:
            if name in layer_configs:
                return layer_configs[name]
        best, best_len = {}, -1
        for name in names:
            dotted = str(name).strip('/').replace('/', '.') + '.'
            for module_path, settings in scoped_configs.items():
                if dotted.startswith(module_path + '.') and len(module_path) > best_len:
                    best, best_len = settings, len(module_path)
        return best

    def claim(tensor, role, owner, layer_config, type_str, q_params, bits=None, provisional=False):
        """Record that layer ``owner`` reads/produces activation ``tensor`` (see docstring above)."""
        if activation_claims is None or not tensor:
            return
        qtype = {**global_qtype, **(layer_config.get("quantization_type") or {})}
        qat_scale = qat_zero_point = None
        params = q_params.get(role) if provisional else params_for(tensor, role, type_str, bits, q_params)
        if params is not None:
            scales = np.atleast_1d(params["scale"]).reshape(-1)
            zero_points = np.atleast_1d(params["zp"]).reshape(-1)
            if scales.size == 1:  # activations are per-tensor; ignore anything else
                qat_scale, qat_zero_point = float(scales[0]), int(zero_points[0])
        activation_claims.setdefault(tensor, []).append({
            "node": owner, "role": role,
            "activations": qtype["activations"], "rounding": qtype["qmn_rounding"],
            "quant_type": type_str, "qat_scale": qat_scale, "qat_zero_point": qat_zero_point,
            "logical_bits": bits, "provisional": provisional,
        })

    def params_for(name, key, type_str, bits, q_params):
        params = q_params.get(key)
        if params is None or bits != 16 or not strict_low_bit:
            return params
        zp = np.asarray(params["zp"])
        if zp.dtype not in (np.int16, np.uint16):
            raise ExportPrecisionError(
                f"Expected a 16-bit QAT reference quantizer for {name!r}, but found {zp.dtype}"
            )
        if type_str == "QUInt16" and zp.dtype == np.int16:
            zp = zp.astype(np.int32) + 32768
        elif type_str == "QInt16" and zp.dtype == np.uint16:
            zp = zp.astype(np.int32) - 32768
        return {**params, "zp": zp}

    def qmn_rounding_for(layer_config):
        """Rounding mode if the layer's weights are QMN, else None."""
        qtype = {**global_qtype, **(layer_config.get("quantization_type") or {})}
        return qtype["qmn_rounding"] if qtype["weights"] == "qmn" else None

    def create_entry(name, key, qtype, bits, q_params, layer_config, axis=1, is_weight=False, owner=None,
                     qmn_rounding=None, input_index=None, provisional=False):
        """Build a per-channel or per-tensor override list for tensor `name`."""

        type_str = qtype.name if hasattr(qtype, "name") else str(qtype)
        per_channel = is_weight and layer_config.get(
            "weight_channel_quant", default_weight_channel_quant
        )

        params = params_for(name, key, type_str, bits, q_params) if not provisional else q_params.get(key)
        if strict_low_bit and model2 is not None and bits in (2, 16) and key in ("X", "W") and params is None:
            raise ExportPrecisionError(
                f"No learned {bits}-bit QAT parameters for {name!r} ({owner!r}).\n"
                "To leave this operation in float, add its ONNX node name to 'nodes_to_exclude' "
                "(name the node first if it is unnamed).\n"
                f"To keep {bits}-bit QAT, check that this tensor has a {bits}-bit quantizer in the "
                "checkpoint and that its scale reaches the fake-quant ONNX graph. If the quantizer "
                "was never trained, add it and fine-tune or retrain before exporting."
            )
        if is_weight and qmn_rounding is not None:
            entries, info = _qmn_weight_entries(model1, name, type_str, params,
                                                per_channel, axis, qmn_rounding, logical_bits=bits)
            info.update(tensor=name, node=owner, input_index=input_index)
            set_override(name, entries, owner, bits, qmn_info=info)
            return

        if params is None:
            entry = {"quant_type": type_str}
            if per_channel:
                entry["axis"] = axis
            if not is_weight and "act_symmetric" in layer_config:
                entry["symmetric"] = layer_config["act_symmetric"]
            set_override(name, [entry], owner, bits, provisional=provisional)
            return

        p = params
        s_vals = np.atleast_1d(p["scale"]).flatten()
        z_vals = np.atleast_1d(p["zp"]).flatten()

        overrides_list = []
        for scale, zero_point in zip(s_vals, z_vals):
            entry = {"quant_type": type_str, "scale": float(scale), "zero_point": int(zero_point)}
            if per_channel:
                entry["axis"] = axis
            overrides_list.append(entry)
        set_override(name, overrides_list, owner, bits, provisional=provisional)

    def apply_rnn_overrides(node, node_name, q_params, output_keys):
        """
        Shared Pass-2 logic for LSTM, GRU, and vanilla RNN tensor override entries.

        output_keys controls which output slots are processed:
            LSTM: ["Y", "Y_h", "Y_c"]
            GRU:  ["Y", "Y_h"]
            RNN:  ["Y", "Y_h"]

        Weight shapes (for reference, axis=0 → per-direction quantization):
            LSTM  W: [num_directions, 4*hidden_size, input_size]
            LSTM  R: [num_directions, 4*hidden_size, hidden_size]
            GRU   W: [num_directions, 3*hidden_size, input_size]
            GRU   R: [num_directions, 3*hidden_size, hidden_size]
            RNN   W: [num_directions,   hidden_size, input_size]
            RNN   R: [num_directions,   hidden_size, hidden_size]
        """
        w_tensor_name = node.input[1] if len(node.input) > 1 else ""
        r_tensor_name = node.input[2] if len(node.input) > 2 else ""
        layer_config = resolve_config(w_tensor_name, r_tensor_name, node_name)

        weight_bits = logical_width(layer_config.get("wbits", w_quant_bits), owner=node_name)
        weight_polarity = layer_config.get("weight_polarity", "bipolar")
        activation_bits = logical_width(layer_config.get("abits", default_activation_bits), owner=node_name)
        activation_polarity = layer_config.get("act_polarity", "bipolar")
        w_quant_str = bits_to_quant_str(weight_bits, weight_polarity)
        r_quant_str = bits_to_quant_str(weight_bits, weight_polarity)
        a_quant_str = bits_to_quant_str(activation_bits, activation_polarity)
        rounding = qmn_rounding_for(layer_config)

        # Activation ownership is recorded even without QAT scales: the layer still owns its
        # input/outputs, which then get their range from calibration.
        if len(node.input) > 0:
            claim(node.input[0], "X", node_name, layer_config, a_quant_str, q_params)
        # Hidden outputs are 8-bit unless the layer is wider (as for Conv / Gemm): a 16-bit layer's
        # output scale was learned on a 16-bit grid, and the next layer reads it as a 16-bit input.
        is_output = node_name in output_nodes
        output_bits = activation_bits if is_output or activation_bits > 8 else 8
        output_type = a_quant_str if is_output or activation_bits > 8 else "QInt8"
        for idx, key in enumerate(output_keys):
            if idx < len(node.output) and node.output[idx]:
                claim(node.output[idx], key, node_name, layer_config, output_type, q_params)

        # Without QAT scales (PTQ) ONNX Runtime calibrates the scales, but not the type: it has no
        # QDQ handler for LSTM / GRU / RNN and would store W and R with the activation type
        # (e.g. 8 or 16 bit for a 4-bit weight configuration). Request the layer's weight type.
        if not q_params and rounding is None:
            for index, key, quant_str in ((1, "W", w_quant_str), (2, "R", r_quant_str)):
                if len(node.input) > index and node.input[index]:
                    create_entry(node.input[index], key, quant_str, weight_bits, q_params, layer_config,
                                 axis=0, is_weight=True, owner=node_name, input_index=index)
            return

        # Input activation X
        if len(node.input) > 0 and q_params:
            create_entry(node.input[0], "X", a_quant_str, activation_bits, q_params,
                         layer_config, axis=1, owner=node_name)

        # Weight W – axis=0: per-direction quantization
        if len(node.input) > 1 and node.input[1]:
            create_entry(node.input[1], "W", w_quant_str, weight_bits, q_params, layer_config, axis=0, is_weight=True,
                         owner=node_name, qmn_rounding=rounding, input_index=1)

        # Recurrent weight R – axis=0: per-direction quantization
        if len(node.input) > 2 and node.input[2]:
            create_entry(node.input[2], "R", r_quant_str, weight_bits, q_params, layer_config, axis=0, is_weight=True,
                         owner=node_name, qmn_rounding=rounding, input_index=2)

        # Outputs (only those present in q_params)
        for idx, key in enumerate(output_keys):
            if idx < len(node.output) and node.output[idx] and key in q_params:
                output_config = layer_config if is_output else {}
                create_entry(node.output[idx], key, output_type, output_bits, q_params, output_config,
                             axis=1, owner=node_name)

    skipped = set(nodes_to_exclude or ()) | set(skip_override_nodes or ())
    for node in model1.graph.node:
        if node.name in skipped:
            continue

        #  Conv / Gemm
        if node.op_type in ["Conv", "Gemm", "MatMul"]:
            conv_name = node.name if node.name != "" else node.output[0]
            x_name, w_name, y_name = node.input[0], node.input[1], node.output[0]
            q_params = conv_scale_mapping.get(conv_name, {})
            layer_config = resolve_config(w_name, conv_name)

            a_bits = logical_width(layer_config.get("abits", default_activation_bits), owner=f"{conv_name!r} abits")
            a_quant_str = bits_to_quant_str(a_bits, layer_config.get("act_polarity", "bipolar"))
            w_is_weight = w_name in constant_tensors
            if w_is_weight:
                w_bits = logical_width(layer_config.get("wbits", w_quant_bits), owner=f"{conv_name!r} wbits")
                w_quant_str = bits_to_quant_str(w_bits, layer_config.get("weight_polarity", "bipolar"))
            else:
                w_quant_str, w_bits = a_quant_str, a_bits

            weight_axis = 0
            if w_bits in (2, 16):
                if node.op_type == "Gemm" and not any(attr.name == "transB" and attr.i for attr in node.attribute):
                    weight_axis = 1
                elif node.op_type == "MatMul":
                    weight_axis = -1
            create_entry(x_name, "X", a_quant_str, a_bits, q_params, layer_config, axis=1, owner=conv_name)
            create_entry(w_name, "W", w_quant_str, w_bits, q_params, layer_config, axis=weight_axis,
                         is_weight=w_is_weight,
                         owner=conv_name, qmn_rounding=qmn_rounding_for(layer_config), input_index=1)
            is_output = conv_name in output_nodes
            # A hidden output keeps the layer's act_symmetric; it otherwise only gets the
            # export-wide ActivationSymmetric when calibrated.
            output_config = layer_config if is_output else {
                key: layer_config[key] for key in ("act_symmetric",) if key in layer_config
            }
            # Hidden outputs are 8-bit (or the 2-bit global default) unless the layer itself is
            # wider: a 16-bit layer's QAT scale was learned on a 16-bit grid. A global 16-bit
            # default must not widen the outputs of layers configured for 8 bits or fewer.
            output_bits = a_bits if is_output or a_bits > 8 else min(default_activation_bits, 8)
            output_type = a_quant_str if is_output else bits_to_quant_str(output_bits)
            create_entry(y_name, "Y", output_type, output_bits, q_params, output_config,
                         axis=1, owner=conv_name, provisional=not is_output)

            # Activation ownership: this layer owns its input X, its output Y (the output always
            # follows the layer's own quantization_type, even when only output layers get the
            # layer's bit width), and the second MatMul input when that is an activation
            # (attention: Q @ K^T, attn @ V).
            claim(x_name, "X", conv_name, layer_config, a_quant_str, q_params, a_bits)
            claim(y_name, "Y", conv_name, layer_config, output_type, q_params, output_bits, provisional=not is_output)
            if not w_is_weight:
                claim(w_name, "W", conv_name, layer_config, a_quant_str, q_params, a_bits)

        #  LSTM
        elif node.op_type == "LSTM":
            lstm_name = node.name if node.name != "" else node.output[0]
            apply_rnn_overrides(
                node, lstm_name,
                lstm_scale_mapping.get(lstm_name, {}),
                output_keys=["Y", "Y_h", "Y_c"],
            )

        #  GRU
        elif node.op_type == "GRU":
            gru_name = node.name if node.name != "" else node.output[0]
            apply_rnn_overrides(
                node, gru_name,
                gru_scale_mapping.get(gru_name, {}),
                output_keys=["Y", "Y_h"],
            )

        # vanilla RNN
        elif node.op_type == "RNN":
            rnn_name = node.name if node.name != "" else node.output[0]
            apply_rnn_overrides(
                node, rnn_name,
                rnn_scale_mapping.get(rnn_name, {}),
                output_keys=["Y", "Y_h"],
            )

    if activation_scopes and model2 is not None:
        _apply_scope_activation_scales(
            model1, model2, output_to_node, activation_scopes, skipped,
            tensor_overrides, resolve_config, create_entry, claim, default_activation_bits,
            strict_low_bit=strict_low_bit,
        )
    _propagate_through_shared_qparam_ops(
        float_producers, constant_tensors, skipped, tensor_overrides, tensor_owner, resolved_bits, set_override,
    )

    if qmn_tensors is not None:
        qmn_tensors.update(qmn_found)
    if tensor_bits is not None:
        tensor_bits.update(resolved_bits)
    return tensor_overrides
