###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
QMN (power-of-two) activation scales in the ONNX export.

Where this runs
---------------
``export_quantized_onnx`` calls :func:`apply_qmn_activations_onnx` after calibration and before
ONNX Runtime (ORT) builds the final QDQ model::

    fake-quant ONNX ──► QAT overrides + ownership claims (get_override_config)
                    ──► calibration on the fake-quant graph (ranges of every tensor)
                    ──► THIS MODULE: decide a power of two for every QMN activation tensor
                        and write it as a TensorQuantOverride (scale = 2^k, zero point 0)
                    ──► ORT QDQQuantizer ──► verify_qmn_activations (raise on failure)

What it decides
---------------
1. Ownership - which activation tensors are QMN:
   * the input (X) and output (Y) of a layer follow that layer's quantization_type
     ("claims", recorded by get_override_config);
   * tensors no layer owns (SiLU, Add, Concat, model input/output, ...) follow the global setting;
   * when owners disagree, QMN wins.

2. Shared-scale groups. ORT does not give the outputs of some ops their own scale; it COPIES the
   scale of the op's input and ignores any override on the output:

       Split, Slice, Reshape, Transpose, Squeeze, Unsqueeze, AveragePool, Gather, GatherElements,
       Resize (opset >= 11), MaxPool (opset >= 12), Pad (only when padding adds no new value)

   So a chain like ``T -> Split -> a, b`` is ONE quantization decision, made on its first tensor
   ``T`` (the "root"). The whole chain is a "group"; the group is QMN if any member is QMN.

3. Proposals. Every QMN claim in a group proposes one power of two:
   * a scale learned in QAT (already a power of two after apply_qmn; rounded here otherwise);
   * otherwise the root's calibrated range, rounded with the claim's qmn_rounding
     (base scale = largest absolute value / largest integer).
   ``mse`` proposals and ties need real data: ONE extra pass over the calibration data keeps
   running squared-error totals for every candidate of every root (one-shot).

4. Tie. If a group ends up with several different proposals (e.g. YOLO Detect head: one feature map
   read by the box conv and the class conv), every proposal is measured on the root's data and the
   lowest error wins (equal error -> larger scale, i.e. less clipping). The PyTorch model is NOT
   changed; differences are listed in the report.

5. Constants. ORT also quantizes float constants that feed element-wise ops (e.g. Add/Mul/Sub
   with anchors or strides in the YOLO Detect head) with the activation type. When the global
   activations setting is QMN they get power-of-two scales too, rounded on their own values.
"""

import os
import tempfile
from collections import defaultdict

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType
from onnxruntime.quantization.registry import QDQRegistry

from neutrino.primitives.quantization.qmn import (
    Pow2ErrorTotals, is_power_of_two, pick_exponent, qmn_format, quant_range, window_exponents,
)
from neutrino.utils import get_logger

logger = get_logger(__name__)

# Ops whose output always reuses the quantization parameters of input[0] in ORT 1.20 (QDQ format,
# with ForceQuantizeNoInputCheck, which the export always sets).
_ALWAYS_SHARED_OPS = {
    "Reshape", "Transpose", "Squeeze", "Unsqueeze", "AveragePool", "Slice",
    "Split", "Gather", "GatherElements",
}
# Same, but only from an opset on (older opsets leave these ops in float).
_SHARED_FROM_OPSET = {"Resize": 11, "MaxPool": 12}

# Ops whose quantized inputs are weights/biases handled elsewhere (Phase 1 / ORT int32 bias).
_WEIGHT_OPS = {"Conv", "ConvTranspose", "Gemm", "MatMul",
               "InstanceNormalization", "LayerNormalization", "BatchNormalization"}

_FLOAT_TYPES = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE, TensorProto.BFLOAT16}


# =================================================================================================
# Small helpers
# =================================================================================================

def _quant_type_name(quant_type):
    """'QInt8' for QuantType.QInt8 or the string 'QInt8'."""
    return quant_type.name if hasattr(quant_type, "name") else str(quant_type)


def _bits_signed(quant_type):
    """(bits, signed) of an ORT quantization type name like 'QInt8' or 'QUInt4'."""
    name = _quant_type_name(quant_type)
    signed = not name.startswith("QUInt")
    digits = "".join(ch for ch in name if ch.isdigit())
    if not name.startswith(("QInt", "QUInt")) or not digits:
        raise ValueError(f"Unsupported activation quantization type for QMN: {name}")
    return int(digits), signed


def _range_of(tensors_range, name):
    """(lowest, highest) calibrated for ``name`` as floats, or None."""
    if tensors_range is None or name not in tensors_range:
        return None
    value = tensors_range.data[name] if hasattr(tensors_range, "data") else tensors_range[name]
    if isinstance(value, tuple):
        low, high = value[0], value[1]
    else:
        low, high = value.range_value
    return float(np.min(low)), float(np.max(high))


def _base_scale(value_range, bits, signed):
    """
    Scale that fits ``value_range`` exactly on the integer grid, before rounding to a power of two.

    Symmetric (zero point 0): scale = largest absolute value / largest integer. An unsigned grid
    cannot hold negatives, so only the positive side counts there. An all-zero range gives 1.0
    (any scale represents 0 exactly).
    """
    low, high = value_range
    _, qmax = quant_range(bits, signed)
    absmax = max(abs(low), abs(high)) if signed else max(high, 0.0)
    return absmax / qmax if absmax > 0 else 1.0


def _override_entry(quant_type, exponent):
    """One TensorQuantOverrides entry: power-of-two scale, zero point 0 (same format as QAT overrides)."""
    return [{
        "quant_type": QuantType[_quant_type_name(quant_type)],
        "scale": np.asarray(2.0 ** exponent, dtype=np.float32).reshape(()),
        "zero_point": np.asarray(0, dtype=np.int64).reshape(()),
    }]


def _attribute(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            return helper.get_attribute_value(attr)
    return default


# =================================================================================================
# Graph analysis: which node shares its input's scale, which constants ORT quantizes
# =================================================================================================

class _Graph:
    """Light index over the clean (float) graph that ORT will quantize."""

    def __init__(self, model, op_types_to_quantize, nodes_to_exclude):
        self.model = model
        self.opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 13)
        self.initializers = {i.name: i for i in model.graph.initializer}
        self.producer = {o: n for n in model.graph.node for o in n.output}
        self.consumers = defaultdict(list)
        for n in model.graph.node:
            for i in n.input:
                if i:
                    self.consumers[i].append(n)
        self.graph_inputs = {i.name for i in model.graph.input} - set(self.initializers)
        self.value_names = self.graph_inputs | set(self.producer)
        self.op_types = set(op_types_to_quantize)
        self.excluded = set(nodes_to_exclude or [])

    def is_quantized(self, node):
        """ORT only touches nodes of the requested op types that are not excluded."""
        return node.op_type in self.op_types and node.name not in self.excluded

    def _pad_shares(self, node):
        # ORT's QDQPad reuses the input scale when padding only repeats existing values
        # (reflect/edge/wrap) or pads with 0 (always representable).
        mode = _attribute(node, "mode", b"constant")
        mode = mode.decode() if isinstance(mode, bytes) else mode
        if mode in ("reflect", "edge", "wrap"):
            return True
        if self.opset < 11:
            return float(_attribute(node, "value", 0.0)) == 0.0
        if len(node.input) < 3 or not node.input[2]:
            return True
        const = self.initializers.get(node.input[2])
        return const is not None and not np.any(numpy_helper.to_array(const))

    def shares_input_scale(self, node):
        """True when ORT gives this node's outputs the quantization params of its input[0]."""
        if not self.is_quantized(node):
            return False
        if node.op_type in _ALWAYS_SHARED_OPS:
            return True
        if node.op_type in _SHARED_FROM_OPSET:
            return self.opset >= _SHARED_FROM_OPSET[node.op_type]
        if node.op_type == "Pad":
            return self._pad_shares(node)
        return False

    def root_of(self, tensor):
        """Follow shared-scale ops upwards to the tensor whose scale ORT actually uses."""
        seen = set()
        while tensor not in seen:
            seen.add(tensor)
            node = self.producer.get(tensor)
            if node is None or not self.shares_input_scale(node) or not node.input:
                return tensor
            tensor = node.input[0]
        return tensor

    def constant_inputs(self):
        """
        Float initializers that ORT quantizes with the ACTIVATION type ("constants").

        Mirrors ORT's op handlers: ops without a dedicated QDQ handler quantize every input
        (Add, Mul, Sub, Div, Concat, ...); Where quantizes inputs 1 and 2; Gather its data input;
        the remaining dedicated handlers only input 0. Weights and biases of Conv/Gemm/MatMul and
        normalization ops are not constants (Phase 1 / ORT int32 bias handle them).
        """
        weights = set()
        for node in self.model.graph.node:
            if node.op_type in _WEIGHT_OPS:
                weights.update(i for i in node.input[1:] if i)
        constants = {}
        for node in self.model.graph.node:
            if not self.is_quantized(node) or node.op_type in _WEIGHT_OPS:
                continue
            if node.op_type not in QDQRegistry:
                positions = range(len(node.input))
            elif node.op_type == "Where":
                positions = (1, 2)
            else:
                positions = (0,)
            for index in positions:
                if index >= len(node.input):
                    continue
                name = node.input[index]
                init = self.initializers.get(name)
                if init is None or name in weights or init.data_type not in _FLOAT_TYPES:
                    continue
                constants.setdefault(name, []).append(node.name or node.output[0])
        return constants

    def clamp_for(self, tensor, tensors_range):
        """
        Range / data adjustments ORT applies before computing a scale (``adjust_tensor_ranges``):
          * a tensor read only by a quantized Relu/Clip uses the Relu/Clip OUTPUT range; values the
            activation removes anyway should not count as error either -> also clamp the data;
          * a Softmax output uses the range [0, 1].
        Returns (adjusted range or None, data clamp function or None).
        """
        consumers = self.consumers.get(tensor, [])
        if len(consumers) == 1 and consumers[0].op_type in ("Relu", "Clip") and self.is_quantized(consumers[0]):
            node = consumers[0]
            out_range = _range_of(tensors_range, node.output[0])
            if node.op_type == "Relu":
                return out_range, (lambda x: x.clamp_min(0))
            low, high = self._clip_bounds(node)
            if low is None and high is None:
                return out_range, None
            return out_range, (lambda x, lo=low, hi=high: x.clamp(min=lo, max=hi))
        producer = self.producer.get(tensor)
        if producer is not None and producer.op_type == "Softmax" and self.is_quantized(producer):
            return (0.0, 1.0), None
        return None, None

    def _clip_bounds(self, node):
        if self.opset < 11:
            return _attribute(node, "min", None), _attribute(node, "max", None)
        bounds = []
        for index in (1, 2):
            init = self.initializers.get(node.input[index]) if index < len(node.input) else None
            bounds.append(float(numpy_helper.to_array(init)) if init is not None else None)
        return tuple(bounds)


def activation_constant_names(model, op_types_to_quantize, nodes_to_exclude):
    """Float initializers that share the default activation precision."""
    return _Graph(model, op_types_to_quantize, nodes_to_exclude).constant_inputs().keys()


# =================================================================================================
# Planning: groups, proposals, what has to be measured
# =================================================================================================

def _plan_groups(graph, tensors_range, tensor_overrides, activation_claims, global_qtype, default_quant_type,
                 tensor_bits=None, default_activation_bits=None):
    """
    Build one entry per QMN group (see module docstring). Nothing is decided yet; the returned
    plan says which proposals are already fixed and which candidates must be measured on data.
    """
    global_qmn = global_qtype.get("activations") == "qmn"
    global_rounding = global_qtype.get("qmn_rounding", "mse")
    logical_widths = tensor_bits or {}

    # Every activation tensor ORT may quantize: calibrated tensors plus tensors some layer claims.
    tensors = {name for name in (tensors_range or {}) if name in graph.value_names}
    tensors |= {name for name in activation_claims if name in graph.value_names}

    def qmn_claims(tensor):
        claims = activation_claims.get(tensor, [])
        if not claims:
            # Unowned tensor: the global setting is its only "owner".
            return ([{"node": None, "role": "global", "activations": "qmn", "rounding": global_rounding,
                      "quant_type": _quant_type_name(default_quant_type), "qat_scale": None,
                      "qat_zero_point": None}] if global_qmn else [])
        return [c for c in claims if c["activations"] == "qmn"]

    members = defaultdict(list)
    for tensor in sorted(tensors):
        members[graph.root_of(tensor)].append(tensor)

    plan = {}
    for root, group in members.items():
        if root in graph.initializers:
            continue  # a constant table (e.g. Gather on an initializer): handled as a constant
        claims = {m: qmn_claims(m) for m in group}
        if root not in claims:
            claims[root] = qmn_claims(root)
        if not any(claims.values()):
            continue  # nobody in this group wants QMN: ORT's normal scale_offset path

        # Integer grid of the group = the type ORT will use for the root.
        quant_type = None
        root_override = (tensor_overrides or {}).get(root)
        if root_override and "quant_type" in root_override[0]:
            quant_type = _quant_type_name(root_override[0]["quant_type"])
        if quant_type is None:
            first = next((c for m in [root] + group for c in claims.get(m, [])), None)
            quant_type = first["quant_type"] if first else _quant_type_name(default_quant_type)
        bits, signed = _bits_signed(quant_type)
        if tensor_bits is not None:
            def own_widths(member):
                """Widths some layer asks for this tensor (none for a tensor nobody owns)."""
                widths = {logical_widths[member]} if member in logical_widths else set()
                widths.update(c["logical_bits"] for c in activation_claims.get(member, [])
                              if c.get("logical_bits") is not None and not c.get("provisional"))
                return widths

            # A root nobody owns (e.g. the SiLU output in front of a Split) has no width of its own.
            # With mixed precision the global width would then clash with the layers that read the
            # group, so it follows them when they agree; a real disagreement still raises below.
            follows_members = not own_widths(root)
            bits = logical_widths.get(root, default_activation_bits or bits)
            if follows_members:
                inherited = set().union(*(own_widths(m) for m in group))
                if len(inherited) == 1:
                    bits = next(iter(inherited))
                    # The integer type follows the width: take it from a layer that asks for it.
                    for m in sorted(group):
                        owner = next((c for c in activation_claims.get(m, [])
                                      if c.get("logical_bits") == bits and not c.get("provisional")), None)
                        if owner is not None:
                            quant_type = owner["quant_type"]
                            signed = _bits_signed(quant_type)[1]
                            break
            for member in set(group) | {root}:
                if follows_members or member != root:
                    # Unowned members (e.g. a MaxPool output read only by Add/Concat) have no width
                    # of their own: they simply share the group's scale.
                    required = own_widths(member)
                else:
                    required = {logical_widths.get(member, default_activation_bits or bits)}
                    required.update(c["logical_bits"] for c in activation_claims.get(member, [])
                                    if c.get("logical_bits") is not None and not c.get("provisional"))
                for width in sorted(required):
                    if width != bits and {width, bits} & {2, 16}:
                        raise ValueError(f"QMN shared-scale group {root!r}: {bits}-bit root and "
                                         f"{width}-bit tensor {member!r} require different grids")

        adjusted_range, clamp = graph.clamp_for(root, tensors_range)
        value_range = adjusted_range or _range_of(tensors_range, root)

        proposals = []
        for tensor in [root] + [m for m in group if m != root]:
            for c in claims.get(tensor, []):
                proposal = {"tensor": tensor, "node": c["node"], "role": c["role"],
                            "rounding": c["rounding"], "exponent": None, "window": None}
                learned = c["qat_scale"] is not None and not c.get("qat_zero_point")
                if learned:
                    proposal["source"] = "qat"
                    scale = c["qat_scale"]
                elif value_range is not None:
                    # No learned scale: use the root's calibrated range (members inherit the
                    # root's scale anyway, so their own range does not matter).
                    proposal["source"] = "calibrated" if c["node"] else "global"
                    scale = _base_scale(value_range, bits, signed)
                else:
                    continue  # no learned scale and no range: nothing to propose
                proposal["base_scale"] = float(scale)
                if is_power_of_two([scale]):
                    proposal["exponent"] = int(round(np.log2(scale)))
                elif c["rounding"] == "mse":
                    proposal["window"] = window_exponents(scale)  # decided after the data pass
                else:
                    proposal["exponent"] = pick_exponent(c["rounding"], scale)
                proposals.append(proposal)

        if not proposals:
            logger.warning(f"QMN: tensor '{root}' should be QMN but has neither a learned scale nor a "
                           f"calibrated range; ONNX Runtime will quantize it as scale_offset")
            continue

        # Candidates to measure: every mse window, plus every fixed proposal when they disagree.
        fixed = {p["exponent"] for p in proposals if p["exponent"] is not None}
        pending = [p for p in proposals if p["window"] is not None]
        measure = set()
        if pending or len(fixed) > 1:
            measure = set(fixed)
            for p in pending:
                measure.update(p["window"])

        plan[root] = {
            "root": root, "members": sorted(set(group) | {root}), "quant_type": quant_type,
            "bits": bits, "signed": signed, "range": value_range, "proposals": proposals,
            "measure": sorted(measure), "clamp": clamp,
        }
    return plan


# =================================================================================================
# The data pass: running error totals for every candidate of every root
# =================================================================================================

def _augmented_session(model_path, names, tmp_dir, tag):
    """ORT session on ``model_path`` with ``names`` exposed as extra graph outputs."""
    model = onnx.load(model_path)
    existing = {o.name for o in model.graph.output}
    for name in names:
        if name not in existing:
            # Element type FLOAT, shape unknown: ORT fills in the real shape at run time.
            model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    path = os.path.join(tmp_dir, f"qmn_{tag}.onnx")
    onnx.save(model, path)
    # Optimizers off: ORT's Clip + QuantizeLinear fusion fails on INT4 zero points (4-bit layers).
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    return onnxruntime.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


def collect_error_totals(totals, model_paths, make_reader):
    """
    Feed the calibration data once and update ``totals`` ({tensor: Pow2ErrorTotals}).

    ``model_paths`` is an ordered list of graphs (the fake-quant calibration graph first, then the
    clean graph): each tensor is read from the first graph that contains it, so values are
    "fake-quant aware" whenever possible. Graph inputs are read from the feed directly.
    """
    if not totals:
        return
    sessions = []
    remaining = set(totals)
    with tempfile.TemporaryDirectory(prefix="neutrino_qmn_") as tmp_dir:
        input_names = set()
        for index, path in enumerate(model_paths):
            model = onnx.load(path)
            inputs = {i.name for i in model.graph.input}
            input_names |= inputs
            values = {o for n in model.graph.node for o in n.output}
            found = sorted(n for n in remaining if n in values and n not in inputs)
            if found:
                sessions.append((_augmented_session(path, found, tmp_dir, index), found))
                remaining -= set(found)
        from_feed = sorted(n for n in remaining if n in input_names)
        missing = sorted(remaining - set(from_feed))
        if missing:
            logger.warning(f"QMN: {len(missing)} tensor(s) not found for the error pass, e.g. {missing[0]!r}")

        reader = make_reader()
        while True:
            feed = reader.get_next()
            if feed is None:
                break
            for name in from_feed:
                totals[name].update(torch.from_numpy(np.asarray(feed[name])))
            for session, names in sessions:
                session_feed = {i.name: feed[i.name] for i in session.get_inputs()}
                for name, value in zip(names, session.run(names, session_feed)):
                    totals[name].update(torch.from_numpy(np.asarray(value, dtype=np.float32)))
        del sessions


# =================================================================================================
# Deciding and writing the overrides
# =================================================================================================

def _decide(entry, totals):
    """Resolve pending mse proposals, then the tie. Returns (exponent, tie flag)."""
    for proposal in entry["proposals"]:
        if proposal["window"] is not None:
            proposal["exponent"] = totals.best(proposal["window"])
    exponents = sorted({p["exponent"] for p in entry["proposals"]})
    if len(exponents) == 1:
        return exponents[0], False
    # Several proposals: the one with the lowest measured error on the root's data wins.
    return totals.best(exponents), True


def _constant_plan(graph, global_qtype, default_quant_type, logical_bits=None):
    """Power-of-two overrides for constants (only when the global activations setting is QMN)."""
    if global_qtype.get("activations") != "qmn":
        return {}
    rounding = global_qtype.get("qmn_rounding", "mse")
    bits, signed = _bits_signed(default_quant_type)
    bits = logical_bits if logical_bits is not None else bits
    result = {}
    for name, users in graph.constant_inputs().items():
        values = numpy_helper.to_array(graph.initializers[name]).astype(np.float32)
        base = _base_scale((float(values.min()), float(values.max())), bits, signed) if values.size else 1.0
        totals = None
        if rounding == "mse" and not is_power_of_two([base]):
            # The data is the constant itself, so 'mse' is exact and needs no calibration pass.
            totals = Pow2ErrorTotals(window_exponents(base), bits=bits, signed=signed)
            totals.update(torch.from_numpy(values))
        exponent = (int(round(np.log2(base))) if is_power_of_two([base])
                    else pick_exponent(rounding, base, totals))
        step = 2.0 ** exponent
        qmin, qmax = quant_range(bits, signed)
        restored = np.clip(np.round(values / step), qmin, qmax) * step
        frac_bits, int_bits = qmn_format([step], bits, signed)
        result[name] = {
            "tensor": name, "kind": "constant", "users": users, "quant_type": _quant_type_name(default_quant_type),
            "bits": bits, "signed": signed, "rounding": rounding, "exponent": exponent, "scale": step,
            "frac_bits": frac_bits[0], "int_bits": int_bits[0],
            "max_abs_error": float(np.max(np.abs(restored - values))) if values.size else 0.0,
        }
        if bits in (2, 16):
            result[name]["storage"] = onnx.TensorProto.DataType.Name(QuantType[_quant_type_name(default_quant_type)].tensor_type)
    return result


def apply_qmn_activations_onnx(clean_model_path, calib_model_path, tensors_range, tensor_overrides,
                               activation_claims, global_qtype, default_quant_type,
                               op_types_to_quantize, nodes_to_exclude, make_reader, *,
                               tensor_bits=None, default_activation_bits=None):
    """
    Decide every QMN activation scale and write it into ``tensor_overrides`` (modified in place).

    Args:
        clean_model_path: the preprocessed float graph ORT will quantize.
        calib_model_path: the fake-quant calibration graph (values are fake-quant aware); may equal
            ``clean_model_path`` when there was nothing to fake-quantize.
        tensors_range: calibrated ranges (ORT TensorsData).
        tensor_overrides: processed TensorQuantOverrides (QAT scales, QMN weights) - updated here.
        activation_claims: ownership claims from ``get_override_config_dict``.
        global_qtype: global quantization_type dict (activations, qmn_rounding).
        default_quant_type: ORT activation type used for tensors no layer owns (e.g. QInt8).
        op_types_to_quantize, nodes_to_exclude: the same values passed to ORT.
        make_reader: factory returning a fresh calibration data reader.

    Returns a result dict for verification and the report::

        {"groups": {root: record}, "constants": {name: record},
         "qmn_tensors": set of every QMN activation tensor (all group members),
         "differences": [learned PyTorch scales the ONNX does not use]}
    """
    model = onnx.load(clean_model_path)
    graph = _Graph(model, op_types_to_quantize, nodes_to_exclude)
    plan = _plan_groups(graph, tensors_range, tensor_overrides, activation_claims or {},
                        global_qtype, default_quant_type, tensor_bits, default_activation_bits)

    # One data pass for every root that needs measuring (mse proposals and/or a tie).
    totals = {root: Pow2ErrorTotals(entry["measure"], bits=entry["bits"], signed=entry["signed"],
                                    clamp=entry["clamp"])
              for root, entry in plan.items() if entry["measure"]}
    if totals:
        print(f"  [qmn] Measuring {len(totals)} activation tensor(s) on the calibration data")
        paths = [calib_model_path] if calib_model_path == clean_model_path else [calib_model_path, clean_model_path]
        collect_error_totals(totals, paths, make_reader)

    groups, differences, qmn_tensors = {}, [], set()
    for root, entry in plan.items():
        root_totals = totals.get(root)
        if root_totals is not None and root_totals.count == 0:
            raise RuntimeError(f"QMN: no calibration data reached tensor '{root}', so its scale "
                               f"cannot be measured")
        exponent, tie = _decide(entry, root_totals)
        for member in entry["members"]:
            # The root's override is the one ORT uses; members get the same value so nothing
            # disagrees if ORT ever quantizes one of them on its own.
            tensor_overrides[member] = _override_entry(entry["quant_type"], exponent)
            if tensor_bits is not None:
                tensor_bits[member] = entry["bits"]
            qmn_tensors.add(member)
        frac_bits, int_bits = qmn_format([2.0 ** exponent], entry["bits"], entry["signed"])
        record = {
            "root": root, "members": entry["members"], "quant_type": entry["quant_type"],
            "bits": entry["bits"], "signed": entry["signed"],
            "range": list(entry["range"]) if entry["range"] else None,
            "exponent": exponent, "scale": 2.0 ** exponent,
            "frac_bits": frac_bits[0], "int_bits": int_bits[0], "tie": tie,
            "proposals": [{k: p[k] for k in ("tensor", "node", "role", "source", "rounding", "base_scale",
                                              "exponent")} for p in entry["proposals"]],
        }
        if entry["bits"] in (2, 16):
            record["storage"] = onnx.TensorProto.DataType.Name(QuantType[entry["quant_type"]].tensor_type)
        groups[root] = record
        for p in entry["proposals"]:
            if p["source"] == "qat" and p["exponent"] != exponent:
                differences.append({
                    "tensor": p["tensor"], "node": p["node"], "role": p["role"],
                    "pytorch_scale": 2.0 ** p["exponent"], "onnx_scale": 2.0 ** exponent,
                    "reason": "tie between several consumers" if tie else f"scale shared from '{root}'",
                })

    constants = _constant_plan(graph, global_qtype, default_quant_type,
                               default_activation_bits if tensor_bits is not None else None)
    for name, record in constants.items():
        tensor_overrides[name] = _override_entry(record["quant_type"], record["exponent"])
        if tensor_bits is not None:
            tensor_bits[name] = record["bits"]

    print(f"  [qmn] Activation groups: {len(groups)} ({sum(g['tie'] for g in groups.values())} tie(s)), "
          f"constants: {len(constants)}, PyTorch/ONNX scale differences: {len(differences)}")
    for d in differences:
        logger.info(f"QMN: {d['node']} {d['role']} uses {d['onnx_scale']} in ONNX instead of its "
                    f"learned {d['pytorch_scale']} ({d['reason']})")
    return {"groups": groups, "constants": constants, "qmn_tensors": qmn_tensors, "differences": differences}


# =================================================================================================
# Verification of the final QDQ model
# =================================================================================================

def verify_qmn_activations(model_path, result, clean_model_path=None):
    """
    Check the exported QDQ model against the QMN activation decisions; raise on any violation.

    * every QuantizeLinear of a QMN activation tensor must use a power-of-two scale and zero point 0;
    * every quantized QMN constant (``<name>_quantized`` initializer) likewise;
    * int32 biases are checked for overflow (warning only): with power-of-two scales ORT is told
      not to enlarge the weight scale, so a bias that does not fit int32 is clipped.

    Returns ``(statuses, warnings, pure_shift_nodes)``: per-tensor status ("ok" / "not quantized"),
    warning messages, and the Conv/Gemm/MatMul nodes whose input, weight and output scales are all
    powers of two (their requantization is a pure bit shift on the target).
    """
    model = model_path if isinstance(model_path, onnx.ModelProto) else onnx.load(model_path)
    label = model.graph.name if isinstance(model_path, onnx.ModelProto) else model_path
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    consumers = defaultdict(list)
    producers = {o: n for n in model.graph.node for o in n.output}
    for n in model.graph.node:
        for i in n.input:
            consumers[i].append(n)

    def qparams(node):
        scale = inits.get(node.input[1])
        zero_point = inits.get(node.input[2]) if len(node.input) > 2 and node.input[2] else np.zeros(1)
        return scale, zero_point

    failures, statuses = [], {}
    low_bit = {name: group for group in result.get("groups", {}).values() if group["bits"] in (2, 16)
               for name in group["members"]}
    for name in result["qmn_tensors"]:
        statuses[name] = "not quantized"
    for node in model.graph.node:
        if node.op_type != "QuantizeLinear":
            continue
        name = node.input[0]
        clip = producers.get(name)
        clamp = clip if clip is not None and clip.op_type == "Clip" and "_neutrino_2bit_clip" in name else None
        if clamp is not None:
            name = clamp.input[0]
        # A quantized graph OUTPUT keeps its name after DequantizeLinear; ORT renames the tensor
        # feeding QuantizeLinear to '<output>_QuantizeLinear_Input'. Map it back.
        if name not in result["qmn_tensors"] and name.endswith("_QuantizeLinear_Input"):
            name = name[: -len("_QuantizeLinear_Input")]
        if name not in result["qmn_tensors"]:
            continue
        scale, zero_point = qparams(node)
        if scale is None or not is_power_of_two(scale):
            failures.append(f"activation '{name}': scale {None if scale is None else scale.reshape(-1)[:2].tolist()} "
                            f"is not a power of two")
        elif zero_point is None or np.any(zero_point != 0):
            failures.append(f"activation '{name}': zero point {zero_point.reshape(-1)[:2].tolist()} is not 0")
        elif name in low_bit and low_bit[name]["bits"] == 2:
            qmin, qmax = quant_range(2, low_bit[name]["signed"])
            if (clamp is None or len(clamp.input) != 3 or scale.size != 1 or
                    any(bound not in inits or not np.array_equal(inits[bound], scale.reshape(()) * code)
                        for bound, code in zip(clamp.input[1:], (qmin, qmax)))):
                failures.append(f"activation '{name}': missing or incorrect 2-bit Clip bounds")
            else:
                statuses[name] = "ok"
        else:
            statuses[name] = "ok"

    for name, record in result["constants"].items():
        quantized = f"{name}_quantized"
        dq = next((c for c in consumers.get(quantized, []) if c.op_type == "DequantizeLinear"), None)
        if dq is None:
            statuses[name] = "not quantized"
            continue
        scale, zero_point = qparams(dq)
        if scale is None or not is_power_of_two(scale) or np.any(zero_point != 0):
            failures.append(f"constant '{name}': scale/zero point is not a power of two with zero point 0")
        elif record.get("bits") == 2 and (
            quantized not in inits or np.any((inits[quantized] < quant_range(2, record["signed"])[0]) |
                                             (inits[quantized] > quant_range(2, record["signed"])[1]))
        ):
            failures.append(f"constant '{name}': values exceed the 2-bit code range")
        else:
            statuses[name] = "ok"

    if failures:
        raise RuntimeError(f"QMN activation check failed for {label}:\n  " + "\n  ".join(failures))

    warnings = _check_bias_overflow(model, inits, clean_model_path)
    pure_shift = _pure_shift_nodes(model, inits, producers, consumers)
    ok = sum(1 for s in statuses.values() if s == "ok")
    print(f"  QMN activation check passed: {ok} tensor(s)/constant(s); "
          f"{len(pure_shift)} node(s) requantize with a pure shift")
    for warning in warnings:
        print(f"WARNING: {warning}")
    return statuses, warnings, pure_shift


def _check_bias_overflow(model, inits, clean_model_path):
    """int32 biases that hit the int32 limits (they were clipped when quantized)."""
    if clean_model_path is None or not os.path.exists(clean_model_path):
        return []
    floats = {i.name: numpy_helper.to_array(i) for i in onnx.load(clean_model_path).graph.initializer}
    limit = np.iinfo(np.int32).max
    warnings = []
    for node in model.graph.node:
        if node.op_type != "DequantizeLinear":
            continue
        quantized = inits.get(node.input[0])
        if quantized is None or quantized.dtype != np.int32 or not node.input[0].endswith("_quantized"):
            continue
        original = floats.get(node.input[0][: -len("_quantized")])
        if original is not None and np.any(np.abs(quantized.astype(np.int64)) >= limit):
            warnings.append(f"bias '{node.input[0][: -len('_quantized')]}' overflows int32 and was clipped "
                            f"(input scale x weight scale is too small for it)")
    return warnings


def _pure_shift_nodes(model, inits, producers, consumers):
    def dq_scale(tensor):
        node = producers.get(tensor)
        return inits.get(node.input[1]) if node is not None and node.op_type == "DequantizeLinear" else None

    result = []
    for node in model.graph.node:
        if node.op_type not in ("Conv", "Gemm", "MatMul") or len(node.input) < 2:
            continue
        x_scale, w_scale = dq_scale(node.input[0]), dq_scale(node.input[1])
        following = list(consumers.get(node.output[0], []))
        following.extend(q for c in following[:] if c.op_type == "Clip" and "_neutrino_2bit_clip" in c.output[0]
                         for q in consumers.get(c.output[0], []))
        q_out = next((c for c in following if c.op_type == "QuantizeLinear"), None)
        y_scale = inits.get(q_out.input[1]) if q_out is not None else None
        if all(s is not None and is_power_of_two(s) for s in (x_scale, w_scale, y_scale)):
            result.append(node.name or node.output[0])
    return result
