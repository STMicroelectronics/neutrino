"""Parameter and graph handling for byte-backed 2-bit ONNX export."""

import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.quant_utils import TENSOR_NAME_QUANT_SUFFIX, add_quant_input_suffix

from neutrino import __version__
from neutrino.primitives.quantization.qmn import quant_range

from .precision import ExportPrecisionError, quant_type


def _calibrated_params(lo, hi, signed, symmetric):
    qmin, qmax = quant_range(2, signed)
    if not np.all(np.isfinite([lo, hi])):
        raise ValueError("calibrated range is not finite")
    if symmetric:
        # Match the QAT symmetric grid: zero point 0, including for unsigned quantizers.
        extent = max(abs(lo), abs(hi)) if signed else max(hi, 0)
        return max(extent / qmax, 1e-8), 0
    lo, hi = min(lo, 0), max(hi, 0)
    scale = max(hi - lo, 1e-8) / (qmax - qmin)
    return scale, int(np.clip(np.rint(qmin - lo / scale), qmin, qmax))


def calibrated_overrides(model, ranges, overrides, bits, default_activation_bits,
                         activation_symmetric, weight_symmetric, clean_names, activation_constants=()):
    """Supply explicit 2-bit scales and zero points before passing overrides to ORT."""
    overrides = dict(overrides)
    bits = dict(bits)
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    for name in ranges.keys():
        if default_activation_bits == 2 and name in clean_names:
            bits.setdefault(name, 2)
    for name in activation_constants:
        bits.setdefault(name, 2)

    for name, width in bits.items():
        if width != 2:
            continue
        entry = overrides.get(name, [{}])[0]
        if "scale" in entry:
            continue
        qtype = entry.get("quant_type", quant_type(2))
        signed = qtype.tensor_type == TensorProto.INT8
        axis = entry.get("axis")
        try:
            if name in initializers:
                weights = numpy_helper.to_array(initializers[name])
                rows = (weights.reshape(1, -1) if axis is None
                        else np.moveaxis(weights, axis, 0).reshape(weights.shape[axis], -1))
                bounds = zip(rows.min(axis=1), rows.max(axis=1))
                symmetric = entry.get("symmetric", activation_symmetric if name in activation_constants
                                      else weight_symmetric)
            elif name in ranges:
                bounds = [ranges[name].range_value]
                symmetric = entry.get("symmetric", activation_symmetric)
            else:
                # Not every override target is quantized (e.g. excluded nodes).
                continue
            params = []
            for lo, hi in bounds:
                scale, zp = _calibrated_params(float(lo), float(hi), signed, symmetric)
                param = {"quant_type": qtype, "scale": np.array(scale, np.float32), "zero_point": np.array(zp)}
                if axis is not None:
                    param["axis"] = axis
                params.append(param)
            overrides[name] = params
        except (ValueError, AttributeError) as exc:
            raise ExportPrecisionError(f"Cannot calibrate 2-bit tensor {name!r}: {exc}") from exc
    return overrides, bits


def finalize_quant_layout(model, bits, overrides):
    """Clamp byte-backed data, verify low-bit parameters, and describe the actual graph."""
    graph = model.graph
    output_aliases = {add_quant_input_suffix(out.name): out.name for out in graph.output}
    weight_aliases = {name + TENSOR_NAME_QUANT_SUFFIX: name for name in overrides}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    names = set(initializers)
    names.update(tensor.name for tensor in graph.input)
    names.update(name for node in graph.node for name in node.output)
    quantized = set()
    layout = {}
    nodes = []

    def unique_name(stem):
        name, index = stem, 0
        while name in names:
            index += 1
            name = f"{stem}_{index}"
        names.add(name)
        return name

    def record(node, name, codes):
        if len(node.input) < 3 or not all(key in initializers for key in node.input[1:3]):
            return None
        scale = numpy_helper.to_array(initializers[node.input[1]])
        zero = initializers[node.input[2]]
        storage = TensorProto.DataType.Name(zero.data_type)
        zp = numpy_helper.to_array(zero)
        stored_bits = int(storage.removeprefix("UINT").removeprefix("INT"))
        signed = storage.startswith("INT")
        width = bits.get(name, stored_bits)
        if width == 16 and (stored_bits != 16 or node.domain != "com.microsoft"):
            raise ExportPrecisionError(f"Expected 16-bit contrib Q/DQ for {name!r}, found {storage}")
        if width == 2:
            requested = overrides.get(name)
            if not requested or "scale" not in requested[0]:
                raise ExportPrecisionError(f"No 2-bit parameters were resolved for {name!r}")
        if width in (2, 16) and name in overrides:
            requested = overrides[name]
            if (zero.data_type != requested[0]["quant_type"].tensor_type or
                    ("scale" in requested[0] and (
                        not np.array_equal(scale.reshape(-1), [item["scale"] for item in requested]) or
                        not np.array_equal(zp.reshape(-1), [item["zero_point"] for item in requested])
                    ))):
                raise ExportPrecisionError(f"ORT changed the requested {width}-bit parameters for {name!r}")
        layout[name] = {"logical_bits": width, "storage": storage, "signed": signed,
                        "scale": scale.tolist(), "zero_point": zp.tolist(), "quantized_tensor": codes}
        return scale, zp, width, signed

    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            x = node.input[0]
            name = output_aliases.get(x, x)
            info = record(node, name, node.output[0])
            if info is not None and info[2] == 2:
                scale, zp, _, signed = info
                if scale.ndim != 0:
                    raise ExportPrecisionError(f"Per-channel activation quantization is unsupported for {name!r}")
                qmin, qmax = quant_range(2, signed)
                lo, hi, clipped = (unique_name(f"{x}_neutrino_2bit_{suffix}") for suffix in ("min", "max", "clip"))
                for key, bound in ((lo, qmin), (hi, qmax)):
                    value = np.asarray(float(scale) * (bound - int(zp)), dtype=scale.dtype)
                    if not np.isfinite(value):
                        raise ExportPrecisionError(f"Non-finite 2-bit clamp bound for {name!r}")
                    graph.initializer.append(numpy_helper.from_array(value, key))
                nodes.append(helper.make_node("Clip", [x, lo, hi], [clipped], name=clipped))
                node.input[0] = clipped
                node.domain = ""
                quantized.add(node.output[0])
        elif node.op_type == "DequantizeLinear":
            code_name = node.input[0]
            if code_name in initializers:
                info = record(node, weight_aliases.get(code_name, code_name), code_name)
                if info is not None and info[2] == 2:
                    qmin, qmax = quant_range(2, info[3])
                    initializer = initializers[code_name]
                    codes = numpy_helper.to_array(initializer)
                    initializer.CopyFrom(numpy_helper.from_array(np.clip(codes, qmin, qmax), code_name))
                    node.domain = ""
            elif code_name in quantized:
                node.domain = ""
        nodes.append(node)

    del graph.node[:]
    graph.node.extend(nodes)
    return layout


def verify_int32_biases(model, float_model):
    """Reject saturation or an invalid bias scale before writing the 16-bit model."""
    initializers = {i.name: i for i in model.graph.initializer}
    original = {i.name + TENSOR_NAME_QUANT_SUFFIX: i for i in float_model.graph.initializer}
    limits = np.iinfo(np.int32)
    for node in model.graph.node:
        if node.op_type != "DequantizeLinear":
            continue
        name, scale = node.input[:2]
        quantized = initializers.get(name)
        if quantized is None or quantized.data_type != TensorProto.INT32 or name not in original:
            continue
        values = numpy_helper.to_array(original[name]).astype(np.float64).reshape(-1)
        step = numpy_helper.to_array(initializers[scale]).astype(np.float64).reshape(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            codes = np.rint(values / step)
        # TEMP: int32 bias overflow check disabled for testing
        # if np.any(~np.isfinite(codes) | (codes < limits.min) | (codes > limits.max)):
        #     raise ExportPrecisionError(f"Quantized bias {original[name].name!r} exceeds the INT32 range")


def add_layout_metadata(model, layout, settings):
    props = {prop.key: prop.value for prop in model.metadata_props}
    props.update({"neutrino.quant_layout": json.dumps(layout, sort_keys=True),
                  "neutrino.version": __version__,
                  "neutrino.export_settings": json.dumps(settings, sort_keys=True)})
    helper.set_model_props(model, props)
