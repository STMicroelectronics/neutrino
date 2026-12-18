###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################


from pathlib import Path
import tempfile
import os
import time
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime


from onnxruntime.quantization.calibrate import create_calibrator
from onnxruntime.quantization.qdq_quantizer import QDQQuantizer
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer

from onnxruntime.quantization import (
    QuantFormat,
    QuantType,
    CalibrationMethod,
    quantize_static,
)
from .data_reader import DataReader, load_numpy_samples
from .get_override_config import get_override_config_dict, load_layer_configs
from .precision import ExportPrecisionError, logical_width, quant_type
from .qmn_activations import activation_constant_names, apply_qmn_activations_onnx, verify_qmn_activations
from .two_bit import add_layout_metadata, calibrated_overrides, finalize_quant_layout, verify_int32_biases
from neutrino.primitives.quantization.qmn import is_power_of_two, qmn_format


def _ensure_ort_int4_types():
    """
    Let ONNX Runtime 1.20 quantize weights to INT4 / UINT4 with onnx >= 1.18.

    ONNX Runtime takes the numpy types of 4-bit values from ``onnx.reference.custom_element_types``,
    which newer onnx releases no longer have. It then falls back to ``int4 = None``: quantized weights
    come out as float64 and quantization stops with "Quantized weights ... must be 8-bit before packing
    as 4-bit values". Its tables also lack the symmetric 4-bit ranges, which symmetric weights need.
    Here the 4-bit types are int8 / uint8 holding values in the 4-bit range, which is what ONNX Runtime
    packs (``pack_bytes_to_4bit``). Does nothing when ONNX Runtime found its own types.
    """
    from onnxruntime.quantization import quant_utils

    if getattr(quant_utils, 'int4', None) is not None:
        return
    int8, uint8 = np.dtype('int8'), np.dtype('uint8')
    quant_utils.int4, quant_utils.uint4 = int8, uint8
    quant_utils.ONNX_TYPE_TO_NP_TYPE[TensorProto.INT4] = int8
    quant_utils.ONNX_TYPE_TO_NP_TYPE[TensorProto.UINT4] = uint8
    int4_ranges = [
        (quant_utils.ONNX_INT_TYPE_RANGE, (-8, 7), (0, 15)),
        (quant_utils.ONNX_INT_TYPE_SYMMETRIC_RANGE, (-7, 7), (0, 14)),
        (quant_utils.ONNX_INT_TYPE_REDUCED_RANGE, (-4, 3), (0, 7)),
    ]
    for table, (int_low, int_high), (uint_low, uint_high) in int4_ranges:
        table[TensorProto.INT4] = (np.array(int_low, dtype=int8), np.array(int_high, dtype=int8))
        table[TensorProto.UINT4] = (np.array(uint_low, dtype=uint8), np.array(uint_high, dtype=uint8))


_ensure_ort_int4_types()


# =============================================================================
# Time-Series Calibration Data Reader
# =============================================================================

class NumpyDataReader:
    """
    Calibration data reader for time-series stored as a single .npy file
    of shape (N, c_in, seq_len).

    Usage:
        dr = NumpyDataReader("./calib_npy/", "model.onnx")
    """

    def __init__(self, calib_dir: str, model_path: str):
        session = onnxruntime.InferenceSession(
            model_path, providers=['CPUExecutionProvider']
        )
        model_input = session.get_inputs()[0]
        self.input_name = model_input.name

        # The file layouts (one calib_data.npy or many .npy files) are handled by the shared
        # loader, which the PyTorch QMN activation pass also uses, so both see the same samples.
        self.samples = load_numpy_samples(calib_dir)
        if len(model_input.shape) == 2:
            # The numpy loader assumes a channel dimension, which a batched Linear input lacks.
            self.samples = [sample[:, 0, :] if sample.ndim == 3 and sample.shape[1] == 1 else sample
                            for sample in self.samples]
        print(f"NumpyDataReader: loaded {len(self.samples)} samples from {calib_dir}")
        self._idx = 0

    def get_next(self):
        if self._idx >= len(self.samples):
            return None
        sample = {self.input_name: self.samples[self._idx]}
        self._idx += 1
        return sample

    def rewind(self):
        self._idx = 0


def save_timeseries_calibration_data(X: np.ndarray, calib_dir: str, num_samples: int = 128):
    """
    Save a subset of time-series samples as individual .npy files for calibration.

    Args:
        X: Array of shape (N, c_in, seq_len).
        calib_dir: Directory to write .npy files into.
        num_samples: How many samples to save (randomly chosen).
    """
    os.makedirs(calib_dir, exist_ok=True)
    idx = np.random.choice(len(X), size=min(num_samples, len(X)), replace=False)
    for i, j in enumerate(idx):
        np.save(os.path.join(calib_dir, f"calib_{i:04d}.npy"), X[j])
    print(f"Saved {len(idx)} calibration samples to {calib_dir}")


# =============================================================================
# Helpers
# =============================================================================

def _get_input_shape_from_onnx(model_path):
    """Extract the first input tensor's shape from an ONNX model.

    Returns the shape tuple if all dimensions are static (concrete values).
    Returns None if any dimension is dynamic (0 or symbolic), so callers
    can fall back to a known-good shape (e.g. from img_size config).
    """
    model = onnx.load(model_path)
    input_tensor = model.graph.input[0]
    dims = input_tensor.type.tensor_type.shape.dim
    shape = []
    for d in dims:
        if d.dim_value > 0:
            shape.append(d.dim_value)
        else:
            # Dynamic dimension found — cannot reliably construct input
            return None
    return tuple(shape)


def _is_timeseries_calib_dir(calib_dir: str) -> bool:
    """Return True if the calibration directory contains .npy files."""
    return any(f.endswith('.npy') for f in os.listdir(calib_dir))


def _resolve_calibrate_method(calibrate_method):
    """
    Normalize a user-supplied calibrate_method (string or CalibrationMethod)
    into a CalibrationMethod enum value.

    Accepted strings (case-insensitive): "MinMax", "Entropy", "Percentile",
    "Distribution".
    """
    if isinstance(calibrate_method, CalibrationMethod):
        return calibrate_method

    if calibrate_method is None:
        return CalibrationMethod.MinMax

    mapping = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
        "distribution": CalibrationMethod.Distribution,
    }
    key = str(calibrate_method).strip().lower()
    if key not in mapping:
        supported = 'MinMax, Entropy, Percentile, Distribution'
        raise ValueError(
            f"Unknown calibrate_method {calibrate_method!r}; expected one of: {supported}"
        )
    return mapping[key]


# ONNX Runtime graph rewrites that mishandle 4-bit QuantizeLinear nodes (checked up to ORT main,
# 2026-10): "ClipQuantRewrite" throws "Unexpected data type for QuantizeLinear input
# y_zero_point of 22/21" when a Clip feeds an INT4/UINT4 QuantizeLinear, so the session cannot be
# created; "ReluQuantRewrite" only recognises 8/16-bit zero points and silently DELETES a Relu that
# feeds an INT4/UINT4 QuantizeLinear, so negative values are no longer clipped. Disabling only
# these two rewrites keeps every other optimization and gives the same results as running the
# model without any optimization.
ORT_INT4_UNSAFE_REWRITES = ("ClipQuantRewrite", "ReluQuantRewrite")


def int4_activation_rewrite_hazards(model_path):
    """
    Clip/Relu nodes whose only consumer is a 4-bit QuantizeLinear, as ``[(op_type, node name)]``.

    A quantized model containing any of them must be loaded in ONNX Runtime with
    ``disabled_optimizers=ORT_INT4_UNSAFE_REWRITES`` (see above). They appear when a Clip/Relu is
    kept in front of a 4-bit activation, e.g. QMN activations (zero point 0 cannot replace the
    clipping) or ``ActivationSymmetric: true``.
    """
    model = model_path if isinstance(model_path, onnx.ModelProto) else onnx.load(model_path)
    four_bit = {TensorProto.INT4, TensorProto.UINT4}
    zero_point_types = {i.name: i.data_type for i in model.graph.initializer}
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    hazards = []
    for node in model.graph.node:
        if node.op_type not in ("Clip", "Relu"):
            continue
        users = consumers.get(node.output[0], [])
        if (len(users) == 1 and users[0].op_type == "QuantizeLinear" and len(users[0].input) > 2
                and zero_point_types.get(users[0].input[2]) in four_bit):
            hazards.append((node.op_type, node.name or node.output[0]))
    return hazards


def ort_session_kwargs(model_path):
    """Extra ``onnxruntime.InferenceSession`` kwargs needed to load ``model_path`` correctly."""
    try:
        hazards = int4_activation_rewrite_hazards(model_path)
    except Exception:  # pylint: disable=broad-exception-caught
        return {}  # unreadable here: let InferenceSession report the real problem
    if hazards:
        return {"disabled_optimizers": list(ORT_INT4_UNSAFE_REWRITES)}
    return {}


def _verify_16bit_cpu(model):
    """Reject integer compute on 16-bit operands; this CPU export is Q/DQ with float compute."""
    integer_ops = {"QLinearConv", "ConvInteger", "QGemm", "QLinearMatMul", "MatMulInteger"}
    wide_types = {TensorProto.INT16, TensorProto.UINT16}
    with tempfile.TemporaryDirectory(prefix="neutrino-cpu-qdq-") as directory:
        path = os.path.join(directory, "optimized.onnx")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.optimized_model_filepath = path
        kwargs = ({"disabled_optimizers": list(ORT_INT4_UNSAFE_REWRITES)}
                  if int4_activation_rewrite_hazards(model) else {})
        onnxruntime.InferenceSession(model.SerializeToString(), options,
                                     providers=["CPUExecutionProvider"], **kwargs)
        optimized = onnx.load(path, load_external_data=False)

    graph = optimized.graph
    wide = {i.name for i in graph.initializer if i.data_type in wide_types}
    wide.update(v.name for v in (*graph.input, *graph.value_info) if v.type.tensor_type.elem_type in wide_types)
    for node in graph.node:
        if node.op_type == "QuantizeLinear" and len(node.input) > 2 and node.input[2] in wide:
            wide.update(node.output)
        if node.op_type in {"Identity", "Reshape", "Transpose"} and node.input[0] in wide:
            wide.update(node.output)
        if node.op_type in integer_ops and wide.intersection(node.input):
            raise ExportPrecisionError(
                f"CPU optimization selected {node.op_type} for {node.name!r} with 16-bit operands; "
                "integer accumulator safety is not supported"
            )


def benchmark(model_path, input_shape):
    """
    Benchmark ONNX model inference speed.

    Args:
        model_path: Path to ONNX model.
        input_shape: Input shape as a tuple, e.g.:
                     - Images:      (1, 3, 224, 224)
                     - Time-series: (1, 1, 140)
                     - Legacy int:  320  (treated as (1, 3, 320, 320))
    """
    try:
        # Resolve input shape from the ONNX model if not a proper tuple
        if isinstance(input_shape, (int, float)):
            input_shape = _get_input_shape_from_onnx(model_path)
        if input_shape is None:
            print("Skipping benchmark: model has dynamic input dimensions")
            return

        session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'],
                                               **ort_session_kwargs(model_path))
        input_name = session.get_inputs()[0].name

        total = 0.0
        runs = 10
        input_data = np.zeros(input_shape, np.float32)

        # Warmup
        _ = session.run([], {input_name: input_data})

        for _ in range(runs):
            start = time.perf_counter()
            _ = session.run([], {input_name: input_data})
            end = (time.perf_counter() - start) * 1000
            total += end

        print(f"Avg inference time: {total/runs:.2f}ms")
    except Exception as e:
        print(f"Benchmark failed: {e}")


def validate_scale_value(scale_val, tensor_name):
    """Validate and fix scale values."""
    if scale_val is None:
        return None, f"{tensor_name}: scale is None"

    if isinstance(scale_val, list):
        scale_arr = np.array(scale_val, dtype=np.float32)
    elif isinstance(scale_val, np.ndarray):
        scale_arr = scale_val.astype(np.float32)
    else:
        scale_arr = np.array([scale_val], dtype=np.float32)

    issues = []

    if np.any(np.isnan(scale_arr)):
        issues.append("contains NaN")
        scale_arr = np.nan_to_num(scale_arr, nan=1e-7)

    if np.any(np.isinf(scale_arr)):
        issues.append("contains Inf")
        scale_arr = np.nan_to_num(scale_arr, posinf=1e7, neginf=1e-7)

    if np.any(scale_arr <= 0):
        issues.append(f"contains non-positive values (min={scale_arr.min()})")
        scale_arr = np.abs(scale_arr)
        scale_arr = np.where(scale_arr < 1e-10, 1e-7, scale_arr)

    if issues:
        print(f"WARNING: {tensor_name}: {', '.join(issues)} -> fixed")

    return scale_arr, None


# Ops whose fake-quant we want to "bake in" during calibration.
_LEARNABLE_OPS = ("Conv", "ConvTranspose", "Gemm", "MatMul")

# Same mapping quantize_static uses internally: extra_options key -> calibrator kwarg.
# Only these are forwarded to the calibrator; TensorQuantOverrides is NOT among them.
_CALIB_KEY_MAP = [
    ("CalibTensorRangeSymmetric", "symmetric"),
    ("CalibMovingAverage", "moving_average"),
    ("CalibMovingAverageConstant", "averaging_constant"),
    ("CalibMaxIntermediateOutputs", "max_intermediate_outputs"),
    ("CalibPercentile", "percentile"),
]


def _extract_calib_options(extra_options):
    """Forward only calibration-relevant keys to the calibrator (mirrors quantize_static)."""
    return {kw: extra_options[name] for (name, kw) in _CALIB_KEY_MAP if name in extra_options}


def _learnable_tensor_names(model_path, learnable_ops, nodes_to_exclude=()):
    """Return (present_op_types, set_of_tensor_names) touched by learnable ops."""
    m = onnx.load(model_path)
    present = set()
    tensors = set()
    for node in m.graph.node:
        if node.op_type in learnable_ops and node.name not in nodes_to_exclude:
            present.add(node.op_type)
            tensors.update(node.input)
            tensors.update(node.output)
    return present, tensors


def _build_fakequant_calib_graph(clean_model_path, make_reader, tensor_overrides,
                                 per_channel, a_quant_type, w_quant_type,
                                 calibrate_method_enum, base_extra_options,
                                 reduce_range, out_path, *, nodes_to_exclude=()):
    """
    Produce a graph identical to the clean model except that the learnable ops
    (Conv/Gemm/MatMul) carry QDQ pairs using the QAT override scales. Running
    calibration on THIS graph makes every downstream (non-overridden) op's range
    fake-quant-aware, while keeping tensor names aligned with the clean graph.

    Returns out_path on success, or None if there is nothing to fake-quantize.
    """
    present_ops, learnable_tensors = _learnable_tensor_names(
        clean_model_path, _LEARNABLE_OPS, set(nodes_to_exclude),
    )
    if not present_ops:
        print("  [fq-calib] No Conv/Gemm/MatMul in graph; skipping fake-quant calibration.")
        return None

    # Scope overrides to just the learnable-op tensors for this partial pass.
    scoped = {t: v for t, v in tensor_overrides.items() if t in learnable_tensors}

    fq_extra = dict(base_extra_options)
    # This throwaway graph must stay structurally close to the clean graph:
    for k in ("SmoothQuant", "SmoothQuantAlpha", "SmoothQuantFolding"):
        fq_extra.pop(k, None)
    if scoped:
        fq_extra["TensorQuantOverrides"] = scoped
    else:
        fq_extra.pop("TensorQuantOverrides", None)

    print(f"  [fq-calib] Building fake-quant calibration graph "
          f"(QDQ on {sorted(present_ops)}, {len(scoped)} scoped overrides)")
    quantize_static(
        clean_model_path,
        out_path,
        make_reader(),                       # fresh reader for this pass
        op_types_to_quantize=sorted(present_ops),
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        activation_type=a_quant_type,
        weight_type=w_quant_type,
        calibrate_method=calibrate_method_enum,
        extra_options=fq_extra,
        reduce_range=reduce_range,
        nodes_to_exclude=list(nodes_to_exclude),
    )
    return out_path


def _calibrate_ranges(calib_model_path, op_types_to_quantize, data_reader,
                      calibrate_method_enum, calib_extra_options,
                      use_external_data_format=False):
    """Run ORT calibration on calib_model_path and return the TensorsData ranges."""
    with tempfile.TemporaryDirectory(prefix="ort.fqcalib.") as tmp:
        calibrator = create_calibrator(
            Path(calib_model_path),
            op_types_to_quantize,
            augmented_model_path=os.path.join(tmp, "augmented_model.onnx"),
            calibrate_method=calibrate_method_enum,
            use_external_data_format=use_external_data_format,
            extra_options=calib_extra_options,
        )
        calibrator.collect_data(data_reader)
        tensors_range = calibrator.compute_data()
        del calibrator
    return tensors_range


from onnxruntime.quantization.calibrate import TensorData


def _add_missing_input_ranges(tensors_range, reader_factory, model_path):
    session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_names = [i.name for i in session.get_inputs()]

    # Detect how existing entries are stored so we match the type.
    sample_td = next(iter(tensors_range.data.values()), None)
    store_as_tuple = isinstance(sample_td, tuple)

    for input_name in input_names:
        if input_name in tensors_range:          # __contains__ via __iter__ — fine
            continue

        lo = None
        hi = None
        reader = reader_factory()                # fresh reader; no rewind assumptions
        while True:
            sample = reader.get_next()
            if sample is None:
                break
            if input_name not in sample:
                continue
            x = sample[input_name]
            xmin = float(np.min(x))
            xmax = float(np.max(x))
            lo = xmin if lo is None else min(lo, xmin)
            hi = xmax if hi is None else max(hi, xmax)

        if lo is None:
            raise RuntimeError(f"Could not infer range for missing input tensor: {input_name}")

        lo = np.float32(lo)
        hi = np.float32(hi)

        # Bypass TensorsData.__setitem__, which refuses brand-new keys.
        if store_as_tuple:
            tensors_range.data[input_name] = (lo, hi)
        else:
            tensors_range.data[input_name] = TensorData(lowest=lo, highest=hi)

        print(f"Added missing input range for {input_name}: [{float(lo)}, {float(hi)}]")

    return tensors_range

def _add_missing_output_ranges(tensors_range, reader_factory, model_path):
    # The fake-quant calibration graph may hold INT4 QuantizeLinear nodes, which ORT's Clip +
    # QuantizeLinear fusion cannot read; ORT's own calibrator disables the optimizers as well.
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(model_path, sess_options=options, providers=['CPUExecutionProvider'])
    input_names  = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]
    missing = [o for o in output_names if o not in tensors_range]
    if not missing:
        return tensors_range

    store_as_tuple = isinstance(next(iter(tensors_range.data.values()), None), tuple)
    lo = {o: None for o in missing}; hi = {o: None for o in missing}
    reader = reader_factory()
    while True:
        sample = reader.get_next()
        if sample is None:
            break
        feeds = {k: v for k, v in sample.items() if k in input_names}
        for name, arr in zip(missing, session.run(missing, feeds)):
            amn, amx = float(np.min(arr)), float(np.max(arr))
            lo[name] = amn if lo[name] is None else min(lo[name], amn)
            hi[name] = amx if hi[name] is None else max(hi[name], amx)

    for name in missing:
        if lo[name] is None:
            continue
        l, h = np.float32(lo[name]), np.float32(hi[name])
        tensors_range.data[name] = (l, h) if store_as_tuple else TensorData(lowest=l, highest=h)
        print(f"Added missing output range for {name}: [{float(l)}, {float(h)}]")
    return tensors_range

def _keep_float_rnn_biases(quantized_path, float_path):
    """
    Put the FP32 biases back on ONNX LSTM / GRU / RNN nodes.

    ONNX Runtime has no QDQ handler for these ops, so it quantizes every float input like an 8-bit
    activation, the bias B included. QAT keeps these biases in FP32, and ONNX Runtime runs the
    recurrent op in float anyway, so an 8-bit bias only adds rounding error that QAT never saw.
    """
    if not os.path.exists(quantized_path):
        return
    model = onnx.load(quantized_path)
    float_model = onnx.load(float_path)
    float_inits = {init.name: init for init in float_model.graph.initializer}
    float_bias = {node.name: node.input[3] for node in float_model.graph.node
                  if node.op_type in ("LSTM", "GRU", "RNN") and len(node.input) > 3 and node.input[3]}
    producers = {out: node for node in model.graph.node for out in node.output}
    existing = {init.name for init in model.graph.initializer}
    restored = []
    for node in model.graph.node:
        bias_name = float_bias.get(node.name)
        if node.op_type not in ("LSTM", "GRU", "RNN") or bias_name not in float_inits or len(node.input) < 4:
            continue
        dq = producers.get(node.input[3])
        if dq is None or dq.op_type != "DequantizeLinear":
            continue
        name = bias_name if bias_name not in existing else f"{node.name}_B_float"
        if name not in existing:
            init = onnx.TensorProto()
            init.CopyFrom(float_inits[bias_name])
            init.name = name
            model.graph.initializer.append(init)
            existing.add(name)
        node.input[3] = name
        restored.append(node.name)
    if not restored:
        return
    # Drop the bias DequantizeLinear nodes and their quantized initializers once nothing reads them.
    used = {i for node in model.graph.node for i in node.input} | {o.name for o in model.graph.output}
    dead = [n for n in model.graph.node if n.op_type == "DequantizeLinear" and n.output[0] not in used]
    for n in dead:
        model.graph.node.remove(n)
    used = {i for node in model.graph.node for i in node.input}
    for init in [i for i in model.graph.initializer if i.name not in used]:
        model.graph.initializer.remove(init)
    onnx.save(model, quantized_path)
    print(f"  Kept FP32 biases on {len(restored)} recurrent node(s): {restored}")


def export_quantized_onnx(original_model,
                          model_with_qdq=None,
                          output_path="model_quantized.onnx",
                          w_quant_bits=8,
                          a_quant_bits=8,
                          input_shape=None,
                          img_size=320,
                          calib_dataset_path="./calib_images/",
                          per_channel=False,
                          data_source="coco",
                          activation_symmetric=True,
                          weight_symmetric=True,
                          mean=None,
                          std=None,
                          layer_map_path=None,
                          nodes_to_exclude=None,
                          skip_override_nodes=None,
                          op_types_to_quantize=None,
                          calibrate_method="MinMax",
                          calib_moving_average=False,
                          calib_moving_average_constant=0.01,
                          smooth_quant=False,
                          smooth_quant_alpha=0.5,
                          smooth_quant_folding=True,
                          reduce_range=False,
                          fakequant_calibration=False,     # <-- NEW: toggle fake-quant-aware calibration
                          quantization_type=None,
                          activation_scopes=None):
    """
    Export quantized ONNX model with PTQ or QAT scales.

    Supports both image and time-series inputs. Pass ``input_shape`` as a tuple
    for explicit control, e.g. ``(1, 1, 140)`` for time-series or
    ``(1, 3, 224, 224)`` for images. If omitted, ``img_size`` is used as a
    legacy fallback for square-image models.

    Calibration data is auto-detected:
    - ``.npy`` files in ``calib_dataset_path``  → :class:`NumpyDataReader`
      (time-series / any numpy array)
    - Image files (``.jpg``, ``.png``, …)       → original :class:`DataReader`

    Args:
        original_model: Path to original ONNX model.
        model_with_qdq: Path to QAT model with QDQ nodes (None for pure PTQ).
        output_path: Output path for quantized model.
        w_quant_bits: Weight quantization bits (2, 4, 8 or 16; 2 uses byte storage).
        a_quant_bits: Activation quantization bits (2, 4, 8 or 16; 2 uses byte storage).
        input_shape: Input shape tuple for benchmarking, e.g. (1, 1, 140).
                     Falls back to (1, 3, img_size, img_size) if not set.
        img_size: Legacy image size (used only when input_shape is None).
        calib_dataset_path: Path to calibration data (.npy or image files).
        per_channel: Whether to use per-channel quantization.
        data_source: Image preprocessing type ("coco", "imagenet") — ignored
                     for .npy calibration.
        activation_symmetric: Use symmetric activation quantization.
        weight_symmetric: Use symmetric weight quantization.
        mean: Custom normalization mean (image DataReader only).
        std: Custom normalization std (image DataReader only).
        layer_map_path: Path to per-layer bitwidth mapping.
        nodes_to_exclude: List of node names to exclude from quantization.
        skip_override_nodes: ONNX nodes (from ``skip_modules``) that take no QAT scales: they stay
            quantized, but are calibrated like PTQ.
        op_types_to_quantize: Optional explicit list of op types to quantize.
                     If None, auto-detected from all unique op types present
                     in the (preprocessed) graph.
        calibrate_method: Calibration method, one of "MinMax", "Entropy",
                     "Percentile", "Distribution" (string, case-insensitive)
                     or an ``onnxruntime.quantization.CalibrationMethod``
                     value directly. Default "MinMax".
        calib_moving_average: If True, compute the moving average of the
                     minimum and maximum values instead of the global
                     min/max (only meaningful with calibrate_method="MinMax").
                     Maps to extra_options["CalibMovingAverage"].
        calib_moving_average_constant: Smoothing constant used when
                     ``calib_moving_average`` is True. Maps to
                     extra_options["CalibMovingAverageConstant"]. Default 0.01.
        smooth_quant: If True, enable SmoothQuant to migrate quantization
                     difficulty from activations to weights prior to
                     quantization (helps with outlier activations, commonly
                     used for transformer-style models). Maps to
                     extra_options["SmoothQuant"].
        smooth_quant_alpha: SmoothQuant alpha parameter controlling the
                     activation/weight migration strength. Maps to
                     extra_options["SmoothQuantAlpha"]. Default 0.5.
        smooth_quant_folding: If True, fold SmoothQuant scales into
                     preceding ops where possible. Maps to
                     extra_options["SmoothQuantFolding"]. Default True.
        reduce_range: If True, quantize weights to 7 bits instead of 8 for
                     platforms/ops that may saturate at full 8-bit range
                     (e.g. some x86 non-VNNI CPUs). Passed directly to
                     ``quantize_static``. Default False.
        fakequant_calibration:
                    If True and QAT overrides are present, downstream (non-overridden)
                    ops are calibrated on a graph where the learnable ops are already fake-quantized
                    with the QAT scales, including missing graph-output ranges. Default False.
                    Falls back to standard calibration when there are no
                    overrides, no learnable ops, or SmoothQuant is enabled.
        quantization_type: Global ``quantization_type`` dict. Weights of layers resolving to
                    ``weights: qmn`` (layer map entry, else this global value) get power-of-two
                    scales with zero point 0; the exported model is checked and a RuntimeError is
                    raised if any of them is not. Activations resolving to ``activations: qmn``
                    (a layer's input/output follow that layer, other tensors the global value)
                    get power-of-two scales too; see ``neutrino.export.qmn_activations``.
        activation_scopes: Module paths of unrolled RNN layers; every activation they
                    fake-quantize inside their cell takes its learned scale from ``model_with_qdq``.

    Returns:
        dict with ``qmn_tensors`` (one record per QMN weight tensor) and, when activations are
        QMN, ``qmn_activations`` (decisions per shared-scale group, constants, statuses,
        PyTorch/ONNX scale differences, pure-shift nodes).
    """
    if nodes_to_exclude is None:
        nodes_to_exclude = []
    w_quant_bits = logical_width(w_quant_bits, owner="w_quant_bits")
    a_quant_bits = logical_width(a_quant_bits, owner="a_quant_bits")
    widths = [(w_quant_bits, "w_quant_bits"), (a_quant_bits, "a_quant_bits")]
    for layer, settings in load_layer_configs(layer_map_path).items():
        for key in ("wbits", "abits"):
            if key in settings:
                owner = f"{layer!r} {key}"
                widths.append((logical_width(settings[key], owner=owner), owner))
    two_bit = any(bits == 2 for bits, _ in widths)
    sixteen_bit = any(bits == 16 for bits, _ in widths)
    extended_precision = two_bit or sixteen_bit
    qmn_requested = _qmn_weights_requested(quantization_type, layer_map_path)
    qmn_act_requested = _qmn_activations_requested(quantization_type, layer_map_path)
    qmn_tensors = {}
    # Ownership claims of every activation tensor, filled by get_override_config_dict.
    activation_claims = {} if qmn_act_requested else None
    if (qmn_requested or qmn_act_requested) and smooth_quant:
        # SmoothQuant rescales weights and activations and inserts new nodes, so the QMN overrides
        # (computed for the original tensors) would no longer match the graph.
        raise ValueError("smooth_quant cannot be combined with quantization_type = qmn")
    if qmn_act_requested and not fakequant_calibration:
        # QMN activations are calibrated on the fake-quant graph, where upstream layers already
        # use their (power-of-two) QAT scales; forced on, as decided for QMN.
        print("WARNING: quantization_type.activations = qmn forces fakequant_calibration = true")
        fakequant_calibration = True

    if input_shape is None:
        try:
            input_shape = _get_input_shape_from_onnx(original_model)
        except Exception:
            input_shape = None
        if input_shape is None:
            input_shape = (1, 3, int(img_size), int(img_size))

    calibrate_method_enum = _resolve_calibrate_method(calibrate_method)

    print("=" * 60)
    print("ONNX QUANTIZATION EXPORT")
    print("=" * 60)
    print(f"  Original model:    {original_model}")
    print(f"  QAT model:         {model_with_qdq}")
    print(f"  Output:            {output_path}")
    print(f"  Quantization:      W{w_quant_bits}A{a_quant_bits}")
    print(f"  Per-channel:       {per_channel}")
    print(f"  Input shape:       {input_shape}")
    print(f"  Calibration path:  {calib_dataset_path}")
    print(f"  Calibrate method:  {calibrate_method_enum}")
    print(f"  FQ calibration:    {fakequant_calibration}")

    if not os.path.exists(original_model):
        raise FileNotFoundError(f"Original model not found: {original_model}")
    if not os.path.exists(calib_dataset_path):
        raise FileNotFoundError(f"Calibration path not found: {calib_dataset_path}")

    # ---- Auto-detect calibration data type -------------------------------------
    use_numpy_reader = _is_timeseries_calib_dir(calib_dataset_path)
    if use_numpy_reader:
        npy_files = [f for f in os.listdir(calib_dataset_path) if f.endswith('.npy')]
        if not npy_files:
            raise ValueError(f"No .npy calibration files in {calib_dataset_path}")
        print(f"  Calibration mode:  time-series ({len(npy_files)} .npy files)")
    else:
        image_exts = ('.jpg', '.jpeg', '.png', '.bmp')
        calib_files = [f for f in os.listdir(calib_dataset_path)
                       if f.lower().endswith(image_exts)]
        if not calib_files:
            raise ValueError(f"No calibration images or .npy files in {calib_dataset_path}")
        print(f"  Calibration mode:  image ({len(calib_files)} files, source={data_source})")

    # ---- Build tensor overrides from the layer map and, for QAT, the fake-quant model ----
    tensor_overrides = {}
    tensor_bits = {}
    qdq_path = model_with_qdq
    if qdq_path is not None and not os.path.exists(qdq_path):
        if extended_precision:
            raise FileNotFoundError(f"Cannot build 2/16-bit QAT overrides: QAT model not found: {qdq_path}")
        print(f"WARNING: QAT model not found: {qdq_path}, using layer config with pure PTQ")
        qdq_path = None
    if extended_precision and (qmn_requested or qmn_act_requested):
        if qdq_path is None:
            raise ExportPrecisionError("QMN export requires a QAT model")
        layer_options = load_layer_configs(layer_map_path)
        if (not weight_symmetric or
                any(settings.get("act_symmetric") is False for settings in layer_options.values())):
            raise ExportPrecisionError("2/16-bit QMN export requires WeightSymmetric = true "
                                       "and symmetric layer activation quantizers")
        if qmn_act_requested and not activation_symmetric:
            print("WARNING: ActivationSymmetric = false; QMN activation overrides still use zero point 0. "
                  "The global setting remains unchanged for non-QMN activations.")
    # LSTM / GRU / RNN weights need an explicit type even in PTQ (see apply_rnn_overrides).
    has_rnn = any(node.op_type in ("LSTM", "GRU", "RNN")
                  for node in onnx.load(original_model, load_external_data=False).graph.node)
    if (qdq_path is not None or layer_map_path is not None or qmn_requested or qmn_act_requested
            or extended_precision or has_rnn):
        if qdq_path is not None:
            print(f"\nExtracting QAT scales from: {model_with_qdq}")
        try:
            raw_dict = get_override_config_dict(
                original_model, qdq_path, w_quant_bits, layer_map_path,
                default_weight_channel_quant=per_channel,
                default_quantization_type=quantization_type,
                qmn_tensors=qmn_tensors,
                activation_claims=activation_claims,
                default_activation_bits=(a_quant_bits if a_quant_bits in (2, 16) or (
                    extended_precision and qdq_path is None and layer_map_path is None
                ) else 8),
                tensor_bits=tensor_bits,
                strict_low_bit=extended_precision,
                nodes_to_exclude=nodes_to_exclude,
                skip_override_nodes=skip_override_nodes,
                activation_scopes=activation_scopes,
            )
            for tensor_name, override_list in raw_dict.items():
                processed_list = []
                for entry in override_list:
                    qt_str = entry["quant_type"]
                    qt_enum = QuantType[qt_str] if isinstance(qt_str, str) else qt_str

                    if "scale" not in entry:
                        processed_entry = {"quant_type": qt_enum}
                        for option in ("axis", "symmetric"):
                            if option in entry:
                                processed_entry[option] = entry[option]
                        processed_list.append(processed_entry)
                        continue

                    scale_val = entry.get("scale")
                    zp_val = entry.get("zero_point", [0])

                    width = tensor_bits.get(tensor_name)
                    if width in (2, 16):
                        scale = np.asarray(scale_val, dtype=np.float32)
                        zp = np.asarray(zp_val, dtype=np.float64)
                        storage_dtype = onnx.helper.tensor_dtype_to_np_dtype(qt_enum.tensor_type)
                        limits = np.iinfo(storage_dtype)
                        if not scale.size or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
                            raise ExportPrecisionError(f"Invalid {width}-bit scale for {tensor_name!r}")
                        if (not zp.size or np.any(~np.isfinite(zp)) or np.any(zp != np.rint(zp))
                                or np.any((zp < limits.min) | (zp > limits.max))):
                            raise ExportPrecisionError(f"Invalid {width}-bit zero point for {tensor_name!r}")

                    scale_arr, error = validate_scale_value(scale_val, tensor_name)
                    if scale_arr is None:
                        print(f"WARNING: Skipping {tensor_name}: {error}")
                        continue

                    zp_arr = np.array(zp_val if isinstance(zp_val, list) else [zp_val], dtype=np.int64)

                    if "axis" in entry:
                        axis = entry["axis"]
                        if axis == 0 or width in (2, 16):
                            scale_flat = np.asarray(scale_arr, dtype=np.float32).reshape(-1)
                            zp_flat = np.asarray(zp_arr, dtype=np.int64).reshape(-1)
                            if scale_flat.size == 1:
                                processed_list.append({
                                    "quant_type": qt_enum,
                                    "scale": scale_flat.reshape(()),
                                    "zero_point": zp_flat.reshape(()),
                                    "axis": axis,
                                })
                            else:
                                if zp_flat.size == 1:
                                    zp_flat = np.repeat(zp_flat, scale_flat.size)
                                for c in range(scale_flat.size):
                                    processed_list.append({
                                        "quant_type": qt_enum,
                                        "scale": np.asarray(scale_flat[c], dtype=np.float32).reshape(()),
                                        "zero_point": np.asarray(zp_flat[c], dtype=np.int64).reshape(()),
                                        "axis": axis,
                                    })
                    else:
                        scale_arr = np.asarray(scale_arr).reshape(())
                        zp_arr = np.asarray(zp_arr).reshape(())
                        processed_list.append({
                            "quant_type": qt_enum,
                            "scale": scale_arr,
                            "zero_point": zp_arr,
                        })

                if processed_list:
                    tensor_overrides[tensor_name] = processed_list

            print(f"  Valid tensor overrides: {len(tensor_overrides)}")
        except ExportPrecisionError:
            raise
        except Exception as e:
            print(f"ERROR building tensor overrides: {e}")
            import traceback
            traceback.print_exc()
            if qmn_requested or qmn_act_requested:
                raise RuntimeError(f"Could not build the QMN overrides: {e}") from e
            if extended_precision:
                precision = "2/16" if two_bit and sixteen_bit else "2" if two_bit else "16"
                raise ExportPrecisionError(f"Could not build {precision}-bit tensor overrides: {e}") from e
            print("  Falling back to global quantization settings")
            tensor_overrides = {}

    # Explicit layer widths can replace the global weight default on every learnable op.
    # Other operators can still use the global activation default without a layer entry.
    if tensor_bits:
        two_bit = a_quant_bits == 2 or 2 in tensor_bits.values()
        sixteen_bit = a_quant_bits == 16 or 16 in tensor_bits.values()
    extended_precision = two_bit or sixteen_bit
    if extended_precision and (smooth_quant or reduce_range):
        raise ExportPrecisionError("2/16-bit export does not support SmoothQuant or reduce_range")

    # ---- Build export options --------------------------------------------------
    export_opt_dict = {
        "ActivationSymmetric": activation_symmetric,
        "WeightSymmetric": weight_symmetric,
        "ForceQuantizeNoInputCheck": True,
        "UseQDQContribOps": True,
    }
    if qmn_tensors:
        # ORT otherwise rescales weights to keep int32 biases in range, breaking powers of two.
        export_opt_dict["QDQDisableWeightAdjustForInt32Bias"] = True
        print(f"  QMN weight tensors: {len(qmn_tensors)}")
    if qmn_act_requested:
        # With asymmetric activations ORT deletes Relu/Clip and lets the zero point do the clipping.
        # QMN tensors have zero point 0, so the clipping would silently disappear: keep the nodes.
        export_opt_dict["QDQKeepRemovableActivations"] = True
    if extended_precision:
        export_opt_dict["QDQKeepRemovableActivations"] = True
        export_opt_dict["QDQDisableWeightAdjustForInt32Bias"] = True
    if two_bit and not sixteen_bit:
        # Preserve calibrated/learned scales. Keep biases in float until the low-bit
        # path can check bias representability before ORT encodes them as int32.
        export_opt_dict["QuantizeBias"] = False
    if calib_moving_average:
        export_opt_dict["CalibMovingAverage"] = True
        export_opt_dict["CalibMovingAverageConstant"] = calib_moving_average_constant
        if calibrate_method_enum != CalibrationMethod.MinMax:
            print("WARNING: CalibMovingAverage is only used with calibrate_method='MinMax'; "
                  f"current method is {calibrate_method_enum}")
    if smooth_quant:
        export_opt_dict["SmoothQuant"] = True
        export_opt_dict["SmoothQuantAlpha"] = smooth_quant_alpha
        export_opt_dict["SmoothQuantFolding"] = smooth_quant_folding

    # ---- Preprocess ONCE; reuse the same clean graph for both stages ------------
    source_model = onnx.load(original_model, load_external_data=False) if extended_precision else None
    try:
        from onnxruntime.quantization import quant_pre_process
        preprocessed_path = original_model.replace('.onnx', '_preprocessed.onnx')
        quant_pre_process(original_model, preprocessed_path)
        original_model = preprocessed_path
        print(f"  Preprocessed model saved to: {preprocessed_path}")
    except Exception as e:
        print(f"  Preprocessing warning (non-fatal): {e}")

    model = onnx.load(original_model)
    unique_op_types = list({node.op_type for node in model.graph.node})
    if op_types_to_quantize is not None:
        resolved_op_types = list(op_types_to_quantize)
        unknown = set(resolved_op_types) - set(unique_op_types)
        if unknown:
            print(f"WARNING: op_types_to_quantize contains types not found in the graph: {unknown}")
    else:
        resolved_op_types = unique_op_types

    if tensor_overrides:
        export_opt_dict["TensorQuantOverrides"] = tensor_overrides
        print(f"\nUsing {len(tensor_overrides)} QAT tensor overrides")
    else:
        print("\nUsing pure PTQ (no QAT overrides)")

    # ---- Data reader factory (fresh reader per pass; no rewind assumptions) -----
    def make_reader():
        if use_numpy_reader:
            return NumpyDataReader(calib_dataset_path, original_model)
        return DataReader(calib_dataset_path, original_model,
                          data_source=data_source, mean=mean, std=std)

    w_quant_type = quant_type(w_quant_bits)
    a_quant_type = quant_type(a_quant_bits)

    # ---- Decide path: fake-quant-aware two-stage vs. standard single-call -------
    # QMN activations always take the two-stage path: it is the only one that exposes the
    # calibrated ranges before ORT builds the model, which the QMN step needs.
    do_fq = fakequant_calibration and (bool(tensor_overrides) or qmn_act_requested) and not smooth_quant
    if fakequant_calibration and not do_fq and not extended_precision:
        why = ("no QAT overrides" if not tensor_overrides
               else "SmoothQuant enabled" if smooth_quant else "disabled")
        print(f"  [fq-calib] Not using fake-quant calibration ({why}); using standard path.")

    qmn_act_result = None
    qmn_result, qmn_act_info = {}, None
    if not do_fq and not extended_precision:
        # ---- Original behavior: single quantize_static call --------------------
        print("\nRunning static quantization (standard)...")
        try:
            quantize_static(
                original_model, output_path, make_reader(),
                op_types_to_quantize=resolved_op_types,
                quant_format=QuantFormat.QDQ,
                per_channel=per_channel,
                activation_type=a_quant_type,
                weight_type=w_quant_type,
                calibrate_method=calibrate_method_enum,
                extra_options=export_opt_dict,
                nodes_to_exclude=nodes_to_exclude,
                reduce_range=reduce_range,
            )
        except Exception as e:
            print(f"ERROR during quantize_static: {e}")
            import traceback; traceback.print_exc()
            raise RuntimeError(f"Quantization failed: {e}")
    else:
        # ---- Two-stage fake-quant-aware path ----------------------------------
        print("\nRunning static quantization (staged calibration)...")
        fq_calib_path = original_model.replace('.onnx', '_fqcalib.onnx')

        calib_extra_options = _extract_calib_options(export_opt_dict)

        def calibrate(path):
            print(f"  Calibrating on: {path}")
            ranges = _calibrate_ranges(
                path, resolved_op_types, make_reader(), calibrate_method_enum, calib_extra_options,
                use_external_data_format=False,
            )
            ranges = _add_missing_input_ranges(ranges, make_reader, original_model)
            return _add_missing_output_ranges(ranges, make_reader, path)

        def two_bit_overrides(ranges):
            # Use only names from the clean graph: the fake-quant graph adds Q/DQ intermediates.
            clean_names = {x.name for x in model.graph.input}
            clean_names.update(name for node in model.graph.node for name in node.output)
            activation_constants = (activation_constant_names(model, resolved_op_types, nodes_to_exclude)
                                    if a_quant_bits == 2 else ())
            return calibrated_overrides(
                model, ranges, tensor_overrides, tensor_bits, a_quant_bits,
                activation_symmetric, weight_symmetric, clean_names, activation_constants,
            )

        calib_graph = original_model
        tensors_range = calibrate(original_model) if two_bit else None
        if do_fq and (not extended_precision or qdq_path is not None):
            fq_overrides, fq_bits = two_bit_overrides(tensors_range) if two_bit else (tensor_overrides, {})
            calib_graph = _build_fakequant_calib_graph(
                clean_model_path=original_model, make_reader=make_reader,
                tensor_overrides=fq_overrides, per_channel=per_channel,
                a_quant_type=a_quant_type, w_quant_type=w_quant_type,
                calibrate_method_enum=calibrate_method_enum, base_extra_options=export_opt_dict,
                reduce_range=reduce_range, out_path=fq_calib_path,
                nodes_to_exclude=nodes_to_exclude,
            ) or original_model
            if extended_precision and calib_graph != original_model:
                fq_model = onnx.load(calib_graph)
                finalize_quant_layout(fq_model, tensor_bits if not two_bit else fq_bits,
                                      tensor_overrides if not two_bit else fq_overrides)
                if sixteen_bit:
                    verify_int32_biases(fq_model, model)
                onnx.checker.check_model(fq_model)
                onnx.save(fq_model, calib_graph)
        if tensors_range is None or calib_graph != original_model:
            tensors_range = calibrate(calib_graph)
        if two_bit:
            tensor_overrides, tensor_bits = two_bit_overrides(tensors_range)
            export_opt_dict["TensorQuantOverrides"] = tensor_overrides

        if qmn_act_requested:
            # Decide every QMN activation scale (ownership, shared-scale groups, one data pass for
            # mse and ties, constants) and write them into tensor_overrides.
            global_qtype = {"weights": "scale_offset", "activations": "scale_offset",
                            "qmn_rounding": "mse", **(quantization_type or {})}
            qmn_act_result = apply_qmn_activations_onnx(
                clean_model_path=original_model,
                calib_model_path=calib_graph,
                tensors_range=tensors_range,
                tensor_overrides=tensor_overrides,
                activation_claims=activation_claims,
                global_qtype=global_qtype,
                default_quant_type=a_quant_type,
                op_types_to_quantize=resolved_op_types,
                nodes_to_exclude=nodes_to_exclude,
                make_reader=make_reader,
                tensor_bits=tensor_bits if extended_precision else None,
                default_activation_bits=a_quant_bits,
            )
            export_opt_dict["TensorQuantOverrides"] = tensor_overrides

        n_overridden = sum(1 for t in tensor_overrides if t in tensors_range)
        print(f"  [fq-calib] Calibrated ranges: {len(list(tensors_range.keys()))} tensors "
              f"({n_overridden} of them will be replaced by QAT overrides)")

        # Stage 3: quantize the CLEAN graph with those ranges + full overrides.
        clean_model = load_model_with_shape_infer(Path(original_model))

        try:
            quantizer = QDQQuantizer(
                clean_model,
                per_channel,
                reduce_range,
                w_quant_type,          # weight_qType
                a_quant_type,          # activation_qType
                tensors_range,
                [],                    # nodes_to_quantize
                nodes_to_exclude,
                resolved_op_types,
                export_opt_dict,       # full extra_options incl. TensorQuantOverrides
            )
            quantized_model = quantizer.quantize_model()
            if extended_precision:
                quantizer.model.topological_sort()
                layout = finalize_quant_layout(quantized_model, tensor_bits, tensor_overrides)
                for width, requested in ((2, two_bit), (16, sixteen_bit)):
                    if requested and not any(item["logical_bits"] == width for item in layout.values()):
                        raise ExportPrecisionError(
                            f"{width}-bit export produced no {width}-bit tensors; check the layer map and exclusions"
                        )
                if sixteen_bit:
                    verify_int32_biases(quantized_model, model)
                imports = {op.domain: op.version for op in quantized_model.opset_import}
                expected_imports = {op.domain: op.version for op in model.opset_import}
                expected_imports.setdefault("com.microsoft", 1)
                if (quantized_model.ir_version != source_model.ir_version or imports != expected_imports
                        or any(imports.get(op.domain) != op.version for op in source_model.opset_import)):
                    raise ExportPrecisionError("Quantized export would change the ONNX opset or IR version")
                if qmn_tensors:
                    qmn_result = verify_qmn_weights(quantized_model, qmn_tensors)
                if qmn_act_requested:
                    statuses, qmn_warnings, pure_shift = verify_qmn_activations(
                        quantized_model, qmn_act_result, original_model
                    )
                    qmn_act_info = _qmn_activation_report(qmn_act_result, statuses, qmn_warnings, pure_shift)
                add_layout_metadata(quantized_model, layout, {
                    "w_quant_bits": w_quant_bits, "a_quant_bits": a_quant_bits,
                    "calibrate_method": calibrate_method_enum.name, "per_channel": per_channel,
                    "activation_symmetric": activation_symmetric, "weight_symmetric": weight_symmetric,
                    "fakequant_calibration": calib_graph != original_model,
                })
                onnx.checker.check_model(quantized_model)
                if sixteen_bit:
                    _verify_16bit_cpu(quantized_model)
            quantizer.model.save_model_to_file(output_path, False)
        except ExportPrecisionError:
            raise
        except Exception as e:
            print(f"ERROR during QDQ quantization: {e}")
            import traceback; traceback.print_exc()
            raise RuntimeError(f"Quantization failed: {e}")

    _keep_float_rnn_biases(output_path, original_model)

    if qmn_tensors and not extended_precision:
        qmn_result = verify_qmn_weights(output_path, qmn_tensors)
    if qmn_act_requested and not extended_precision:
        statuses, qmn_warnings, pure_shift = verify_qmn_activations(output_path, qmn_act_result, original_model)
        qmn_act_info = _qmn_activation_report(qmn_act_result, statuses, qmn_warnings, pure_shift)

    # The model is valid ONNX, but ONNX Runtime's default optimizations cannot run it correctly when
    # a Clip/Relu feeds a 4-bit QuantizeLinear (see ORT_INT4_UNSAFE_REWRITES): say how to load it.
    # Advisory only, so it must never break the export.
    try:
        hazards = int4_activation_rewrite_hazards(output_path) if os.path.exists(output_path) else []
    except Exception as e:  # pylint: disable=broad-exception-caught
        print(f"WARNING: could not check {output_path} for 4-bit Clip/Relu patterns: {e}")
        hazards = []
    if hazards:
        print(f"WARNING: {len(hazards)} Clip/Relu node(s) feed a 4-bit QuantizeLinear (e.g. {hazards[0][1]!r}). "
              f"ONNX Runtime's default optimizations fail to load this model (Clip) or silently drop the "
              f"Relu. Create sessions with onnxruntime.InferenceSession(path, ..., "
              f"disabled_optimizers={list(ORT_INT4_UNSAFE_REWRITES)}).")

    print(f"\n✅ Quantized model saved to: {output_path}")
    print("\nBenchmarking FP32 model...")
    benchmark(original_model, input_shape)
    print("Benchmarking quantized model...")
    benchmark(output_path, input_shape)
    print("=" * 60)
    return {"qmn_tensors": qmn_result, "qmn_activations": qmn_act_info, "float_model": original_model}


def _qmn_requested(kind, quantization_type, layer_map_path):
    """True when ``kind`` (weights/activations) is qmn globally or for any layer of the layer map."""
    if (quantization_type or {}).get(kind) == "qmn":
        return True
    return any((entry.get("quantization_type") or {}).get(kind) == "qmn"
               for entry in load_layer_configs(layer_map_path).values())


def _qmn_weights_requested(quantization_type, layer_map_path):
    return _qmn_requested("weights", quantization_type, layer_map_path)


def _qmn_activations_requested(quantization_type, layer_map_path):
    return _qmn_requested("activations", quantization_type, layer_map_path)


def _qmn_activation_report(result, statuses, warnings, pure_shift):
    """JSON-friendly summary of the QMN activation decisions for the export report."""
    tensors = {}
    for root, group in result["groups"].items():
        for member in group["members"]:
            tensors[member] = {
                "root": root, "status": statuses.get(member, "not quantized"),
                "scale": group["scale"], "exponent": group["exponent"],
                "frac_bits": group["frac_bits"], "int_bits": group["int_bits"],
                "quant_type": group["quant_type"], "tie": group["tie"],
            }
            if "storage" in group:
                tensors[member].update(bits=group["bits"], storage=group["storage"])
    constants = {name: {**record, "status": statuses.get(name, "not quantized")}
                 for name, record in result["constants"].items()}
    return {
        "tensors": tensors,
        "groups": result["groups"],
        "constants": constants,
        "pytorch_onnx_differences": result["differences"],
        "pure_shift_nodes": pure_shift,
        "warnings": warnings,
    }


def verify_qmn_weights(model_path, qmn_tensors):
    """
    Check every QMN weight in the quantized model has power-of-two scales and zero point 0.

    Returns the records of ``qmn_tensors`` updated with the exported scales; raises RuntimeError
    listing every violation. Weights left in float (e.g. excluded nodes) are reported as ``float``.
    """
    model = model_path if isinstance(model_path, onnx.ModelProto) else onnx.load(model_path)
    label = model.graph.name if isinstance(model_path, onnx.ModelProto) else model_path
    inits = {i.name: i for i in model.graph.initializer}
    producers = {o: n for n in model.graph.node for o in n.output}
    nodes = {n.name: n for n in model.graph.node}
    dq_by_source = {n.input[0]: n for n in model.graph.node if n.op_type == "DequantizeLinear"}

    def value(name):
        return numpy_helper.to_array(inits[name]) if name in inits else None

    failures, result = [], {}
    for tensor, info in qmn_tensors.items():
        dq = None
        node, index = nodes.get(info.get("node")), info.get("input_index")
        if node is not None and index is not None and index < len(node.input):
            producer = producers.get(node.input[index])
            if producer is not None and producer.op_type == "DequantizeLinear":
                dq = producer
        if dq is None:
            dq = dq_by_source.get(f"{tensor}_quantized")
        if dq is None:
            print(f"WARNING: QMN weight '{tensor}' is not quantized in {label}")
            result[tensor] = {**info, "status": "float"}
            continue
        scale = value(dq.input[1])
        zero_point = value(dq.input[2]) if len(dq.input) > 2 and dq.input[2] else np.zeros(1)
        if scale is None or not is_power_of_two(scale):
            failures.append(f"'{tensor}': scale {None if scale is None else scale.reshape(-1)[:4].tolist()} "
                            f"is not a power of two")
        elif zero_point is None or np.any(zero_point != 0):
            failures.append(f"'{tensor}': zero point is not 0")
        elif info["bits"] == 2 and (
            (codes := value(dq.input[0])) is None or
            np.any((codes < (-2 if info["signed"] else 0)) | (codes > (1 if info["signed"] else 3)))
        ):
            failures.append(f"'{tensor}': weights exceed the 2-bit code range")
        else:
            frac_bits, int_bits = qmn_format(scale, info["bits"], info["signed"])
            result[tensor] = {**info, "status": "ok", "scale": scale.reshape(-1).tolist(),
                              "frac_bits": frac_bits, "int_bits": int_bits}
    if failures:
        raise RuntimeError(f"QMN check failed for {label}:\n  " + "\n  ".join(failures))
    print(f"  QMN check passed: {sum(r['status'] == 'ok' for r in result.values())} weight tensor(s)")
    return result
