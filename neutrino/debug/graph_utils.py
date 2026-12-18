###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Helpers to read ONNX graphs: producers and consumers, and the Quantize/Dequantize (QDQ) structure
around a tensor.

A QDQ graph keeps the original tensor ``t`` that a layer produces and adds
``t -> QuantizeLinear -> DequantizeLinear -> t_dq``. The value the next layer sees is ``t_dq``, so
that is the tensor to compare with the float model.
"""

from collections import defaultdict
from dataclasses import dataclass
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .metrics import dequantize

QUANTIZE = "QuantizeLinear"
DEQUANTIZE = "DequantizeLinear"
QDQ_OPS = (QUANTIZE, DEQUANTIZE)


def _integer_types() -> Dict[int, Tuple[int, int, int]]:
    types = {
        TensorProto.INT8: (8, -128, 127),
        TensorProto.UINT8: (8, 0, 255),
        TensorProto.INT16: (16, -32768, 32767),
        TensorProto.UINT16: (16, 0, 65535),
    }
    if hasattr(TensorProto, "INT4"):
        types[TensorProto.INT4] = (4, -8, 7)
        types[TensorProto.UINT4] = (4, 0, 15)
    return types


# ONNX tensor type -> (bits, qmin, qmax)
INTEGER_TYPES = _integer_types()


@dataclass
class QuantInfo:
    """Parameters of one quantizer."""
    scale: np.ndarray
    zero_point: np.ndarray
    bits: int
    qmin: int
    qmax: int
    storage_bits: Optional[int] = None
    width_source: str = "dtype"
    clip_missing: bool = False

    @property
    def per_tensor(self) -> bool:
        return self.scale.size == 1


@dataclass
class Tap:
    """
    Where to read a layer output in a graph.

    ``post`` is the float tensor the next layer sees (after Dequantize). ``pre`` is the float tensor
    that feeds the quantizer, ``None`` when the output is not quantized.
    """
    post: str
    pre: Optional[str] = None
    quant: Optional[QuantInfo] = None


@dataclass
class DequantizedWeight:
    values: np.ndarray
    scale: np.ndarray
    zero_point: np.ndarray
    axis: int
    bits: int
    storage_bits: Optional[int] = None
    width_source: str = "dtype"

    @property
    def per_channel(self) -> bool:
        return self.scale.size > 1


class GraphIndex:
    """Lookup tables over an ONNX model."""

    def __init__(self, model: onnx.ModelProto):
        self.model = model
        graph = model.graph
        self.nodes: List[onnx.NodeProto] = list(graph.node)
        self.initializers: Dict[str, onnx.TensorProto] = {init.name: init for init in graph.initializer}
        self.producer: Dict[str, Tuple[onnx.NodeProto, int]] = {}
        self.consumers: Dict[str, List[onnx.NodeProto]] = defaultdict(list)
        for node in self.nodes:
            for idx, out in enumerate(node.output):
                if out:
                    self.producer[out] = (node, idx)
            for inp in node.input:
                if inp:
                    self.consumers[inp].append(node)
        self.by_name: Dict[str, onnx.NodeProto] = {self.node_key(n): n for n in self.nodes if n.output}
        self.output_names = [o.name for o in graph.output]
        self.input_names = [i.name for i in graph.input if i.name not in self.initializers]
        self.layout = {}
        self.layout_by_code = {}
        for prop in model.metadata_props:
            if prop.key != "neutrino.quant_layout":
                continue
            try:
                layout = json.loads(prop.value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid neutrino.quant_layout metadata: {exc.msg}") from exc
            if not isinstance(layout, dict):
                raise ValueError("Invalid neutrino.quant_layout metadata: expected a tensor map")
            self.layout = {name: info for name, info in layout.items() if isinstance(info, dict)}
            self.layout_by_code = {info["quantized_tensor"]: info for info in self.layout.values()
                                   if isinstance(info.get("quantized_tensor"), str)}
            break

    @staticmethod
    def node_key(node: onnx.NodeProto) -> str:
        """Same convention as the export code: the node name, or its first output when unnamed."""
        return node.name if node.name else node.output[0]

    def underlying(self, tensor: str) -> Optional[Tuple[onnx.NodeProto, int]]:
        """Producer of ``tensor``, looking through Quantize/Dequantize nodes."""
        entry = self.producer.get(tensor)
        for _ in range(5):
            if entry is None or (entry[0].op_type not in QDQ_OPS and not self._neutrino_clip(entry[0])):
                break
            node = entry[0]
            entry = self.producer.get(node.input[0]) if node.input else None
        return entry

    def float_initializer(self, name: str) -> Optional[np.ndarray]:
        init = self.initializers.get(name)
        if init is None:
            return None
        arr = numpy_helper.to_array(init)
        return arr.astype(np.float32) if arr.dtype.kind == "f" else None

    @staticmethod
    def _neutrino_clip(node):
        return node.op_type == "Clip" and "_neutrino_2bit_clip" in node.output[0]

    def _quantizer_input(self, node):
        name = node.input[0]
        producer = self.producer.get(name)
        if producer and self._neutrino_clip(producer[0]):
            return producer[0].input[0]
        return name

    def _width(self, info, layer_bits, dtype):
        storage_bits, qmin, qmax = INTEGER_TYPES[dtype]
        width, source = storage_bits, "dtype"
        if info and isinstance(info.get("logical_bits"), int) and 1 <= info["logical_bits"] <= storage_bits:
            width, source = info["logical_bits"], "metadata"
        elif isinstance(layer_bits, int) and 1 <= layer_bits <= storage_bits:
            width, source = layer_bits, "layer_map"
        if width != storage_bits:
            qmin, qmax = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if qmin < 0 else (0, (1 << width) - 1)
        return width, storage_bits, qmin, qmax, source

    def quant_info(self, quantize_node: onnx.NodeProto, layer_bits=None) -> Optional[QuantInfo]:
        """Scale, zero point and integer type of a QuantizeLinear node with constant parameters."""
        if len(quantize_node.input) < 2 or quantize_node.input[1] not in self.initializers:
            return None
        scale = numpy_helper.to_array(self.initializers[quantize_node.input[1]]).astype(np.float64)
        zp_name = quantize_node.input[2] if len(quantize_node.input) > 2 else ""
        if zp_name and zp_name in self.initializers:
            zp_init = self.initializers[zp_name]
            zero_point, dtype = numpy_helper.to_array(zp_init), zp_init.data_type
        else:
            zero_point, dtype = np.zeros(scale.shape, dtype=np.int32), TensorProto.UINT8
        if dtype not in INTEGER_TYPES:
            return None
        name = self._quantizer_input(quantize_node)
        info = self.layout_by_code.get(quantize_node.output[0]) or self.layout.get(name)
        if info is None and name.endswith("_QuantizeLinear_Input"):
            info = self.layout.get(name.removesuffix("_QuantizeLinear_Input"))
        bits, storage_bits, qmin, qmax, source = self._width(info, layer_bits, dtype)
        clip_missing = source == "metadata" and bits == 2 and name == quantize_node.input[0]
        return QuantInfo(scale, zero_point.astype(np.int64), bits, qmin, qmax, storage_bits, source, clip_missing)

    def missing_two_bit_input_clip(self, node: onnx.NodeProto) -> bool:
        for name in node.input:
            dq = self.producer.get(name)
            if dq is None or dq[0].op_type != DEQUANTIZE:
                continue
            q = self.producer.get(dq[0].input[0])
            if q is not None and q[0].op_type == QUANTIZE:
                info = self.quant_info(q[0])
                if info is not None and info.clip_missing:
                    return True
        return False

    def resolve_tap(self, tensor: str, layer_bits=None) -> Optional[Tap]:
        """The Tap of ``tensor`` in this graph, or ``None`` when no node produces it."""
        entry = self.producer.get(tensor)
        if entry is None:
            return None
        node = entry[0]
        if node.op_type == DEQUANTIZE:
            # The quantizer renamed the layer output: the Dequantize output carries the original name.
            q_entry = self.producer.get(node.input[0]) if node.input else None
            if q_entry is not None and q_entry[0].op_type == QUANTIZE:
                q_node = q_entry[0]
                return Tap(post=tensor, pre=self._quantizer_input(q_node), quant=self.quant_info(q_node, layer_bits))
            return Tap(post=tensor)
        candidates = []
        for node in self.consumers.get(tensor, []):
            candidates.extend(self.consumers.get(node.output[0], []) if self._neutrino_clip(node) else [node])
        for q_node in candidates:
            if q_node.op_type != QUANTIZE:
                continue
            for dq_node in self.consumers.get(q_node.output[0], []):
                if dq_node.op_type == DEQUANTIZE:
                    return Tap(post=dq_node.output[0], pre=tensor, quant=self.quant_info(q_node, layer_bits))
        return Tap(post=tensor)

    def dequantized_weight(self, tensor: str, layer_bits=None) -> Optional[DequantizedWeight]:
        """The dequantized values of a weight input fed by ``DequantizeLinear(initializer)``."""
        entry = self.producer.get(tensor)
        if entry is None or entry[0].op_type != DEQUANTIZE:
            return None
        dq = entry[0]
        if len(dq.input) < 2 or dq.input[0] not in self.initializers or dq.input[1] not in self.initializers:
            return None
        q_init = self.initializers[dq.input[0]]
        if q_init.data_type not in INTEGER_TYPES:
            return None
        scale = numpy_helper.to_array(self.initializers[dq.input[1]]).astype(np.float32)
        if len(dq.input) > 2 and dq.input[2] in self.initializers:
            zero_point = numpy_helper.to_array(self.initializers[dq.input[2]])
        else:
            zero_point = np.zeros(scale.shape, dtype=np.int32)
        attrs = {a.name: helper.get_attribute_value(a) for a in dq.attribute}
        axis = int(attrs.get("axis", 1))
        values = numpy_helper.to_array(q_init)
        info = self.layout_by_code.get(q_init.name) or self.layout.get(q_init.name.removesuffix("_quantized"))
        bits, storage_bits, _, _, source = self._width(info, layer_bits, q_init.data_type)
        return DequantizedWeight(
            values=dequantize(values, scale, zero_point, axis),
            scale=scale,
            zero_point=zero_point.astype(np.int64),
            axis=axis,
            bits=bits,
            storage_bits=storage_bits,
            width_source=source,
        )
