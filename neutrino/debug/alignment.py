###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Layer list of the float model and alignment of its tensors to the other graphs.

The float graph defines the layers: one per float output of every node. The other graphs (PTQ,
QAT final, QAT fake-quant) come from other exports, so a layer is looked up in two steps:

1. **By tensor name**: the tensor exists in the other graph and is produced (through any
   Quantize/Dequantize pair) by a node with the same op type. QDQ graphs made from the float graph,
   like the PTQ and QAT final models, match this way. A Relu/Clip that the quantizer folded into the
   node before it keeps its output tensor name, so it matches that node; the folded node's own
   output no longer exists and is reported as unmatched.
2. **By position**: the nodes left over are paired in order, per op type, when both graphs have the
   same number of them. This covers the fake-quant graph, where BatchNorm folding renames nodes.

Then the **affine tail** of every Conv-like layer is reconciled. The bias ``Add`` and the
``BatchNormalization`` that follow a Conv can be folded into it in one graph and kept as separate
nodes in another (ONNX Runtime folds BatchNorm only into a constant weight, so a fake-quant graph
exported with ``bn_fuse: false`` keeps it). The Conv output then holds a different value in each
graph; only the value after the whole tail exists in both:

- the Conv has a tail in the other graph only: the Conv layer is compared after that tail;
- the Conv has a tail in the reference graph only (or different tails): the Conv layer and the inner
  tail nodes have no counterpart; the last tail node is compared with the other graph's value after
  its own tail.

Layers that match neither way are reported as unmatched, never guessed.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import onnx

from .graph_utils import GraphIndex, QDQ_OPS

SKIPPED_OPS = frozenset({"Constant", "ConstantOfShape", "Shape", "Size", "Identity", *QDQ_OPS})
BIAS_OPS = frozenset({"Conv", "ConvTranspose", "Gemm", "MatMul"})
# Activations that the quantizer folds into the node before them.
FOLDABLE_ACTIVATIONS = frozenset({"Relu", "Clip"})


@dataclass
class Layer:
    """One float output of a node of the float graph."""
    key: str            # node name, plus ``:<output index>`` for outputs after the first one
    node_key: str
    op_type: str
    tensor: str
    out_index: int
    node: onnx.NodeProto


def list_layers(index: GraphIndex, include_op_types: Optional[Iterable[str]] = None,
                exclude_op_types: Optional[Iterable[str]] = None) -> List[Layer]:
    """The layers of the float graph, in execution order."""
    include = set(include_op_types) if include_op_types else None
    exclude = SKIPPED_OPS | set(exclude_op_types or ())
    layers: List[Layer] = []
    used_keys = set()
    for node in index.nodes:
        if node.op_type in exclude or (include is not None and node.op_type not in include):
            continue
        base = GraphIndex.node_key(node)
        first = True
        for out_index, tensor in enumerate(node.output):
            if not tensor:
                continue
            key = base if first else f"{base}:{out_index}"
            first = False
            suffix = 1
            unique = key
            while unique in used_keys:
                suffix += 1
                unique = f"{key}#{suffix}"
            used_keys.add(unique)
            layers.append(Layer(unique, base, node.op_type, tensor, out_index, node))
    return layers


def affine_tail(index: GraphIndex, tensor: str) -> List[onnx.NodeProto]:
    """
    The bias ``Add`` and ``BatchNormalization`` nodes with constant parameters that directly follow
    ``tensor``, each the only consumer of the value before it: what a Conv-like node can absorb.
    """
    tail: List[onnx.NodeProto] = []
    for _ in range(4):
        consumers = index.consumers.get(tensor, [])
        if len(consumers) != 1:
            break
        node = consumers[0]
        if node.op_type == "BatchNormalization":
            if node.input[0] != tensor or not all(i in index.initializers for i in node.input[1:5]):
                break
        elif node.op_type == "Add":
            others = [i for i in node.input if i and i != tensor]
            if len(others) != 1 or others[0] not in index.initializers:
                break
        else:
            break
        tail.append(node)
        tensor = node.output[0]
    return tail


def _end(tensor: str, tail: List[onnx.NodeProto]) -> str:
    return tail[-1].output[0] if tail else tensor


def _reconcile_tails(base: GraphIndex, other: GraphIndex, layers: List[Layer], matched: Dict[str, str]) -> None:
    """Compare Conv-like layers after their bias/BatchNorm tail when only one graph folded it (in place)."""
    by_tensor = {layer.tensor: layer for layer in layers}
    for layer in layers:
        if layer.op_type not in BIAS_OPS or layer.out_index != 0 or layer.key not in matched:
            continue
        other_tensor = matched[layer.key]
        base_tail = affine_tail(base, layer.tensor)
        other_tail = affine_tail(other, other_tensor)
        if [n.op_type for n in base_tail] == [n.op_type for n in other_tail]:
            continue
        if not base_tail:
            matched[layer.key] = _end(other_tensor, other_tail)
            continue
        # The reference keeps tail nodes that the other graph folded (or folded differently): the
        # values before the end of the tail do not exist there.
        del matched[layer.key]
        for node in base_tail[:-1]:
            inner = by_tensor.get(node.output[0])
            if inner is not None:
                matched.pop(inner.key, None)
        end_layer = by_tensor.get(base_tail[-1].output[0])
        if end_layer is not None:
            matched[end_layer.key] = _end(other_tensor, other_tail)


def align(other: GraphIndex, layers: List[Layer], base: Optional[GraphIndex] = None) -> Dict[str, str]:
    """
    Map each layer key (see ``list_layers``) to the tensor of ``other`` that holds the same value.

    ``base`` is the graph the layers come from; with it, Conv-like layers whose bias Add or
    BatchNorm is folded in only one of the two graphs are compared after it (see the module
    docstring). The returned tensor is the value before any Quantize/Dequantize pair; read it with
    ``other.resolve_tap``. Layers without a counterpart are left out.
    """
    matched: Dict[str, str] = {}
    matched_nodes = set()

    def claim_tail(node: onnx.NodeProto, layer: Layer) -> None:
        # A bias Add / BatchNorm that the Conv absorbs (the graphs differ there) is no longer a
        # candidate for the layers of its own type.
        if node.op_type not in BIAS_OPS or not node.output:
            return
        tail = affine_tail(other, node.output[0])
        if base is not None and [n.op_type for n in tail] == [n.op_type for n in affine_tail(base, layer.tensor)]:
            return
        matched_nodes.update(id(n) for n in tail)

    for layer in layers:
        entry = other.underlying(layer.tensor)
        if entry is None:
            continue
        # A folded Relu/Clip leaves its output tensor to the node before it, whose own output is gone.
        folded = (layer.op_type in FOLDABLE_ACTIVATIONS and layer.node.input[0] not in other.producer
                  and layer.node.input[0] not in other.initializers)
        if entry[0].op_type == layer.op_type or folded:
            matched[layer.key] = layer.tensor
            matched_nodes.add(id(entry[0]))
            if entry[0].op_type == layer.op_type:
                claim_tail(entry[0], layer)

    layers_by_node: Dict[int, List[Layer]] = defaultdict(list)
    for layer in layers:
        layers_by_node[id(layer.node)].append(layer)
    pending_nodes = [group for group in layers_by_node.values()
                     if not any(layer.key in matched for layer in group)]

    ref_by_type: Dict[str, List[List[Layer]]] = defaultdict(list)
    for group in pending_nodes:
        ref_by_type[group[0].op_type].append(group)

    # Conv-like nodes first: the bias Add / BatchNorm they absorb is then no longer a candidate.
    for op_type in sorted(ref_by_type, key=lambda t: (t not in BIAS_OPS, t)):
        groups = ref_by_type[op_type]
        candidates = [n for n in other.nodes
                      if n.op_type == op_type and id(n) not in matched_nodes]
        if len(groups) != len(candidates):
            continue
        for group, node in zip(groups, candidates):
            matched_nodes.add(id(node))
            claim_tail(node, group[0])
            for layer in group:
                if layer.out_index >= len(node.output) or not node.output[layer.out_index]:
                    continue
                matched[layer.key] = node.output[layer.out_index]

    if base is not None:
        _reconcile_tails(base, other, layers, matched)
    else:
        # Without the reference graph, only the other graph's tail is known: compare after it.
        for layer in layers:
            if layer.op_type in BIAS_OPS and layer.out_index == 0 and layer.key in matched:
                matched[layer.key] = _end(matched[layer.key], affine_tail(other, matched[layer.key]))
    return matched
