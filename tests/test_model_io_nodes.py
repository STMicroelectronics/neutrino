###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Regression tests for graph input/output node detection on real model families
(classification, Ultralytics detection, time series).

``OptimusExecutor`` applies ``input_layer_*``/``output_layer_*`` bits to the layers held by
``graph.inputs()``/``graph.outputs()``, so these nodes must be the model's true endpoint layers.
Models are checked in train mode, which is the mode QAT runs in.
"""

import pytest
import torch
import torch.nn as nn

from neutrino import ModelAdapter
from neutrino.graph.lgetter import JITGraphGetter


IMG = (torch.rand(1, 3, 64, 64),)


class _Conv1dClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 16, 5, padding=2)
        self.conv2 = nn.Conv1d(16, 16, 3, padding=1)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        x = torch.relu(self.conv2(torch.relu(self.conv1(x))))
        return self.fc(x.mean(-1))


class _LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 16, batch_first=True)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


def _torchvision(name):
    torchvision = pytest.importorskip('torchvision')
    return getattr(torchvision.models, name)()


def _timm(name):
    timm = pytest.importorskip('timm')
    return timm.create_model(name, pretrained=False)


def _ultralytics(cfg):
    pytest.importorskip('ultralytics')
    from ultralytics.nn.tasks import DetectionModel
    return DetectionModel(cfg, verbose=False)


def _detect_head_outputs(model):
    """Final conv of every box (cv2) and class (cv3) branch of an Ultralytics Detect head."""
    head_idx = len(model.model) - 1
    head = model.model[head_idx]
    return {f'model.{head_idx}.{branch}.{i}.{len(getattr(head, branch)[i]) - 1}'
            for branch in ('cv2', 'cv3') for i in range(head.nl)}


# (id, model factory, model_args, expected input names, expected output names or callable(model))
MODEL_CASES = [
    ('resnet18', lambda: _torchvision('resnet18'), IMG, {'conv1'}, {'fc'}),
    ('mobilenet_v2', lambda: _torchvision('mobilenet_v2'), IMG, {'features.0.0'}, {'classifier.1'}),
    ('timm_resnet18', lambda: _timm('resnet18'), IMG, {'conv1'}, {'fc'}),
    ('timm_mobilenetv3', lambda: _timm('mobilenetv3_small_100'), IMG, {'conv_stem'}, {'classifier'}),
    ('yolov8n', lambda: _ultralytics('yolov8n.yaml'), IMG, {'model.0.conv'}, _detect_head_outputs),
    ('yolo11n', lambda: _ultralytics('yolo11n.yaml'), IMG, {'model.0.conv'}, _detect_head_outputs),
    ('conv1d_timeseries', _Conv1dClassifier, (torch.rand(1, 3, 32),), {'conv1'}, {'fc'}),
    ('lstm_timeseries', _LSTMClassifier, (torch.rand(1, 10, 3),), None, {'fc'}),
]


def _names(nodes):
    return {node.name for node in nodes}


@pytest.mark.integration
@pytest.mark.parametrize('name,factory,model_args,expected_inputs,expected_outputs',
                         MODEL_CASES, ids=[case[0] for case in MODEL_CASES])
def test_graph_endpoints(name, factory, model_args, expected_inputs, expected_outputs):
    model = factory().train()
    if callable(expected_outputs):
        expected_outputs = expected_outputs(model)

    graph = JITGraphGetter(model_args=model_args).parse_model(model)

    assert _names(graph.outputs()) == expected_outputs
    modules = dict(model.named_modules())
    assert all(node.layer is modules[node.name] for node in graph.outputs())
    if expected_inputs is not None:
        assert _names(graph.inputs()) == expected_inputs


@pytest.mark.integration
def test_yolov8n_detect_head_has_six_output_convs():
    model = _ultralytics('yolov8n.yaml').train()
    graph = JITGraphGetter(model_args=IMG).parse_model(model)
    outputs = list(graph.outputs())
    assert len(outputs) == 6
    assert all(isinstance(node.layer, nn.Conv2d) and node.layer.kernel_size == (1, 1) for node in outputs)


# =============================================================================
# End-to-end: IO bits on a detection model
# =============================================================================

def _bits(model, name):
    module = dict(model.named_modules())[name]
    return module.wbits, module.abits


def _yolo_cfg(tmp_path, **extra):
    cfg = {
        'pattern': 'conv|input|output', 'bn_fuse': False,
        'img_size': 64, 'export_img_size': 64,
        'wbits': 8, 'abits': 8,
        'input_layer_wbits': 6, 'input_layer_abits': 6,
        'output_layer_wbits': 4, 'output_layer_abits': 4,
        'onnx_mapping_dir': str(tmp_path),
    }
    cfg.update(extra)
    return cfg


@pytest.mark.integration
@pytest.mark.slow
def test_yolov8n_output_bits_land_on_detect_head(tmp_path):
    model = _ultralytics('yolov8n.yaml').train()
    outputs = _detect_head_outputs(model)

    qm = ModelAdapter(model, config_dict=_yolo_cfg(tmp_path)).quantize(model_args=IMG)

    assert _bits(qm, 'model.0.conv') == (6, 6)
    for name in outputs:
        assert _bits(qm, name) == (4, 4), name
    assert _bits(qm, 'model.1.conv') == (8, 8)
    assert _bits(qm, 'model.22.cv2.0.0.conv') == (8, 8)


@pytest.mark.integration
@pytest.mark.slow
def test_yolov8n_listed_io_layers_keep_their_own_bits(tmp_path):
    model = _ultralytics('yolov8n.yaml').train()
    out_a, out_b, *rest = sorted(_detect_head_outputs(model))
    layer_quant_config = {
        'model.0.conv': {'wbits': 2, 'abits': 2},
        out_a: {'wbits': 8, 'abits': 8},
        out_b: {'abits': 2},
    }

    qm = ModelAdapter(model, config_dict=_yolo_cfg(
        tmp_path, pattern='conv', layer_quant_config=layer_quant_config)).quantize(model_args=IMG)

    assert _bits(qm, 'model.0.conv') == (2, 2)
    assert _bits(qm, out_a) == (8, 8)
    assert _bits(qm, out_b) == (4, 2)
    for name in rest:
        assert _bits(qm, name) == (4, 4), name
