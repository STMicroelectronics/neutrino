###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Comprehensive unit tests for model_adapter.py and quantizer.py.

Tests cover:
- ModelAdapter class
- _ConfigManager
- _BitwidthMappingManager
- _QuantizationManager
- _ONNXExporter
- Quantizer classes from quantize.py
"""

import pytest
import os
import json
import tempfile
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn as nn
import yaml

from neutrino.model_adapter import (
    ModelAdapter,
    _ConfigManager,
    _BitwidthMappingManager,
    _QuantizationManager,
    _infer_dummy_input,
)


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_cnn():
    """Create a simple CNN model."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10),
    )


@pytest.fixture
def conv1d_model():
    """Create a Conv1d model."""
    return nn.Sequential(
        nn.Conv1d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv1d(16, 32, 3, padding=1),
    )


@pytest.fixture
def rnn_model():
    """Create an RNN model."""
    class RNNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(32, 64, batch_first=True)
            self.fc = nn.Linear(64, 10)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    return RNNModel()


@pytest.fixture
def attention_model():
    """Create a model with attention."""
    class AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(64, 4, batch_first=True)
            self.fc = nn.Linear(64, 10)
        
        def forward(self, x):
            out, _ = self.attn(x, x, x)
            return self.fc(out.mean(dim=1))
    
    return AttentionModel()


@pytest.fixture
def linear_model():
    """Create a linear-only model."""
    return nn.Sequential(
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


@pytest.fixture
def config_dict():
    """Create a config dictionary."""
    return {
        'img_size': 224,
        'export_img_size': 224,
        'wbits': 8,
        'abits': 8,
        'per_channel': True,
        'ActivationSymmetric': False,
        'WeightSymmetric': True,
    }


# =============================================================================
# Test _infer_dummy_input
# =============================================================================

class TestInferDummyInput:
    """Tests for _infer_dummy_input function."""

    @pytest.mark.unit
    def test_infer_conv2d(self, simple_cnn):
        """Test inferring input for Conv2d model."""
        device = torch.device('cpu')
        dummy = _infer_dummy_input(simple_cnn, device, img_size=224)
        
        assert dummy.shape == (1, 3, 224, 224)
        assert dummy.device == device

    @pytest.mark.unit
    def test_infer_conv1d(self, conv1d_model):
        """Test inferring input for Conv1d model."""
        device = torch.device('cpu')
        dummy = _infer_dummy_input(conv1d_model, device, img_size=100)
        
        assert dummy.shape == (1, 8, 100)

    @pytest.mark.unit
    def test_infer_rnn(self, rnn_model):
        """Test inferring input for RNN model."""
        device = torch.device('cpu')
        dummy = _infer_dummy_input(rnn_model, device, img_size=64)
        
        # LSTM with batch_first=True expects (batch, seq, features)
        assert dummy.dim() == 3
        assert dummy.shape[2] == 32  # input_size of LSTM

    @pytest.mark.unit
    @pytest.mark.parametrize("unroll", [False, True])
    def test_infer_rnn_channel_first_qat(self, unroll):
        """tsai-style model transposes (batch, c_in, seq) internally; also after QAT wrapping."""
        from neutrino.primitives.quantization.algorithms.qat.qat_lstm import QATLSTM

        class ChannelFirstLSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = QATLSTM(nn.LSTM(1, 16, batch_first=True), wbits=8, abits=8, unroll=unroll)
                self.fc = nn.Linear(16, 5)

            def forward(self, x):
                out, _ = self.rnn(x.transpose(2, 1))
                return self.fc(out[:, -1])

        dummy = _infer_dummy_input(ChannelFirstLSTM(), torch.device('cpu'), img_size=140)

        assert dummy.shape == (1, 1, 140)

    @pytest.mark.unit
    def test_infer_attention(self, attention_model):
        """Test inferring input for attention model."""
        device = torch.device('cpu')
        dummy = _infer_dummy_input(attention_model, device, img_size=64)
        
        # MHA with batch_first=True expects (batch, seq, embed_dim)
        assert dummy.dim() == 3
        assert dummy.shape[2] == 64  # embed_dim

    @pytest.mark.unit
    def test_infer_linear(self, linear_model):
        """Test inferring input for linear model."""
        device = torch.device('cpu')
        dummy = _infer_dummy_input(linear_model, device, img_size=224)
        
        # Should have 128 features
        assert 128 in dummy.shape

    @pytest.mark.unit
    def test_infer_custom_size(self, simple_cnn):
        """Test inferring with custom image size."""
        device = torch.device('cpu')
        dummy = _infer_dummy_input(simple_cnn, device, img_size=320)
        
        assert dummy.shape == (1, 3, 320, 320)


# =============================================================================
# Test _ConfigManager
# =============================================================================

class TestConfigManager:
    """Tests for _ConfigManager class."""

    @pytest.mark.unit
    def test_create_default(self):
        """Test creating with default config."""
        config = _ConfigManager()
        
        assert 'img_size' in config
        assert config['img_size'] == 320
        assert config['export_img_size'] == 320
        assert 'wbits' in config
        assert 'abits' in config

    @pytest.mark.unit
    def test_create_from_dict(self, config_dict):
        """Test creating from dict."""
        config = _ConfigManager(config_dict)
        
        assert config['img_size'] == 224
        assert config['wbits'] == 8

    @pytest.mark.unit
    def test_create_from_yaml(self):
        """Test creating from YAML file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({'wbits': 4, 'abits': 4}, f)
            yaml_path = f.name
        
        try:
            config = _ConfigManager(yaml_path)
            assert config['wbits'] == 4
            assert config['abits'] == 4
        finally:
            os.unlink(yaml_path)

    @pytest.mark.unit
    def test_create_from_json(self):
        """Test creating from JSON file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({'wbits': 4, 'abits': 4}, f)
            json_path = f.name
        
        try:
            config = _ConfigManager(json_path)
            assert config['wbits'] == 4
            assert config['abits'] == 4
        finally:
            os.unlink(json_path)

    @pytest.mark.unit
    def test_create_with_overrides(self, config_dict):
        """Test creating with overrides."""
        config = _ConfigManager(config_dict, wbits=4)
        
        assert config['wbits'] == 4

    @pytest.mark.unit
    def test_get_method(self, config_dict):
        """Test get method."""
        config = _ConfigManager(config_dict)
        
        assert config.get('wbits') == 8
        assert config.get('nonexistent', 'default') == 'default'

    @pytest.mark.unit
    def test_contains(self, config_dict):
        """Test __contains__ method."""
        config = _ConfigManager(config_dict)
        
        assert 'wbits' in config
        assert 'nonexistent' not in config

    @pytest.mark.unit
    def test_update(self, config_dict):
        """Test update method."""
        config = _ConfigManager(config_dict)
        config.update(wbits=4, new_key='value')
        
        assert config['wbits'] == 4
        assert config['new_key'] == 'value'

    @pytest.mark.unit
    def test_to_dict(self, config_dict):
        """Test to_dict method."""
        config = _ConfigManager(config_dict)
        d = config.to_dict()
        
        assert isinstance(d, dict)
        assert d['wbits'] == 8

    @pytest.mark.unit
    def test_validate_keys(self, config_dict):
        """Test validate_keys method."""
        config = _ConfigManager(config_dict)
        
        # Should not raise
        config.validate_keys(['wbits', 'abits'])
        
        # Should raise
        with pytest.raises(ValueError):
            config.validate_keys(['nonexistent_key'])

    @pytest.mark.unit
    def test_file_not_found(self):
        """Test with non-existent file."""
        with pytest.raises(FileNotFoundError):
            _ConfigManager('/nonexistent/config.yaml')

    @pytest.mark.unit
    def test_img_size_below_export_img_size_only_warns(self, caplog):
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'):
            config = _ConfigManager({'img_size': 224, 'export_img_size': 320})
        assert config['img_size'] == 224 and config['export_img_size'] == 320
        assert 'export_img_size' in caplog.text

    @pytest.mark.unit
    @pytest.mark.parametrize('img_size', [320, 640])
    def test_img_size_at_or_above_export_img_size_does_not_warn(self, caplog, img_size):
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'):
            _ConfigManager({'img_size': img_size, 'export_img_size': 320})
        assert 'export_img_size' not in caplog.text

    @pytest.mark.unit
    def test_update_to_smaller_img_size_warns(self, caplog):
        config = _ConfigManager({'img_size': 320, 'export_img_size': 320})
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'):
            config.update(img_size=160)
        assert 'export_img_size' in caplog.text


class TestExportDevice:

    @pytest.mark.unit
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("method", ["export", "ptq_export"])
    def test_export_follows_model_after_device_move(self, simple_cnn, tmp_path, monkeypatch, method):
        adapter = ModelAdapter(simple_cnn, config_dict={
            'onnx_mapping_dir': str(tmp_path),
            'data_source': 'imagenet',
            'calib_path': str(tmp_path),
        })
        assert adapter.device.type == 'cpu'
        simple_cnn.cuda()

        class ExportReached(Exception):
            pass

        def check_export(**kwargs):
            device = next(kwargs['model'].parameters()).device
            assert kwargs['dummy_input'].device == device
            assert kwargs['device'] == device
            raise ExportReached()

        monkeypatch.setattr('neutrino.model_adapter.export_with_validation', check_export)
        with pytest.raises(ExportReached):
            getattr(adapter, method)(model=simple_cnn, out_dir=str(tmp_path / 'export'))


class TestReduceRangeWarning:

    class _Stop(Exception):
        pass

    def _adapter(self, simple_cnn, tmp_path, monkeypatch, reduce_range):
        from neutrino.model_adapter import _ONNXExporter

        def stop(*args, **kwargs):
            raise self._Stop()

        monkeypatch.setattr(_ONNXExporter, '_next_folder', staticmethod(stop))
        return ModelAdapter(simple_cnn, config_dict={
            'reduce_range': reduce_range, 'onnx_mapping_dir': str(tmp_path)})

    @pytest.mark.unit
    def test_qat_export_with_reduce_range_warns(self, simple_cnn, tmp_path, monkeypatch, caplog):
        adapter = self._adapter(simple_cnn, tmp_path, monkeypatch, reduce_range=True)
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'), pytest.raises(self._Stop):
            adapter.export(out_dir=str(tmp_path))
        assert 'reduce_range' in caplog.text
        assert adapter._config['reduce_range'] is True

    @pytest.mark.unit
    def test_qat_export_without_reduce_range_does_not_warn(self, simple_cnn, tmp_path, monkeypatch, caplog):
        adapter = self._adapter(simple_cnn, tmp_path, monkeypatch, reduce_range=False)
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'), pytest.raises(self._Stop):
            adapter.export(out_dir=str(tmp_path))
        assert 'reduce_range' not in caplog.text

    @pytest.mark.unit
    def test_ptq_export_with_reduce_range_does_not_warn(self, simple_cnn, tmp_path, monkeypatch, caplog):
        adapter = self._adapter(simple_cnn, tmp_path, monkeypatch, reduce_range=True)
        adapter.update_config(w_quant_bits=8, a_quant_bits=8, calib_path=str(tmp_path), data_source='imagenet')
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'), pytest.raises(self._Stop):
            adapter.ptq_export(out_dir=str(tmp_path))
        assert 'reduce_range' not in caplog.text


class TestSkipModulesToOnnxNodes:

    def _exporter(self, tmp_path, **config):
        from neutrino.model_adapter import _ONNXExporter
        cfg = _ConfigManager({'onnx_mapping_dir': str(tmp_path), **config})
        mapping = _BitwidthMappingManager(cfg)
        mapping.pytorch_to_onnx = {'model.22.dfl.conv': '/model.22/dfl/conv/Conv', '0': '/0/Conv'}
        return _ONNXExporter(cfg, mapping, torch.device('cpu'))

    @pytest.mark.unit
    def test_skip_modules_are_resolved_to_onnx_nodes(self, tmp_path):
        exporter = self._exporter(tmp_path, skip_modules=['model.22.dfl.conv'])
        assert exporter._skip_module_nodes() == ['/model.22/dfl/conv/Conv']

    @pytest.mark.unit
    def test_unmapped_skip_module_warns(self, tmp_path, caplog):
        exporter = self._exporter(tmp_path, skip_modules=['missing'])
        with caplog.at_level('WARNING', logger='neutrino.model_adapter'):
            assert exporter._skip_module_nodes() == []
        assert 'missing' in caplog.text


# =============================================================================
# Test _BitwidthMappingManager
# =============================================================================

class TestBitwidthMappingManager:
    """Tests for _BitwidthMappingManager class."""

    @pytest.mark.unit
    def test_quantization_type_inheritance(self):
        manager = _BitwidthMappingManager(_ConfigManager({
            'quantization_type': {'weights': 'qmn', 'qmn_rounding': 'nearest'},
            'layer_quant_config': {
                '0': {'quantization_type': {'weights': 'scale_offset', 'qmn_rounding': 'ceil'}},
                '2': {'quantization_type': {'activations': 'scale_offset'}},
            },
        }))
        mapping = manager._build_layer_quant_mapping({'0': 'first', '2': 'second'}, 8)
        assert mapping['first']['quantization_type'] == {
            'weights': 'scale_offset', 'activations': 'scale_offset', 'qmn_rounding': 'ceil',
        }
        assert mapping['second']['quantization_type'] == {
            'weights': 'qmn', 'activations': 'scale_offset', 'qmn_rounding': 'nearest',
        }
        assert mapping['first']['quantization_type']['qmn_rounding'] == 'ceil'
        assert mapping['second']['quantization_type']['qmn_rounding'] == 'nearest'

    @pytest.mark.unit
    @pytest.mark.parametrize('entry,expected', [
        ({}, (4, 4)),
        ({'wbits': 8}, (8, 4)),
        ({'abits': 8}, (4, 8)),
        ({'wbits': 8, 'abits': 8}, (8, 8)),
    ])
    @pytest.mark.parametrize('cached', [False, True])
    def test_io_mapping_precedence(self, simple_cnn, tmp_path, monkeypatch, entry, expected, cached):
        config = _ConfigManager({
            'onnx_mapping_dir': str(tmp_path), 'wbits': 8, 'abits': 8,
            'input_layer_wbits': 4, 'input_layer_abits': 4,
            'output_layer_wbits': 4, 'output_layer_abits': 4,
            'layer_quant_config': {'0': entry, '6': entry},
        })
        manager = _BitwidthMappingManager(config)
        mapping = {'0': '/0/Conv', '2': '/2/Conv', '6': '/6/Gemm'}
        if cached:
            Path(manager.mapping_path).write_text(json.dumps(mapping))
        else:
            monkeypatch.setattr(manager, '_generate_via_onnx_export', lambda *args: (mapping, []))
        manager.generate(simple_cnn, torch.randn(1, 3, 16, 16), save=False)
        for name in ('/0/Conv', '/6/Gemm'):
            settings = manager.onnx_bitwidths[name]
            assert (settings['wbits'], settings['abits']) == expected
        middle = manager.onnx_bitwidths['/2/Conv']
        assert (middle['wbits'], middle['abits']) == (8, 8)

    @pytest.fixture
    def mapping_manager(self, config_dict):
        """Create a mapping manager."""
        config = _ConfigManager(config_dict)
        return _BitwidthMappingManager(config)

    @pytest.mark.unit
    def test_create(self, mapping_manager):
        """Test creating mapping manager."""
        assert mapping_manager.pytorch_to_onnx == {}
        assert mapping_manager.onnx_bitwidths == {}

    @pytest.mark.unit
    def test_has_mappings_false(self, mapping_manager):
        """Test has_mappings when empty."""
        assert mapping_manager.has_mappings() is False

    @pytest.mark.unit
    def test_has_mappings_true(self, mapping_manager):
        """Test has_mappings when populated."""
        mapping_manager.pytorch_to_onnx = {'layer1': '/layer1/Conv'}
        
        assert mapping_manager.has_mappings() is True

    @pytest.mark.unit
    def test_get_checkpoint_data(self, mapping_manager):
        """Test get_checkpoint_data method."""
        mapping_manager.pytorch_to_onnx = {'layer1': '/layer1/Conv'}
        mapping_manager.onnx_bitwidths = {'/layer1/Conv': 8}
        
        data = mapping_manager.get_checkpoint_data()
        
        assert 'onnx_pytorch_mapping' in data
        assert 'onnx_bitwidth_mapping' in data

    @pytest.mark.unit
    def test_load_from_checkpoint(self, mapping_manager):
        """Test load_from_checkpoint method."""
        ckpt = {
            'onnx_pytorch_mapping': {'layer1': '/layer1/Conv'},
            'onnx_bitwidth_mapping': {'/layer1/Conv': 8}
        }
        
        mapping_manager.load_from_checkpoint(ckpt)
        
        assert mapping_manager.pytorch_to_onnx == {'layer1': '/layer1/Conv'}
        assert mapping_manager.onnx_bitwidths == {'/layer1/Conv': 8}


# =============================================================================
# Test ModelAdapter Creation
# =============================================================================

class TestModelAdapterCreation:
    """Tests for ModelAdapter creation."""

    @pytest.mark.unit
    def test_create_basic(self, simple_cnn):
        """Test basic ModelAdapter creation."""
        adapter = ModelAdapter(simple_cnn)
        
        assert adapter.model is simple_cnn
        assert adapter.device == torch.device('cpu')

    @pytest.mark.unit
    def test_create_with_config_dict(self, simple_cnn, config_dict):
        """Test creation with config dict."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        assert adapter._config['wbits'] == 8

    @pytest.mark.unit
    def test_create_with_overrides(self, simple_cnn, config_dict):
        """Test creation with overrides."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict, wbits=4)
        
        assert adapter._config['wbits'] == 4

    @pytest.mark.unit
    def test_repr(self, simple_cnn):
        """Test __repr__ method."""
        adapter = ModelAdapter(simple_cnn)
        
        repr_str = repr(adapter)
        assert 'ModelAdapter' in repr_str
        assert 'Sequential' in repr_str


# =============================================================================
# Test ModelAdapter Configuration
# =============================================================================

class TestModelAdapterConfig:
    """Tests for ModelAdapter configuration methods."""

    @pytest.mark.unit
    def test_update_config(self, simple_cnn, config_dict):
        """Test update_config method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        adapter.update_config(wbits=4, new_param='value')
        
        assert adapter._config['wbits'] == 4
        assert adapter._config['new_param'] == 'value'

    @pytest.mark.unit
    def test_pass_config(self, simple_cnn, config_dict):
        """Test pass_config method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        config = adapter.pass_config()
        
        assert isinstance(config, dict)
        assert config['wbits'] == 8


# =============================================================================
# Test ModelAdapter Mapping Methods
# =============================================================================

class TestModelAdapterMapping:
    """Tests for ModelAdapter mapping methods."""

    @pytest.mark.unit
    def test_get_bitwidth_mapping_paths(self, simple_cnn, config_dict):
        """Test get_bitwidth_mapping_paths method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        paths = adapter.get_bitwidth_mapping_paths()
        
        assert 'mapping_json_path' in paths
        assert 'bitwidth_json_path' in paths

    @pytest.mark.unit
    def test_set_bitwidth_mapping_paths(self, simple_cnn, config_dict):
        """Test set_bitwidth_mapping_paths method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            mapping_path = os.path.join(tmpdir, 'mapping.json')
            bitwidth_path = os.path.join(tmpdir, 'bitwidth.json')
            
            adapter.set_bitwidth_mapping_paths(mapping_path, bitwidth_path)
            
            paths = adapter.get_bitwidth_mapping_paths()
            assert paths['mapping_json_path'] == mapping_path
            assert paths['bitwidth_json_path'] == bitwidth_path

    @pytest.mark.unit
    def test_has_mappings(self, simple_cnn, config_dict):
        """Test has_mappings method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        assert adapter.has_mappings() is False

    @pytest.mark.unit
    def test_get_mappings_for_checkpoint(self, simple_cnn, config_dict):
        """Test get_mappings_for_checkpoint method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        data = adapter.get_mappings_for_checkpoint()
        
        assert 'onnx_pytorch_mapping' in data
        assert 'onnx_bitwidth_mapping' in data

    @pytest.mark.unit
    def test_load_mappings_from_checkpoint(self, simple_cnn, config_dict):
        """Test load_mappings_from_checkpoint method."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        ckpt = {
            'onnx_pytorch_mapping': {'0': '/0/Conv'},
            'onnx_bitwidth_mapping': {'/0/Conv': 8}
        }
        
        adapter.load_mappings_from_checkpoint(ckpt)
        
        assert adapter.onnx_pytorch_mapping == {'0': '/0/Conv'}
        assert adapter.onnx_bitwidth_mapping == {'/0/Conv': 8}

    @pytest.mark.unit
    def test_onnx_pytorch_mapping_property(self, simple_cnn, config_dict):
        """Test onnx_pytorch_mapping property."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        adapter.onnx_pytorch_mapping = {'layer': '/layer/Conv'}
        assert adapter.onnx_pytorch_mapping == {'layer': '/layer/Conv'}

    @pytest.mark.unit
    def test_onnx_bitwidth_mapping_property(self, simple_cnn, config_dict):
        """Test onnx_bitwidth_mapping property."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        adapter.onnx_bitwidth_mapping = {'/layer/Conv': 8}
        assert adapter.onnx_bitwidth_mapping == {'/layer/Conv': 8}


# =============================================================================
# Test ModelAdapter Forward
# =============================================================================

class TestModelAdapterForward:
    """Tests for ModelAdapter forward pass."""

    @pytest.mark.unit
    def test_forward_basic(self, simple_cnn, config_dict):
        """Test basic forward pass."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        x = torch.randn(1, 3, 224, 224)
        out = adapter(x)
        
        assert out.shape == (1, 10)

    @pytest.mark.unit
    def test_forward_with_normalization(self, simple_cnn, config_dict):
        """Test forward with mean/std normalization."""
        config_dict['mean'] = [0.485, 0.456, 0.406]
        config_dict['std'] = [0.229, 0.224, 0.225]
        
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        x = torch.randn(1, 3, 224, 224)
        out = adapter(x)
        
        assert out.shape == (1, 10)


# =============================================================================
# Test ModelAdapter Generate Mapping
# =============================================================================

class TestModelAdapterGenerateMapping:
    """Tests for generate_onnx_bitwidth_mapping method."""

    @pytest.mark.unit
    def test_generate_mapping(self, simple_cnn, config_dict):
        """Test generating ONNX mapping."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter.set_bitwidth_mapping_paths(
                os.path.join(tmpdir, 'mapping.json'),
                os.path.join(tmpdir, 'bitwidth.json')
            )
            
            pt_to_onnx, unmapped = adapter.generate_onnx_bitwidth_mapping(
                default_bits=8,
                save_to_files=True
            )
            
            # Should have some mappings
            assert isinstance(pt_to_onnx, dict)
            assert isinstance(unmapped, list)

    @pytest.mark.unit
    def test_generate_mapping_force(self, simple_cnn, config_dict):
        """Test force regenerating mapping."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter.set_bitwidth_mapping_paths(
                os.path.join(tmpdir, 'mapping.json'),
                os.path.join(tmpdir, 'bitwidth.json')
            )
            
            # Generate first time
            pt_to_onnx1, _ = adapter.generate_onnx_bitwidth_mapping(
                default_bits=8,
                force_regenerate=False
            )
            
            # Force regenerate
            pt_to_onnx2, _ = adapter.generate_onnx_bitwidth_mapping(
                default_bits=8,
                force_regenerate=True
            )
            
            # Both should have mappings
            assert len(pt_to_onnx1) > 0 or len(pt_to_onnx2) > 0

    @pytest.mark.unit
    def test_generate_mapping_uses_layer_bitwidth_overrides(self, simple_cnn, config_dict):
        """Test that ONNX bitwidths preserve per-layer weight overrides."""
        config_dict['layer_quant_config'] = {
            '0': {'wbits': 4},
            '2': {'wbits': 2},
        }
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)

        with tempfile.TemporaryDirectory() as tmpdir:
            adapter.set_bitwidth_mapping_paths(
                os.path.join(tmpdir, 'mapping.json'),
                os.path.join(tmpdir, 'bitwidth.json')
            )

            pt_to_onnx, _ = adapter.generate_onnx_bitwidth_mapping(
                default_bits=8,
                force_regenerate=True,
                save_to_files=True,
            )

            assert adapter.onnx_bitwidth_mapping[pt_to_onnx['0']]['wbits'] == 4
            assert adapter.onnx_bitwidth_mapping[pt_to_onnx['2']]['wbits'] == 2
            assert adapter.onnx_bitwidth_mapping[pt_to_onnx['6']]['wbits'] == 8
            assert adapter.onnx_bitwidth_mapping[pt_to_onnx['0']]['act_symmetric'] is True

            with open(os.path.join(tmpdir, 'bitwidth.json'), 'w') as bitwidth_file:
                json.dump({onnx_name: 8 for onnx_name in pt_to_onnx.values()}, bitwidth_file)

            cached_adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
            cached_adapter.set_bitwidth_mapping_paths(
                os.path.join(tmpdir, 'mapping.json'),
                os.path.join(tmpdir, 'bitwidth.json')
            )
            cached_adapter.generate_onnx_bitwidth_mapping(
                default_bits=8,
                force_regenerate=False,
                save_to_files=False,
            )

            cached_config = cached_adapter.onnx_bitwidth_mapping[pt_to_onnx['0']]
            assert cached_config['wbits'] == 4
            assert cached_config['weight_polarity'] == 'bipolar'


class TestModelAdapterGenerateConfig:
    """Tests for generate_config method."""

    @pytest.mark.unit
    def test_default_image_sizes(self, simple_cnn, tmp_path):
        path = tmp_path / 'qat.yaml'
        cfg = ModelAdapter(simple_cnn).generate_config(path=path)

        assert cfg['img_size'] == 320
        assert cfg['export_img_size'] == 320
        assert cfg['w_quant_bits'] == 8
        assert cfg['a_quant_bits'] == 8
        assert cfg['calib_path'] == 'calib_data/'
        with path.open() as generated:
            saved_config = yaml.safe_load(generated)
        assert saved_config['img_size'] == 320
        assert saved_config['export_img_size'] == 320
        assert saved_config['w_quant_bits'] == 8
        assert saved_config['a_quant_bits'] == 8
        assert saved_config['calib_path'] == 'calib_data/'

    @pytest.mark.unit
    def test_calib_path_can_be_overridden(self, simple_cnn, tmp_path):
        custom_path = str(tmp_path / 'custom_calib')
        cfg = ModelAdapter(
            simple_cnn, config_dict={'calib_path': custom_path}
        ).generate_config(path=None)

        assert cfg['calib_path'] == custom_path

    @pytest.mark.unit
    def test_export_bitwidths_can_be_overridden(self, simple_cnn):
        cfg = ModelAdapter(
            simple_cnn,
            config_dict={'w_quant_bits': 4, 'a_quant_bits': 4},
        ).generate_config(path=None)

        assert cfg['w_quant_bits'] == 4
        assert cfg['a_quant_bits'] == 4

    @pytest.mark.unit
    def test_rejects_unknown_calibrate_method(self, simple_cnn, config_dict):
        with pytest.raises(ValueError, match='calibrate_method'):
            ModelAdapter(
                simple_cnn,
                config_dict={**config_dict, 'calibrate_method': 'Unknown'},
            )

    @pytest.mark.unit
    def test_rejects_invalid_layer_config_before_export(self, simple_cnn, config_dict):
        config_dict['layer_quant_config'] = {'0': {'act_symmetric': 'true'}}

        with pytest.raises(ValueError, match=r'0\.act_symmetric'):
            ModelAdapter(simple_cnn, config_dict=config_dict)

    @pytest.mark.unit
    def test_lists_all_quantizable_layers(self, simple_cnn, config_dict):
        cfg = ModelAdapter(simple_cnn, config_dict=config_dict).generate_config(path=None)

        assert cfg['bn_fuse'] is False
        assert list(cfg['layer_quant_config']) == ['0', '2', '6']
        assert cfg['layer_quant_config']['0'] == {
            'wbits': 8, 'abits': 8,
            'weight_polarity': 'bipolar', 'weight_channel_quant': False,
            'act_polarity': 'bipolar', 'act_symmetric': True,
            'quantization_type': {
                'weights': 'scale_offset',
                'activations': 'scale_offset',
                'qmn_rounding': 'mse',
            },
        }

    @pytest.mark.unit
    def test_quantization_type_defaults_and_yaml_roundtrip(self, simple_cnn, tmp_path):
        path = tmp_path / 'qat.yaml'
        cfg = ModelAdapter(simple_cnn).generate_config(path=path)
        expected = {'weights': 'scale_offset', 'activations': 'scale_offset'}
        expected_type = {**expected, 'qmn_rounding': 'mse'}
        assert cfg['quantization_type'] == expected_type
        for entry in cfg['layer_quant_config'].values():
            assert entry['quantization_type'] == expected_type
        assert cfg['quantization_type']['qmn_rounding'] == 'mse'
        assert yaml.safe_load(path.read_text()) == cfg
        assert ModelAdapter(simple_cnn, config_dict=path).generate_config(path=None) == cfg
        cfg['layer_quant_config']['0']['quantization_type']['weights'] = 'qmn'
        assert cfg['quantization_type'] == expected_type
        assert cfg['layer_quant_config']['2']['quantization_type'] == expected_type

    @pytest.mark.unit
    def test_quantization_type_partial_overrides(self, simple_cnn, tmp_path):
        config = {
            'quantization_type': {'weights': 'qmn'},
            'layer_quant_config': {
                '0': {'quantization_type': {'weights': 'scale_offset'}},
                '2': {'quantization_type': {'activations': 'scale_offset'}},
            },
        }
        original = deepcopy(config)
        path = tmp_path / 'qat.yaml'
        cfg = ModelAdapter(simple_cnn, config_dict=config).generate_config(path=path)
        assert cfg['quantization_type'] == {
            'weights': 'qmn', 'activations': 'scale_offset', 'qmn_rounding': 'mse',
        }
        assert cfg['layer_quant_config']['0']['quantization_type'] == {
            'weights': 'scale_offset', 'activations': 'scale_offset', 'qmn_rounding': 'mse',
        }
        for name in ('2', '6'):
            assert cfg['layer_quant_config'][name]['quantization_type'] == cfg['quantization_type']
        assert config == original
        assert yaml.safe_load(path.read_text()) == cfg
        assert ModelAdapter(simple_cnn, config_dict=path).generate_config(path=None) == cfg

    @pytest.mark.unit
    @pytest.mark.parametrize('layer', [False, True], ids=['global', 'layer'])
    @pytest.mark.parametrize('value,error', [
        ({'weights': 'invalid'}, ValueError),
        ({'activations': 'invalid'}, ValueError),
        ({'weights': None}, ValueError),
        ({'weights': ['qmn']}, ValueError),
        ({'activations': 1}, ValueError),
        ({'weigths': 'qmn'}, ValueError),
        (None, TypeError),
        ('scale_offset', TypeError),
        ([], TypeError),
    ])
    def test_rejects_invalid_quantization_type(self, simple_cnn, layer, value, error):
        settings = {'quantization_type': value}
        config = {'layer_quant_config': {'0': settings}} if layer else settings
        with pytest.raises(error, match='quantization_type'):
            ModelAdapter(simple_cnn, config_dict=config)

    @pytest.mark.unit
    @pytest.mark.parametrize('layer', [False, True], ids=['global', 'layer'])
    def test_quantization_type_update_validation(self, simple_cnn, layer):
        adapter = ModelAdapter(simple_cnn)
        settings = {'quantization_type': {'weights': 'invalid'}}
        changes = {'layer_quant_config': {'0': settings}} if layer else settings
        previous = deepcopy(adapter._config.to_dict())
        with pytest.raises(ValueError, match='quantization_type'):
            adapter.update_config(**changes)
        assert adapter._config.to_dict() == previous

    @pytest.mark.unit
    @pytest.mark.parametrize('layer', [False, True], ids=['global', 'layer'])
    def test_quantization_type_accepts_qmn_activations(self, simple_cnn, layer):
        config = (
            {'layer_quant_config': {'0': {'quantization_type': {'activations': 'qmn'}}}}
            if layer else {'quantization_type': {'activations': 'qmn'}}
        )
        cfg = ModelAdapter(simple_cnn, config_dict=config).generate_config(path=None)
        if layer:
            assert cfg['layer_quant_config']['0']['quantization_type']['activations'] == 'qmn'
            assert cfg['layer_quant_config']['2']['quantization_type']['activations'] == 'scale_offset'
        else:
            assert cfg['quantization_type'] == {
                'weights': 'scale_offset', 'activations': 'qmn', 'qmn_rounding': 'mse',
            }
            assert all(
                entry['quantization_type']['activations'] == 'qmn'
                for entry in cfg['layer_quant_config'].values()
            )

    @pytest.mark.unit
    def test_quantization_type_valid_update(self, simple_cnn):
        adapter = ModelAdapter(simple_cnn)
        adapter.update_config(quantization_type={'weights': 'qmn'})
        adapter.update_config(layer_quant_config={
            '0': {'quantization_type': {'weights': 'scale_offset'}},
        })
        cfg = adapter.generate_config(path=None)
        assert cfg['quantization_type']['weights'] == 'qmn'
        assert cfg['layer_quant_config']['0']['quantization_type']['weights'] == 'scale_offset'
        assert cfg['layer_quant_config']['2']['quantization_type']['weights'] == 'qmn'

    @pytest.mark.unit
    def test_qmn_rounding_layer_precedence_and_generation(self, simple_cnn, tmp_path):
        config = {
            'quantization_type': {'qmn_rounding': 'nearest'},
            'layer_quant_config': {'0': {'quantization_type': {'qmn_rounding': 'floor'}}},
        }
        path = tmp_path / 'qat.yaml'
        cfg = ModelAdapter(simple_cnn, config_dict=config).generate_config(path=path)
        assert cfg['quantization_type']['qmn_rounding'] == 'nearest'
        assert cfg['layer_quant_config']['0']['quantization_type']['qmn_rounding'] == 'floor'
        assert cfg['layer_quant_config']['2']['quantization_type']['qmn_rounding'] == 'nearest'
        text = path.read_text()
        assert 'qmn_rounding = mse, nearest, ceil, or floor' in text
        assert 'omitted local fields inherit the corresponding global value.' in text
        assert yaml.safe_load(text) == cfg

    @pytest.mark.unit
    @pytest.mark.parametrize('layer', [False, True], ids=['global', 'layer'])
    @pytest.mark.parametrize('value', ['MSE', 'trunc', None, 1])
    def test_rejects_invalid_nested_qmn_rounding(self, simple_cnn, layer, value):
        config = (
            {'layer_quant_config': {'0': {'quantization_type': {'qmn_rounding': value}}}}
            if layer else {'quantization_type': {'qmn_rounding': value}}
        )
        with pytest.raises(ValueError, match='quantization_type.qmn_rounding'):
            ModelAdapter(simple_cnn, config_dict=config)

    @pytest.mark.unit
    def test_qmn_rounding_update_validation(self, simple_cnn):
        adapter = ModelAdapter(simple_cnn)
        previous = deepcopy(adapter._config.to_dict())
        with pytest.raises(ValueError, match='quantization_type.qmn_rounding'):
            adapter.update_config(quantization_type={'qmn_rounding': 'trunc'})
        assert adapter._config.to_dict() == previous

    @pytest.mark.unit
    def test_excludes_mha_internals(self, attention_model, config_dict):
        cfg = ModelAdapter(attention_model, config_dict=config_dict).generate_config(path=None)

        assert list(cfg['layer_quant_config']) == ['attn', 'fc']

    @pytest.mark.unit
    def test_rnn_entries_get_rnn_unroll(self, conv_lstm_model, config_dict):
        config_dict['rnn_unroll'] = True
        cfg = ModelAdapter(conv_lstm_model, config_dict=config_dict).generate_config(path=None)

        assert cfg['layer_quant_config']['lstm']['rnn_unroll'] is True
        assert 'rnn_unroll' not in cfg['layer_quant_config']['conv']
        assert 'rnn_unroll' not in cfg['layer_quant_config']['fc']

    @pytest.mark.unit
    def test_rejects_non_bool_rnn_unroll(self, conv_lstm_model, config_dict):
        config_dict['layer_quant_config'] = {'lstm': {'rnn_unroll': 'yes'}}

        with pytest.raises(ValueError, match=r'lstm\.rnn_unroll'):
            ModelAdapter(conv_lstm_model, config_dict=config_dict)

    @pytest.mark.unit
    def test_places_time_series_keys_in_sections(self, conv_lstm_model, config_dict, tmp_path):
        path = tmp_path / 'qat.yaml'
        config_dict.update(qat_checkpoint=None, default_bits=8, act_channel_quant=False)
        ModelAdapter(conv_lstm_model, config_dict=config_dict).generate_config(path=path)

        text = path.read_text()
        assert '# Additional configuration options' not in text
        assert text.index('# Quantization config') < text.index('qat_checkpoint: null') < text.index('# ONNX mapping files')
        assert text.index('# Keys not read by Neutrino') < text.index('default_bits: 8')
        assert 'act_channel_quant: false' in text

    @pytest.mark.unit
    def test_writes_qmn_training_flags(self, simple_cnn, config_dict, tmp_path):
        path = tmp_path / 'qat.yaml'
        cfg = ModelAdapter(simple_cnn, config_dict=config_dict).generate_config(path=path)
        assert cfg['share_activation_scales'] is False
        assert cfg['qmn_aware_training'] is False

        text = path.read_text()
        assert '# Additional configuration options' not in text
        quant = text.index('# Quantization config')
        assert quant < text.index('share_activation_scales: false') < text.index('# Optional input/output')
        assert quant < text.index('qmn_aware_training: false') < text.index('# Optional input/output')
        assert '# share_activation_scales: true or false (default false).' in text
        assert '# qmn_aware_training: true or false (default false).' in text

        config_dict.update(share_activation_scales=True, qmn_aware_training=True)
        cfg = ModelAdapter(simple_cnn, config_dict=config_dict).generate_config(path=None)
        assert cfg['share_activation_scales'] is True
        assert cfg['qmn_aware_training'] is True

    @pytest.mark.unit
    def test_preserves_existing_overrides(self, simple_cnn, config_dict):
        config_dict['layer_quant_config'] = {'2': {'wbits': 4}}
        cfg = ModelAdapter(simple_cnn, config_dict=config_dict).generate_config(path=None)

        assert cfg['layer_quant_config']['2']['wbits'] == 4
        assert cfg['layer_quant_config']['0']['wbits'] == 8

    @pytest.mark.unit
    def test_written_yaml_is_loadable(self, simple_cnn, config_dict):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'qat.yaml')
            cfg = ModelAdapter(simple_cnn, config_dict=config_dict).generate_config(path=path)

            reloaded = ModelAdapter(simple_cnn, config_dict=path)
            assert set(reloaded._config['layer_quant_config']) == {'0', '2', '6'}
            assert reloaded._config['skip_modules'] == []
            assert reloaded._config['nodes_to_exclude'] == []
            assert cfg['skip_modules'] == []
            assert cfg['nodes_to_exclude'] == []
            for key in ('input_layer_wbits', 'input_layer_abits',
                        'output_layer_wbits', 'output_layer_abits'):
                assert reloaded._config[key] is None

            with open(path) as generated:
                text = generated.read()
            assert text.index('# Layer getter config') < text.index('# Quantization config')
            assert text.index('# Quantization config') < text.index('# ONNX mapping files')
            assert text.index('# ONNX mapping files') < text.index('# Export config')
            assert 'skip_modules: []' in text
            assert 'nodes_to_exclude: []' in text
            assert text.index('# Optional input/output layer bitwidths') < text.index('# ONNX mapping files')
            assert 'input_layer_wbits: null' in text
            assert 'input_layer_abits: null' in text
            assert 'output_layer_wbits: null' in text
            assert 'output_layer_abits: null' in text
            assert '# calibrate_method: MinMax, Entropy, Percentile, or Distribution (experimental).' in text
            assert '# weight_polarity, act_polarity: bipolar (signed) or unipolar (unsigned).' in text
            assert 'even if pattern would exclude it' in text
            assert 'default_bits' not in text and 'act_channel_quant' not in text

    @pytest.mark.unit
    def test_written_yaml_preserves_io_bitwidth_overrides(self, simple_cnn, config_dict):
        io_bits = {
            'input_layer_wbits': 2,
            'input_layer_abits': 16,
            'output_layer_wbits': 2,
            'output_layer_abits': 4,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'qat.yaml')
            ModelAdapter(simple_cnn, config_dict={**config_dict, **io_bits}).generate_config(path=path)

            with open(path) as generated:
                reloaded = yaml.safe_load(generated)
            assert {key: reloaded[key] for key in io_bits} == io_bits


# =============================================================================
# Test Quantizer Classes
# =============================================================================

class TestQuantizerClasses:
    """Tests for Quantizer classes from quantize.py."""

    @pytest.mark.unit
    def test_import_quantizer(self):
        """Test that Quantizer can be imported."""
        from neutrino.primitives.quantization.quantize import ModelQuantize
        assert ModelQuantize is not None

    @pytest.mark.unit
    def test_quantization_operation(self):
        """Test QuantizationOperation class."""
        from neutrino.primitives.quantization.base.quantizer import (
            QuantizationOperation,
        )
        
        op = QuantizationOperation(method='qat', wbits=8, abits=8)
        
        assert op.wbits == 8
        assert op.abits == 8
        assert op.name == 'qat'

    @pytest.mark.unit
    def test_quantization_operation_q_params(self):
        """Test QuantizationOperation q_params property."""
        from neutrino.primitives.quantization.base.quantizer import (
            QuantizationOperation,
        )
        
        op = QuantizationOperation(
            method='qat',
            wbits=8,
            abits=8,
            weight_polarity='bipolar'
        )
        
        params = op.q_params
        
        assert params['wbits'] == 8
        assert params['abits'] == 8
        assert params['weight_polarity'] == 'bipolar'

    @pytest.mark.unit
    def test_quantization_operation_to_dict(self):
        """Test QuantizationOperation to_dict method."""
        from neutrino.primitives.quantization.base.quantizer import (
            QuantizationOperation,
        )
        
        op = QuantizationOperation(method='qat', wbits=8, abits=8)
        d = op.to_dict()
        
        assert d['method'] == 'qat'
        assert d['wbits'] == 8
        assert d['abits'] == 8

    @pytest.mark.unit
    def test_quantization_operation_default_params(self):
        """Test QuantizationOperation default params."""
        from neutrino.primitives.quantization.base.quantizer import (
            QuantizationOperation,
        )
        
        # Check default params map exists
        assert hasattr(QuantizationOperation, 'DEFAULT_PARAMS_MAP')
        assert 'qat_8' in QuantizationOperation.DEFAULT_PARAMS_MAP
        assert 'qat_4' in QuantizationOperation.DEFAULT_PARAMS_MAP


# =============================================================================
# Test Integration
# =============================================================================

class TestModelAdapterIntegration:
    """Integration tests for ModelAdapter."""

    @pytest.mark.unit
    def test_full_workflow_simple(self, simple_cnn, config_dict):
        """Test simple workflow without actual quantization."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        # Test forward
        x = torch.randn(1, 3, 224, 224)
        out = adapter(x)
        
        assert out.shape == (1, 10)
        
        # Test config access
        assert adapter._config['wbits'] == 8
        
        # Test mapping access
        assert adapter.has_mappings() is False

    @pytest.mark.unit
    def test_adapter_with_different_models(self, config_dict):
        """Test adapter with different model types."""
        models = [
            nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU()),
            nn.Sequential(nn.Linear(128, 64), nn.ReLU()),
        ]
        
        for model in models:
            adapter = ModelAdapter(model, config_dict=config_dict)
            assert adapter.model is model

    @pytest.mark.unit
    def test_adapter_device_detection(self, simple_cnn, config_dict):
        """Test device detection."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        assert adapter.device == torch.device('cpu')

    @pytest.mark.unit
    def test_adapter_save_load_mappings(self, simple_cnn, config_dict):
        """Test saving and loading mappings."""
        adapter = ModelAdapter(simple_cnn, config_dict=config_dict)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            mapping_path = os.path.join(tmpdir, 'mapping.json')
            bitwidth_path = os.path.join(tmpdir, 'bitwidth.json')
            
            adapter.set_bitwidth_mapping_paths(mapping_path, bitwidth_path)
            
            # Set some mappings
            adapter.onnx_pytorch_mapping = {'0': '/0/Conv'}
            adapter.onnx_bitwidth_mapping = {'/0/Conv': 8}
            
            # Save
            adapter.save_mappings_to_files()
            
            # Create new adapter
            adapter2 = ModelAdapter(simple_cnn, config_dict=config_dict)
            adapter2.set_bitwidth_mapping_paths(mapping_path, bitwidth_path)
            
            # Load
            adapter2.load_mappings_from_files()
            
            assert adapter2.onnx_pytorch_mapping == {'0': '/0/Conv'}
