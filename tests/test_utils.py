###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.utils.utils module.

Tests cover:
- Logging configuration
- Path utilities
- Model utilities
- Dict utilities
- String/hash utilities
- Numeric utilities
- Casting utilities
- TorchModuleUtils
- SingletonToken
"""

import pytest
import logging
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import torch
import torch.nn as nn

from neutrino.utils.utils import (
    get_neutrino_root,
    NT_ROOT,
    get_log_formatter,
    get_log_dir,
    get_logger,
    setup_logging,
    StreamToLogger,
    ExecutionStatus,
    Device,
    model_info,
    get_num_params,
    get_num_gradients,
    switch_train_mode,
    get_module_parent_name,
    get_submodule,
    get_submodule_name,
    update_dict,
    update_dict_matching_keys,
    nested_dict_shallow_copy,
    get_string_hash,
    get_timestamp,
    is_integer,
    ceil,
    floor,
    multiple_of,
    split_list_in_chunks,
    cast_tuple,
    cast_list,
    safe_open,
    TorchModuleUtils,
    SingletonToken,
    Missing,
)


# =============================================================================
# Test Path Configuration
# =============================================================================

class TestPathConfiguration:
    """Tests for path configuration utilities."""

    @pytest.mark.unit
    def test_get_neutrino_root(self):
        """Test getting neutrino root directory."""
        root = get_neutrino_root()
        assert isinstance(root, Path)
        assert root.exists()

    @pytest.mark.unit
    def test_nt_root_is_path(self):
        """Test NT_ROOT is a Path object."""
        assert isinstance(NT_ROOT, Path)


# =============================================================================
# Test Logging Configuration
# =============================================================================

class TestLoggingConfiguration:
    """Tests for logging configuration utilities."""

    @pytest.mark.unit
    def test_get_log_formatter(self):
        """Test getting log formatter."""
        formatter = get_log_formatter()
        assert isinstance(formatter, logging.Formatter)

    @pytest.mark.unit
    def test_get_log_dir(self):
        """Test getting log directory."""
        log_dir = get_log_dir()
        # May return None if RANK is not 0 or -1
        if log_dir is not None:
            assert isinstance(log_dir, Path)

    @pytest.mark.unit
    def test_get_logger_default(self):
        """Test getting default logger."""
        logger = get_logger()
        assert isinstance(logger, logging.Logger)
        assert logger.name == 'neutrino'

    @pytest.mark.unit
    def test_get_logger_named(self):
        """Test getting named logger."""
        logger = get_logger('test_module')
        assert isinstance(logger, logging.Logger)
        assert logger.name == 'test_module'

    @pytest.mark.unit
    def test_get_logger_with_file(self):
        """Test getting logger with file handler."""
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            log_file = f.name
        
        try:
            # Clear any existing configuration
            logger = get_logger('test_file_logger', log_file=log_file)
            assert isinstance(logger, logging.Logger)
        finally:
            if os.path.exists(log_file):
                os.unlink(log_file)

    @pytest.mark.unit
    def test_setup_logging(self):
        """Test setup_logging function."""
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = setup_logging(log_dir=tmpdir)
            assert isinstance(logger, logging.Logger)


# =============================================================================
# Test StreamToLogger
# =============================================================================

class TestStreamToLogger:
    """Tests for StreamToLogger class."""

    @pytest.mark.unit
    def test_stream_to_logger_write(self):
        """Test StreamToLogger write method."""
        mock_logger = MagicMock(spec=logging.Logger)
        mock_logger.handlers = []
        
        stream = StreamToLogger(mock_logger, stream=sys.stdout)
        stream.write("Test message\n")
        stream.flush()

    @pytest.mark.unit
    def test_stream_to_logger_flush(self):
        """Test StreamToLogger flush method."""
        mock_logger = MagicMock(spec=logging.Logger)
        mock_logger.handlers = []
        
        stream = StreamToLogger(mock_logger, stream=sys.stdout)
        stream.write("Test")
        stream.flush()


# =============================================================================
# Test Enums
# =============================================================================

class TestEnums:
    """Tests for enum classes."""

    @pytest.mark.unit
    def test_execution_status_success(self):
        """Test ExecutionStatus.SUCCESS."""
        assert ExecutionStatus.SUCCESS.value == 1

    @pytest.mark.unit
    def test_execution_status_failed(self):
        """Test ExecutionStatus.FAILED."""
        assert ExecutionStatus.FAILED.value == 2

    @pytest.mark.unit
    def test_device_cpu(self):
        """Test Device.CPU."""
        assert Device.CPU.value == 'cpu'

    @pytest.mark.unit
    def test_device_gpu(self):
        """Test Device.GPU."""
        assert Device.GPU.value == 'cuda'

    @pytest.mark.unit
    def test_device_from_string_cpu(self):
        """Test Device.from_string for CPU."""
        device = Device.from_string('cpu')
        assert device == Device.CPU

    @pytest.mark.unit
    def test_device_from_string_cuda(self):
        """Test Device.from_string for CUDA."""
        device = Device.from_string('cuda')
        assert device == Device.GPU


# =============================================================================
# Test Model Utilities
# =============================================================================

class TestModelUtilities:
    """Tests for model utility functions."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        return nn.Sequential(
            nn.Conv2d(3, 16, 3),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3),
            nn.Linear(32, 10)
        )

    @pytest.mark.unit
    def test_model_info_verbose(self, simple_model):
        """Test model_info with verbose output."""
        result = model_info(simple_model, verbose=True)
        
        assert result is not None
        assert len(result) == 3
        layers, params, grads = result
        assert layers > 0
        assert params > 0

    @pytest.mark.unit
    def test_model_info_not_verbose(self, simple_model):
        """Test model_info without verbose output."""
        result = model_info(simple_model, verbose=False)
        assert result is None

    @pytest.mark.unit
    def test_model_info_detailed(self, simple_model):
        """Test model_info with detailed output."""
        result = model_info(simple_model, detailed=True, verbose=True)
        assert result is not None

    @pytest.mark.unit
    def test_get_num_params(self, simple_model):
        """Test get_num_params function."""
        num_params = get_num_params(simple_model)
        assert isinstance(num_params, int)
        assert num_params > 0

    @pytest.mark.unit
    def test_get_num_gradients(self, simple_model):
        """Test get_num_gradients function."""
        num_grads = get_num_gradients(simple_model)
        assert isinstance(num_grads, int)
        assert num_grads > 0

    @pytest.mark.unit
    def test_switch_train_mode(self, simple_model):
        """Test switch_train_mode context manager."""
        simple_model.train()
        assert simple_model.training is True
        
        with switch_train_mode(simple_model, is_training=False):
            assert simple_model.training is False
        
        assert simple_model.training is True

    @pytest.mark.unit
    def test_switch_train_mode_restore(self, simple_model):
        """Test switch_train_mode restores original mode."""
        simple_model.eval()
        assert simple_model.training is False
        
        with switch_train_mode(simple_model, is_training=True):
            assert simple_model.training is True
        
        assert simple_model.training is False


# =============================================================================
# Test Module Utilities
# =============================================================================

class TestModuleUtilities:
    """Tests for module utility functions."""

    @pytest.mark.unit
    def test_get_module_parent_name_simple(self):
        """Test get_module_parent_name with simple name."""
        parent, name = get_module_parent_name('conv1')
        assert parent == ''
        assert name == 'conv1'

    @pytest.mark.unit
    def test_get_module_parent_name_nested(self):
        """Test get_module_parent_name with nested name."""
        parent, name = get_module_parent_name('layer1.conv1')
        assert parent == 'layer1'
        assert name == 'conv1'

    @pytest.mark.unit
    def test_get_module_parent_name_deeply_nested(self):
        """Test get_module_parent_name with deeply nested name."""
        parent, name = get_module_parent_name('features.layer1.conv1')
        assert parent == 'features.layer1'
        assert name == 'conv1'

    @pytest.mark.unit
    def test_get_submodule_empty_name(self):
        """Test get_submodule with empty name."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        submodule = get_submodule(model, '')
        assert submodule is model

    @pytest.mark.unit
    def test_get_submodule_simple(self):
        """Test get_submodule with simple name."""
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 16, 3)
            
            def forward(self, x):
                return self.conv1(x)
        
        model = SimpleModel()
        submodule = get_submodule(model, 'conv1')
        assert submodule is model.conv1

    @pytest.mark.unit
    def test_get_submodule_nested(self):
        """Test get_submodule with nested name."""
        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 16, 3),
                    nn.ReLU()
                )
            
            def forward(self, x):
                return self.features(x)
        
        model = NestedModel()
        submodule = get_submodule(model, 'features')
        assert submodule is model.features

    @pytest.mark.unit
    def test_get_submodule_not_found(self):
        """Test get_submodule with non-existent name."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        
        with pytest.raises(AttributeError):
            get_submodule(model, 'nonexistent')

    @pytest.mark.unit
    def test_get_submodule_name(self):
        """Test get_submodule_name function."""
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 16, 3)
            
            def forward(self, x):
                return self.conv1(x)
        
        model = SimpleModel()
        name = get_submodule_name(model.conv1, model)
        assert name == 'conv1'

    @pytest.mark.unit
    def test_get_submodule_name_not_found(self):
        """Test get_submodule_name with non-existent submodule."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        other_module = nn.Linear(10, 5)
        
        name = get_submodule_name(other_module, model)
        assert name is None


# =============================================================================
# Test Dict Utilities
# =============================================================================

class TestDictUtilities:
    """Tests for dictionary utility functions."""

    @pytest.mark.unit
    def test_update_dict_simple(self):
        """Test update_dict with simple dicts."""
        d = {'a': 1, 'b': 2}
        u = {'b': 3, 'c': 4}
        
        result = update_dict(d, u)
        
        assert result['a'] == 1
        assert result['b'] == 3
        assert result['c'] == 4

    @pytest.mark.unit
    def test_update_dict_nested(self):
        """Test update_dict with nested dicts."""
        d = {'a': 1, 'nested': {'x': 10, 'y': 20}}
        u = {'nested': {'y': 30, 'z': 40}}
        
        result = update_dict(d, u)
        
        assert result['nested']['x'] == 10
        assert result['nested']['y'] == 30
        assert result['nested']['z'] == 40

    @pytest.mark.unit
    def test_update_dict_matching_keys(self):
        """Test update_dict_matching_keys function."""
        d = {'a': 1, 'b': 2}
        u = {'b': 3, 'c': 4}
        
        update_dict_matching_keys(d, u)
        
        assert d['a'] == 1
        assert d['b'] == 3
        assert 'c' not in d

    @pytest.mark.unit
    def test_update_dict_matching_keys_nested(self):
        """Test update_dict_matching_keys with nested dicts."""
        d = {'a': 1, 'nested': {'x': 10, 'y': 20}}
        u = {'nested': {'y': 30, 'z': 40}}
        
        update_dict_matching_keys(d, u)
        
        assert d['nested']['x'] == 10
        assert d['nested']['y'] == 30
        assert 'z' not in d['nested']

    @pytest.mark.unit
    def test_nested_dict_shallow_copy(self):
        """Test nested_dict_shallow_copy function."""
        original = {'a': 1, 'nested': {'x': 10, 'y': 20}}
        
        copied = nested_dict_shallow_copy(original)
        
        # Modify copy
        copied['a'] = 2
        copied['nested']['x'] = 100
        
        # Original should be unchanged at top level
        assert original['a'] == 1
        # Nested dicts are also copied
        assert original['nested']['x'] == 10


# =============================================================================
# Test String/Hash Utilities
# =============================================================================

class TestStringHashUtilities:
    """Tests for string and hash utilities."""

    @pytest.mark.unit
    def test_get_string_hash(self):
        """Test get_string_hash function."""
        hash1 = get_string_hash("test")
        hash2 = get_string_hash("test")
        hash3 = get_string_hash("other")
        
        assert hash1 == hash2
        assert hash1 != hash3
        assert len(hash1) == 16

    @pytest.mark.unit
    def test_get_string_hash_custom_length(self):
        """Test get_string_hash with custom length."""
        hash_val = get_string_hash("test", max_hash_symbols=8)
        assert len(hash_val) == 8

    @pytest.mark.unit
    def test_get_string_hash_non_string(self):
        """Test get_string_hash with non-string input."""
        hash_val = get_string_hash(12345)
        assert isinstance(hash_val, str)
        assert len(hash_val) == 16

    @pytest.mark.unit
    def test_get_timestamp(self):
        """Test get_timestamp function."""
        timestamp = get_timestamp()
        assert isinstance(timestamp, str)
        assert '_' in timestamp
        assert '-' in timestamp


# =============================================================================
# Test Numeric Utilities
# =============================================================================

class TestNumericUtilities:
    """Tests for numeric utilities."""

    @pytest.mark.unit
    def test_is_integer_int(self):
        """Test is_integer with int."""
        assert is_integer(5) is True

    @pytest.mark.unit
    def test_is_integer_float_whole(self):
        """Test is_integer with whole float."""
        assert is_integer(5.0) is True

    @pytest.mark.unit
    def test_is_integer_float_fractional(self):
        """Test is_integer with fractional float."""
        assert is_integer(5.5) is False

    @pytest.mark.unit
    def test_is_integer_string(self):
        """Test is_integer with string."""
        assert is_integer("5") is False

    @pytest.mark.unit
    def test_ceil(self):
        """Test ceil function."""
        assert ceil(4.2) == 5
        assert ceil(4.0) == 4
        assert ceil(-4.2) == -4

    @pytest.mark.unit
    def test_floor(self):
        """Test floor function."""
        assert floor(4.8) == 4
        assert floor(4.0) == 4
        assert floor(-4.2) == -5

    @pytest.mark.unit
    def test_multiple_of_scalar(self):
        """Test multiple_of with scalar."""
        assert multiple_of(7, 4) == 8
        assert multiple_of(8, 4) == 8
        assert multiple_of(9, 4) == 12

    @pytest.mark.unit
    def test_multiple_of_tuple(self):
        """Test multiple_of with tuple."""
        result = multiple_of((7, 9, 11), 4)
        assert result == (8, 12, 12)

    @pytest.mark.unit
    def test_split_list_in_chunks(self):
        """Test split_list_in_chunks function."""
        arr = [1, 2, 3, 4, 5, 6, 7]
        chunks = split_list_in_chunks(arr, 3)
        
        assert len(chunks) == 3
        assert chunks[0] == [1, 2, 3]
        assert chunks[1] == [4, 5, 6]
        assert chunks[2] == [7]


# =============================================================================
# Test Casting Utilities
# =============================================================================

class TestCastingUtilities:
    """Tests for casting utilities."""

    @pytest.mark.unit
    def test_cast_tuple_from_none(self):
        """Test cast_tuple with None."""
        result = cast_tuple(None)
        assert result == ()

    @pytest.mark.unit
    def test_cast_tuple_from_tuple(self):
        """Test cast_tuple with tuple."""
        result = cast_tuple((1, 2, 3))
        assert result == (1, 2, 3)

    @pytest.mark.unit
    def test_cast_tuple_from_list(self):
        """Test cast_tuple with list."""
        result = cast_tuple([1, 2, 3])
        assert result == (1, 2, 3)

    @pytest.mark.unit
    def test_cast_tuple_from_scalar(self):
        """Test cast_tuple with scalar."""
        result = cast_tuple(5)
        assert result == (5,)

    @pytest.mark.unit
    def test_cast_tuple_from_string(self):
        """Test cast_tuple with string."""
        result = cast_tuple("test")
        assert result == ("test",)

    @pytest.mark.unit
    def test_cast_list_from_none(self):
        """Test cast_list with None."""
        result = cast_list(None)
        assert result == []

    @pytest.mark.unit
    def test_cast_list_from_list(self):
        """Test cast_list with list."""
        result = cast_list([1, 2, 3])
        assert result == [1, 2, 3]

    @pytest.mark.unit
    def test_cast_list_from_tuple(self):
        """Test cast_list with tuple."""
        result = cast_list((1, 2, 3))
        assert result == [1, 2, 3]

    @pytest.mark.unit
    def test_cast_list_from_scalar(self):
        """Test cast_list with scalar."""
        result = cast_list(5)
        assert result == [5]


# =============================================================================
# Test File Utilities
# =============================================================================

class TestFileUtilities:
    """Tests for file utilities."""

    @pytest.mark.unit
    def test_safe_open_normal_file(self):
        """Test safe_open with normal file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("test content")
            temp_path = Path(f.name)
        
        try:
            with safe_open(temp_path, 'r') as f:
                content = f.read()
            assert content == "test content"
        finally:
            temp_path.unlink()


# =============================================================================
# Test TorchModuleUtils
# =============================================================================

class TestTorchModuleUtils:
    """Tests for TorchModuleUtils class."""

    @pytest.mark.unit
    def test_is_conv_true(self):
        """Test is_conv returns True for conv layers."""
        conv = nn.Conv2d(3, 16, 3)
        assert TorchModuleUtils.is_conv(conv) is True

    @pytest.mark.unit
    def test_is_conv_false(self):
        """Test is_conv returns False for non-conv layers."""
        linear = nn.Linear(10, 5)
        assert TorchModuleUtils.is_conv(linear) is False

    @pytest.mark.unit
    def test_conv_dim_2d(self):
        """Test conv_dim for Conv2d."""
        conv = nn.Conv2d(3, 16, 3)
        assert TorchModuleUtils.conv_dim(conv) == 2

    @pytest.mark.unit
    def test_conv_dim_1d(self):
        """Test conv_dim for Conv1d."""
        conv = nn.Conv1d(3, 16, 3)
        assert TorchModuleUtils.conv_dim(conv) == 1

    @pytest.mark.unit
    def test_conv_dim_non_conv(self):
        """Test conv_dim raises for non-conv."""
        linear = nn.Linear(10, 5)
        with pytest.raises(TypeError):
            TorchModuleUtils.conv_dim(linear)

    @pytest.mark.unit
    def test_is_transpose_true(self):
        """Test is_transpose returns True for transposed conv."""
        conv_t = nn.ConvTranspose2d(16, 3, 3)
        assert TorchModuleUtils.is_transpose(conv_t) is True

    @pytest.mark.unit
    def test_is_transpose_false(self):
        """Test is_transpose returns False for normal conv."""
        conv = nn.Conv2d(3, 16, 3)
        assert TorchModuleUtils.is_transpose(conv) is False

    @pytest.mark.unit
    def test_conv_forward_cls_1d(self):
        """Test conv_forward_cls for Conv1d."""
        conv = nn.Conv1d(3, 16, 3)
        cls = TorchModuleUtils.conv_forward_cls(conv)
        assert cls == nn.Conv1d

    @pytest.mark.unit
    def test_conv_forward_cls_2d(self):
        """Test conv_forward_cls for Conv2d."""
        conv = nn.Conv2d(3, 16, 3)
        cls = TorchModuleUtils.conv_forward_cls(conv)
        assert cls == nn.Conv2d

    @pytest.mark.unit
    def test_conv_forward_cls_3d(self):
        """Test conv_forward_cls for Conv3d."""
        conv = nn.Conv3d(3, 16, 3)
        cls = TorchModuleUtils.conv_forward_cls(conv)
        assert cls == nn.Conv3d

    @pytest.mark.unit
    def test_get_layer_size_conv(self):
        """Test get_layer_size for conv layer."""
        conv = nn.Conv2d(3, 16, 3)
        size = TorchModuleUtils.get_layer_size(conv)
        # 3*16*3*3 + 16 = 432 + 16 = 448
        assert size == 448

    @pytest.mark.unit
    def test_get_layer_size_linear(self):
        """Test get_layer_size for linear layer."""
        linear = nn.Linear(10, 5)
        size = TorchModuleUtils.get_layer_size(linear)
        # 10*5 + 5 = 55
        assert size == 55

    @pytest.mark.unit
    def test_get_layer_size_list(self):
        """Test get_layer_size for list of layers."""
        layers = [nn.Linear(10, 5), nn.Linear(5, 2)]
        size = TorchModuleUtils.get_layer_size(layers)
        # (10*5 + 5) + (5*2 + 2) = 55 + 12 = 67
        assert size == 67

    @pytest.mark.unit
    def test_get_out_channels_conv(self):
        """Test get_out_channels for conv layer."""
        conv = nn.Conv2d(3, 16, 3)
        assert TorchModuleUtils.get_out_channels(conv) == 16

    @pytest.mark.unit
    def test_get_out_channels_linear(self):
        """Test get_out_channels for linear layer."""
        linear = nn.Linear(10, 5)
        assert TorchModuleUtils.get_out_channels(linear) == 5

    @pytest.mark.unit
    def test_get_out_channels_unsupported(self):
        """Test get_out_channels raises for unsupported type."""
        relu = nn.ReLU()
        with pytest.raises(NotImplementedError):
            TorchModuleUtils.get_out_channels(relu)


# =============================================================================
# Test SingletonToken
# =============================================================================

class TestSingletonToken:
    """Tests for SingletonToken class."""

    @pytest.mark.unit
    def test_missing_singleton(self):
        """Test Missing is a singleton."""
        from neutrino.utils.utils import Missing, _Missing
        
        m1 = Missing
        m2 = _Missing()
        
        assert m1 is m2

    @pytest.mark.unit
    def test_missing_repr(self):
        """Test Missing repr."""
        assert repr(Missing) == '_Missing'

    @pytest.mark.unit
    def test_missing_copy(self):
        """Test Missing copy returns same object."""
        import copy
        
        m1 = Missing
        m2 = copy.copy(m1)
        m3 = copy.deepcopy(m1)
        
        assert m1 is m2
        assert m1 is m3


# =============================================================================
# Test Edge Cases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases."""

    @pytest.mark.unit
    def test_model_info_with_yaml_file(self):
        """Test model_info with model that has yaml_file attribute."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        model.yaml_file = '/path/to/yolov8.yaml'
        
        result = model_info(model, verbose=True)
        assert result is not None

    @pytest.mark.unit
    def test_model_info_with_yaml_dict(self):
        """Test model_info with model that has yaml dict."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        model.yaml = {'yaml_file': '/path/to/model.yaml'}
        
        result = model_info(model, verbose=True)
        assert result is not None

    @pytest.mark.unit
    def test_model_info_fused(self):
        """Test model_info with fused model."""
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        model.is_fused = lambda: True
        
        result = model_info(model, verbose=True)
        assert result is not None

    @pytest.mark.unit
    def test_get_submodule_non_module_attribute(self):
        """Test get_submodule when path leads to non-Module."""
        class ModelWithNonModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 16, 3)
                self.count = 5  # Non-module attribute
            
            def forward(self, x):
                return self.conv(x)
        
        model = ModelWithNonModule()
        
        with pytest.raises(AttributeError):
            get_submodule(model, 'count')
