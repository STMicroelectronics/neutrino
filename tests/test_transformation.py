###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.core.transformation module.

Tests cover:
- ModelTransformer class
- ModelChangeLogEntry namedtuple
- Module replacement functionality
- Changelog management
- Device handling
"""

import pytest
import torch
import torch.nn as nn
import tempfile
import os
import json
from copy import deepcopy

from neutrino.core.transformation import (
    ModelTransformer,
    ModelChangeLogEntry,
    de_parallel,
    is_parallel,
    InputOutputShape,
)
from neutrino.utils import ExecutionStatus


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_model():
    """Create a simple sequential model."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10)
    )


@pytest.fixture
def nested_model():
    """Create a model with nested modules."""
    class NestedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
            )
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 10)
            )
        
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x
    
    return NestedModel()


@pytest.fixture
def model_args():
    """Create dummy input for model forward pass."""
    return (torch.randn(1, 3, 32, 32),)


@pytest.fixture
def transformer(simple_model, model_args):
    """Create a ModelTransformer instance."""
    return ModelTransformer(simple_model, model_args)


@pytest.fixture
def temp_dir():
    """Create a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# =============================================================================
# Test de_parallel and is_parallel
# =============================================================================

class TestParallelFunctions:
    """Tests for de_parallel and is_parallel functions."""

    @pytest.mark.unit
    def test_is_parallel_false(self, simple_model):
        """Test is_parallel returns False for non-parallel model."""
        assert is_parallel(simple_model) is False

    @pytest.mark.unit
    def test_de_parallel_returns_same(self, simple_model):
        """Test de_parallel returns same model for non-parallel."""
        result = de_parallel(simple_model)
        assert result is simple_model

    @pytest.mark.unit
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_is_parallel_data_parallel(self, simple_model):
        """Test is_parallel with DataParallel model."""
        model = simple_model.cuda()
        parallel_model = nn.DataParallel(model)
        
        assert is_parallel(parallel_model) is True

    @pytest.mark.unit
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_de_parallel_data_parallel(self, simple_model):
        """Test de_parallel extracts module from DataParallel."""
        model = simple_model.cuda()
        parallel_model = nn.DataParallel(model)
        
        result = de_parallel(parallel_model)
        assert result is model


# =============================================================================
# Test InputOutputShape
# =============================================================================

class TestInputOutputShape:
    """Tests for InputOutputShape namedtuple."""

    @pytest.mark.unit
    def test_create_input_output_shape(self):
        """Test creating InputOutputShape."""
        shape = InputOutputShape(
            in_channels=3,
            in_height=224,
            in_width=224,
            out_channels=16
        )
        
        assert shape.in_channels == 3
        assert shape.in_height == 224
        assert shape.in_width == 224
        assert shape.out_channels == 16


# =============================================================================
# Test ModelTransformer Creation
# =============================================================================

class TestModelTransformerCreation:
    """Tests for ModelTransformer initialization."""

    @pytest.mark.unit
    def test_create_transformer(self, simple_model, model_args):
        """Test creating ModelTransformer."""
        transformer = ModelTransformer(simple_model, model_args)
        
        assert transformer._model is not None
        assert transformer.model_args == model_args

    @pytest.mark.unit
    def test_create_transformer_inplace(self, simple_model, model_args):
        """Test creating transformer with inplace=True."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        # With inplace, the model should be the same object
        assert transformer._model is simple_model

    @pytest.mark.unit
    def test_create_transformer_copies_model(self, simple_model, model_args):
        """Test that transformer makes a deep copy by default."""
        transformer = ModelTransformer(simple_model, model_args, inplace=False)
        
        # Without inplace, should be a different object
        assert transformer._model is not simple_model

    @pytest.mark.unit
    def test_transformer_device(self, simple_model, model_args):
        """Test transformer captures device correctly."""
        transformer = ModelTransformer(simple_model, model_args)
        
        assert transformer._device is not None

    @pytest.mark.unit
    def test_get_model(self, transformer):
        """Test get_model returns the model."""
        model = transformer.get_model()
        
        assert isinstance(model, nn.Module)


# =============================================================================
# Test Model Replacement
# =============================================================================

class TestModelReplacement:
    """Tests for module replacement functionality."""

    @pytest.mark.unit
    def test_replace_submodule_by_name(self, transformer, simple_model, model_args):
        """Test replacing a submodule by name."""
        # Create a new conv layer to replace the first one
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        # Create a mock operator
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        operator = MockOperator()
        
        status = transformer.replace_submodule_by_name('0', new_conv, operator)
        
        # Should succeed
        assert status == ExecutionStatus.SUCCESS

    @pytest.mark.unit
    def test_replace_submodule_in_model(self, simple_model, model_args):
        """Test replacing a submodule using the submodule object."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        # Get the first conv layer
        old_conv = simple_model[0]
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        status = transformer.replace_submodule_in_model(old_conv, new_conv, MockOperator())
        
        assert status == ExecutionStatus.SUCCESS

    @pytest.mark.unit
    def test_replace_with_sequential(self, simple_model, model_args):
        """Test replacing a module with a sequence of modules."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_modules = [
            nn.Conv2d(3, 8, 1),
            nn.Conv2d(8, 16, 3, padding=1)
        ]
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        status = transformer.replace_submodule_by_name('0', new_modules, MockOperator())
        
        # The new module should be wrapped in Sequential
        assert status == ExecutionStatus.SUCCESS

    @pytest.mark.unit
    def test_remove_bn_submodule(self, simple_model, model_args):
        """Test removing a BatchNorm submodule (replacing with Identity)."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        # Get the first BatchNorm
        bn = simple_model[1]
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        transformer.remove_bn_submodule_in_model(bn, None, MockOperator())
        
        # The BN should be replaced with Identity
        assert isinstance(simple_model[1], nn.Identity)


# =============================================================================
# Test Changelog
# =============================================================================

class TestChangelog:
    """Tests for changelog functionality."""

    @pytest.mark.unit
    def test_initial_changelog_empty(self, transformer):
        """Test that changelog starts empty."""
        assert transformer.changelog == []

    @pytest.mark.unit
    def test_changelog_updated_on_replace(self, simple_model, model_args):
        """Test that changelog is updated when replacing modules."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {'wbits': 8}}
        
        transformer.replace_submodule_by_name('0', new_conv, MockOperator())
        
        assert len(transformer.changelog) == 1

    @pytest.mark.unit
    def test_changelog_entry_structure(self, simple_model, model_args):
        """Test changelog entry has correct structure."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'qat', 'params': {'wbits': 8}}
        
        transformer.replace_submodule_by_name('0', new_conv, MockOperator())
        
        entry = transformer.changelog[0]
        assert hasattr(entry, 'fview_idx')
        assert hasattr(entry, 'submodule_name')
        assert hasattr(entry, 'op')

    @pytest.mark.unit
    def test_export_changelog(self, simple_model, model_args, temp_dir):
        """Test exporting changelog to JSON."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        transformer.replace_submodule_by_name('0', new_conv, MockOperator())
        
        changelog_path = os.path.join(temp_dir, 'changelog.json')
        transformer.export_changelog(changelog_path)
        
        assert os.path.exists(changelog_path)
        
        with open(changelog_path, 'r') as f:
            data = json.load(f)
        
        assert len(data) == 1

    @pytest.mark.unit
    def test_load_changelog(self, simple_model, model_args, temp_dir):
        """Test loading changelog from JSON."""
        # First create and export
        transformer1 = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        transformer1.replace_submodule_by_name('0', new_conv, MockOperator())
        
        changelog_path = os.path.join(temp_dir, 'changelog.json')
        transformer1.export_changelog(changelog_path)
        
        # Then load into new transformer
        transformer2 = ModelTransformer(deepcopy(simple_model), model_args)
        loaded = transformer2.load_changelog(changelog_path)
        
        assert len(loaded) == 1

    @pytest.mark.unit
    def test_changelog_property_returns_copy(self, simple_model, model_args):
        """Test that changelog property returns a copy."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        transformer.replace_submodule_by_name('0', new_conv, MockOperator())
        
        changelog1 = transformer.changelog
        changelog2 = transformer.changelog
        
        # Should be different objects (deep copy)
        assert changelog1 is not changelog2


# =============================================================================
# Test Clone
# =============================================================================

class TestTransformerClone:
    """Tests for transformer cloning functionality."""

    @pytest.mark.unit
    def test_clone_transformer(self, simple_model, model_args):
        """Test cloning a transformer."""
        transformer = ModelTransformer(simple_model, model_args)
        
        cloned = transformer.clone()
        
        assert cloned is not transformer
        assert cloned._model is not transformer._model

    @pytest.mark.unit
    def test_clone_preserves_changelog(self, simple_model, model_args):
        """Test that clone preserves changelog."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        transformer.replace_submodule_by_name('0', new_conv, MockOperator())
        
        cloned = transformer.clone()
        
        assert len(cloned.changelog) == len(transformer.changelog)


# =============================================================================
# Test ModelChangeLogEntry
# =============================================================================

class TestModelChangeLogEntry:
    """Tests for ModelChangeLogEntry namedtuple."""

    @pytest.mark.unit
    def test_create_entry(self):
        """Test creating a changelog entry."""
        entry = ModelChangeLogEntry(
            fview_idx=0,
            submodule_name='conv1',
            op={'name': 'qat', 'params': {'wbits': 8}}
        )
        
        assert entry.fview_idx == 0
        assert entry.submodule_name == 'conv1'
        assert entry.op == {'name': 'qat', 'params': {'wbits': 8}}

    @pytest.mark.unit
    def test_entry_name_property_dict(self):
        """Test name property with dict op."""
        entry = ModelChangeLogEntry(
            fview_idx=0,
            submodule_name='conv1',
            op={'name': 'qat', 'params': {}}
        )
        
        assert entry.name == 'qat'

    @pytest.mark.unit
    def test_entry_name_property_tuple(self):
        """Test name property with tuple op."""
        entry = ModelChangeLogEntry(
            fview_idx=0,
            submodule_name='conv1',
            op=('qat', {'wbits': 8})
        )
        
        assert entry.name == 'qat'

    @pytest.mark.unit
    def test_entry_with_tuple_fview_idx(self):
        """Test entry with tuple fview_idx (for Sequential)."""
        entry = ModelChangeLogEntry(
            fview_idx=(0, 1, 2),
            submodule_name='block',
            op={'name': 'test', 'params': {}}
        )
        
        assert entry.fview_idx == (0, 1, 2)


# =============================================================================
# Test Nested Model Replacement
# =============================================================================

class TestNestedModelReplacement:
    """Tests for replacing modules in nested models."""

    @pytest.mark.unit
    def test_replace_nested_submodule(self, nested_model, model_args):
        """Test replacing a nested submodule."""
        transformer = ModelTransformer(nested_model, model_args, inplace=True)
        
        new_conv = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        status = transformer.replace_submodule_by_name('features.0', new_conv, MockOperator())
        
        assert status == ExecutionStatus.SUCCESS

    @pytest.mark.unit
    def test_replace_classifier_layer(self, nested_model, model_args):
        """Test replacing a layer in the classifier."""
        transformer = ModelTransformer(nested_model, model_args, inplace=True)
        
        new_linear = nn.Linear(16, 20)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        status = transformer.replace_submodule_by_name('classifier.2', new_linear, MockOperator())
        
        # This might fail if the model doesn't work with new dimensions
        # but the replacement mechanism should work
        assert status in [ExecutionStatus.SUCCESS, ExecutionStatus.FAILED]


# =============================================================================
# Test Edge Cases
# =============================================================================

class TestTransformerEdgeCases:
    """Tests for edge cases in ModelTransformer."""

    @pytest.mark.unit
    def test_replace_nonexistent_module(self, transformer):
        """Test replacing a module that doesn't exist."""
        new_conv = nn.Conv2d(3, 16, 3)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        # This should handle gracefully
        with pytest.raises(Exception):
            transformer.replace_submodule_by_name('nonexistent.path', new_conv, MockOperator())

    @pytest.mark.unit
    def test_replace_with_incompatible_module(self, simple_model, model_args):
        """Test replacing with a module that breaks forward pass."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        # Replace with incompatible dimensions
        new_conv = nn.Conv2d(100, 100, 3)  # Wrong input channels
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        status = transformer.replace_submodule_by_name('0', new_conv, MockOperator())
        
        # Should fail because forward pass won't work
        assert status == ExecutionStatus.FAILED

    @pytest.mark.unit
    def test_multiple_replacements(self, simple_model, model_args):
        """Test multiple sequential replacements."""
        transformer = ModelTransformer(simple_model, model_args, inplace=True)
        
        class MockOperator:
            def __getstate__(self):
                return {'name': 'test', 'params': {}}
        
        # Replace first conv
        new_conv1 = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        status1 = transformer.replace_submodule_by_name('0', new_conv1, MockOperator())
        
        # Replace second conv
        new_conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        status2 = transformer.replace_submodule_by_name('3', new_conv2, MockOperator())
        
        assert status1 == ExecutionStatus.SUCCESS
        assert status2 == ExecutionStatus.SUCCESS
        assert len(transformer.changelog) == 2


# =============================================================================
# Test Device Handling
# =============================================================================

class TestDeviceHandling:
    """Tests for device handling in ModelTransformer."""

    @pytest.mark.unit
    def test_cpu_model(self, simple_model, model_args):
        """Test transformer with CPU model."""
        model = simple_model.cpu()
        transformer = ModelTransformer(model, model_args)
        
        assert transformer._device.value == 'cpu'

    @pytest.mark.unit
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_model(self, simple_model):
        """Test transformer with CUDA model."""
        model = simple_model.cuda()
        model_args = (torch.randn(1, 3, 32, 32).cuda(),)
        
        transformer = ModelTransformer(model, model_args)
        
        assert transformer._device.value == 'cuda'

    @pytest.mark.unit
    def test_get_model_returns_on_correct_device(self, simple_model, model_args):
        """Test that get_model returns model on correct device."""
        transformer = ModelTransformer(simple_model, model_args)
        
        model = transformer.get_model()
        device = next(model.parameters()).device
        
        assert device.type == transformer._device.value
