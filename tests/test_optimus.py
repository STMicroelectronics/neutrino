###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.core.optimus module.

Tests cover:
- LayerOperator creation and manipulation
- OptimusOperation and its subclasses
- OptimusGenerator and OptimusExecutor
- Optimus primitive registration and execution
- Helper functions (compare_layers, layer_in_graph, etc.)
"""

import pytest
import torch
import torch.nn as nn
import os
import json
import tempfile

from neutrino.core.optimus import (
    LayerOperator,
    OptimusOperation,
    NoneOperation,
    OptimusGenerator,
    OptimusExecutor,
    OptimusApplicator,
    Optimus,
    OptimusSimpleGenerator,
    ABOptimusApplicator,
    ScalingOperation,
    RankSlicingOperation,
    PrimitiveMethod,
    compare_layers,
    extract_module_from_node,
    layer_in_graph,
    update_operator,
    find_module_names,
    find_weight_param_name,
    pytorch_name_to_simple_key,
    load_json_or_empty,
    save_json,
    scale_rank,
)


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_conv_layer():
    """Create a simple Conv2d layer."""
    return nn.Conv2d(3, 16, kernel_size=3, padding=1)


@pytest.fixture
def simple_linear_layer():
    """Create a simple Linear layer."""
    return nn.Linear(64, 32)


@pytest.fixture
def simple_lstm_layer():
    """Create a simple LSTM layer."""
    return nn.LSTM(input_size=32, hidden_size=64, num_layers=1, batch_first=True)


@pytest.fixture
def simple_mha_layer():
    """Create a simple MultiheadAttention layer."""
    return nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)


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
def temp_json_dir():
    """Create a temporary directory for JSON files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# =============================================================================
# Test LayerOperator
# =============================================================================

class TestLayerOperator:
    """Tests for LayerOperator class."""

    @pytest.mark.unit
    def test_create_layer_operator(self, simple_conv_layer):
        """Test creating a LayerOperator."""
        op = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8, 'abits': 8})
        
        assert op.layer is simple_conv_layer
        assert op.name == 'qat'
        assert op.params == {'wbits': 8, 'abits': 8}
        assert op.chained == []

    @pytest.mark.unit
    def test_layer_operator_default_params(self, simple_conv_layer):
        """Test LayerOperator with default params."""
        op = LayerOperator(simple_conv_layer, 'test')
        
        assert op.params == {}

    @pytest.mark.unit
    def test_layer_operator_chain(self, simple_conv_layer):
        """Test chaining operators."""
        op = LayerOperator(simple_conv_layer, 'qat')
        op.chain({'name': 'another_op', 'params': {}})
        
        assert len(op.chained) == 1

    @pytest.mark.unit
    def test_layer_operator_get_param(self, simple_conv_layer):
        """Test getting parameters from operator."""
        op = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8, 'abits': 4})
        
        assert op.get_param('wbits') == 8
        assert op.get_param('abits') == 4
        assert op.get_param('name') == 'qat'
        assert op.get_param('params') == {'wbits': 8, 'abits': 4}

    @pytest.mark.unit
    def test_layer_operator_get_param_default(self, simple_conv_layer):
        """Test getting parameter with default value."""
        op = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8})
        
        assert op.get_param('nonexistent', 'default') == 'default'

    @pytest.mark.unit
    def test_layer_operator_get_param_missing(self, simple_conv_layer):
        """Test getting missing parameter raises KeyError."""
        op = LayerOperator(simple_conv_layer, 'qat', {})
        
        with pytest.raises(KeyError):
            op.get_param('nonexistent')

    @pytest.mark.unit
    def test_layer_operator_repr(self, simple_conv_layer):
        """Test string representation."""
        op = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8})
        
        repr_str = repr(op)
        assert 'LayerOperator' in repr_str
        assert 'qat' in repr_str

    @pytest.mark.unit
    def test_layer_operator_getstate_setstate(self, simple_conv_layer):
        """Test pickling support."""
        op = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8})
        
        state = op.__getstate__()
        assert 'name' in state
        assert 'params' in state
        assert 'chained' in state
        
        new_op = LayerOperator.__new__(LayerOperator)
        new_op.__setstate__(state)
        
        assert new_op.layer is None  # Layer is not pickled
        assert new_op.name == 'qat'
        assert new_op.params == {'wbits': 8}

    @pytest.mark.unit
    def test_layer_operator_factory_from_dict(self, simple_conv_layer):
        """Test factory method with dict input."""
        op = LayerOperator.factory({'name': 'qat', 'params': {'wbits': 8}}, simple_conv_layer)
        
        assert op.name == 'qat'
        assert op.params == {'wbits': 8}

    @pytest.mark.unit
    def test_layer_operator_factory_from_tuple(self, simple_conv_layer):
        """Test factory method with tuple input."""
        op = LayerOperator.factory(('qat', {'wbits': 8}), simple_conv_layer)
        
        assert op.name == 'qat'
        assert op.params == {'wbits': 8}

    @pytest.mark.unit
    def test_layer_operator_factory_from_operator(self, simple_conv_layer):
        """Test factory method with LayerOperator input."""
        original = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8})
        op = LayerOperator.factory(original, simple_conv_layer)
        
        assert op.name == 'qat'
        assert op.params == {'wbits': 8}

    @pytest.mark.unit
    def test_layer_operator_factory_invalid_tuple(self, simple_conv_layer):
        """Test factory method with invalid tuple length."""
        with pytest.raises(TypeError):
            LayerOperator.factory(('a', 'b', 'c', 'd'), simple_conv_layer)

    @pytest.mark.unit
    def test_layer_operator_factory_invalid_type(self, simple_conv_layer):
        """Test factory method with invalid type."""
        with pytest.raises(TypeError):
            LayerOperator.factory(12345, simple_conv_layer)

    @pytest.mark.unit
    def test_make_operator_chain(self, simple_conv_layer):
        """Test make_operator_chain method."""
        op = LayerOperator(simple_conv_layer, 'qat', {'wbits': 8})
        op.chain({'name': 'another', 'params': {}})
        
        chain = list(op.make_operator_chain())
        assert len(chain) == 2


# =============================================================================
# Test OptimusOperation
# =============================================================================

class TestOptimusOperation:
    """Tests for OptimusOperation class."""

    @pytest.mark.unit
    def test_create_operation(self):
        """Test creating an OptimusOperation."""
        op = OptimusOperation('qat')
        
        assert op.name == 'qat'

    @pytest.mark.unit
    def test_operation_to_dict(self):
        """Test converting operation to dict."""
        op = OptimusOperation('qat')
        
        d = op.to_dict()
        assert d == {'name': 'qat'}

    @pytest.mark.unit
    def test_make_layer_operator(self, simple_conv_layer):
        """Test making LayerOperator from operation."""
        op = OptimusOperation('qat')
        
        layer_op = op.make_layer_operator(simple_conv_layer)
        
        assert isinstance(layer_op, LayerOperator)
        assert layer_op.name == 'qat'

    @pytest.mark.unit
    def test_make_from_args(self, simple_conv_layer):
        """Test class method make_from_args."""
        layer_op = OptimusOperation.make_from_args(simple_conv_layer, 'qat')
        
        assert isinstance(layer_op, LayerOperator)
        assert layer_op.name == 'qat'

    @pytest.mark.unit
    def test_factory_from_dict(self):
        """Test factory method with dict."""
        op = OptimusOperation.factory({'name': 'qat'})
        
        assert isinstance(op, OptimusOperation)
        assert op.name == 'qat'

    @pytest.mark.unit
    def test_factory_none(self):
        """Test factory method with None."""
        op = OptimusOperation.factory(None)
        
        assert isinstance(op, NoneOperation)

    @pytest.mark.unit
    def test_factory_operation(self):
        """Test factory method with existing operation."""
        original = OptimusOperation('qat')
        op = OptimusOperation.factory(original)
        
        assert op is original

    @pytest.mark.unit
    def test_iter_over(self, simple_conv_layer):
        """Test iter_over static method."""
        op = OptimusOperation('qat')
        make_method = op.make_layer_operator
        
        iter_make = OptimusOperation.iter_over(make_method)
        results = list(iter_make([simple_conv_layer]))
        
        assert len(results) == 1
        assert isinstance(results[0], LayerOperator)


# =============================================================================
# Test NoneOperation
# =============================================================================

class TestNoneOperation:
    """Tests for NoneOperation class."""

    @pytest.mark.unit
    def test_create_none_operation(self):
        """Test creating NoneOperation."""
        op = NoneOperation()
        
        assert op.name is None

    @pytest.mark.unit
    def test_none_operation_to_dict(self):
        """Test NoneOperation to_dict."""
        op = NoneOperation()
        
        assert op.to_dict() == {}


# =============================================================================
# Test Helper Functions
# =============================================================================

class TestHelperFunctions:
    """Tests for helper functions."""

    @pytest.mark.unit
    def test_compare_layers_same_conv2d(self):
        """Test comparing identical Conv2d layers."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.Conv2d(3, 16, 3)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_different_conv2d(self):
        """Test comparing different Conv2d layers."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.Conv2d(3, 32, 3)
        
        assert compare_layers(layer1, layer2) is False

    @pytest.mark.unit
    def test_compare_layers_same_linear(self):
        """Test comparing identical Linear layers."""
        layer1 = nn.Linear(64, 32)
        layer2 = nn.Linear(64, 32)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_different_linear(self):
        """Test comparing different Linear layers."""
        layer1 = nn.Linear(64, 32)
        layer2 = nn.Linear(64, 64)
        
        assert compare_layers(layer1, layer2) is False

    @pytest.mark.unit
    def test_compare_layers_same_lstm(self):
        """Test comparing identical LSTM layers."""
        layer1 = nn.LSTM(32, 64, num_layers=2, batch_first=True)
        layer2 = nn.LSTM(32, 64, num_layers=2, batch_first=True)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_different_lstm(self):
        """Test comparing different LSTM layers."""
        layer1 = nn.LSTM(32, 64, num_layers=2)
        layer2 = nn.LSTM(32, 128, num_layers=2)
        
        assert compare_layers(layer1, layer2) is False

    @pytest.mark.unit
    def test_compare_layers_same_gru(self):
        """Test comparing identical GRU layers."""
        layer1 = nn.GRU(32, 64, num_layers=1)
        layer2 = nn.GRU(32, 64, num_layers=1)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_same_rnn(self):
        """Test comparing identical RNN layers."""
        layer1 = nn.RNN(32, 64, num_layers=1)
        layer2 = nn.RNN(32, 64, num_layers=1)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_same_mha(self):
        """Test comparing identical MultiheadAttention layers."""
        layer1 = nn.MultiheadAttention(64, 4, batch_first=True)
        layer2 = nn.MultiheadAttention(64, 4, batch_first=True)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_different_mha(self):
        """Test comparing different MultiheadAttention layers."""
        layer1 = nn.MultiheadAttention(64, 4)
        layer2 = nn.MultiheadAttention(64, 8)
        
        assert compare_layers(layer1, layer2) is False

    @pytest.mark.unit
    def test_compare_layers_same_conv1d(self):
        """Test comparing identical Conv1d layers."""
        layer1 = nn.Conv1d(3, 16, 3)
        layer2 = nn.Conv1d(3, 16, 3)
        
        assert compare_layers(layer1, layer2) is True

    @pytest.mark.unit
    def test_compare_layers_different_types(self):
        """Test comparing layers of different types."""
        layer1 = nn.Conv2d(3, 16, 3)
        layer2 = nn.Linear(64, 32)
        
        assert compare_layers(layer1, layer2) is False

    @pytest.mark.unit
    def test_compare_layers_bias_mismatch(self):
        """Test comparing layers with different bias settings."""
        layer1 = nn.Conv2d(3, 16, 3, bias=True)
        layer2 = nn.Conv2d(3, 16, 3, bias=False)
        
        assert compare_layers(layer1, layer2) is False

    @pytest.mark.unit
    def test_find_module_names(self, simple_model):
        """Test finding module names."""
        conv = simple_model[0]
        names = find_module_names(simple_model, conv)
        
        assert '0' in names

    @pytest.mark.unit
    def test_find_weight_param_name(self, simple_model):
        """Test finding weight parameter name."""
        conv = simple_model[0]
        name = find_weight_param_name(simple_model, conv)
        
        assert name is not None
        assert 'weight' in name

    @pytest.mark.unit
    def test_find_weight_param_name_no_weight(self, simple_model):
        """Test finding weight param for module without weight."""
        relu = simple_model[2]  # ReLU has no weight
        name = find_weight_param_name(simple_model, relu)
        
        assert name is None

    @pytest.mark.unit
    def test_pytorch_name_to_simple_key(self):
        """Test converting PyTorch name to simple key."""
        key = pytorch_name_to_simple_key("features.12.conv")
        
        assert key == "/features/12/conv/Conv"

    @pytest.mark.unit
    def test_scale_rank(self):
        """Test scale_rank function."""
        assert scale_rank(100, 0.5) == 50
        assert scale_rank(100, 0.25) == 25
        assert scale_rank(100, 0.1) >= 1  # At least 1

    @pytest.mark.unit
    def test_scale_rank_with_multiple(self):
        """Test scale_rank with multiple parameter."""
        result = scale_rank(100, 0.5, m=8)
        assert result % 8 == 0


# =============================================================================
# Test JSON Functions
# =============================================================================

class TestJSONFunctions:
    """Tests for JSON load/save functions."""

    @pytest.mark.unit
    def test_load_json_or_empty_nonexistent(self, temp_json_dir):
        """Test loading nonexistent JSON file."""
        path = os.path.join(temp_json_dir, 'nonexistent.json')
        result = load_json_or_empty(path)
        
        assert result == {}

    @pytest.mark.unit
    def test_load_json_or_empty_valid(self, temp_json_dir):
        """Test loading valid JSON file."""
        path = os.path.join(temp_json_dir, 'test.json')
        data = {'key': 'value'}
        
        with open(path, 'w') as f:
            json.dump(data, f)
        
        result = load_json_or_empty(path)
        assert result == data

    @pytest.mark.unit
    def test_load_json_or_empty_empty_file(self, temp_json_dir):
        """Test loading empty JSON file."""
        path = os.path.join(temp_json_dir, 'empty.json')
        
        with open(path, 'w') as f:
            pass  # Create empty file
        
        result = load_json_or_empty(path)
        assert result == {}

    @pytest.mark.unit
    def test_load_json_or_empty_invalid(self, temp_json_dir):
        """Test loading invalid JSON file."""
        path = os.path.join(temp_json_dir, 'invalid.json')
        
        with open(path, 'w') as f:
            f.write('not valid json {')
        
        result = load_json_or_empty(path)
        assert result == {}

    @pytest.mark.unit
    def test_save_json(self, temp_json_dir):
        """Test saving JSON file."""
        path = os.path.join(temp_json_dir, 'output.json')
        data = {'test': 123, 'nested': {'a': 1}}
        
        save_json(path, data)
        
        with open(path, 'r') as f:
            loaded = json.load(f)
        
        assert loaded == data

    @pytest.mark.unit
    def test_save_json_creates_directory(self, temp_json_dir):
        """Test that save_json creates parent directories."""
        path = os.path.join(temp_json_dir, 'subdir', 'nested', 'output.json')
        data = {'key': 'value'}
        
        save_json(path, data)
        
        assert os.path.exists(path)


# =============================================================================
# Test OptimusSimpleGenerator
# =============================================================================

class TestOptimusSimpleGenerator:
    """Tests for OptimusSimpleGenerator class."""

    @pytest.mark.unit
    def test_create_generator_with_getter(self):
        """Test creating a simple generator with a valid getter."""
        from neutrino.graph.lgetter import LayersGetter
        
        operation = OptimusOperation('qat')
        # Create a valid layer getter using factory
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = OptimusSimpleGenerator(layer_getter=getter, operation=operation)
        
        assert gen._operation is operation

    @pytest.mark.unit
    def test_operations(self):
        """Test getting operations from generator."""
        from neutrino.graph.lgetter import LayersGetter
        
        operation = OptimusOperation('qat')
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = OptimusSimpleGenerator(layer_getter=getter, operation=operation)
        
        ops = list(gen.operations())
        assert len(ops) == 1
        assert ops[0] is operation

    @pytest.mark.unit
    def test_operations_filter_none(self):
        """Test filtering None operations."""
        from neutrino.graph.lgetter import LayersGetter
        
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = OptimusSimpleGenerator(layer_getter=getter, operation=None)
        
        ops = list(gen.operations(filter_none=True))
        assert len(ops) == 0

    @pytest.mark.unit
    def test_generate_layer_operators(self, simple_conv_layer):
        """Test generating layer operators."""
        from neutrino.graph.lgetter import LayersGetter
        
        operation = OptimusOperation('qat')
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = OptimusSimpleGenerator(layer_getter=getter, operation=operation)
        
        operators = gen.generate_layer_operators([simple_conv_layer])
        
        assert len(operators) == 1
        assert isinstance(operators[0], LayerOperator)


# =============================================================================
# Test ABOptimusApplicator
# =============================================================================

class TestABOptimusApplicator:
    """Tests for ABOptimusApplicator class."""

    @pytest.mark.unit
    def test_make_generator_with_valid_getter(self):
        """Test make_generator factory method with valid getter."""
        from neutrino.graph.lgetter import LayersGetter
        
        operation = OptimusOperation('qat')
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = ABOptimusApplicator.make_generator(
            operation=operation,
            layer_getter=getter
        )
        
        assert isinstance(gen, OptimusSimpleGenerator)

    @pytest.mark.unit
    def test_operation_property(self):
        """Test operation property getter/setter."""
        from neutrino.graph.lgetter import LayersGetter
        
        operation = OptimusOperation('qat')
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = OptimusSimpleGenerator(layer_getter=getter, operation=operation)
        
        # Create minimal optimus-like object
        class MockOptimus:
            pass
        
        mock_optimus = MockOptimus()
        executor = OptimusExecutor(mock_optimus)
        
        applicator = ABOptimusApplicator(executor, gen)
        
        assert applicator.operation is operation
        
        new_op = OptimusOperation('new_op')
        applicator.operation = new_op
        assert applicator.operation is new_op


# =============================================================================
# Test Optimus Class
# =============================================================================

class TestOptimus:
    """Tests for Optimus class."""

    @pytest.mark.unit
    def test_create_optimus(self):
        """Test creating Optimus instance."""
        optimus = Optimus()
        
        assert optimus.model_transformer is None
        assert optimus.config == {}

    @pytest.mark.unit
    def test_create_optimus_with_config(self):
        """Test creating Optimus with config."""
        config = {'wbits': 8, 'abits': 8}
        optimus = Optimus(config=config)
        
        assert optimus.config == config

    @pytest.mark.unit
    def test_primitives_returns_tuple(self):
        """Test primitives class method."""
        primitives = Optimus.primitives()
        
        assert isinstance(primitives, tuple)

    @pytest.mark.unit
    def test_has_primitive_false(self):
        """Test has_primitive for non-existent primitive."""
        assert Optimus.has_primitive('nonexistent_primitive_xyz') is False


# =============================================================================
# Test OptimusExecutor
# =============================================================================

class TestOptimusExecutor:
    """Tests for OptimusExecutor class."""

    @pytest.mark.unit
    def test_create_executor(self):
        """Test creating OptimusExecutor."""
        class MockOptimus:
            config = {}
        
        executor = OptimusExecutor(MockOptimus())
        
        assert executor.optimus is not None

    @pytest.mark.unit
    def test_create_executor_with_config(self, temp_json_dir):
        """Test creating executor with config paths."""
        class MockOptimus:
            config = {}
        
        config = {
            'mapping_json_path': os.path.join(temp_json_dir, 'mapping.json'),
            'bitwidth_json_path': os.path.join(temp_json_dir, 'bitwidth.json'),
        }
        
        executor = OptimusExecutor(MockOptimus(), config=config)
        
        assert executor.mapping_json_path == config['mapping_json_path']
        assert executor.bitwidth_json_path == config['bitwidth_json_path']

    @pytest.mark.unit
    def test_setup_bitwidth_paths_default(self):
        """Test default bitwidth path setup."""
        class MockOptimus:
            config = {}
        
        executor = OptimusExecutor(MockOptimus())
        
        assert 'onnx_mappings' in executor.mapping_json_path
        assert 'onnx_mappings' in executor.bitwidth_json_path


# =============================================================================
# Test extract_module_from_node
# =============================================================================

class TestExtractModuleFromNode:
    """Tests for extract_module_from_node function."""

    @pytest.mark.unit
    def test_extract_from_node_with_layer_attr(self):
        """Test extracting module from node with layer attribute."""
        class MockNode:
            def __init__(self, layer):
                self.layer = layer
        
        conv = nn.Conv2d(3, 16, 3)
        node = MockNode(conv)
        
        result = extract_module_from_node(node)
        assert result is conv

    @pytest.mark.unit
    def test_extract_from_node_with_module_attr(self):
        """Test extracting module from node with module attribute."""
        class MockNode:
            def __init__(self, module):
                self.module = module
        
        conv = nn.Conv2d(3, 16, 3)
        node = MockNode(conv)
        
        result = extract_module_from_node(node)
        assert result is conv

    @pytest.mark.unit
    def test_extract_from_module_directly(self):
        """Test extracting when node is a module itself."""
        conv = nn.Conv2d(3, 16, 3)
        
        result = extract_module_from_node(conv)
        assert result is conv

    @pytest.mark.unit
    def test_extract_from_invalid_node(self):
        """Test extracting from node without module."""
        class MockNode:
            pass
        
        node = MockNode()
        
        result = extract_module_from_node(node)
        assert result is None


# =============================================================================
# Test update_operator
# =============================================================================

class TestUpdateOperator:
    """Tests for update_operator function."""

    @pytest.mark.unit
    def test_update_operator_preserves_configured_bits(self, simple_conv_layer):
        """Test that update_operator does not rewrite configured bitwidths."""
        config = {'wbits': 4, 'abits': 4}
        
        result = update_operator(simple_conv_layer, config)

        assert isinstance(result, LayerOperator)
        assert result.params == config

    @pytest.mark.unit
    def test_update_operator_keeps_high_bits(self, simple_conv_layer):
        """Test that high bit values are preserved."""
        config = {'wbits': 16, 'abits': 16}
        
        result = update_operator(simple_conv_layer, config)
        
        assert isinstance(result, LayerOperator)
        assert result.params == config


# =============================================================================
# Test RankSlicingOperation
# =============================================================================

class TestRankSlicingOperation:
    """Tests for RankSlicingOperation class."""

    @pytest.mark.unit
    def test_create_rank_slicing(self):
        """Test creating RankSlicingOperation."""
        op = RankSlicingOperation(temperature=0.5)
        
        assert op.name == 'slicing'
        assert op.temperature == 0.5

    @pytest.mark.unit
    def test_compute_op_params(self):
        """Test computing operation parameters."""
        op = RankSlicingOperation(temperature=0.5)
        
        # Create layer group with weights
        layer1 = nn.Linear(64, 32)
        layer2 = nn.Linear(32, 16)
        
        params = op.compute_op_params([layer1, layer2])
        
        assert 'rank' in params
        assert isinstance(params['rank'], tuple)

    @pytest.mark.unit
    def test_compute_op_params_tuple_temperature(self):
        """Test with tuple temperature."""
        op = RankSlicingOperation(temperature=(0.5, 0.3))
        
        layer1 = nn.Linear(64, 32)
        layer2 = nn.Linear(32, 16)
        
        params = op.compute_op_params([layer1, layer2])
        
        assert 'rank' in params

    @pytest.mark.unit
    def test_factory(self):
        """Test factory method."""
        op = RankSlicingOperation.factory({'temperature': 0.5})
        
        assert isinstance(op, RankSlicingOperation)


# =============================================================================
# Test Integration
# =============================================================================

class TestOptimusIntegration:
    """Integration tests for Optimus components."""

    @pytest.mark.unit
    def test_operation_to_layer_operator_flow(self, simple_conv_layer):
        """Test the flow from operation to layer operator."""
        # Create operation
        operation = OptimusOperation('test_op')
        
        # Make layer operator
        layer_op = operation.make_layer_operator(simple_conv_layer)
        
        assert layer_op.layer is simple_conv_layer
        assert layer_op.name == 'test_op'

    @pytest.mark.unit
    def test_generator_to_operators_flow(self, simple_conv_layer):
        """Test generator creating operators."""
        from neutrino.graph.lgetter import LayersGetter
        
        operation = OptimusOperation('test_op')
        quant_config = {'bn_fuse': False}
        getter = LayersGetter.factory(pattern='conv', quant_config=quant_config)
        gen = OptimusSimpleGenerator(layer_getter=getter, operation=operation)
        
        operators = gen.generate_layer_operators([simple_conv_layer])
        
        assert len(operators) == 1
        assert all(isinstance(op, LayerOperator) for op in operators)

    @pytest.mark.unit
    def test_factory_chain(self, simple_conv_layer):
        """Test chaining factory methods."""
        # Create operation directly (not via factory with params)
        operation = OptimusOperation('test')
        
        # Create layer operator
        layer_op = operation.make_layer_operator(simple_conv_layer)
        
        # Verify the chain
        assert layer_op.name == 'test'
        assert layer_op.layer is simple_conv_layer

    @pytest.mark.unit
    def test_layer_operator_from_dict(self, simple_conv_layer):
        """Test creating LayerOperator from dict specification."""
        op_dict = {'name': 'test', 'params': {'a': 1}}
        
        layer_op = LayerOperator.factory(op_dict, simple_conv_layer)
        
        assert layer_op.name == 'test'
        assert layer_op.get_param('a') == 1
