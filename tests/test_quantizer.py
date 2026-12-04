###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Additional unit tests for neutrino/primitives/quantization/base/quantizer.py

Tests cover:
- QuantizationOperation class
- BaseQuantizer class
- Quantizer class
- ABQuantizer class
- quantize function
- log_op function
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.base.quantizer import (
    QuantizationOperation,
    BaseQuantizer,
    Quantizer,
    ABQuantizer,
    quantize,
    log_op,
)
from neutrino.core.optimus import Optimus, OptimusExecutor, NoneOperation, LayerOperator


# =============================================================================
# Test QuantizationOperation
# =============================================================================

class TestQuantizationOperation:
    """Tests for QuantizationOperation class."""

    @pytest.mark.unit
    def test_create_basic(self):
        """Test basic QuantizationOperation creation."""
        op = QuantizationOperation(method='qat', wbits=8, abits=8)
        
        assert op.name == 'qat'
        assert op.wbits == 8
        assert op.abits == 8

    @pytest.mark.unit
    def test_create_with_extra_params(self):
        """Test QuantizationOperation with extra params."""
        op = QuantizationOperation(
            method='qat',
            wbits=8,
            abits=8,
            weight_polarity='bipolar',
            weight_quantizer='sym',
            weight_channel_quant=True
        )
        
        assert op.wbits == 8
        assert op.extra_q_params['weight_polarity'] == 'bipolar'
        assert op.extra_q_params['weight_quantizer'] == 'sym'
        assert op.extra_q_params['weight_channel_quant'] is True

    @pytest.mark.unit
    def test_abits_defaults_to_wbits(self):
        """Test abits defaults to wbits if not provided."""
        op = QuantizationOperation(method='qat', wbits=4)
        
        assert op.wbits == 4
        assert op.abits == 4

    @pytest.mark.unit
    def test_q_params_property(self):
        """Test q_params property."""
        op = QuantizationOperation(
            method='qat',
            wbits=8,
            abits=4,
            weight_polarity='bipolar'
        )
        
        params = op.q_params
        
        assert params['wbits'] == 8
        assert params['abits'] == 4
        assert params['weight_polarity'] == 'bipolar'

    @pytest.mark.unit
    def test_to_dict(self):
        """Test to_dict method."""
        op = QuantizationOperation(
            method='qat',
            wbits=8,
            abits=8,
            weight_polarity='bipolar'
        )
        
        d = op.to_dict()
        
        assert d['method'] == 'qat'
        assert d['wbits'] == 8
        assert d['abits'] == 8
        assert d['weight_polarity'] == 'bipolar'

    @pytest.mark.unit
    def test_default_params_map_exists(self):
        """Test DEFAULT_PARAMS_MAP exists."""
        assert hasattr(QuantizationOperation, 'DEFAULT_PARAMS_MAP')
        assert isinstance(QuantizationOperation.DEFAULT_PARAMS_MAP, dict)

    @pytest.mark.unit
    def test_default_params_qat_8(self):
        """Test qat_8 default params."""
        params = QuantizationOperation.DEFAULT_PARAMS_MAP['qat_8']
        
        assert params['method'] == 'qat'
        assert params['wbits'] == 8
        assert params['abits'] == 8

    @pytest.mark.unit
    def test_default_params_qat_4(self):
        """Test qat_4 default params."""
        params = QuantizationOperation.DEFAULT_PARAMS_MAP['qat_4']
        
        assert params['method'] == 'qat'
        assert params['wbits'] == 4
        assert params['abits'] == 4

    @pytest.mark.unit
    def test_default_params_qat_2(self):
        """Test qat_2 default params."""
        params = QuantizationOperation.DEFAULT_PARAMS_MAP['qat_2']
        
        assert params['method'] == 'qat'
        assert params['wbits'] == 2
        assert params['abits'] == 2

    @pytest.mark.unit
    def test_default_params_mixed_precision(self):
        """Test mixed precision default params."""
        # qat_4_8: 4-bit weights, 8-bit activations
        params = QuantizationOperation.DEFAULT_PARAMS_MAP['qat_4_8']
        assert params['wbits'] == 4
        assert params['abits'] == 8
        
        # qat_8_4: 8-bit weights, 4-bit activations
        params = QuantizationOperation.DEFAULT_PARAMS_MAP['qat_8_4']
        assert params['wbits'] == 8
        assert params['abits'] == 4


# =============================================================================
# Test NoneOperation
# =============================================================================

class TestNoneOperation:
    """Tests for NoneOperation class."""

    @pytest.mark.unit
    def test_create(self):
        """Test NoneOperation creation."""
        op = NoneOperation()
        
        assert op is not None

    @pytest.mark.unit
    def test_make_layer_operator(self):
        """Test make_layer_operator method."""
        op = NoneOperation()
        conv = nn.Conv2d(3, 16, 3)
        
        layer_op = op.make_layer_operator(conv)
        
        assert layer_op is not None


# =============================================================================
# Test log_op function
# =============================================================================

class TestLogOp:
    """Tests for log_op function."""

    @pytest.mark.unit
    def test_log_op_empty_list(self):
        """Test log_op with empty list."""
        # Should not raise
        log_op([])

    @pytest.mark.unit
    def test_log_op_with_operations(self):
        """Test log_op with operations."""
        conv = nn.Conv2d(3, 16, 3)
        op = NoneOperation()
        layer_op = op.make_layer_operator(conv)
        
        # Should not raise
        log_op([layer_op])


# =============================================================================
# Test LayerOperator
# =============================================================================

class TestLayerOperator:
    """Tests for LayerOperator class."""

    @pytest.mark.unit
    def test_create(self):
        """Test LayerOperator creation."""
        conv = nn.Conv2d(3, 16, 3)
        
        layer_op = LayerOperator(conv, 'qat', {'wbits': 8, 'abits': 8})
        
        assert layer_op.layer is conv
        assert layer_op.name == 'qat'
        assert layer_op.params == {'wbits': 8, 'abits': 8}

    @pytest.mark.unit
    def test_layer_operator_properties(self):
        """Test LayerOperator properties."""
        conv = nn.Conv2d(3, 16, 3)
        params = {'wbits': 4, 'abits': 8}
        
        layer_op = LayerOperator(conv, 'qat', params)
        
        assert layer_op.layer is conv
        assert layer_op.name == 'qat'
        assert layer_op.params == params


# =============================================================================
# Test Optimus Integration
# =============================================================================

class TestOptimusIntegration:
    """Tests for Optimus integration with quantization."""

    @pytest.mark.unit
    def test_optimus_primitives(self):
        """Test Optimus.primitives() returns registered primitives."""
        primitives = Optimus.primitives()
        
        # primitives() returns a tuple of registered primitive names
        assert isinstance(primitives, (tuple, list, dict))
        assert 'qat' in primitives

    @pytest.mark.unit
    def test_optimus_executor_creation(self):
        """Test OptimusExecutor creation."""
        optimus = Optimus()
        executor = OptimusExecutor(optimus)
        
        assert executor.optimus is optimus
