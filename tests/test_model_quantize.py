###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.quantize module.

Tests cover:
- ModelQuantize initialization
- Configuration handling
- Layer getter creation
- Quantization workflow
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.quantize import ModelQuantize
from neutrino.primitives.quantization.algorithms.qat.qat_base import QATQuan_a_asym


# =============================================================================
# Test ModelQuantize Initialization
# =============================================================================

class TestModelQuantizeInit:
    """Tests for ModelQuantize initialization."""
    
    @pytest.mark.unit
    def test_init_simple_model(self, simple_conv2d_model, device):
        """Test initialization with simple model."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        assert mq is not None
        assert mq.model is simple_conv2d_model
    
    @pytest.mark.unit
    def test_default_config(self, simple_conv2d_model, device):
        """Test default configuration values."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config={'bn_fuse': False}
        )
        
        # Check default values
        assert mq.quant_config['wbits'] == 8
        assert mq.quant_config['abits'] == 8
        assert mq.quant_config['method'] == 'qat'
        assert mq.quant_config['weight_polarity'] == 'bipolar'
    
    @pytest.mark.unit
    def test_custom_config(self, simple_conv2d_model, device):
        """Test custom configuration."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'wbits': 4,
            'abits': 8,
            'weight_channel_quant': True,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        assert mq.quant_config['wbits'] == 4
        assert mq.quant_config['abits'] == 8
        assert mq.quant_config['weight_channel_quant'] == True


# =============================================================================
# Test Layer Getter
# =============================================================================

class TestModelQuantizeLayerGetter:
    """Tests for layer getter functionality."""
    
    @pytest.mark.unit
    def test_get_layer_getter(self, simple_conv2d_model, device):
        """Test get_layer_getter method."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config={'bn_fuse': False}
        )
        
        layer_getter = mq.get_layer_getter()
        
        assert layer_getter is not None
    
    @pytest.mark.unit
    def test_layer_getter_with_pattern(self, simple_conv2d_model, device):
        """Test layer getter with pattern filter."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'pattern': 'conv',  # Only match conv layers
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        layer_getter = mq.get_layer_getter()
        
        assert layer_getter is not None
    
    @pytest.mark.unit
    def test_layer_getter_with_skip_modules(self, simple_conv2d_model, device):
        """Test layer getter with skip_modules."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'skip_modules': ['0'],  # Skip first layer
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        layer_getter = mq.get_layer_getter()
        
        assert layer_getter is not None


# =============================================================================
# Test Quantize Model
# =============================================================================

class TestModelQuantizeQuantization:
    """Tests for model quantization."""
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_quantize_conv2d_model(self, simple_conv2d_model, device):
        """Test quantizing Conv2D model."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_quantize_linear_model(self, simple_linear_model, device):
        """Test quantizing Linear model."""
        simple_linear_model.to(device)
        dummy = torch.randn(1, 128).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_linear_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_quantize_dryrun(self, simple_conv2d_model, device):
        """Test quantization with dryrun mode."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        # Dryrun should not actually quantize
        quantized_model, status = mq.quantize_model(dryrun=True)
        
        assert quantized_model is not None

    @pytest.mark.unit
    def test_layer_quant_config_applies_per_module(self, device):
        """Test mixed bitwidths on nested module names."""
        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 4, 3),
                    nn.ReLU(),
                    nn.Conv2d(4, 4, 3),
                )
                self.classifier = nn.Linear(4, 2)

            def forward(self, x):
                x = self.features(x).mean((2, 3))
                return self.classifier(x)

        model = NestedModel().to(device)
        quantize = ModelQuantize(
            model=model,
            model_args=(torch.randn(1, 3, 8, 8, device=device),),
            target_metric=None,
            target_fn=None,
            config={
                'pattern': 'conv|linear|input|output',
                'bn_fuse': False,
                'wbits': 8,
                'abits': 8,
                'quantization_type': {'weights': 'qmn', 'qmn_rounding': 'nearest'},
                'layer_quant_config': {
                    'features.0': {
                        'wbits': 4,
                        'weight_polarity': 'unipolar',
                        'weight_channel_quant': True,
                        'act_polarity': 'unipolar',
                        'act_symmetric': False,
                        'quantization_type': {'weights': 'scale_offset', 'qmn_rounding': 'floor'},
                    },
                    'features.2': {'wbits': 2, 'abits': 4},
                },
            },
        )

        quantize.quantize_model(dryrun=True)

        assert model.features[0].wbits == 4
        assert model.features[0].abits == 8
        assert model.features[0].polarity == 'unipolar'
        assert model.features[0].channel_quant is True
        assert model.features[0].quan_w_fn.per_channel is True
        assert isinstance(model.features[0].quan_a_fn, QATQuan_a_asym)
        assert model.features[0].quan_a_fn.all_positive is True
        assert model.features[2].wbits == 2
        assert model.features[2].abits == 4
        assert model.classifier.wbits == 8
        assert quantize.quant_config['quantization_type'] == {
            'weights': 'qmn', 'activations': 'scale_offset', 'qmn_rounding': 'nearest',
        }
        assert ModelQuantize.default_quant_config['quantization_type'] == {
            'weights': 'scale_offset', 'activations': 'scale_offset', 'qmn_rounding': 'mse',
        }

    @pytest.mark.unit
    @pytest.mark.parametrize('value,error', [
        ({'weights': 'invalid'}, ValueError),
        ({'weigths': 'qmn'}, ValueError),
        (None, TypeError),
    ])
    def test_rejects_invalid_global_quantization_type(self, simple_conv2d_model, value, error):
        with pytest.raises(error, match='quantization_type'):
            ModelQuantize(
                model=simple_conv2d_model,
                model_args=(torch.randn(1, 3, 32, 32),),
                target_metric=None,
                target_fn=None,
                config={'quantization_type': value},
            )

    @pytest.mark.unit
    @pytest.mark.parametrize(('key', 'value'), [
        ('wbits', 0),
        ('abits', True),
        ('weight_polarity', 'positive'),
        ('weight_channel_quant', 1),
        ('act_polarity', 'signed'),
        ('act_symmetric', 'true'),
        ('quantization_type', {'weights': 'invalid'}),
    ])
    def test_layer_quant_config_rejects_invalid_values(
        self, simple_conv2d_model, device, key, value
    ):
        """Test that malformed layer overrides fail before model mutation."""
        simple_conv2d_model.to(device)
        with pytest.raises(ValueError, match=rf"0\.{key}"):
            ModelQuantize(
                model=simple_conv2d_model,
                model_args=(torch.randn(1, 3, 32, 32, device=device),),
                target_metric=None,
                target_fn=None,
                config={
                    'bn_fuse': False,
                    'layer_quant_config': {'0': {key: value}},
                },
            )

    @pytest.mark.unit
    def test_layer_quant_config_rejects_unknown_module(self, simple_conv2d_model, device):
        """Test that invalid override names fail before model mutation."""
        simple_conv2d_model.to(device)
        with pytest.raises(ValueError, match='Unknown layer_quant_config module'):
            ModelQuantize(
                model=simple_conv2d_model,
                model_args=(torch.randn(1, 3, 32, 32, device=device),),
                target_metric=None,
                target_fn=None,
                config={
                    'bn_fuse': False,
                    'layer_quant_config': {'does_not_exist': {'wbits': 4}},
                },
            )


# =============================================================================
# Test with Different Model Types
# =============================================================================

class TestModelQuantizeModelTypes:
    """Tests for different model types."""
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_quantize_conv1d_model(self, simple_conv1d_model, device):
        """Test quantizing Conv1D model."""
        simple_conv1d_model.to(device)
        dummy = torch.randn(1, 1, 128).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv1d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_quantize_lstm_model(self, simple_lstm_model, device):
        """Test quantizing LSTM model."""
        simple_lstm_model.to(device)
        dummy = torch.randn(1, 16, 10).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'pattern': 'lstm',  # Target LSTM layers
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_lstm_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_quantize_attention_model(self, simple_attention_model, device):
        """Test quantizing Attention model."""
        simple_attention_model.to(device)
        dummy = torch.randn(1, 16, 64).to(device)
        
        config = {
            'wbits': 8,
            'abits': 8,
            'pattern': 'attention',  # Target attention layers
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_attention_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None


# =============================================================================
# Test Quantization with Different Bit Widths
# =============================================================================

class TestModelQuantizeBitWidths:
    """Tests for different bit width configurations."""
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_w4a8_quantization(self, simple_conv2d_model, device):
        """Test W4A8 quantization."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'wbits': 4,
            'abits': 8,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None
    
    @pytest.mark.unit
    @pytest.mark.slow
    def test_w8a16_quantization(self, simple_conv2d_model, device):
        """Test W8A16 quantization."""
        simple_conv2d_model.to(device)
        dummy = torch.randn(1, 3, 32, 32).to(device)
        
        config = {
            'wbits': 8,
            'abits': 16,
            'bn_fuse': False,
        }
        
        mq = ModelQuantize(
            model=simple_conv2d_model,
            model_args=(dummy,),
            target_metric=None,
            target_fn=None,
            config=config
        )
        
        quantized_model, status = mq.quantize_model()
        
        assert quantized_model is not None
