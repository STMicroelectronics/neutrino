###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Shared pytest fixtures for Neutrino tests.

This module provides common fixtures used across all test modules.
"""

import sys
import os

# Ensure the source directory is in the path for coverage to work
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import pytest
import torch
import torch.nn as nn
import tempfile
import shutil


# =============================================================================
# Pytest Configuration
# =============================================================================

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests (fast, isolated)"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests (full pipeline)"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "requires_onnx_export: marks tests requiring onnxscript"
    )


# =============================================================================
# Device Fixtures
# =============================================================================

@pytest.fixture
def device():
    """Return available device (CUDA if available, else CPU)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def cpu_device():
    """Return CPU device."""
    return torch.device('cpu')


# =============================================================================
# Configuration Fixtures
# =============================================================================

@pytest.fixture
def default_qat_config():
    """Default QAT configuration."""
    return {
        'wbits': 8,
        'abits': 8,
        'weight_polarity': 'bipolar',
        'weight_channel_quant': False,
        'act_symmetric': True,
        'bn_fuse': False,
        'method': 'qat',
    }


@pytest.fixture
def config_w4a8():
    """W4A8 quantization configuration."""
    return {
        'wbits': 4,
        'abits': 8,
        'weight_polarity': 'bipolar',
        'weight_channel_quant': False,
        'act_symmetric': True,
        'bn_fuse': False,
    }


@pytest.fixture
def config_w8a16():
    """W8A16 quantization configuration."""
    return {
        'wbits': 8,
        'abits': 16,
        'weight_polarity': 'bipolar',
        'weight_channel_quant': False,
        'act_symmetric': True,
        'bn_fuse': False,
    }


@pytest.fixture
def config_per_channel():
    """Per-channel quantization configuration."""
    return {
        'wbits': 8,
        'abits': 8,
        'weight_polarity': 'bipolar',
        'weight_channel_quant': True,
        'act_symmetric': True,
        'bn_fuse': False,
    }


@pytest.fixture
def config_asymmetric():
    """Asymmetric activation quantization configuration."""
    return {
        'wbits': 8,
        'abits': 8,
        'weight_polarity': 'bipolar',
        'weight_channel_quant': False,
        'act_symmetric': False,
        'bn_fuse': False,
    }


# =============================================================================
# Simple Model Fixtures
# =============================================================================

@pytest.fixture
def simple_conv2d_model():
    """Simple Conv2D model."""
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10)
    )


@pytest.fixture
def conv2d_bn_model():
    """Conv2D model with BatchNorm."""
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 10)
    )


@pytest.fixture
def simple_conv1d_model():
    """Simple Conv1D model for time series."""
    return nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.Conv1d(16, 32, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 5)
    )


@pytest.fixture
def simple_linear_model():
    """Simple MLP model."""
    return nn.Sequential(
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10)
    )


# =============================================================================
# RNN Model Fixtures
# =============================================================================

@pytest.fixture
def simple_lstm_model():
    """Simple LSTM model."""
    class LSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=10, hidden_size=20, 
                               num_layers=1, batch_first=True)
            self.fc = nn.Linear(20, 5)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    return LSTMModel()


@pytest.fixture
def simple_gru_model():
    """Simple GRU model."""
    class GRUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_size=10, hidden_size=20,
                             num_layers=1, batch_first=True)
            self.fc = nn.Linear(20, 5)
        
        def forward(self, x):
            out, _ = self.gru(x)
            return self.fc(out[:, -1, :])
    
    return GRUModel()


@pytest.fixture
def simple_rnn_model():
    """Simple vanilla RNN model."""
    class RNNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.RNN(input_size=10, hidden_size=20,
                             num_layers=1, batch_first=True)
            self.fc = nn.Linear(20, 5)
        
        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc(out[:, -1, :])
    
    return RNNModel()


@pytest.fixture
def bidirectional_lstm_model():
    """Bidirectional LSTM model."""
    class BiLSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=10, hidden_size=20,
                               num_layers=1, batch_first=True,
                               bidirectional=True)
            self.fc = nn.Linear(40, 5)  # 20 * 2 for bidirectional
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    return BiLSTMModel()


# =============================================================================
# Transformer Model Fixtures
# =============================================================================

@pytest.fixture
def simple_attention_model():
    """Simple model with MultiheadAttention."""
    class AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = nn.MultiheadAttention(
                embed_dim=64, num_heads=4, batch_first=True
            )
            self.fc = nn.Linear(64, 10)
        
        def forward(self, x):
            out, _ = self.attention(x, x, x)
            return self.fc(out.mean(dim=1))
    
    return AttentionModel()


@pytest.fixture
def transformer_encoder_model():
    """Transformer encoder model."""
    class TransformerEncoderModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(64, 64)
            self.attention = nn.MultiheadAttention(
                embed_dim=64, num_heads=4, batch_first=True
            )
            self.norm1 = nn.LayerNorm(64)
            self.ffn = nn.Sequential(
                nn.Linear(64, 256),
                nn.ReLU(),
                nn.Linear(256, 64)
            )
            self.norm2 = nn.LayerNorm(64)
            self.classifier = nn.Linear(64, 10)
        
        def forward(self, x):
            x = self.input_proj(x)
            attn_out, _ = self.attention(x, x, x)
            x = self.norm1(x + attn_out)
            ffn_out = self.ffn(x)
            x = self.norm2(x + ffn_out)
            return self.classifier(x.mean(dim=1))
    
    return TransformerEncoderModel()


# =============================================================================
# Hybrid Model Fixtures
# =============================================================================

@pytest.fixture
def conv_lstm_model():
    """Hybrid Conv1D + LSTM model."""
    class ConvLSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(1, 16, kernel_size=5, padding=2)
            self.lstm = nn.LSTM(16, 32, batch_first=True)
            self.fc = nn.Linear(32, 5)
        
        def forward(self, x):
            x = torch.relu(self.conv(x))
            x = x.permute(0, 2, 1)  # (batch, seq, channels)
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    return ConvLSTMModel()


@pytest.fixture
def conv_attention_model():
    """Hybrid Conv1D + Attention model."""
    class ConvAttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(1, 64, kernel_size=5, padding=2)
            self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
            self.fc = nn.Linear(64, 5)
        
        def forward(self, x):
            x = torch.relu(self.conv(x))
            x = x.permute(0, 2, 1)  # (batch, seq, channels)
            out, _ = self.attention(x, x, x)
            return self.fc(out.mean(dim=1))
    
    return ConvAttentionModel()


# =============================================================================
# Input Tensor Fixtures
# =============================================================================

@pytest.fixture
def conv2d_input():
    """Sample input for Conv2D models."""
    return torch.randn(2, 3, 32, 32)


@pytest.fixture
def conv1d_input():
    """Sample input for Conv1D models."""
    return torch.randn(2, 1, 128)


@pytest.fixture
def linear_input():
    """Sample input for Linear models."""
    return torch.randn(2, 128)


@pytest.fixture
def rnn_input():
    """Sample input for RNN models (batch_first=True)."""
    return torch.randn(2, 16, 10)


@pytest.fixture
def attention_input():
    """Sample input for Attention models (batch_first=True)."""
    return torch.randn(2, 32, 64)


# =============================================================================
# Temporary Directory Fixtures
# =============================================================================

@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    # Cleanup
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def temp_config_file(temp_dir):
    """Create a temporary config file."""
    import json
    config = {
        'wbits': 8,
        'abits': 8,
        'img_size': 224,
        'export_img_size': 224,
    }
    config_path = os.path.join(temp_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f)
    return config_path


# =============================================================================
# Utility Fixtures
# =============================================================================

@pytest.fixture
def set_seed():
    """Set random seeds for reproducibility."""
    def _set_seed(seed=42):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return _set_seed


@pytest.fixture
def assert_tensor_close():
    """Assert two tensors are close within tolerance."""
    def _assert_close(t1, t2, rtol=1e-4, atol=1e-6):
        assert torch.allclose(t1, t2, rtol=rtol, atol=atol), \
            f"Tensors not close. Max diff: {(t1 - t2).abs().max()}"
    return _assert_close
