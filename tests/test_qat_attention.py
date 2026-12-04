###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.primitives.quantization.algorithms.qat.qat_attention module.

Tests cover:
- QATMultiheadAttention creation and initialization
- Forward pass with different configurations
- Self-attention and cross-attention
- Gradient flow
- Export modes
"""

import pytest
import torch
import torch.nn as nn

from neutrino.primitives.quantization.algorithms.qat import QATMultiheadAttention


# =============================================================================
# Test QATMultiheadAttention Creation
# =============================================================================

class TestQATMultiheadAttentionCreation:
    """Tests for QATMultiheadAttention creation and initialization."""
    
    @pytest.mark.unit
    def test_create_from_mha(self):
        """Test QATMultiheadAttention can be created from nn.MultiheadAttention."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        assert qat_mha is not None
        assert qat_mha.embed_dim == 64
        assert qat_mha.num_heads == 4
    
    @pytest.mark.unit
    def test_create_batch_first_true(self):
        """Test QATMultiheadAttention with batch_first=True."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        assert qat_mha.batch_first == True
    
    @pytest.mark.unit
    def test_create_batch_first_false(self):
        """Test QATMultiheadAttention with batch_first=False."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=False)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        assert qat_mha.batch_first == False
    
    @pytest.mark.unit
    def test_create_different_heads(self):
        """Test QATMultiheadAttention with different head counts."""
        for num_heads in [1, 2, 4, 8]:
            mha = nn.MultiheadAttention(embed_dim=64, num_heads=num_heads, batch_first=True)
            qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
            
            assert qat_mha.num_heads == num_heads
            assert qat_mha.head_dim == 64 // num_heads
    
    @pytest.mark.unit
    def test_create_with_dropout(self):
        """Test QATMultiheadAttention with dropout."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, dropout=0.1, batch_first=True)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8)
        
        assert qat_mha.dropout == 0.1


# =============================================================================
# Test QATMultiheadAttention Forward Pass
# =============================================================================

class TestQATMultiheadAttentionForward:
    """Tests for QATMultiheadAttention forward pass."""
    
    @pytest.mark.unit
    def test_forward_self_attention(self, device):
        """Test forward pass with self-attention."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, attn_weights = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)
        assert attn_weights.shape == (2, 16, 16)
    
    @pytest.mark.unit
    def test_forward_cross_attention(self, device):
        """Test forward pass with cross-attention."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        query = torch.randn(2, 10, 64).to(device)
        key = torch.randn(2, 20, 64).to(device)
        value = torch.randn(2, 20, 64).to(device)
        
        out, attn_weights = qat_mha(query, key, value)
        
        assert out.shape == (2, 10, 64)  # Same as query length
        assert attn_weights.shape == (2, 10, 20)  # query_len x key_len
    
    @pytest.mark.unit
    def test_forward_batch_first_false(self, device):
        """Test forward pass with batch_first=False."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=False).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(16, 2, 64).to(device)  # (seq, batch, embed)
        out, attn_weights = qat_mha(x, x, x)
        
        assert out.shape == (16, 2, 64)
    
    @pytest.mark.unit
    def test_forward_need_weights_false(self, device):
        """Test forward pass with need_weights=False."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, attn_weights = qat_mha(x, x, x, need_weights=False)
        
        assert out.shape == (2, 16, 64)
        # attn_weights may be None or empty when need_weights=False
    
    @pytest.mark.unit
    def test_forward_with_attn_mask(self, device):
        """Test forward pass with attention mask."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        attn_mask = torch.zeros(16, 16).to(device)
        # Create causal mask
        attn_mask = torch.triu(torch.ones(16, 16), diagonal=1).bool().to(device)
        
        out, attn_weights = qat_mha(x, x, x, attn_mask=attn_mask)
        
        assert out.shape == (2, 16, 64)
    
    @pytest.mark.unit
    def test_forward_with_key_padding_mask(self, device):
        """Test forward pass with key padding mask."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        key_padding_mask = torch.zeros(2, 16).bool().to(device)
        key_padding_mask[0, 12:] = True  # Pad last 4 positions in first batch
        
        out, attn_weights = qat_mha(x, x, x, key_padding_mask=key_padding_mask)
        
        assert out.shape == (2, 16, 64)


# =============================================================================
# Test QATMultiheadAttention Bit Widths
# =============================================================================

class TestQATMultiheadAttentionBitWidths:
    """Tests for different bit width configurations."""
    
    @pytest.mark.unit
    def test_4bit_weights(self, device):
        """Test with 4-bit weights."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=4, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)
        assert qat_mha.wbits == 4
    
    @pytest.mark.unit
    def test_8bit_weights(self, device):
        """Test with 8-bit weights."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)
        assert qat_mha.wbits == 8
    
    @pytest.mark.unit
    def test_16bit_activations(self, device):
        """Test with 16-bit activations."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=16).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)
        assert qat_mha.abits == 16


# =============================================================================
# Test QATMultiheadAttention Gradient Flow
# =============================================================================

class TestQATMultiheadAttentionGradients:
    """Tests for gradient flow through QATMultiheadAttention."""
    
    @pytest.mark.unit
    def test_gradient_flow(self, device):
        """Test that gradients flow through the layer."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64, device=device, requires_grad=True)
        out, _ = qat_mha(x, x, x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
    
    @pytest.mark.unit
    def test_gradient_not_nan(self, device):
        """Test that gradients are not NaN."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64, device=device, requires_grad=True)
        out, _ = qat_mha(x, x, x)
        loss = out.sum()
        loss.backward()
        
        assert not torch.isnan(x.grad).any()
    
    @pytest.mark.unit
    def test_weight_gradients(self, device):
        """Test that weight gradients are computed."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        loss = out.sum()
        loss.backward()
        
        # Check that some weight has gradient
        has_grads = False
        for param in qat_mha.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grads = True
                break
        
        assert has_grads, "No weight gradients found"


# =============================================================================
# Test QATMultiheadAttention Modes
# =============================================================================

class TestQATMultiheadAttentionModes:
    """Tests for train/eval modes."""
    
    @pytest.mark.unit
    def test_train_mode(self, device):
        """Test behavior in training mode."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        qat_mha.train()
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)
    
    @pytest.mark.unit
    def test_eval_mode(self, device):
        """Test behavior in evaluation mode."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        qat_mha.eval()
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)


# =============================================================================
# Test QATMultiheadAttention in Model Context
# =============================================================================

class TestQATMultiheadAttentionInModel:
    """Tests for QATMultiheadAttention in model context."""
    
    @pytest.mark.unit
    def test_in_transformer_encoder(self, device):
        """Test QATMultiheadAttention in transformer encoder."""
        class TransformerBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
                self.norm1 = nn.LayerNorm(64)
                self.ffn = nn.Sequential(
                    nn.Linear(64, 256),
                    nn.ReLU(),
                    nn.Linear(256, 64)
                )
                self.norm2 = nn.LayerNorm(64)
            
            def forward(self, x):
                attn_out, _ = self.attention(x, x, x)
                x = self.norm1(x + attn_out)
                ffn_out = self.ffn(x)
                x = self.norm2(x + ffn_out)
                return x
        
        model = TransformerBlock().to(device)
        
        # Replace with quantized attention
        qat_attn = QATMultiheadAttention(model.attention, wbits=8, abits=8).to(device)
        model.attention = qat_attn
        
        x = torch.randn(2, 16, 64).to(device)
        y = model(x)
        
        assert y.shape == (2, 16, 64)
    
    @pytest.mark.unit
    def test_multi_layer_transformer(self, device):
        """Test multiple QATMultiheadAttention layers."""
        class MultiLayerTransformer(nn.Module):
            def __init__(self, num_layers=3):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.MultiheadAttention(64, 4, batch_first=True)
                    for _ in range(num_layers)
                ])
                self.classifier = nn.Linear(64, 10)
            
            def forward(self, x):
                for layer in self.layers:
                    attn_out, _ = layer(x, x, x)
                    x = x + attn_out
                return self.classifier(x.mean(dim=1))
        
        model = MultiLayerTransformer(num_layers=3).to(device)
        
        # Replace all attention layers
        for i, layer in enumerate(model.layers):
            model.layers[i] = QATMultiheadAttention(layer, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        y = model(x)
        
        assert y.shape == (2, 10)
    
    @pytest.mark.unit
    def test_count_quantized_layers(self, device):
        """Test counting quantized attention layers."""
        class MultiLayerTransformer(nn.Module):
            def __init__(self, num_layers=3):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.MultiheadAttention(64, 4, batch_first=True)
                    for _ in range(num_layers)
                ])
            
            def forward(self, x):
                for layer in self.layers:
                    x, _ = layer(x, x, x)
                return x
        
        model = MultiLayerTransformer(num_layers=3).to(device)
        
        # Replace all attention layers
        for i, layer in enumerate(model.layers):
            model.layers[i] = QATMultiheadAttention(layer, wbits=8, abits=8).to(device)
        
        # Count QATMultiheadAttention layers directly
        quantized_count = sum(1 for m in model.modules() if isinstance(m, QATMultiheadAttention))
        
        assert quantized_count == 3


# =============================================================================
# Test QATMultiheadAttention Edge Cases
# =============================================================================

class TestQATMultiheadAttentionEdgeCases:
    """Tests for edge cases."""
    
    @pytest.mark.unit
    def test_single_head(self, device):
        """Test with single attention head."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=1, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 16, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 16, 64)
    
    @pytest.mark.unit
    def test_small_embed_dim(self, device):
        """Test with small embedding dimension."""
        mha = nn.MultiheadAttention(embed_dim=16, num_heads=2, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 8, 16).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 8, 16)
    
    @pytest.mark.unit
    def test_large_embed_dim(self, device):
        """Test with large embedding dimension."""
        mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 32, 512).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 32, 512)
    
    @pytest.mark.unit
    def test_sequence_length_one(self, device):
        """Test with sequence length of 1."""
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True).to(device)
        qat_mha = QATMultiheadAttention(mha, wbits=8, abits=8).to(device)
        
        x = torch.randn(2, 1, 64).to(device)
        out, _ = qat_mha(x, x, x)
        
        assert out.shape == (2, 1, 64)
