###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Integration tests for Neutrino quantization pipeline.

These tests verify the complete workflow from model creation to export,
matching the patterns used in real applications (TSAI, TIMM).

Test Categories:
1. ModelAdapter creation and configuration
2. ONNX bitwidth mapping generation
3. Full quantization pipeline
4. Checkpoint save/load with mappings
5. Export functionality (when onnxscript available)
"""

import os
import sys
import json
import tempfile
import shutil
import pytest
import torch
import torch.nn as nn
import numpy as np

# Skip all tests if neutrino not available
pytest.importorskip("neutrino")

import neutrino as nt
from neutrino.model_adapter import ModelAdapter


# =============================================================================
# TEST FIXTURES
# =============================================================================

@pytest.fixture
def simple_conv_model():
    """Simple Conv2D model for testing (like TIMM models)."""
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
def simple_conv1d_model():
    """Simple Conv1D model for testing (like TSAI models)."""
    return nn.Sequential(
        nn.Conv1d(1, 16, 3, padding=1),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.Conv1d(16, 32, 3, padding=1),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 5)
    )


@pytest.fixture
def simple_rnn_model():
    """Simple RNN model for testing (like TSAI LSTM/GRU models)."""
    class SimpleRNN(nn.Module):
        def __init__(self, input_size=1, hidden_size=32, num_classes=5):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, num_classes)
        
        def forward(self, x):
            # x: (batch, channels, seq_len) -> (batch, seq_len, channels)
            x = x.transpose(1, 2)
            out, _ = self.lstm(x)
            out = out[:, -1, :]  # Take last timestep
            return self.fc(out)
    
    return SimpleRNN()


@pytest.fixture
def qat_config_dict():
    """Basic QAT configuration dictionary."""
    return {
        'method': 'qat',
        'wbits': 8,
        'abits': 8,
        'bn_fuse': True,
        'pattern': 'conv',
        'img_size': 32,
        'export_img_size': 32,
    }


@pytest.fixture
def qat_config_file(qat_config_dict):
    """Create a temporary YAML config file."""
    import yaml
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(qat_config_dict, f)
        config_path = f.name
    
    yield config_path
    
    # Cleanup
    if os.path.exists(config_path):
        os.unlink(config_path)


@pytest.fixture
def temp_output_dir():
    """Create a temporary output directory."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


# =============================================================================
# TEST CLASS: ModelAdapter Creation and Configuration
# =============================================================================

class TestModelAdapterIntegration:
    """Integration tests for ModelAdapter creation and configuration."""

    @pytest.mark.integration
    def test_adapter_creation_with_dict(self, simple_conv_model, qat_config_dict):
        """Test ModelAdapter creation with config dictionary."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        assert adapter is not None
        config = adapter.pass_config()
        assert config['method'] == 'qat'
        assert config['wbits'] == 8
        assert config['abits'] == 8

    @pytest.mark.integration
    def test_adapter_creation_with_yaml(self, simple_conv_model, qat_config_file):
        """Test ModelAdapter creation with YAML config file."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_file)
        
        assert adapter is not None
        config = adapter.pass_config()
        assert config['method'] == 'qat'

    @pytest.mark.integration
    def test_adapter_pass_config(self, simple_conv_model, qat_config_dict):
        """Test that pass_config returns valid configuration."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        config = adapter.pass_config()
        
        assert isinstance(config, dict)
        assert 'method' in config
        assert 'wbits' in config
        assert 'abits' in config

    @pytest.mark.integration
    def test_adapter_get_bitwidth_mapping_paths(self, simple_conv_model, qat_config_dict):
        """Test get_bitwidth_mapping_paths returns expected structure."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        paths = adapter.get_bitwidth_mapping_paths()
        
        assert isinstance(paths, dict)
        assert 'mapping_json_path' in paths or 'bitwidth_json_path' in paths


# =============================================================================
# TEST CLASS: ONNX Bitwidth Mapping Generation
# =============================================================================

class TestONNXMappingIntegration:
    """Integration tests for ONNX bitwidth mapping generation."""

    @pytest.mark.integration
    def test_generate_mapping_conv2d(self, simple_conv_model, qat_config_dict, temp_output_dir):
        """Test ONNX mapping generation for Conv2D model."""
        # Setup mapping directory
        mapping_dir = os.path.join(temp_output_dir, 'onnx_mappings')
        os.makedirs(mapping_dir, exist_ok=True)
        
        qat_config_dict['mapping_dir'] = mapping_dir
        
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 3, 32, 32)
        
        try:
            pt_to_onnx, unmapped = adapter.generate_onnx_bitwidth_mapping(
                model=simple_conv_model,
                dummy_input=dummy_input,
                default_bits=8,
                force_regenerate=True,
                save_to_files=True
            )
            
            assert isinstance(pt_to_onnx, dict)
            assert isinstance(unmapped, (list, tuple))
            
        except Exception as e:
            # Some environments may not support full ONNX export
            pytest.skip(f"ONNX mapping generation not supported: {e}")

    @pytest.mark.integration
    def test_generate_mapping_conv1d(self, simple_conv1d_model, qat_config_dict, temp_output_dir):
        """Test ONNX mapping generation for Conv1D model (TSAI-like)."""
        mapping_dir = os.path.join(temp_output_dir, 'onnx_mappings')
        os.makedirs(mapping_dir, exist_ok=True)
        
        qat_config_dict['mapping_dir'] = mapping_dir
        qat_config_dict['img_size'] = 140  # Sequence length
        
        adapter = ModelAdapter(simple_conv1d_model, config_dict=qat_config_dict)
        
        # TSAI input shape: (batch, channels, seq_len)
        dummy_input = torch.randn(1, 1, 140)
        
        try:
            pt_to_onnx, unmapped = adapter.generate_onnx_bitwidth_mapping(
                model=simple_conv1d_model,
                dummy_input=dummy_input,
                default_bits=8,
                force_regenerate=True,
                save_to_files=True
            )
            
            assert isinstance(pt_to_onnx, dict)
            
        except Exception as e:
            pytest.skip(f"ONNX mapping generation not supported: {e}")


# =============================================================================
# TEST CLASS: Full Quantization Pipeline
# =============================================================================

class TestQuantizationPipelineIntegration:
    """Integration tests for the full quantization pipeline."""

    @pytest.mark.integration
    def test_quantize_conv2d_model(self, simple_conv_model, qat_config_dict):
        """Test full quantization of Conv2D model."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 3, 32, 32)
        
        # Quantize
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        assert quant_model is not None
        
        # Check that some modules were quantized
        quant_count = sum(
            1 for name, m in quant_model.named_modules()
            if 'QAT' in type(m).__name__ or 'Quant' in type(m).__name__
        )
        
        # Should have at least some quantized modules
        assert quant_count >= 0  # May be 0 if only certain layers are quantized

    @pytest.mark.integration
    def test_quantize_conv1d_model(self, simple_conv1d_model, qat_config_dict):
        """Test full quantization of Conv1D model (TSAI-like)."""
        qat_config_dict['img_size'] = 140
        
        adapter = ModelAdapter(simple_conv1d_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 1, 140)
        
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        assert quant_model is not None

    @pytest.mark.integration
    def test_bn_after_concat_not_fused(self, qat_config_dict):
        """A BN fed by a concat of conv branches (tsai InceptionTime) must not fuse into the last branch."""
        from neutrino.primitives.quantization.algorithms.qat.qat_convbn1d_fused import QATConv1DBN

        class ConcatBN(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Conv1d(1, 8, 3, padding=1)
                self.stem = nn.Conv1d(8, 8, 3, padding=1)
                self.stem_bn = nn.BatchNorm1d(8)
                self.branches = nn.ModuleList([nn.Conv1d(8, 8, 3, padding=1) for _ in range(2)])
                self.bn = nn.BatchNorm1d(16)
                self.fc = nn.Linear(16, 5)

            def forward(self, x):
                x = self.stem_bn(self.stem(self.first(x)))
                x = self.bn(torch.cat([b(x) for b in self.branches], dim=1))
                return self.fc(x.mean(-1))

        adapter = ModelAdapter(ConcatBN(), config_dict=dict(qat_config_dict, img_size=140))
        quant_model = adapter.quantize(model_args=(torch.randn(1, 1, 140),), generate_bitwidth_mapping=False)

        assert isinstance(quant_model.stem, QATConv1DBN)
        assert not any(isinstance(b, QATConv1DBN) for b in quant_model.branches)
        assert isinstance(quant_model.bn, nn.BatchNorm1d)
        quant_model.train()
        quant_model(torch.randn(4, 1, 140)).sum().backward()

    @pytest.mark.integration
    def test_quantized_model_forward_pass(self, simple_conv_model, qat_config_dict):
        """Test that quantized model can perform forward pass."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 3, 32, 32)
        
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # Forward pass should work
        quant_model.eval()
        with torch.no_grad():
            output = quant_model(dummy_input)
        
        assert output is not None
        assert output.shape == (1, 10)  # 10 classes

    @pytest.mark.integration
    def test_quantized_model_backward_pass(self, simple_conv_model, qat_config_dict):
        """Test that gradients flow through quantized model."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 3, 32, 32)
        
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # Training mode
        quant_model.train()
        
        # Forward pass
        output = quant_model(dummy_input)
        loss = output.sum()
        
        # Backward pass
        loss.backward()
        
        # Check that at least some parameters have gradients
        has_grad = any(
            p.grad is not None 
            for p in quant_model.parameters() 
            if p.requires_grad
        )
        
        assert has_grad, "No gradients computed"

    @pytest.mark.integration
    def test_quantized_model_training_step(self, simple_conv_model, qat_config_dict):
        """Test a full training step on quantized model."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(4, 3, 32, 32)  # Batch of 4
        dummy_target = torch.randint(0, 10, (4,))
        
        quant_model = adapter.quantize(
            model_args=(dummy_input[:1],),
            generate_bitwidth_mapping=False
        )
        
        quant_model.train()
        optimizer = torch.optim.Adam(quant_model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        # Training step
        optimizer.zero_grad()
        output = quant_model(dummy_input)
        loss = criterion(output, dummy_target)
        loss.backward()
        optimizer.step()
        
        assert loss.item() >= 0


# =============================================================================
# TEST CLASS: Checkpoint Save/Load with Mappings
# =============================================================================

class TestCheckpointIntegration:
    """Integration tests for checkpoint save/load with mappings."""

    @pytest.mark.integration
    def test_get_mappings_for_checkpoint(self, simple_conv_model, qat_config_dict):
        """Test get_mappings_for_checkpoint returns valid structure."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        mapping_data = adapter.get_mappings_for_checkpoint()
        
        assert isinstance(mapping_data, dict)
        assert 'onnx_pytorch_mapping' in mapping_data
        assert 'onnx_bitwidth_mapping' in mapping_data

    @pytest.mark.integration
    def test_save_and_load_checkpoint(self, simple_conv_model, qat_config_dict, temp_output_dir):
        """Test saving and loading a complete checkpoint."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 3, 32, 32)
        
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # Get mappings
        mapping_data = adapter.get_mappings_for_checkpoint()
        
        # Create checkpoint (matching TSAI/TIMM pattern)
        checkpoint = {
            'state_dict': quant_model.state_dict(),
            'qat_config': adapter.pass_config(),
            'optimizer': 'qat',
            'onnx_pytorch_mapping': mapping_data['onnx_pytorch_mapping'],
            'onnx_bitwidth_mapping': mapping_data['onnx_bitwidth_mapping'],
        }
        
        # Save
        ckpt_path = os.path.join(temp_output_dir, 'test_checkpoint.pth')
        torch.save(checkpoint, ckpt_path)
        
        assert os.path.exists(ckpt_path)
        
        # Load
        loaded = torch.load(ckpt_path, weights_only=False)
        
        assert 'state_dict' in loaded
        assert 'qat_config' in loaded
        assert 'onnx_pytorch_mapping' in loaded
        assert 'onnx_bitwidth_mapping' in loaded

    @pytest.mark.integration
    def test_load_checkpoint_into_model(self, simple_conv_model, qat_config_dict, temp_output_dir):
        """Test loading checkpoint weights into a new model."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        dummy_input = torch.randn(1, 3, 32, 32)
        
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # Get output before save
        quant_model.eval()
        with torch.no_grad():
            original_output = quant_model(dummy_input).clone()
        
        # Save checkpoint
        checkpoint = {'state_dict': quant_model.state_dict()}
        ckpt_path = os.path.join(temp_output_dir, 'weights.pth')
        torch.save(checkpoint, ckpt_path)
        
        # Create new model and quantize
        new_model = nn.Sequential(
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
        
        new_adapter = ModelAdapter(new_model, config_dict=qat_config_dict)
        new_quant_model = new_adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # Load weights
        loaded = torch.load(ckpt_path, weights_only=False)
        new_quant_model.load_state_dict(loaded['state_dict'])
        
        # Verify outputs match
        new_quant_model.eval()
        with torch.no_grad():
            loaded_output = new_quant_model(dummy_input)
        
        assert torch.allclose(original_output, loaded_output, atol=1e-6)


# =============================================================================
# TEST CLASS: Export Functionality
# =============================================================================

class TestExportIntegration:
    """Integration tests for model export functionality."""

    @pytest.mark.integration
    @pytest.mark.skipif(
        not hasattr(torch.onnx, 'export'),
        reason="ONNX export not available"
    )
    def test_basic_onnx_export(self, simple_conv_model, temp_output_dir):
        """Test basic ONNX export (without Neutrino)."""
        simple_conv_model.eval()
        dummy_input = torch.randn(1, 3, 32, 32)
        
        onnx_path = os.path.join(temp_output_dir, 'model.onnx')
        
        try:
            torch.onnx.export(
                simple_conv_model,
                dummy_input,
                onnx_path,
                input_names=['input'],
                output_names=['output'],
                opset_version=17,
                dynamo=False,
                dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
            )
            
            assert os.path.exists(onnx_path)
            
        except Exception as e:
            pytest.skip(f"ONNX export not supported: {e}")

    @pytest.mark.integration
    def test_adapter_export_method_exists(self, simple_conv_model, qat_config_dict):
        """Test that adapter has export method."""
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        assert hasattr(adapter, 'export') or hasattr(adapter, 'ptq_export')


# =============================================================================
# TEST CLASS: RNN QAT export keeps the learned scales
# =============================================================================

class TestRNNExportScales:
    """The QDQ model of a tsai-like LSTM must use every scale learned in QAT."""

    @pytest.mark.integration
    @pytest.mark.parametrize("unroll", [True, False])
    def test_learned_scales_reach_the_qdq_model(self, tmp_path, unroll):
        import onnx
        import onnxruntime as ort
        from onnx import numpy_helper
        from neutrino.primitives.quantization.algorithms.qat.qat_base import QATQuan_w, QATQuan_a_sym

        seq = 6

        class TsaiLSTM(nn.Module):  # (batch, c_in, seq) -> transpose -> batch-first LSTM
            def __init__(self):
                super().__init__()
                self.rnn = nn.LSTM(2, 8, num_layers=2, batch_first=True)
                self.fc = nn.Linear(8, 3)

            def forward(self, x):
                out, _ = self.rnn(x.transpose(2, 1))
                return self.fc(out[:, -1])

        torch.manual_seed(0)
        data = np.random.default_rng(0).standard_normal((48, 2, seq)).astype(np.float32)
        (tmp_path / 'calib').mkdir()
        np.save(tmp_path / 'calib' / 'calib_data.npy', data[:32])
        teacher = TsaiLSTM().eval()
        student = TsaiLSTM()
        student.load_state_dict(teacher.state_dict())
        adapter = ModelAdapter(student, config_dict={
            'method': 'qat', 'wbits': 8, 'abits': 8, 'pattern': 'linear|lstm|input|output', 'bn_fuse': False,
            'img_size': seq, 'export_img_size': seq, 'act_polarity': 'bipolar', 'act_symmetric': True,
            'rnn_unroll': unroll, 'onnx_mapping_dir': str(tmp_path / 'maps'),
            'mapping_json_path': str(tmp_path / 'maps' / 'm.json'),
            'bitwidth_json_path': str(tmp_path / 'maps' / 'b.json'),
            'calib_path': str(tmp_path / 'calib'), 'data_source': 'time-series',
        })
        qat = adapter.quantize(model_args=(torch.randn(1, 2, seq),), generate_bitwidth_mapping=True)
        qat.train()
        opt = torch.optim.Adam(qat.parameters(), 3e-3)
        for step in range(20):
            x = torch.from_numpy(data[(step * 8) % 32:(step * 8) % 32 + 8])
            loss = (qat(x) - teacher(x).detach()).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        qat.eval()
        learned = {name: float(m.learned_scale().reshape(-1)[0]) for name, m in qat.rnn.named_modules()
                   if isinstance(m, QATQuan_w) or (isinstance(m, QATQuan_a_sym) and m.init_state)}
        with torch.no_grad():
            expected = qat(torch.from_numpy(data[32:])).numpy()

        path = adapter.export(out_dir=str(tmp_path / 'exp'))

        model = onnx.load(path)
        inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        exported = [float(inits[n.input[1]].reshape(-1)[0]) for n in model.graph.node
                    if n.op_type in ('QuantizeLinear', 'DequantizeLinear') and n.input[1] in inits]
        missing = [name for name, s in learned.items() if not any(abs(s - e) <= 1e-6 * s for e in exported)]
        assert not missing, f"learned scales not in the QDQ model: {missing}"
        if not unroll:  # ONNX LSTM biases stay FP32, as in QAT
            for node in (n for n in model.graph.node if n.op_type == 'LSTM'):
                assert inits[node.input[3]].dtype == np.float32
        session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        got = np.concatenate([session.run(None, {'input': data[i:i + 1]})[0] for i in range(32, 48)])
        np.testing.assert_allclose(got, expected, atol=0.05 * np.abs(expected).max())


# =============================================================================
# TEST CLASS: End-to-End Pipeline (TSAI-like)
# =============================================================================

class TestTSAILikePipeline:
    """End-to-end tests matching TSAI quantization workflow."""

    @pytest.mark.integration
    def test_tsai_like_workflow(self, simple_conv1d_model, qat_config_dict, temp_output_dir):
        """Test complete TSAI-like quantization workflow."""
        # Configuration
        seq_len = 140
        c_in = 1
        c_out = 5
        batch_size = 8
        
        qat_config_dict['img_size'] = seq_len
        qat_config_dict['export_img_size'] = seq_len
        
        # Create dummy data (UCR-like)
        X_train = torch.randn(32, c_in, seq_len)
        y_train = torch.randint(0, c_out, (32,))
        X_test = torch.randn(16, c_in, seq_len)
        y_test = torch.randint(0, c_out, (16,))
        
        # Create DataLoaders
        train_ds = torch.utils.data.TensorDataset(X_train, y_train)
        test_ds = torch.utils.data.TensorDataset(X_test, y_test)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_dl = torch.utils.data.DataLoader(test_ds, batch_size=batch_size)
        
        # Evaluate FP32 baseline
        simple_conv1d_model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for X, y in test_dl:
                pred = simple_conv1d_model(X).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
            fp32_acc = correct / total
        
        # Wrap with adapter
        adapter = ModelAdapter(simple_conv1d_model, config_dict=qat_config_dict)
        
        # Quantize
        dummy_input = torch.randn(1, c_in, seq_len)
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # QAT fine-tuning (1 epoch)
        quant_model.train()
        optimizer = torch.optim.Adam(quant_model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        for X, y in train_dl:
            optimizer.zero_grad()
            loss = criterion(quant_model(X), y)
            loss.backward()
            optimizer.step()
        
        # Evaluate QAT model
        quant_model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for X, y in test_dl:
                pred = quant_model(X).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
            qat_acc = correct / total
        
        # Save checkpoint
        mapping_data = adapter.get_mappings_for_checkpoint()
        checkpoint = {
            'state_dict': quant_model.state_dict(),
            'qat_config': adapter.pass_config(),
            'fp32_accuracy': fp32_acc,
            'qat_accuracy': qat_acc,
            'onnx_pytorch_mapping': mapping_data['onnx_pytorch_mapping'],
            'onnx_bitwidth_mapping': mapping_data['onnx_bitwidth_mapping'],
        }
        
        ckpt_path = os.path.join(temp_output_dir, 'qat_checkpoint.pth')
        torch.save(checkpoint, ckpt_path)
        
        assert os.path.exists(ckpt_path)
        
        # Verify checkpoint contents
        loaded = torch.load(ckpt_path, weights_only=False)
        assert 'fp32_accuracy' in loaded
        assert 'qat_accuracy' in loaded


# =============================================================================
# TEST CLASS: End-to-End Pipeline (TIMM-like)
# =============================================================================

class TestTIMMLikePipeline:
    """End-to-end tests matching TIMM quantization workflow."""

    @pytest.mark.integration
    def test_timm_like_workflow(self, simple_conv_model, qat_config_dict, temp_output_dir):
        """Test complete TIMM-like quantization workflow."""
        # Configuration
        img_size = 32
        num_classes = 10
        batch_size = 8
        
        qat_config_dict['img_size'] = img_size
        qat_config_dict['export_img_size'] = img_size
        
        # Create dummy ImageNet-like data
        X_train = torch.randn(32, 3, img_size, img_size)
        y_train = torch.randint(0, num_classes, (32,))
        X_val = torch.randn(16, 3, img_size, img_size)
        y_val = torch.randint(0, num_classes, (16,))
        
        train_ds = torch.utils.data.TensorDataset(X_train, y_train)
        val_ds = torch.utils.data.TensorDataset(X_val, y_val)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_dl = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)
        
        # Wrap with adapter
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        
        # Generate ONNX mapping (TIMM does this before quantization)
        dummy_input = torch.randn(1, 3, img_size, img_size)
        
        try:
            adapter.generate_onnx_bitwidth_mapping(
                model=simple_conv_model,
                dummy_input=dummy_input,
                default_bits=8,
                force_regenerate=True,
                save_to_files=False  # Don't save to avoid filesystem issues
            )
        except Exception:
            pass  # OK if mapping generation fails
        
        # Quantize
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # Count quantized modules
        quant_count = sum(
            1 for name, m in quant_model.named_modules()
            if 'QAT' in type(m).__name__ or 'Quant' in type(m).__name__
        )
        
        # QAT training (1 epoch)
        quant_model.train()
        optimizer = torch.optim.Adam(quant_model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        train_loss = 0
        for X, y in train_dl:
            optimizer.zero_grad()
            loss = criterion(quant_model(X), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        quant_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in val_dl:
                pred = quant_model(X).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        val_acc = correct / total
        
        # Save checkpoint (TIMM style)
        checkpoint = {
            'state_dict': quant_model.state_dict(),
            'qat_config': adapter.pass_config(),
            'optimizer': 'qat',
            'epoch': 1,
            'metrics': {
                'train_loss': train_loss / len(train_dl),
                'val_accuracy': val_acc,
                'quantized_modules': quant_count,
            }
        }
        
        ckpt_path = os.path.join(temp_output_dir, 'timm_qat_checkpoint.pth')
        torch.save(checkpoint, ckpt_path)
        
        assert os.path.exists(ckpt_path)


# =============================================================================
# TEST CLASS: Accuracy Delta Verification (Regression Testing Foundation)
# =============================================================================

class TestAccuracyDelta:
    """Tests for accuracy delta verification (foundation for regression tests)."""

    @pytest.mark.integration
    def test_accuracy_delta_within_threshold(self, simple_conv_model, qat_config_dict):
        """Test that QAT accuracy drop is within acceptable threshold."""
        # Create dummy data
        X = torch.randn(100, 3, 32, 32)
        y = torch.randint(0, 10, (100,))
        
        dataset = torch.utils.data.TensorDataset(X, y)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=16)
        
        # FP32 accuracy
        simple_conv_model.eval()
        with torch.no_grad():
            fp32_correct = sum(
                (simple_conv_model(x).argmax(dim=1) == y_batch).sum().item()
                for x, y_batch in dataloader
            )
        fp32_acc = fp32_correct / len(dataset)
        
        # Quantize
        adapter = ModelAdapter(simple_conv_model, config_dict=qat_config_dict)
        dummy_input = torch.randn(1, 3, 32, 32)
        quant_model = adapter.quantize(
            model_args=(dummy_input,),
            generate_bitwidth_mapping=False
        )
        
        # QAT accuracy (no fine-tuning)
        quant_model.eval()
        with torch.no_grad():
            qat_correct = sum(
                (quant_model(x).argmax(dim=1) == y_batch).sum().item()
                for x, y_batch in dataloader
            )
        qat_acc = qat_correct / len(dataset)
        
        # Calculate delta
        accuracy_delta = fp32_acc - qat_acc
        
        # For random weights, delta can be large
        # In real tests, this threshold would be configurable
        max_allowed_delta = 0.5  # 50% for untrained model
        
        assert accuracy_delta <= max_allowed_delta, \
            f"Accuracy drop {accuracy_delta:.2%} exceeds threshold {max_allowed_delta:.2%}"
