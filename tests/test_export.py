###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Unit tests for neutrino.export modules.

Tests cover:
- data_reader.py: DataReader, image preprocessing
- model_exporter.py: ModelExporter, ONNX export
- get_override_config.py: QAT scale extraction
- export_onnx.py: Full ONNX quantization export

NOTE: Many tests require onnxscript which may not be installed in CI.
These tests are skipped if onnxscript is not available.
"""

import pytest
import os
import tempfile
import json
from pathlib import Path
from unittest.mock import patch, MagicMock, Mock
import numpy as np

import torch
import torch.nn as nn

# Neutrino exports with the legacy TorchScript exporter (dynamo=False), which does not need onnxscript.
requires_onnx_export = pytest.mark.skipif(False, reason="legacy TorchScript ONNX exporter is always available")


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
    )


@pytest.fixture
def simple_quantized_model():
    """Create a simple quantized model for testing."""
    from neutrino.primitives.quantization.algorithms.qat import QATConv2D
    
    conv1 = nn.Conv2d(3, 16, 3, padding=1)
    conv2 = nn.Conv2d(16, 32, 3, padding=1)
    
    qat_conv1 = QATConv2D(conv1, wbits=8, abits=8)
    qat_conv2 = QATConv2D(conv2, wbits=8, abits=8)
    
    return nn.Sequential(qat_conv1, nn.ReLU(), qat_conv2)


class TestCalibrateMethod:
    @pytest.mark.unit
    def test_rejects_unknown_calibration_method(self):
        from neutrino.export.export_onnx import _resolve_calibrate_method

        with pytest.raises(ValueError, match='calibrate_method'):
            _resolve_calibrate_method('Unknown')


class TestFakequantCalibration:
    @pytest.mark.unit
    @pytest.mark.parametrize("has_learnable_ops", [True, False])
    def test_calibration_uses_selected_graph(self, tmp_path, has_learnable_ops):
        import importlib
        import onnx
        from onnx import TensorProto, helper

        export = importlib.import_module("neutrino.export.export_onnx")
        original = str(tmp_path / "model.onnx")
        output = str(tmp_path / "quantized.onnx")
        preprocessed = str(tmp_path / "model_preprocessed.onnx")
        fakequant = str(tmp_path / "model_preprocessed_fqcalib.onnx")
        selected = fakequant if has_learnable_ops else preprocessed
        onnx.save(helper.make_model(helper.make_graph(
            [helper.make_node("Relu", ["input"], ["output"])],
            "test",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
        ), opset_imports=[helper.make_opsetid("", 21)], ir_version=10), original)
        np.save(tmp_path / "calib_data.npy", np.ones((1, 1), dtype=np.float32))
        ranges = {"output": Mock()}
        reader = Mock()
        clean_model = Mock()

        def preprocess(source, destination):
            onnx.save(onnx.load(source), destination)

        with (
            patch("onnxruntime.quantization.quant_pre_process", side_effect=preprocess),
            patch.object(export, "get_override_config_dict", return_value={
                "input": [{"quant_type": "QInt8", "scale": 0.1, "zero_point": 0}],
            }),
            patch.object(export, "NumpyDataReader", return_value=reader),
            patch.object(export, "_build_fakequant_calib_graph",
                         return_value=fakequant if has_learnable_ops else None),
            patch.object(export, "_calibrate_ranges", return_value=ranges) as calibrate,
            patch.object(export, "_add_missing_input_ranges", return_value=ranges) as inputs,
            patch.object(export, "_add_missing_output_ranges", return_value=ranges) as outputs,
            patch.object(export, "load_model_with_shape_infer", return_value=clean_model) as load,
            patch.object(export, "QDQQuantizer") as quantizer,
            patch.object(export, "benchmark"),
        ):
            export.export_quantized_onnx(
                original, model_with_qdq=original, output_path=output,
                input_shape=(1,), calib_dataset_path=str(tmp_path),
                fakequant_calibration=True,
            )

        assert calibrate.call_args.args[0] == selected
        assert calibrate.call_args.args[2] is reader
        assert inputs.call_args.args[2] == preprocessed
        assert outputs.call_args.args[2] == selected
        load.assert_called_once_with(Path(preprocessed))
        assert quantizer.call_args.args[0] is clean_model
        assert quantizer.call_args.args[5] is ranges
        quantizer.return_value.quantize_model.assert_called_once_with()
        quantizer.return_value.model.save_model_to_file.assert_called_once_with(output, False)

    @pytest.mark.integration
    @pytest.mark.parametrize("missing_output_range", [False, True])
    def test_downstream_ranges_reflect_fakequant_clipping(self, tmp_path, missing_output_range):
        import importlib
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        export = importlib.import_module("neutrino.export.export_onnx")
        original = str(tmp_path / "model.onnx")
        output = str(tmp_path / "quantized.onnx")
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("MatMul", ["input", "weight"], ["hidden"]),
                    helper.make_node("Sigmoid", ["hidden"], ["output"]),
                ],
                "clipping",
                [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 1])],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 1])],
                [numpy_helper.from_array(np.ones((1, 1), dtype=np.float32), "weight")],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        onnx.save(model, original)
        np.save(tmp_path / "calib_data.npy", np.array([[[10.0]]], dtype=np.float32))
        overrides = {
            name: [{"quant_type": "QInt8", "scale": scale, "zero_point": 0}]
            for name, scale in [("input", 0.1), ("weight", 0.1), ("hidden", 0.01)]
        }
        calibrate = export._calibrate_ranges

        def collect_ranges(*args, **kwargs):
            ranges = calibrate(*args, **kwargs)
            if missing_output_range:
                ranges.data.pop("output", None)
            return ranges

        with (
            patch.object(export, "get_override_config_dict", return_value=overrides),
            patch.object(export, "_calibrate_ranges", side_effect=collect_ranges),
            patch.object(export, "QDQQuantizer", wraps=export.QDQQuantizer) as quantizer,
            patch.object(export, "benchmark"),
        ):
            export.export_quantized_onnx(
                original, model_with_qdq=original, output_path=output,
                input_shape=(1, 1, 1), calib_dataset_path=str(tmp_path),
                fakequant_calibration=True,
            )

        output_range = quantizer.call_args.args[5]["output"]
        # QInt8 clips hidden=10 to 127 * 0.01, rather than calibrating sigmoid(10).
        expected = 1.0 / (1.0 + np.exp(-1.27))
        np.testing.assert_allclose(output_range.lowest, expected, atol=1e-6)
        np.testing.assert_allclose(output_range.highest, expected, atol=1e-6)
        onnx.checker.check_model(onnx.load(output))


# =============================================================================
# Test ExportMode Enum
# =============================================================================

class TestExportMode:
    """Tests for ExportMode enum."""

    @pytest.mark.unit
    def test_export_mode_values(self):
        """Test ExportMode enum values exist."""
        from neutrino.primitives.quantization.algorithms import ExportMode
        
        assert hasattr(ExportMode, 'MANUAL_EXPORT')
        assert hasattr(ExportMode, 'FAKE_QUANT_EXPORT')

    @pytest.mark.unit
    def test_export_mode_comparison(self):
        """Test ExportMode comparison."""
        from neutrino.primitives.quantization.algorithms import ExportMode
        
        assert ExportMode.MANUAL_EXPORT != ExportMode.FAKE_QUANT_EXPORT


# =============================================================================
# Test ModelExporter Creation (No ONNX export required)
# =============================================================================

class TestModelExporterCreation:
    """Tests for ModelExporter creation that don't require ONNX export."""

    @pytest.mark.unit
    def test_exporter_creation(self, simple_quantized_model):
        """Test ModelExporter creation."""
        from neutrino.export.model_exporter import ModelExporter
        
        exporter = ModelExporter(simple_quantized_model)
        
        assert exporter.model is simple_quantized_model


# =============================================================================
# Test GetOverrideConfig Functions
# =============================================================================

class TestGetOverrideConfig:
    """Tests for get_override_config.py functions."""

    @pytest.mark.unit
    def test_get_initializer_tensor(self):
        """Test _get_initializer_tensor function."""
        try:
            from neutrino.export.get_override_config import _get_initializer_tensor
        except ImportError:
            pytest.skip("get_override_config not available")
        
        # Create a mock ONNX model with initializers
        mock_model = MagicMock()
        mock_initializer = MagicMock()
        mock_initializer.name = "test_tensor"
        mock_initializer.dims = [3, 3]
        mock_initializer.data_type = 1  # FLOAT
        mock_initializer.raw_data = b'\x00' * 36  # 9 floats
        mock_model.graph.initializer = [mock_initializer]
        
        result = _get_initializer_tensor(mock_model, "test_tensor")
        
        # May return None if tensor not properly formatted
        # Just check it doesn't crash

    @pytest.mark.unit
    def test_build_output_to_node(self):
        """Test _build_output_to_node function."""
        try:
            from neutrino.export.get_override_config import _build_output_to_node
        except ImportError:
            pytest.skip("get_override_config not available")
        
        # Create mock nodes
        mock_model = MagicMock()
        mock_node = MagicMock()
        mock_node.output = ["output1", "output2"]
        mock_model.graph.node = [mock_node]
        
        result = _build_output_to_node(mock_model)
        
        assert isinstance(result, dict)
        assert "output1" in result
        assert "output2" in result

    @pytest.mark.unit
    def test_build_tensor_consumers(self):
        """Test _build_tensor_consumers function."""
        try:
            from neutrino.export.get_override_config import _build_tensor_consumers
        except ImportError:
            pytest.skip("get_override_config not available")
        
        # Create mock model
        mock_model = MagicMock()
        mock_node = MagicMock()
        mock_node.input = ["input1", "input2"]
        mock_node.name = "test_node"
        mock_model.graph.node = [mock_node]
        
        result = _build_tensor_consumers(mock_model)
        
        assert isinstance(result, dict)

    @pytest.mark.unit
    def test_load_layer_map_missing_file(self):
        """Test load_layer_map with missing file."""
        try:
            from neutrino.export.get_override_config import load_layer_map
        except ImportError:
            pytest.skip("get_override_config not available")
        
        # load_layer_map raises FileNotFoundError for missing files
        with pytest.raises(FileNotFoundError):
            load_layer_map("/nonexistent/path.json")


# =============================================================================
# Test 4-bit weights (ONNX Runtime 1.20 with onnx >= 1.18) and PTQ of RNN weights
# =============================================================================

class TestInt4AndRnnPtq:
    """4-bit weight export, and the weight type of LSTM / GRU / RNN layers in PTQ."""

    @pytest.mark.integration
    @pytest.mark.parametrize("weight_symmetric", [True, False])
    def test_ort_quantizes_weights_to_int4(self, tmp_path, weight_symmetric):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        import neutrino.export.export_onnx  # noqa: F401  (makes ONNX Runtime's INT4 types work)

        rng = np.random.default_rng(0)
        weights = [numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)
                   for name, shape in (("w", (8, 1, 3)), ("fc", (3, 8)))]
        graph = helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["c"], name="conv", pads=[1, 1]),
             helper.make_node("GlobalAveragePool", ["c"], ["p"], name="pool"),
             helper.make_node("Flatten", ["p"], ["f"], name="flat"),
             helper.make_node("Gemm", ["f", "fc"], ["y"], name="gemm", transB=1)],
            "int4", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 16])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])], weights)
        model_path, quant_path = str(tmp_path / "f.onnx"), str(tmp_path / "q.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9), model_path)

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.data = iter([{"x": rng.standard_normal((1, 1, 16)).astype(np.float32)} for _ in range(4)])

            def get_next(self):
                return next(self.data, None)

        quantize_static(model_path, quant_path, Reader(), quant_format=QuantFormat.QDQ,
                        weight_type=QuantType.QInt4, activation_type=QuantType.QInt8,
                        extra_options={"WeightSymmetric": weight_symmetric})

        quantized = onnx.load(quant_path)
        int4 = {i.name: numpy_helper.to_array(i).astype(int) for i in quantized.graph.initializer
                if i.data_type == TensorProto.INT4 and i.name.endswith("_quantized")}
        assert set(int4) == {"w_quantized", "fc_quantized"}
        assert all(-8 <= a.min() and a.max() <= 7 and a.max() - a.min() > 8 for a in int4.values())
        session = ort.InferenceSession(quant_path, providers=["CPUExecutionProvider"])
        assert session.run(None, {"x": np.ones((1, 1, 16), np.float32)})[0].shape == (1, 3)

    @pytest.mark.unit
    @pytest.mark.parametrize("w_bits,a_bits,expected", [(4, 8, "QInt4"), (8, 16, "QInt8")])
    def test_ptq_requests_the_weight_type_of_rnn_weights(self, tmp_path, w_bits, a_bits, expected):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from neutrino.export.get_override_config import get_override_config_dict

        hidden, features = 4, 2
        weights = [numpy_helper.from_array(np.ones(shape, dtype=np.float32), name)
                   for name, shape in (("W", (1, 4 * hidden, features)), ("R", (1, 4 * hidden, hidden)))]
        graph = helper.make_graph(
            [helper.make_node("LSTM", ["x", "W", "R"], ["y"], name="/rnn/LSTM", hidden_size=hidden)],
            "lstm", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [5, 1, features])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [5, 1, 1, hidden])], weights)
        path = str(tmp_path / "lstm.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=9), path)

        overrides = get_override_config_dict(path, None, w_quant_bits=w_bits, layer_map_path=None,
                                             default_activation_bits=a_bits)

        # Only the type: ONNX Runtime still calibrates the scale; without it W and R would be stored
        # with the activation type.
        assert overrides["W"] == [{"quant_type": expected}]
        assert overrides["R"] == [{"quant_type": expected}]
        assert "x" not in overrides


# =============================================================================
# Test Validate Scale Value
# =============================================================================

class TestValidateScaleValue:
    """Tests for _validate_scale_value function."""

    @pytest.mark.unit
    def test_validate_scale_value_valid_scalar(self):
        """Test with valid scalar scale."""
        try:
            from neutrino.export.export_onnx import _validate_scale_value
        except ImportError:
            pytest.skip("export_onnx not available")
        
        scale = np.array([0.5], dtype=np.float32)
        result = _validate_scale_value(scale, "test_layer")
        
        assert result is not None
        np.testing.assert_array_almost_equal(result, scale, decimal=6)

    @pytest.mark.unit
    def test_validate_scale_value_valid_array(self):
        """Test with valid array scale."""
        try:
            from neutrino.export.export_onnx import _validate_scale_value
        except ImportError:
            pytest.skip("export_onnx not available")
        
        scale = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        result = _validate_scale_value(scale, "test_layer")
        
        assert result is not None
        np.testing.assert_array_almost_equal(result, scale, decimal=6)

    @pytest.mark.unit
    def test_validate_scale_value_none(self):
        """Test with None scale."""
        try:
            from neutrino.export.export_onnx import _validate_scale_value
        except ImportError:
            pytest.skip("export_onnx not available")
        
        result = _validate_scale_value(None, "test_layer")
        
        assert result is None

    @pytest.mark.unit
    def test_validate_scale_value_nan(self):
        """Test with NaN scale."""
        try:
            from neutrino.export.export_onnx import _validate_scale_value
        except ImportError:
            pytest.skip("export_onnx not available")
        
        scale = np.array([np.nan], dtype=np.float32)
        result = _validate_scale_value(scale, "test_layer")
        
        assert result is None

    @pytest.mark.unit
    def test_validate_scale_value_inf(self):
        """Test with Inf scale."""
        try:
            from neutrino.export.export_onnx import _validate_scale_value
        except ImportError:
            pytest.skip("export_onnx not available")
        
        scale = np.array([np.inf], dtype=np.float32)
        result = _validate_scale_value(scale, "test_layer")
        
        assert result is None

    @pytest.mark.unit
    def test_validate_scale_value_negative(self):
        """Test with negative scale."""
        try:
            from neutrino.export.export_onnx import _validate_scale_value
        except ImportError:
            pytest.skip("export_onnx not available")
        
        scale = np.array([-0.5], dtype=np.float32)
        result = _validate_scale_value(scale, "test_layer")
        
        # Negative scales should be flagged or handled
        # Implementation may vary


# =============================================================================
# Test Data Reader Helpers (mocked, no ONNX required)
# =============================================================================

class TestDataReaderHelpersMocked:
    """Tests for DataReader helper functions with mocking."""

    @pytest.mark.unit
    def test_process_single_image_imagenet_mock(self):
        """Test _process_single_image with ImageNet preprocessing (mocked)."""
        try:
            from neutrino.export.data_reader import _process_single_image
        except ImportError:
            pytest.skip("data_reader not available")
        
        # Create a test image
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            # Create a simple image using PIL
            from PIL import Image
            img = Image.new('RGB', (256, 256), color='red')
            img.save(f.name)
            img_path = f.name
        
        try:
            # ImageNet mean and std
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
            result = _process_single_image(img_path, 224, 224, 'imagenet', mean, std)
            
            assert result.shape == (1, 3, 224, 224)
        finally:
            os.unlink(img_path)

    @pytest.mark.unit
    def test_process_single_image_coco_mock(self):
        """Test _process_single_image with COCO preprocessing (mocked)."""
        try:
            from neutrino.export.data_reader import _process_single_image
        except ImportError:
            pytest.skip("data_reader not available")
        
        # Create a test image
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            from PIL import Image
            img = Image.new('RGB', (256, 256), color='blue')
            img.save(f.name)
            img_path = f.name
        
        try:
            # COCO mean and std
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
            result = _process_single_image(img_path, 224, 224, 'coco', mean, std)
            
            assert result.shape == (1, 3, 224, 224)
        finally:
            os.unlink(img_path)

    @pytest.mark.unit
    def test_preprocess_images(self):
        """Test _preprocess_images function."""
        try:
            from neutrino.export.data_reader import _preprocess_images
        except ImportError:
            pytest.skip("data_reader not available")
        
        # Create test images
        with tempfile.TemporaryDirectory() as tmpdir:
            from PIL import Image
            
            for i in range(3):
                img = Image.new('RGB', (256, 256), color='green')
                img.save(os.path.join(tmpdir, f'img_{i}.jpg'))
            
            # Function signature: _preprocess_images(images_folder, height, width, size_limit=0, data_source="coco", mean=None, std=None)
            result = _preprocess_images(tmpdir, 224, 224, size_limit=0, data_source='imagenet')
            
            assert len(result) == 3
            for img in result:
                assert img.shape == (1, 3, 224, 224)


# =============================================================================
# Test ONNX Export (requires onnxscript)
# =============================================================================

class TestONNXExport:
    """Tests that require actual ONNX export."""

    @pytest.mark.unit
    @requires_onnx_export
    def test_export_to_onnx(self, simple_quantized_model):
        """Test ONNX export."""
        from neutrino.export.model_exporter import ModelExporter, ExportMode
        
        with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
            onnx_path = f.name
        
        try:
            exporter = ModelExporter(simple_quantized_model)
            dummy_input = torch.randn(1, 3, 32, 32)
            
            success = exporter.export_to_onnx(
                dummy_input=dummy_input,
                export_path=onnx_path,
                export_mode=ExportMode.FAKE_QUANT_EXPORT,
                device='cpu'
            )
            
            assert success is True
            assert os.path.exists(onnx_path)
        finally:
            if os.path.exists(onnx_path):
                os.unlink(onnx_path)

    @pytest.mark.unit
    @requires_onnx_export
    def test_export_quantized_model_simple(self):
        """Test export_quantized_model_simple function."""
        from neutrino.export.model_exporter import export_quantized_model_simple, ExportMode
        
        model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1))
        
        with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
            onnx_path = f.name
        
        try:
            success = export_quantized_model_simple(
                model=model,
                dummy_input=torch.randn(1, 3, 32, 32),
                export_path=onnx_path,
                export_mode=ExportMode.FAKE_QUANT_EXPORT,
                device='cpu'
            )
            
            assert success is True
        finally:
            if os.path.exists(onnx_path):
                os.unlink(onnx_path)


# =============================================================================
# Test Layer Map Loading
# =============================================================================

class TestLayerMapLoading:
    """Tests for layer map loading functionality."""

    @pytest.mark.unit
    def test_layer_config_controls_onnx_tensor_overrides(self):
        """Test layerwise polarity, channel mode, and symmetry in ONNX overrides."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from neutrino.export.get_override_config import get_override_config_dict

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.onnx")
            map_path = os.path.join(tmpdir, "layers.json")
            weight = numpy_helper.from_array(
                np.ones((2, 3, 1, 1), dtype=np.float32), name="weight"
            )
            graph = helper.make_graph(
                [helper.make_node("Conv", ["input", "weight"], ["output"], name="conv")],
                "layer_config_test",
                [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 4, 4])],
                [weight],
            )
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10), model_path)
            with open(map_path, "w", encoding="utf-8") as config_file:
                json.dump({
                    "conv": {
                        "wbits": 8,
                        "abits": 4,
                        "weight_polarity": "unipolar",
                        "weight_channel_quant": True,
                        "act_polarity": "unipolar",
                        "act_symmetric": False,
                    }
                }, config_file)

            overrides = get_override_config_dict(
                model_path, None, w_quant_bits=8, layer_map_path=map_path
            )

        assert overrides["weight"] == [{"quant_type": "QUInt8", "axis": 0}]
        assert overrides["input"] == [{"quant_type": "QUInt4", "symmetric": False}]
        assert overrides["output"] == [{"quant_type": "QUInt4", "symmetric": False}]

    @pytest.mark.unit
    def test_activation_matmul_input_is_never_per_channel(self):
        """MatMul whose second input is an activation (attention Q@K^T) must stay per-tensor."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from neutrino.export.get_override_config import get_override_config_dict

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.onnx")
            weight = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name="weight")
            graph = helper.make_graph(
                [
                    helper.make_node("Transpose", ["k"], ["k_t"], name="transpose"),
                    helper.make_node("MatMul", ["q", "k_t"], ["scores"], name="attn_matmul"),
                    helper.make_node("MatMul", ["scores", "weight"], ["out"], name="proj_matmul"),
                ],
                "attention_matmul_test",
                [
                    helper.make_tensor_value_info("q", TensorProto.FLOAT, [4, 4]),
                    helper.make_tensor_value_info("k", TensorProto.FLOAT, [4, 4]),
                ],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [4, 4])],
                [weight],
            )
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10), model_path)

            overrides = get_override_config_dict(
                model_path, None, w_quant_bits=4, layer_map_path=None,
                default_weight_channel_quant=True,
            )

        assert overrides["k_t"] == [{"quant_type": "QInt8"}]
        assert overrides["weight"] == [{"quant_type": "QInt4", "axis": 0}]

    @pytest.mark.unit
    def test_skip_override_nodes_get_no_override(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from neutrino.export.get_override_config import get_override_config_dict

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.onnx")
            weights = [numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name=f"w{i}") for i in (1, 2)]
            graph = helper.make_graph(
                [
                    helper.make_node("MatMul", ["x", "w1"], ["h"], name="kept"),
                    helper.make_node("MatMul", ["h", "w2"], ["out"], name="skipped"),
                ],
                "skip_test",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 4])],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [4, 4])],
                weights,
            )
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10), model_path)
            overrides = get_override_config_dict(
                model_path, None, w_quant_bits=8, skip_override_nodes=["skipped"])

        assert "w1" in overrides
        assert "w2" not in overrides

    @pytest.mark.unit
    def test_unsupported_bit_width_names_owner(self):
        from neutrino.export import get_override_config as goc

        with pytest.raises(ValueError, match="Unsupported bit width 6.*conv"):
            goc.bits_to_quant_str(6, owner="conv")

    @pytest.mark.unit
    def test_load_layer_map_valid(self):
        """Test loading valid layer map."""
        try:
            from neutrino.export.get_override_config import load_layer_map
        except ImportError:
            pytest.skip("get_override_config not available")
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"/layer1/Conv": 8, "/layer2/Conv": 4}, f)
            map_path = f.name
        
        try:
            result = load_layer_map(map_path)
            
            assert result == {"/layer1/Conv": 8, "/layer2/Conv": 4}
        finally:
            os.unlink(map_path)

    @pytest.mark.unit
    def test_load_layer_map_empty(self):
        """Test loading empty layer map."""
        try:
            from neutrino.export.get_override_config import load_layer_map
        except ImportError:
            pytest.skip("get_override_config not available")
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({}, f)
            map_path = f.name
        
        try:
            result = load_layer_map(map_path)
            
            assert result == {}
        finally:
            os.unlink(map_path)
