###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

from enum import Enum
from io import BytesIO

from typing import Tuple, Dict, Optional, Union
import warnings

import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np


def _finalize_fakequant16(data):
    """Legalize Torch's 16-bit Q/DQ symbols without raising the default ONNX opset."""
    model = onnx.load_from_string(data)
    graph = model.graph
    storage = {i.name: i.data_type for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            storage[node.output[0]] = next((a.t.data_type for a in node.attribute if a.name == "value"), None)
        elif node.op_type == "Cast":
            storage[node.output[0]] = next(a.i for a in node.attribute if a.name == "to")
        elif node.op_type == "Identity" and node.input[0] in storage:
            storage[node.output[0]] = storage[node.input[0]]
    rewritten = False
    for node in graph.node:
        if (not node.domain and node.op_type in {"QuantizeLinear", "DequantizeLinear"} and len(node.input) > 2
                and storage.get(node.input[2]) in {onnx.TensorProto.INT16, onnx.TensorProto.UINT16}):
            node.domain = "com.microsoft"
            rewritten = True
    if rewritten and not any(op.domain == "com.microsoft" for op in model.opset_import):
        model.opset_import.append(onnx.helper.make_opsetid("com.microsoft", 1))
    onnx.checker.check_model(model)
    return model


class ExportMode(Enum):
    MANUAL_EXPORT = "manual"
    FAKE_QUANT_EXPORT = "fake"

class ModelExporter:
    """
    Utility class for exporting models containing QuantizedModules to ONNX format.
    """
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._original_state = {}

    def prepare_model_for_export(self, export_mode: ExportMode):
        """
        Prepares all QuantizedModules in the model for the specified export mode.
        Args:
            export_mode: Either ExportMode.MANUAL_EXPORT or ExportMode.FAKE_QUANT_EXPORT
        """
        # Store original preparation states for restoration
        self._store_original_states()
        # Prepare all QuantizedModules for export
        for _, module in self.model.named_modules():
            if hasattr(module, 'prepare_for_export_manual') and hasattr(module, 'prepare_for_export_fakequant'):
                if export_mode.value == "manual":  # Compare with the enum value
                    module.prepare_for_export_manual()
                elif export_mode.value == "fake":  # Compare with the enum value
                    module.prepare_for_export_fakequant()
                else:
                    raise ValueError(f"Unsupported export mode: {export_mode}")
            else:
                # Skip modules that don't have the required methods (non-quantized modules)
                continue

    def _store_original_states(self):
        """Store original states of QuantizedModules for potential restoration."""
        self._original_state = {}
        for name, module in self.model.named_modules():
            if hasattr(module, '_prepared_for_export_manual') and hasattr(module, '_prepared_for_export_fakequant'):
                self._original_state[name] = {
                    'prepared_for_export_manual': module._prepared_for_export_manual,
                    'prepared_for_export_fakequant': module._prepared_for_export_fakequant,
                    'onnx_annotation': getattr(module, 'onnx_annotation', None)
                }

    def restore_original_states(self):
        """Restore QuantizedModules to their original states."""
        for name, module in self.model.named_modules():
            if name in self._original_state:
                state = self._original_state[name]
                module._prepared_for_export_manual = state['prepared_for_export_manual']
                module._prepared_for_export_fakequant = state['prepared_for_export_fakequant']
                module.onnx_annotation = state['onnx_annotation']

    # pylint:disable=too-many-locals
    def export_to_onnx(
        self,
        dummy_input: torch.Tensor,
        export_path: str,
        export_mode: ExportMode,
        input_names: Optional[list] = None,
        output_names: Optional[list] = None,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        opset_version: int = 19,
        export_params: bool = True,
        do_constant_folding: bool = True,
        verbose: bool = False,
        restore_after_export: bool = True,
        device: Optional[Union[str, torch.device]] = None
    ) -> bool:
        """
        Export the model to ONNX format with the specified export mode.

        Args:
            dummy_input: Sample input tensor for tracing
            export_path: File path to save the ONNX model
            export_mode: Export mode (MANUAL_EXPORT or FAKE_QUANT_EXPORT)
            input_names: Names for input nodes
            output_names: Names for output nodes
            dynamic_axes: Dynamic axes specification
            opset_version: ONNX opset version
            export_params: Whether to export parameters
            do_constant_folding: Whether to do constant folding optimization
            verbose: Whether to print verbose information
            restore_after_export: Whether to restore model to original state after export
            device: Device to use for export ('cpu', 'cuda', or None for auto-detection)

        Returns:
            bool: True if export was successful, False otherwise
        """
        _, __, __, ___ = dynamic_axes, export_params, do_constant_folding, verbose  # Unused for now
        try:
            # Prepare model for export
            print(f"Preparing model for {export_mode.value} export...")
            self.prepare_model_for_export(export_mode)

            # Set model to evaluation mode
            self.model.eval()

            # Handle device compatibility
            if device is None:
                # Auto-detect device: check if model has parameters and get their device
                model_device = None
                for param in self.model.parameters():
                    model_device = param.device
                    break

                if model_device is not None:
                    device = str(model_device)
                    print(f"Auto-detected model device: {device}")
                else:
                    device = 'cpu'
                    print("No model parameters found, using CPU")
            # Ensure input tensor is on the same device as the model
            device_str = str(device) if not isinstance(device, str) else device
            if device_str.startswith("cuda"):
                if not dummy_input.is_cuda:
                    dummy_input = dummy_input.to(device_str)
                    print(f"Moving input to CUDA: {dummy_input.device}")
            else:
                dummy_input = dummy_input.cpu() if dummy_input.is_cuda else dummy_input
                self.model = self.model.cpu()
                print(f"Moving model and input to CPU: {dummy_input.device}")

            # Default names if not provided
            if input_names is None:
                input_names = ['input']
            if output_names is None:
                output_names = ['output']

            # dummy_input_ = torch.randn(64, 3, 320, 320)
            # dummy_input = dummy_input_
            print(f"Input device: {dummy_input.device}")
            # pylint:disable=C0301
            print(f"Model device: {next(self.model.parameters()).device if list(self.model.parameters()) else 'No parameters'}")

            if export_mode.value == "fake":
                print(f"Exporting model to {export_path}...")
                wide_reference = any(getattr(m, "bit", None) == 16 for m in self.model.modules())
                destination = BytesIO() if wide_reference else export_path
                # Export to ONNX
                torch.onnx.export(
                    self.model,
                    dummy_input,
                    destination,
                    # export_params=False,
                    opset_version=opset_version,
                    dynamo=False,
                    # do_constant_folding=do_constant_folding,
                    input_names=["input"], output_names = ["output"],
                    # dynamic_axes = {"input": {0:"batch_size"},  "output": {0:"batch_size"}}
                    # output_names=output_names,
                    # dynamic_axes=dynamic_axes,
                    # verbose=True
                )
                if wide_reference:
                    onnx.save_model(_finalize_fakequant16(destination.getvalue()), export_path)
            else:
                print(f"Exporting model to {export_path}...")
                torch.onnx.export(
                    self.model,
                    dummy_input,
                    export_path,
                    # export_params=False,
                    opset_version=opset_version,
                    dynamo=False,
                    # do_constant_folding=do_constant_folding,
                    input_names=["input"], output_names = ["output"],
                    #dynamic_axes = {"input": {0:"batch_size"},  "output": {0:"batch_size"}}
                    # output_names=output_names,
                    # dynamic_axes=dynamic_axes,
                    # verbose=True
                )
                # Export to ONNX dynamic only for model_manual, no need for fake_quant
                parts = export_path.rsplit("/", 1)
                dynamic_export_path = f"{parts[0]}/dynamic_{parts[1]}"
                print(f"Exporting model to {dynamic_export_path}...")
                torch.onnx.export(
                    self.model,
                    dummy_input,
                    dynamic_export_path,
                    # export_params=False,
                    opset_version=opset_version,
                    dynamo=False,
                    # do_constant_folding=do_constant_folding,
                    input_names=["input"], output_names = ["output"],
                    dynamic_axes = {"input": {0:"batch_size"},  "output": {0:"batch_size"}}
                    # output_names=output_names,
                    # dynamic_axes=dynamic_axes,
                    # verbose=True
                )

            print(f"Successfully exported model to {export_path}")
            return True

        except Exception as e: # pylint: disable=broad-exception-caught
            print(f"Error during ONNX export: {str(e)}")
            return False

        finally:
            # Restore original states if requested
            if restore_after_export:
                print("Restoring model to original state...")
                self.restore_original_states()

    def validate_export(self, onnx_path: str, dummy_input: torch.Tensor, tolerance: float = 1e-5) -> bool:
        """
        Validate the exported ONNX model by comparing outputs with the original PyTorch model.
        Args:
            onnx_path: Path to the exported ONNX model
            dummy_input: Input tensor for validation
            tolerance: Tolerance for output comparison
        Returns:
            bool: True if validation passes, False otherwise
        """
        try:
            # Ensure model and input are on the same device
            model_device = None
            for param in self.model.parameters():
                model_device = param.device
                break
            if model_device is not None:
                dummy_input = dummy_input.to(model_device)

            # Get PyTorch model output
            self.model.eval()
            with torch.no_grad():
                pytorch_output = self.model(dummy_input)

            # Convert to numpy (move to CPU first if needed)
            # pylint:disable=C0301
            pytorch_np = pytorch_output.cpu().detach().numpy() if isinstance(pytorch_output, torch.Tensor) else pytorch_output
            dummy_input_np = dummy_input.cpu().numpy()

            # Get ONNX model output
            ort_session = ort.InferenceSession(onnx_path)
            input_name = ort_session.get_inputs()[0].name
            onnx_output = ort_session.run(None, {input_name: dummy_input_np})

            # Compare outputs
            onnx_np = onnx_output[0]

            if np.allclose(pytorch_np, onnx_np, atol=tolerance):
                print("Validation passed: ONNX and PyTorch outputs match!")
                return True

            print(f"Validation failed: Max difference = {np.max(np.abs(pytorch_np - onnx_np))}")
            return False

        except ImportError:
            warnings.warn("onnxruntime not available. Skipping validation.")
            return True
        except Exception as e: # pylint: disable=broad-exception-caught
            print(f"Validation error: {str(e)}")
            return False


# Example usage functions
def export_quantized_model_simple(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    export_path: str,
    input_names: Optional[list] = None,
    export_mode: ExportMode = ExportMode.MANUAL_EXPORT,
    device: Optional[Union[str, torch.device]] = None
) -> bool:
    """
    Simple function to export a quantized model to ONNX.
    Args:
        model: The PyTorch model containing QuantizedModules
        dummy_input: Sample input for tracing
        export_path: Path to save the ONNX model
        export_mode: Export mode (default: MANUAL_EXPORT)
        device: Device to use ('cpu', 'cuda', or None for auto-detection)
    Returns:
        bool: True if export successful
    """
    exporter = ModelExporter(model)
    return exporter.export_to_onnx(
        dummy_input=dummy_input,
        export_path=export_path,
        export_mode=export_mode,
        input_names=input_names,
        device=device
    )


def export_with_validation(
        model: torch.nn.Module,
        dummy_input: torch.Tensor,
        export_path: str,
        input_names: Optional[list] = None,
        export_mode: ExportMode = ExportMode.MANUAL_EXPORT,
        opset_version: int = 19,
        validate: bool = True,
        device: Optional[Union[str, torch.device]] = None
        ) -> Tuple[bool, bool]:
    """
    Export model and optionally validate the export.
    Returns:
        Tuple[bool, bool]: (export_success, validation_success)
    """
    model.to(device if device else 'cpu')  # Ensure model is on the correct device
    exporter = ModelExporter(model)
    # Export model
    export_success = exporter.export_to_onnx(
        dummy_input=dummy_input,
        export_path=export_path,
        input_names=input_names,
        opset_version=opset_version,  # Default ONNX opset version
        export_mode=export_mode,
        restore_after_export=False,  # Keep prepared state for validation
        device=device
    )

    validation_success = True
    if validate and export_success:
        validation_success = exporter.validate_export(export_path, dummy_input)
    # Restore original state
    exporter.restore_original_states()
    return export_success, validation_success
