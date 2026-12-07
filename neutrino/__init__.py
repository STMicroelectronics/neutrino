###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Neutrino - Neural Network Quantization Library

A library for quantizing PyTorch models with support for:
- Quantization-Aware Training (QAT)
- Post-Training Quantization (PTQ)
- ONNX export
"""

__version__ = "2.0.0"
__author__ = "STMicroelectronics"

__all__ = [
    "__version__",
    "ModelAdapter",
]

from .primitives.quantization.base.quantizer import BaseQuantizer
from .primitives.quantization.quantize import ModelQuantize
from .primitives.quantization.transform import QAT
from .model_adapter import ModelAdapter
