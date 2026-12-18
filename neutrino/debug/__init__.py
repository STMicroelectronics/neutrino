###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################

"""
Debugging and analysis tools for quantized models.

``analyze_onnx`` computes per-layer error and SQNR metrics of PTQ, QAT final and QAT fake-quant ONNX
models against the float model, compares float and quantized activation ranges, and flags outliers.
``ModelAdapter.analyze`` runs the same analysis from PyTorch models or ONNX files.
"""

from .analyzer import COMPARISONS, ModelPaths, analyze_onnx
from .outliers import DebugThresholds
from .report import AnalysisReport

__all__ = ["COMPARISONS", "AnalysisReport", "DebugThresholds", "ModelPaths", "analyze_onnx"]
