"""Logical quantization widths and their ONNX Runtime storage types."""

from onnxruntime.quantization import QuantType


_STORAGE_WIDTHS = {2: 8, 4: 4, 8: 8, 16: 16}


class ExportPrecisionError(ValueError):
    """A requested precision cannot be represented by this export."""


def logical_width(bits, *, owner):
    try:
        width = int(bits)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ExportPrecisionError(f"Invalid bit width {bits!r} for {owner}; expected 2, 4, 8, or 16") from exc
    if width not in _STORAGE_WIDTHS or (not isinstance(bits, str) and bits != width):
        raise ExportPrecisionError(f"Unsupported bit width {bits!r} for {owner}; expected 2, 4, 8, or 16")
    return width


def quant_type(bits, polarity="bipolar", *, owner="ONNX export"):
    width = _STORAGE_WIDTHS[logical_width(bits, owner=owner)]
    prefix = "QInt" if polarity == "bipolar" else "QUInt"
    return QuantType[f"{prefix}{width}"]
