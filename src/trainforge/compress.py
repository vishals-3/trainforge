"""Gradient compression with error feedback.

Two schemes, both with exact byte accounting (float32 dense baseline):

* Top-k sparsification + error feedback (EF-SGD style): send only the
  k largest-magnitude coordinates; the unsent remainder stays in a
  per-worker residual and is added to the next gradient, so no signal
  is permanently dropped -- it is deferred. Without the residual,
  top-k is biased and training can stall; with it, the cumulative
  sent vector tracks the cumulative true gradient.
* Int8 quantization: per-tensor symmetric scale, 1 byte/element,
  max per-element error scale/2.
"""
from __future__ import annotations


class TopKCompressor:
    """Stateful top-k compressor with error-feedback residual."""

    def __init__(self, dim: int, k: int):
        if not 0 < k <= dim:
            raise ValueError("k must be in (0, dim]")
        self.dim = dim
        self.k = k
        self.residual = [0.0] * dim

    def compress(self, grad):
        """Return (indices, values, payload_bytes).

        Payload model: float32 value + int32 index per kept coordinate.
        """
        if len(grad) != self.dim:
            raise ValueError("gradient dimension mismatch")
        corrected = [g + r for g, r in zip(grad, self.residual)]
        order = sorted(range(self.dim),
                       key=lambda i: abs(corrected[i]), reverse=True)
        keep = sorted(order[: self.k])
        keep_set = set(keep)
        values = [corrected[i] for i in keep]
        self.residual = [0.0 if i in keep_set else corrected[i]
                         for i in range(self.dim)]
        return keep, values, self.k * 8

    @staticmethod
    def decompress(dim: int, indices, values):
        out = [0.0] * dim
        for i, v in zip(indices, values):
            out[i] = v
        return out


class Int8Quantizer:
    """Per-tensor symmetric int8 quantization."""

    @staticmethod
    def compress(grad):
        """Return (codes, scale, payload_bytes)."""
        peak = max((abs(g) for g in grad), default=0.0)
        scale = peak / 127.0 if peak > 0 else 1.0
        codes = [max(-127, min(127, round(g / scale))) for g in grad]
        return codes, scale, len(grad) + 4  # codes + float32 scale

    @staticmethod
    def decompress(codes, scale):
        return [c * scale for c in codes]
