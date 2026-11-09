"""Spatial Rich Model (SRM) high-pass filters as a fixed CNN preprocessing layer.

Steganographic changes are +/-1 noise, far weaker than image content. The 30
SRM kernels (Fridrich & Kodovsky, 2012) suppress content and expose the noise
residual, which is what the CNN then learns from. Used the same way in
Ye-Net, Yedroudj-Net and SRNet-style detectors.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad5(k: np.ndarray) -> np.ndarray:
    out = np.zeros((5, 5), dtype=np.float32)
    o = (5 - k.shape[0]) // 2
    out[o:o + k.shape[0], o:o + k.shape[1]] = k
    return out


def srm_kernels() -> np.ndarray:
    """Return the 30 SRM kernels as a (30, 5, 5) float32 array."""
    kernels = []
    dirs8 = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

    # Class 1: first-order, 8 directions.
    for dy, dx in dirs8:
        k = np.zeros((3, 3), np.float32)
        k[1, 1] = -1
        k[1 + dy, 1 + dx] = 1
        kernels.append(_pad5(k))

    # Class 2: second-order, 4 orientations.
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        k = np.zeros((3, 3), np.float32)
        k[1, 1] = -2
        k[1 + dy, 1 + dx] = 1
        k[1 - dy, 1 - dx] = 1
        kernels.append(_pad5(k / 2))

    # Class 3: third-order, 8 directions (coefficients 1, -3, 3, -1 along a line).
    for dy, dx in dirs8:
        k = np.zeros((5, 5), np.float32)
        k[2 - dy, 2 - dx] = 1
        k[2, 2] = -3
        k[2 + dy, 2 + dx] = 3
        k[2 + 2 * dy, 2 + 2 * dx] = -1
        kernels.append(k / 3)

    # SQUARE 3x3 and its four EDGE 3x3 halves.
    sq3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32)
    kernels.append(_pad5(sq3 / 4))
    e3 = sq3.copy()
    e3[2, :] = 0
    for r in range(4):
        kernels.append(_pad5(np.rot90(e3, r).copy() / 4))

    # SQUARE 5x5 and its four EDGE 5x5 halves.
    sq5 = np.array(
        [[-1, 2, -2, 2, -1],
         [2, -6, 8, -6, 2],
         [-2, 8, -12, 8, -2],
         [2, -6, 8, -6, 2],
         [-1, 2, -2, 2, -1]], np.float32)
    kernels.append(sq5 / 12)
    e5 = sq5.copy()
    e5[3:, :] = 0
    for r in range(4):
        kernels.append(np.rot90(e5, r).copy() / 12)

    out = np.stack(kernels)
    assert out.shape == (30, 5, 5), out.shape
    return out


class TLU(nn.Module):
    """Truncated linear unit: clamps residuals to [-t, t] (Ye-Net)."""

    def __init__(self, threshold: float = 3.0):
        super().__init__()
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, -self.threshold, self.threshold)


class SRMConv(nn.Module):
    """Applies the 30 SRM kernels to every input channel (3 -> 90 maps for RGB).

    Input is expected in the 0..255 pixel range so residuals are in pixel units.
    Set ``trainable=True`` to fine-tune the kernels after initialisation.
    """

    def __init__(self, in_channels: int = 3, trainable: bool = False, tlu: float = 3.0):
        super().__init__()
        k = torch.from_numpy(srm_kernels()).unsqueeze(1)  # (30,1,5,5)
        k = k.repeat(in_channels, 1, 1, 1)  # (30*C,1,5,5), grouped per channel
        self.weight = nn.Parameter(k, requires_grad=trainable)
        self.in_channels = in_channels
        self.out_channels = 30 * in_channels
        self.tlu = TLU(tlu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tlu(F.conv2d(x, self.weight, padding=2, groups=self.in_channels))
