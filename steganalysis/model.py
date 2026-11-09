"""The attention-based CNN steganalyser, built stage by stage as in the
project's Proposed System Architecture:

    Input JPEG image
      -> 1. Image preprocessing        decoding (data.py) & normalisation to [0, 1]
      -> 2. High-pass residual extraction  30 fixed SRM filters per colour channel + TLU
      -> 3. CNN backbone               residual convolution blocks that learn image features
      -> 4. CBAM attention module      channel attention -> spatial attention
      -> 5. Classification layer       global pooling -> fully connected -> {cover, stego}

Softmax over the two outputs gives the prediction and its confidence; Grad-CAM
on the CBAM-refined features gives the visual heatmap.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import CBAM
from .srm import SRMConv

CLASSES = ("cover", "stego")


class Preprocess(nn.Module):
    """Normalisation: decoded 8-bit pixels (0..255) -> [0, 1]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / 255.0


class HighPassResidual(nn.Module):
    """High-pass residual extraction with the 30 SRM kernels (fixed, not trained).

    Removes image content and keeps the high-frequency noise where the +/-1
    embedding changes live. The truncation (TLU) is +/-3 grey levels.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.srm = SRMConv(in_channels, trainable=False, tlu=3 / 255)
        self.out_channels = self.srm.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.srm(x)


def _conv_bn(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(cout))


class ResBlock(nn.Module):
    """Residual block: two 3x3 conv + BN with a skip connection, optionally downsampling."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(_conv_bn(cin, cout, stride), nn.ReLU(inplace=True), _conv_bn(cout, cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout
                     else nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class Backbone(nn.Module):
    """CNN backbone. The first blocks keep full resolution, because pooling early
    would average the weak stego noise away; four strided blocks then build
    increasingly abstract features."""

    def __init__(self, in_channels: int, width: int = 32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(in_channels, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.noise = nn.Sequential(ResBlock(w, w), ResBlock(w, w))
        self.down = nn.Sequential(ResBlock(w, 2 * w, 2), ResBlock(2 * w, 4 * w, 2),
                                  ResBlock(4 * w, 8 * w, 2), ResBlock(8 * w, 16 * w, 2))
        self.out_channels = 16 * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.noise(self.stem(x)))


class Classifier(nn.Module):
    """Classification layer: global average pooling -> dropout -> fully connected (2 classes)."""

    def __init__(self, channels: int, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels, len(CLASSES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(x))


class AttentionStegNet(nn.Module):
    def __init__(self, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.preprocess = Preprocess()
        self.residual = HighPassResidual(3)
        self.backbone = Backbone(self.residual.out_channels, width)
        self.cbam = CBAM(self.backbone.out_channels)
        self.classifier = Classifier(self.backbone.out_channels, dropout)

    @property
    def cam_layer(self) -> nn.Module:
        """Grad-CAM uses the attention-refined features, the input to the classification layer."""
        return self.cbam

    @property
    def attention(self) -> CBAM:
        return self.cbam

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) decoded RGB in 0..255. Returns logits (B, 2) for (cover, stego)."""
        return self.classifier(self.cbam(self.backbone(self.residual(self.preprocess(x)))))

    @torch.no_grad()
    def stages(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Every stage's output for one forward pass (for the visual pipeline)."""
        normalised = self.preprocess(x)
        residual = self.residual(normalised)
        features = self.backbone(residual)
        refined = self.cbam(features)
        logits = self.classifier(refined)
        return {"normalised": normalised, "residual": residual, "features": features,
                "channel_weights": self.cbam.last_channel_weights, "spatial_map": self.cbam.last_spatial_map,
                "refined": refined, "logits": logits, "probabilities": torch.softmax(logits.float(), dim=1)}


MODELS = {"srm_cbam": AttentionStegNet}


def build_model(name: str = "srm_cbam", **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
