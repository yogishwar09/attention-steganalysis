"""Attention-based CNN steganalysers.

``srm_cbam`` (default, trained from scratch)
    SRM high-pass preprocessing -> residual CNN with CBAM attention after each
    stage. The first stages keep full resolution (no pooling), because pooling
    early averages away the +/-1 stego noise; this follows SRNet's design.

``effnet_cbam`` (ImageNet-pretrained transfer learning)
    EfficientNet-B0 backbone with a CBAM block on its last feature map. The
    top ALASKA2 Kaggle solutions used EfficientNet on decoded pixels; this is
    the stronger baseline when GPU time is available.

Both output a single logit (> 0 means stego) and expose ``cam_layer``, the
module whose output Grad-CAM uses, and ``attention`` (the last CBAM).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import CBAM
from .srm import SRMConv

# ImageNet statistics in 0..255 units, for the pretrained backbone.
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def _conv_bn(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
    )


class ResBlock(nn.Module):
    """Residual block, optionally downsampling, followed by CBAM attention."""

    def __init__(self, cin: int, cout: int, stride: int = 1, attention: bool = True):
        super().__init__()
        self.body = nn.Sequential(_conv_bn(cin, cout, stride), nn.ReLU(inplace=True), _conv_bn(cout, cout))
        self.skip = (
            nn.Identity() if stride == 1 and cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        )
        self.cbam = CBAM(cout) if attention else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.cbam(self.body(x)) + self.skip(x))


class SRMCBAMNet(nn.Module):
    def __init__(self, width: int = 32, dropout: float = 0.3, trainable_srm: bool = False):
        super().__init__()
        self.srm = SRMConv(3, trainable=trainable_srm)
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(self.srm.out_channels, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)
        )
        # Full-resolution stages: learn the noise residual without pooling.
        self.noise = nn.Sequential(ResBlock(w, w, attention=False), ResBlock(w, w))
        # Downsampling stages with attention.
        self.stage1 = ResBlock(w, 2 * w, stride=2)
        self.stage2 = ResBlock(2 * w, 4 * w, stride=2)
        self.stage3 = ResBlock(4 * w, 8 * w, stride=2)
        self.stage4 = ResBlock(8 * w, 16 * w, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(16 * w, 1))

    @property
    def cam_layer(self) -> nn.Module:
        return self.stage4

    @property
    def attention(self) -> CBAM:
        return self.stage4.cbam

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) RGB in 0..255
        x = self.stem(self.srm(x))
        x = self.noise(x)
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        return self.head(self.pool(x)).squeeze(1)


class EffNetCBAM(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = net.features  # (B,1280,H/32,W/32)
        self.cbam = CBAM(1280)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(1280, 1))
        self.register_buffer("mean", _IMAGENET_MEAN.clone(), persistent=False)
        self.register_buffer("std", _IMAGENET_STD.clone(), persistent=False)

    @property
    def cam_layer(self) -> nn.Module:
        return self.cbam

    @property
    def attention(self) -> CBAM:
        return self.cbam

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        x = self.cbam(self.features(x))
        return self.head(self.pool(x)).squeeze(1)


MODELS = {"srm_cbam": SRMCBAMNet, "effnet_cbam": EffNetCBAM}


def build_model(name: str = "srm_cbam", **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
