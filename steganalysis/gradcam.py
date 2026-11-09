"""Explainability: Grad-CAM and CBAM spatial-attention heatmaps.

Grad-CAM (Selvaraju et al., 2017) weights the CBAM-refined feature maps by the
gradient of the predicted class score, highlighting the regions that influenced
the prediction. The CBAM spatial map shows where the network chose to look. Both are
upsampled to the input size and scaled to [0, 1].
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module | None = None):
        self.model = model
        layer = layer if layer is not None else model.cam_layer
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._h1 = layer.register_forward_hook(self._save_act)
        self._h2 = layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _i, out):
        self._acts = out

    def _save_grad(self, _m, _gi, go):
        self._grads = go[0]

    def remove(self) -> None:
        self._h1.remove()
        self._h2.remove()

    def __call__(self, x: torch.Tensor, target: int | None = None) -> tuple[torch.Tensor, np.ndarray, np.ndarray | None]:
        """Return (logits, gradcam maps (B,H,W), attention maps (B,H,W) or None).

        ``target`` is the class to explain (0 cover, 1 stego); by default each
        image's predicted class, i.e. the regions that drove its prediction.
        """
        self.model.eval()
        x = x.clone().requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if logits.dim() == 1:  # single-logit models
                logits.sum().backward()
            else:
                idx = logits.argmax(1, keepdim=True) if target is None else torch.full_like(logits[:, :1], target, dtype=torch.long)
                logits.gather(1, idx).sum().backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))
        cam = _norm(F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False))

        att = None
        attn_mod = getattr(self.model, "attention", None)
        if attn_mod is not None and attn_mod.last_spatial_map is not None:
            a = F.interpolate(attn_mod.last_spatial_map, size=x.shape[2:], mode="bilinear", align_corners=False)
            att = _norm(a)[:, 0].cpu().numpy()
        return logits.detach(), cam[:, 0].detach().cpu().numpy(), att


def _norm(m: torch.Tensor) -> torch.Tensor:
    b = m.shape[0]
    flat = m.reshape(b, -1)
    lo = flat.min(dim=1, keepdim=True).values
    hi = flat.max(dim=1, keepdim=True).values
    return ((flat - lo) / (hi - lo + 1e-8)).reshape_as(m)


def overlay(image_rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45, cmap: str = "jet") -> np.ndarray:
    """Blend a [0,1] heatmap over a uint8 RGB image; returns uint8 RGB."""
    import matplotlib

    colored = matplotlib.colormaps[cmap](heat)[..., :3] * 255
    return np.clip((1 - alpha) * image_rgb + alpha * colored, 0, 255).astype(np.uint8)
