"""Single-image analysis shared by the CLI (predict.py) and the web app.

``Analyzer.analyze`` returns the verdict, the Grad-CAM and CBAM attention
heatmaps, the SRM noise residual (what the CNN's first layer sees), optional
test-time-augmentation (TTA) results, the hottest regions and a forensic
report dictionary.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import uniform_filter

from .attention import CBAM
from .gradcam import GradCAM, overlay
from .model import ResBlock, count_parameters
from .srm import SRMConv, srm_kernels
from .utils import load_checkpoint, pick_device

REPORT_NOTE = "Heatmaps show regions that influenced the decision; they are not an exact map of hidden bits."

# The 8 lossless dihedral views (rotations x flips) used for test-time augmentation.
# Stego noise survives them exactly, so averaging over them reduces variance without bias.
TTA_VIEWS = [(k, f) for f in (False, True) for k in range(4)]


def top_regions(heat: np.ndarray, grid: int = 8, k: int = 3) -> list[dict]:
    """Split the heatmap into a grid x grid layout and return the k hottest cells."""
    h, w = heat.shape
    cells = []
    for r in range(grid):
        for c in range(grid):
            y0, y1 = r * h // grid, (r + 1) * h // grid
            x0, x1 = c * w // grid, (c + 1) * w // grid
            cells.append({"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0,
                          "score": round(float(heat[y0:y1, x0:x1].mean()), 4)})
    return sorted(cells, key=lambda d: d["score"], reverse=True)[:k]


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _stretch(m: np.ndarray, lo_pct: float = 1, hi_pct: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(m, [lo_pct, hi_pct])
    return np.clip((m - lo) / (hi - lo + 1e-8), 0, 1)


def change_map(stego_rgb: np.ndarray, cover_rgb: np.ndarray, window: int = 9) -> tuple[np.ndarray, float]:
    """Local density of modified pixels between a stego image and its cover.

    Returns (density map in [0,1], fraction of changed pixels).
    """
    changed = np.any(stego_rgb != cover_rgb, axis=2).astype(np.float32)
    density = uniform_filter(changed, window)
    return density / (density.max() + 1e-8), float(changed.mean())


def model_summary(model: nn.Module, size: int = 256) -> dict:
    """Layer-by-layer table (name, description, output shape, parameters)."""
    def describe(name: str, m: nn.Module) -> str:
        if isinstance(m, SRMConv):
            return f"SRM high-pass filters: 30 fixed 5x5 kernels per colour channel + TLU (clamp ±{m.tlu.threshold:g})"
        if isinstance(m, ResBlock):
            stride = m.body[0][0].stride[0]
            att = isinstance(m.cbam, CBAM)
            return (f"Residual block{' (stride 2, downsample)' if stride == 2 else ' (full resolution)'}"
                    f"{' + CBAM attention' if att else ''}")
        if isinstance(m, CBAM):
            return "CBAM attention (channel + spatial)"
        if isinstance(m, nn.AdaptiveAvgPool2d):
            return "Global average pooling"
        if name == "head":
            return "Dropout + fully connected -> 1 logit (P(stego) via sigmoid)"
        if name == "stem":
            return "Conv 3x3 + BatchNorm + ReLU"
        if name.startswith("features."):
            return "EfficientNet-B0 stage (MBConv, ImageNet-pretrained)"
        return type(m).__name__

    layers: list[tuple[str, nn.Module]] = []
    for name, m in model.named_children():
        if isinstance(m, nn.Sequential) and any(isinstance(c, (ResBlock, nn.Sequential)) for c in m.children()):
            layers += [(f"{name}.{n}", c) for n, c in m.named_children()]
        else:
            layers.append((name, m))
    shapes: dict[str, list[int]] = {}
    hooks = [m.register_forward_hook(lambda _m, _i, o, n=n: shapes.__setitem__(n, list(o.shape[1:])))
             for n, m in layers]
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    rows = [{"name": n, "description": describe(n, m), "output": shapes.get(n),
             "params": sum(p.numel() for p in m.parameters()),
             "trainable": sum(p.numel() for p in m.parameters() if p.requires_grad)} for n, m in layers]
    return {"input": [3, size, size], "layers": rows,
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": count_parameters(model)}


@dataclass
class Analysis:
    rgb: np.ndarray            # (H,W,3) uint8 input
    gradcam: np.ndarray        # (H,W) in [0,1]
    attention: np.ndarray | None
    residual: np.ndarray       # (H,W) in [0,1]: SRM noise residual energy
    report: dict
    extras: dict = field(default_factory=dict)

    @property
    def gradcam_overlay(self) -> np.ndarray:
        return overlay(self.rgb, self.gradcam)

    @property
    def attention_overlay(self) -> np.ndarray | None:
        return None if self.attention is None else overlay(self.rgb, self.attention)

    @property
    def residual_image(self) -> np.ndarray:
        import matplotlib

        return (matplotlib.colormaps["magma"](self.residual)[..., :3] * 255).astype(np.uint8)


class Analyzer:
    def __init__(self, checkpoint: str | Path, device: str = "auto", threshold: float | None = None):
        self.device = pick_device(device)
        self.model, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.cam = GradCAM(self.model)
        self.srm = SRMConv(3).to(self.device).eval()
        self.checkpoint = str(checkpoint)
        # Default: the threshold calibrated on the validation set during training.
        self.threshold = float(threshold if threshold is not None else self.ckpt.get("threshold", 0.5))
        self.calibrated = threshold is None and "threshold" in self.ckpt
        self.threshold_source = ("calibrated on validation set" if self.calibrated
                                 else "set by user" if threshold is not None else "default 0.5")
        self._lock = threading.Lock()  # Grad-CAM hooks keep per-call state
        self._summary: dict | None = None

    @property
    def info(self) -> dict:
        cfg = self.ckpt["config"]
        hist = self.ckpt.get("history") or []
        best = max((h.get("val_weighted_auc", 0) for h in hist), default=None)
        return {"model": cfg["model"], "checkpoint": self.checkpoint, "epoch": self.ckpt["epoch"] + 1,
                "epochs_planned": cfg.get("epochs"), "trained_on": cfg.get("data_root"),
                "algorithms": cfg.get("algorithms"), "crop": cfg.get("crop"),
                "val_weighted_auc": best, "threshold": self.threshold, "calibrated": self.calibrated,
                "device": str(self.device), "params": count_parameters(self.model)}

    def summary(self) -> dict:
        if self._summary is None:
            with self._lock:
                self._summary = model_summary(self.model)
            self._summary["srm_kernels"] = np.round(srm_kernels(), 4).tolist()
        return self._summary

    @torch.no_grad()
    def _tta(self, x: torch.Tensor) -> list[float]:
        probs = []
        for k, flip in TTA_VIEWS:
            v = torch.rot90(x, k, dims=(2, 3))
            if flip:
                v = v.flip(3)
            probs.append(float(torch.sigmoid(self.model(v).float())[0]))
        return probs

    def analyze(self, image: Image.Image, name: str = "image", raw: bytes | None = None,
                tta: bool = False, light: bool = False) -> Analysis:
        """light=True skips heatmaps (fast path for batch screening)."""
        x = image_to_tensor(image).unsqueeze(0).to(self.device)
        with self._lock:
            if light:
                with torch.no_grad():
                    logits = self.model(x)
                gc = att = None
            else:
                logits, gc, att = self.cam(x)
            p_single = float(torch.sigmoid(logits.float())[0])
            views = self._tta(x) if tta else None
            with torch.no_grad():
                res = None if light else self.srm(x).abs().mean(dim=1)[0].cpu().numpy()
        prob = float(np.mean(views)) if views else p_single
        rgb = x[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        label = "STEGO" if prob >= self.threshold else "COVER"
        report = {
            "file": name,
            "sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
            "size": [int(x.shape[3]), int(x.shape[2])],
            "prediction": label,
            "stego_probability": round(prob, 6),
            "threshold": round(self.threshold, 6),
            "threshold_source": self.threshold_source,
            "margin": round(prob - self.threshold, 6),
            "suspicious_regions": top_regions(gc[0]) if gc is not None else [],
            "model": self.ckpt["config"]["model"],
            "checkpoint": self.checkpoint,
            "checkpoint_epoch": self.ckpt["epoch"] + 1,
            "analysed_at": dt.datetime.now().isoformat(timespec="seconds"),
            "note": REPORT_NOTE,
        }
        if views:
            agree = sum((v >= self.threshold) == (label == "STEGO") for v in views)
            report["tta"] = {"views": len(views), "probabilities": [round(v, 6) for v in views],
                             "std": round(float(np.std(views)), 6), "agreement": agree / len(views),
                             "single_view_probability": round(p_single, 6)}
        empty = np.zeros(rgb.shape[:2], np.float32)
        return Analysis(rgb, gc[0] if gc is not None else empty,
                        None if att is None else att[0],
                        _stretch(res) if res is not None else empty, report)

    def analyze_file(self, path: str | Path, **kw) -> Analysis:
        path = Path(path)
        raw = path.read_bytes()
        return self.analyze(Image.open(io.BytesIO(raw)), str(path), raw, **kw)
