"""Single-image analysis shared by the CLI (predict.py) and the web app.

``Analyzer.analyze`` returns the verdict, the Grad-CAM and CBAM attention
heatmaps (as [0,1] arrays and RGB overlays), the hottest regions and a
forensic report dictionary.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .gradcam import GradCAM, overlay
from .utils import load_checkpoint, pick_device

REPORT_NOTE = "Heatmaps show regions that influenced the decision; they are not an exact map of hidden bits."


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


@dataclass
class Analysis:
    rgb: np.ndarray            # (H,W,3) uint8 input
    gradcam: np.ndarray        # (H,W) in [0,1]
    attention: np.ndarray | None
    report: dict

    @property
    def gradcam_overlay(self) -> np.ndarray:
        return overlay(self.rgb, self.gradcam)

    @property
    def attention_overlay(self) -> np.ndarray | None:
        return None if self.attention is None else overlay(self.rgb, self.attention)


class Analyzer:
    def __init__(self, checkpoint: str | Path, device: str = "auto", threshold: float = 0.5):
        self.device = pick_device(device)
        self.model, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.cam = GradCAM(self.model)
        self.checkpoint = str(checkpoint)
        self.threshold = threshold
        self._lock = threading.Lock()  # Grad-CAM hooks keep per-call state

    @property
    def info(self) -> dict:
        cfg = self.ckpt["config"]
        hist = self.ckpt.get("history") or []
        best = max((h.get("val_weighted_auc", 0) for h in hist), default=None)
        return {"model": cfg["model"], "checkpoint": self.checkpoint, "epoch": self.ckpt["epoch"] + 1,
                "trained_on": cfg.get("data_root"), "val_weighted_auc": best,
                "threshold": self.threshold, "device": str(self.device)}

    def analyze(self, image: Image.Image, name: str = "image", raw: bytes | None = None) -> Analysis:
        x = image_to_tensor(image).unsqueeze(0).to(self.device)
        with self._lock:
            logits, gc, att = self.cam(x)
        prob = float(torch.sigmoid(logits.float())[0])
        rgb = x[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        label = "STEGO" if prob >= self.threshold else "COVER"
        report = {
            "file": name,
            "sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
            "size": [int(x.shape[3]), int(x.shape[2])],
            "prediction": label,
            "stego_probability": round(prob, 6),
            "threshold": self.threshold,
            "suspicious_regions": top_regions(gc[0]),
            "model": self.ckpt["config"]["model"],
            "checkpoint": self.checkpoint,
            "checkpoint_epoch": self.ckpt["epoch"] + 1,
            "analysed_at": dt.datetime.now().isoformat(timespec="seconds"),
            "note": REPORT_NOTE,
        }
        return Analysis(rgb, gc[0], None if att is None else att[0], report)

    def analyze_file(self, path: str | Path) -> Analysis:
        path = Path(path)
        raw = path.read_bytes()
        return self.analyze(Image.open(io.BytesIO(raw)), str(path), raw)
