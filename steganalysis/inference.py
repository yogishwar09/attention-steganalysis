"""Image steganalysis for one JPEG, following the project's system architecture.

``Analyzer.analyze`` runs the use case "Request steganalysis":

    Image acquisition (JPEG) -> preprocessing (decoding & normalisation)
    -> high-pass residual extraction -> CNN backbone -> CBAM attention
    -> classification -> Grad-CAM -> output (prediction, confidence, heatmap, report)

and returns every stage's output (for the visual pipeline), the prediction and
its confidence, the Grad-CAM and CBAM attention heatmaps, and the forensic
report's classification summary. Shared by predict.py and the web app.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .gradcam import GradCAM, overlay
from .model import CLASSES, count_parameters
from .utils import load_checkpoint, pick_device

REPORT_NOTE = ("Heatmaps show the regions that influenced the model's prediction; they are not an exact "
               "map of hidden bits. A CNN prediction is probabilistic evidence and should be corroborated.")

# Standard JPEG (IJG) luminance quantisation table, used to estimate the quality factor.
_IJG_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                      14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                      49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)


class NotJPEGError(ValueError):
    pass


def jpeg_quality(img: Image.Image) -> int | None:
    """Estimate the JPEG quality factor from the luminance quantisation table (IJG scaling)."""
    q = getattr(img, "quantization", None)
    if not q or 0 not in q:
        return None
    s = float(np.mean(np.array(q[0], float) / _IJG_LUMA * 100))
    quality = (200 - s) / 2 if s <= 100 else 5000 / s
    return int(round(min(100, max(1, quality))))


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


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class Analysis:
    rgb: np.ndarray                 # (H,W,3) uint8 decoded input
    gradcam: np.ndarray             # (H,W) in [0,1]
    attention: np.ndarray           # (H,W) in [0,1] CBAM spatial attention
    residual: np.ndarray            # (H,W) in [0,1] high-pass residual energy
    feature_maps: list[np.ndarray]  # strongest backbone feature maps, each (h,w) in [0,1]
    channel_weights: np.ndarray     # (C,) CBAM channel attention weights
    report: dict
    pipeline: list[dict] = field(default_factory=list)

    @property
    def gradcam_overlay(self) -> np.ndarray:
        return overlay(self.rgb, self.gradcam)

    @property
    def attention_overlay(self) -> np.ndarray:
        return overlay(self.rgb, self.attention)

    @property
    def residual_image(self) -> np.ndarray:
        import matplotlib

        return (matplotlib.colormaps["gray"](self.residual)[..., :3] * 255).astype(np.uint8)


class Analyzer:
    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.device = pick_device(device)
        self.model, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.cam = GradCAM(self.model)
        self.checkpoint = str(checkpoint)
        self._lock = threading.Lock()  # Grad-CAM hooks and stage buffers keep per-call state

    @property
    def info(self) -> dict:
        cfg = self.ckpt["config"]
        hist = self.ckpt.get("history") or []
        best = max((h.get("val_weighted_auc", 0) for h in hist), default=None)
        return {"model": "Attention CNN (SRM residuals + CNN backbone + CBAM)", "checkpoint": self.checkpoint,
                "epoch": self.ckpt["epoch"] + 1, "trained_on": cfg.get("data_root"),
                "algorithms": cfg.get("algorithms"), "val_weighted_auc": best,
                "device": str(self.device), "params": count_parameters(self.model)}

    def analyze_bytes(self, raw: bytes, name: str = "image.jpg") -> Analysis:
        """Image acquisition: accepts JPEG images only, as the system specifies."""
        try:
            img = Image.open(io.BytesIO(raw))
            fmt = img.format
            img.load()
        except Exception as e:  # noqa: BLE001 - any decoder failure means "not a readable image"
            raise NotJPEGError("This file could not be read as an image. Please upload a JPEG (.jpg) image.") from e
        if fmt != "JPEG":
            raise NotJPEGError(f"The system accepts JPEG images only; this file is {fmt or 'not an image'}.")
        return self.analyze(img, name, raw)

    def analyze_file(self, path: str | Path) -> Analysis:
        path = Path(path)
        return self.analyze_bytes(path.read_bytes(), str(path))

    def analyze(self, img: Image.Image, name: str = "image.jpg", raw: bytes | None = None) -> Analysis:
        m, dev = self.model, self.device
        timings: dict[str, float] = {}

        def timed(key, fn):
            _sync(dev)
            t = time.perf_counter()
            out = fn()
            _sync(dev)
            timings[key] = (time.perf_counter() - t) * 1000
            return out

        with self._lock, torch.no_grad():
            # 1-2. Image acquisition + preprocessing (JPEG decoding to RGB, then normalisation).
            arr = timed("decode", lambda: np.asarray(img.convert("RGB"), dtype=np.float32))
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous().to(dev)
            normalised = timed("preprocess", lambda: m.preprocess(x))
            # 3-6. High-pass residuals -> CNN backbone -> CBAM -> classification layer.
            residual = timed("residual", lambda: m.residual(normalised))
            features = timed("backbone", lambda: m.backbone(residual))
            refined = timed("cbam", lambda: m.cbam(features))
            channel_w = m.cbam.last_channel_weights[0].float().cpu().numpy()
            logits = timed("classifier", lambda: m.classifier(refined))
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

        # 7. Grad-CAM for the predicted class (re-runs the network with gradients).
        with self._lock:
            t = time.perf_counter()
            _, gc, att = self.cam(x)
            timings["gradcam"] = (time.perf_counter() - t) * 1000

        pred = int(np.argmax(probs))
        label = CLASSES[pred].upper()
        confidence = float(probs[pred])
        rgb = arr.astype(np.uint8)
        # Residual for display: the signed SQUARE 3x3 SRM response (kernel 20 of each colour's 30), averaged
        # over R, G, B and shown on a grey scale centred at 0, like a classic high-pass image.
        sq = residual[0, [20, 50, 80]].mean(dim=0).float().cpu().numpy()
        res_map = np.clip(sq / (np.percentile(np.abs(sq), 99) + 1e-8), -1, 1) * 0.5 + 0.5
        f = features[0].float().cpu().numpy()
        strongest = np.argsort(f.mean(axis=(1, 2)))[::-1][:8]
        fmaps = [(f[i] - f[i].min()) / (np.ptp(f[i]) + 1e-8) for i in strongest]

        quality = jpeg_quality(img)
        h, w = rgb.shape[:2]
        report = {
            "file": name,
            "sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
            "format": "JPEG",
            "jpeg_quality_estimate": quality,
            "size": [w, h],
            "prediction": label,
            "confidence": round(confidence, 6),
            "probabilities": {"cover": round(float(probs[0]), 6), "stego": round(float(probs[1]), 6)},
            "stego_probability": round(float(probs[1]), 6),
            "suspicious_regions": top_regions(gc[0]),
            "model": "Attention CNN: high-pass (SRM) residuals + CNN backbone + CBAM + Grad-CAM",
            "checkpoint": self.checkpoint,
            "checkpoint_epoch": self.ckpt["epoch"] + 1,
            "analysed_at": dt.datetime.now().isoformat(timespec="seconds"),
            "processing_ms": round(sum(timings.values()), 1),
            "note": REPORT_NOTE,
        }
        shape = lambda t: list(t.shape[1:])  # noqa: E731
        pipeline = [
            {"key": "input", "title": "Input JPEG image", "detail": f"{w}×{h} px" + (f", quality ≈{quality}" if quality else ""),
             "shape": [3, h, w], "ms": None},
            {"key": "preprocess", "title": "Image preprocessing", "detail": "Decoding & normalisation to [0, 1]",
             "shape": shape(normalised), "ms": timings["decode"] + timings["preprocess"],
             "stats": {"min": float(normalised.min()), "max": float(normalised.max()), "mean": float(normalised.mean())}},
            {"key": "residual", "title": "High-pass residual extraction", "detail": "30 SRM filters × 3 channels",
             "shape": shape(residual), "ms": timings["residual"]},
            {"key": "backbone", "title": "CNN backbone", "detail": "6 residual blocks learn image features",
             "shape": shape(features), "ms": timings["backbone"]},
            {"key": "cbam", "title": "CBAM attention module", "detail": "Channel → spatial attention",
             "shape": shape(refined), "ms": timings["cbam"]},
            {"key": "classifier", "title": "Classification layer", "detail": "Pooling → fully connected → softmax",
             "shape": [len(CLASSES)], "ms": timings["classifier"]},
            {"key": "gradcam", "title": "Grad-CAM", "detail": "Heatmap of regions behind the prediction",
             "shape": [h, w], "ms": timings["gradcam"]},
        ]
        return Analysis(rgb, gc[0], att[0], res_map, fmaps, channel_w, report, pipeline)
