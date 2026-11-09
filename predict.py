"""Classify images as Cover or Stego and produce a heatmap + forensic report.

For every input image this writes, into --out:
    <name>_heatmap.png   original | Grad-CAM overlay | CBAM attention overlay
    <name>_report.json   prediction, probability, top suspicious regions
and prints a one-line verdict.

Example:
    python predict.py --checkpoint runs/exp/best.pt suspect1.jpg suspect2.jpg
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from steganalysis.data import load_image
from steganalysis.gradcam import GradCAM, overlay
from steganalysis.utils import load_checkpoint, pick_device


def top_regions(heat: np.ndarray, grid: int = 8, k: int = 3) -> list[dict]:
    """Split the heatmap into a grid x grid layout and return the k hottest cells."""
    h, w = heat.shape
    cells = []
    for r in range(grid):
        for c in range(grid):
            y0, y1 = r * h // grid, (r + 1) * h // grid
            x0, x1 = c * w // grid, (c + 1) * w // grid
            cells.append({"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0,
                          "score": float(heat[y0:y1, x0:x1].mean())})
    return sorted(cells, key=lambda d: d["score"], reverse=True)[:k]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="predictions")
    p.add_argument("images", nargs="+")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cam = GradCAM(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    for path in map(Path, args.images):
        # Same file name in different folders (e.g. Cover/00001 vs UERD/00001): prefix the folder.
        name = path.stem if path.stem not in used else f"{path.parent.name}_{path.stem}"
        used.add(name)
        x = load_image(path).unsqueeze(0).to(device)
        logits, gc, att = cam(x)
        prob = float(torch.sigmoid(logits)[0])
        label = "STEGO" if prob >= args.threshold else "COVER"
        rgb = x[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)

        panels = [(rgb, "Input"), (overlay(rgb, gc[0]), "Grad-CAM")]
        if att is not None:
            panels.append((overlay(rgb, att[0]), "CBAM spatial attention"))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
        for ax, (img, title) in zip(axes, panels):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{path.name}: {label}  (P(stego) = {prob:.3f})")
        fig.tight_layout()
        fig.savefig(out / f"{name}_heatmap.png", dpi=120)
        plt.close(fig)

        report = {
            "file": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": [int(x.shape[3]), int(x.shape[2])],
            "prediction": label,
            "stego_probability": round(prob, 6),
            "threshold": args.threshold,
            "suspicious_regions": top_regions(gc[0]),
            "model": ckpt["config"]["model"],
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": ckpt["epoch"] + 1,
            "analysed_at": dt.datetime.now().isoformat(timespec="seconds"),
            "note": "Heatmaps show regions that influenced the decision; they are not an exact map of hidden bits.",
        }
        (out / f"{name}_report.json").write_text(json.dumps(report, indent=2))
        print(f"{path.name}: {label} (P(stego)={prob:.3f}) -> {out / (name + '_heatmap.png')}")
    cam.remove()


if __name__ == "__main__":
    main()
