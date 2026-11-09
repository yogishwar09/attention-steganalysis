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
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from steganalysis.inference import Analyzer


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=None,
                   help="decision threshold (default: the one calibrated on validation, else 0.5)")
    p.add_argument("--tta", action="store_true", help="average over the 8 lossless flips/rotations")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="predictions")
    p.add_argument("images", nargs="+")
    args = p.parse_args(argv)

    analyzer = Analyzer(args.checkpoint, args.device, args.threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    for path in map(Path, args.images):
        # Same file name in different folders (e.g. Cover/00001 vs UERD/00001): prefix the folder.
        name = path.stem if path.stem not in used else f"{path.parent.name}_{path.stem}"
        used.add(name)
        a = analyzer.analyze_file(path, tta=args.tta)
        label, prob = a.report["prediction"], a.report["stego_probability"]

        panels = [(a.rgb, "Input"), (a.gradcam_overlay, "Grad-CAM")]
        if a.attention is not None:
            panels.append((a.attention_overlay, "CBAM spatial attention"))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
        for ax, (img, title) in zip(axes, panels):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{path.name}: {label}  (P(stego) = {prob:.3f})")
        fig.tight_layout()
        fig.savefig(out / f"{name}_heatmap.png", dpi=120)
        plt.close(fig)

        (out / f"{name}_report.json").write_text(json.dumps(a.report, indent=2))
        print(f"{path.name}: {label} (P(stego)={prob:.3f}) -> {out / (name + '_heatmap.png')}")


if __name__ == "__main__":
    main()
