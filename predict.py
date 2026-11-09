"""Steganalysis of JPEG images from the command line.

For every input JPEG this prints the prediction and confidence score and writes,
into --out:
    <name>_heatmap.png   input | Grad-CAM heatmap | CBAM spatial attention
    <name>_report.json   classification summary
    <name>_report.pdf    forensic report (classification summary + heatmap)

Example:
    python predict.py --checkpoint runs/exp/best.pt suspect1.jpg suspect2.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from steganalysis.inference import Analyzer, NotJPEGError
from steganalysis.report import forensic_report_pdf


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="predictions")
    p.add_argument("images", nargs="+", help="JPEG images")
    args = p.parse_args(argv)

    analyzer = Analyzer(args.checkpoint, args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    failed = 0
    for path in map(Path, args.images):
        try:
            a = analyzer.analyze_file(path)
        except NotJPEGError as e:
            print(f"{path.name}: skipped: {e}", file=sys.stderr)
            failed += 1
            continue
        # Same file name in different folders (e.g. Cover/00001 vs UERD/00001): prefix the folder.
        name = path.stem if path.stem not in used else f"{path.parent.name}_{path.stem}"
        used.add(name)
        r = a.report

        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))
        for ax, (img, title) in zip(axes, [(a.rgb, "Input JPEG"), (a.gradcam_overlay, "Grad-CAM heatmap"),
                                           (a.attention_overlay, "CBAM spatial attention")]):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{path.name}: {r['prediction']} (confidence {r['confidence'] * 100:.1f}%)")
        fig.tight_layout()
        fig.savefig(out / f"{name}_heatmap.png", dpi=120)
        plt.close(fig)

        (out / f"{name}_report.json").write_text(json.dumps(r, indent=2))
        (out / f"{name}_report.pdf").write_bytes(forensic_report_pdf(a))
        print(f"{path.name}: {r['prediction']} (confidence {r['confidence'] * 100:.1f}%) -> {out / (name + '_report.pdf')}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
