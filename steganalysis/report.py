"""Forensic report generation (PDF): classification summary + heatmap.

One A4 page: evidence integrity (file, SHA-256, format, size), the prediction
and confidence score, the input image with its Grad-CAM and CBAM attention
heatmaps, the most suspicious regions, and the model used.
"""

from __future__ import annotations

import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from .inference import Analysis

INK, MUTED, LINE = "#14181f", "#5d6573", "#d9dde3"
STEGO, COVER = "#c8372d", "#1f8a5b"


def forensic_report_pdf(a: Analysis, title: str = "Image Steganalysis: Forensic Report") -> bytes:
    r = a.report
    stego = r["prediction"] == "STEGO"
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait, inches
    fig.patch.set_facecolor("white")

    def text(x, y, s, size=9, color=INK, weight="normal", **kw):
        fig.text(x, y, s, fontsize=size, color=color, weight=weight, va="top", **kw)

    text(0.07, 0.965, title, 17, weight="bold")
    text(0.07, 0.94, "Attention-Based Deep Learning Framework for Detecting Content-Adaptive Image Steganography",
         8.5, MUTED)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.925, 0.925], color=LINE, lw=1))

    # Classification summary banner.
    color = STEGO if stego else COVER
    fig.add_artist(FancyBboxPatch((0.07, 0.835), 0.86, 0.075, boxstyle="round,pad=0.004,rounding_size=0.01",
                                  fc=color + "18", ec=color, lw=1.2, transform=fig.transFigure))
    text(0.09, 0.9, "PREDICTION", 7.5, MUTED, weight="bold")
    text(0.09, 0.885, "STEGO IMAGE (hidden data detected)" if stego else "COVER IMAGE (no hidden data detected)",
         15, color, weight="bold")
    text(0.09, 0.856, f"Confidence score {r['confidence'] * 100:.2f}%   ·   P(cover) {r['probabilities']['cover']:.4f}"
         f"   ·   P(stego) {r['probabilities']['stego']:.4f}", 9.5)

    # Evidence details.
    text(0.07, 0.815, "Classification summary", 11, weight="bold")
    q = r.get("jpeg_quality_estimate")
    rows = [
        ("File", r["file"]),
        ("SHA-256", r["sha256"] or "-"),
        ("Format", f"JPEG{f', estimated quality {q}' if q else ''}"),
        ("Dimensions", f"{r['size'][0]} × {r['size'][1]} px (analysed at full resolution)"),
        ("Prediction", f"{r['prediction'].title()} (confidence {r['confidence'] * 100:.2f}%)"),
        ("Model", r["model"]),
        ("Checkpoint", f"{r['checkpoint']} (epoch {r['checkpoint_epoch']})"),
        ("Analysed at", f"{r['analysed_at']} ({r['processing_ms']:.0f} ms)"),
    ]
    y = 0.79
    for k, v in rows:
        text(0.07, y, k, 8.5, MUTED)
        lines = textwrap.wrap(str(v), 78) or [""]
        for i, line in enumerate(lines):
            text(0.24, y - i * 0.014, line, 8.5, family="monospace" if k == "SHA-256" else None)
        y -= 0.016 * len(lines) + 0.004

    # Heatmaps.
    top = y - 0.015
    text(0.07, top, "Visual explanation", 11, weight="bold")
    panels = [(a.rgb, "Input JPEG image"), (a.gradcam_overlay, "Grad-CAM heatmap"),
              (a.attention_overlay, "CBAM spatial attention")]
    w, gap, h = 0.27, 0.025, 0.27 * 8.27 / 11.69 * a.rgb.shape[0] / a.rgb.shape[1]
    for i, (img, cap) in enumerate(panels):
        ax = fig.add_axes([0.07 + i * (w + gap), top - 0.02 - h, w, h])
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(LINE)
        if i == 0:
            for n, reg in enumerate(r["suspicious_regions"], 1):
                ax.add_patch(Rectangle((reg["x"], reg["y"]), reg["width"], reg["height"], fill=False, ec="white", lw=1.4))
                ax.text(reg["x"] + 2, reg["y"] + 2, str(n), color="black", fontsize=6.5, va="top",
                        bbox=dict(fc="white", ec="none", pad=0.6))
        text(0.07 + i * (w + gap), top - 0.025 - h, cap, 8.5, MUTED)

    # Suspicious regions.
    y = top - 0.06 - h
    text(0.07, y, "Most suspicious regions (Grad-CAM)", 11, weight="bold")
    y -= 0.025
    for k, hdr in zip([0.07, 0.13, 0.3, 0.45], ["#", "Position (x, y)", "Size", "Score"]):
        text(k, y, hdr, 8.5, MUTED)
    for n, reg in enumerate(r["suspicious_regions"], 1):
        y -= 0.016
        for k, v in zip([0.07, 0.13, 0.3, 0.45], [str(n), f"{reg['x']}, {reg['y']}",
                                                  f"{reg['width']} × {reg['height']}", f"{reg['score']:.3f}"]):
            text(k, y, v, 8.5)

    fig.add_artist(plt.Line2D([0.07, 0.93], [0.07, 0.07], color=LINE, lw=1))
    for i, line in enumerate(textwrap.wrap(r["note"], 120)):
        text(0.07, 0.06 - i * 0.013, line, 7.5, MUTED)

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()
