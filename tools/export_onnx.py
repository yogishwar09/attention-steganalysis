"""Export a trained checkpoint to ONNX for the browser version of the web app (docs/).

The exported graph returns everything the web app shows, in one forward pass:

    probs      (1, 2)        softmax P(cover), P(stego)
    cam        (1, 2, h, w)  Grad-CAM for each class, before upsampling and normalisation
    spatial    (1, 1, h, w)  CBAM spatial attention map
    channel    (1, C)        CBAM channel attention weights
    features   (1, C, h, w)  backbone features (before CBAM)
    residual   (1, H, W)     signed SQUARE 3x3 SRM response averaged over R, G, B (for display)

Grad-CAM is computed in closed form. The classification layer is global average pooling
followed by one linear layer, so the gradient of class score c with respect to the CBAM-refined
features is W[c, k] / (h * w) at every position. Grad-CAM's channel weights are therefore
W[c, k] / (h * w), and the map is ReLU(sum_k W[c, k] * refined_k) up to a positive scale,
which the [0, 1] normalisation removes. This gives the same heatmap as steganalysis.gradcam.GradCAM.

    python tools/export_onnx.py --checkpoint runs/demo_jpeg/best.pt --out docs/model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.model import count_parameters  # noqa: E402
from steganalysis.utils import load_checkpoint  # noqa: E402


class BrowserGraph(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.m = model
        fc = [l for l in model.classifier.fc if isinstance(l, nn.Linear)][0]
        self.register_buffer("w", fc.weight.detach().clone())  # (2, C)

    def forward(self, x: torch.Tensor):
        m = self.m
        normalised = m.preprocess(x)
        residual = m.residual(normalised)
        features = m.backbone(residual)
        ca = m.cbam.ca(features)
        xc = features * ca
        sa = m.cbam.sa(xc)
        refined = xc * sa
        logits = m.classifier(refined)
        probs = torch.softmax(logits, dim=1)
        cam = torch.relu(torch.einsum("kc,bchw->bkhw", self.w, refined))
        sq = residual[:, [20, 50, 80]].mean(dim=1)
        return probs, cam, sa, ca[:, :, 0, 0], features, sq


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="docs/model")
    args = p.parse_args()

    model, ckpt = load_checkpoint(args.checkpoint, torch.device("cpu"))
    graph = BrowserGraph(model).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 3, 128, 160) * 255
    torch.onnx.export(
        graph, (x,), out / "steganalysis.onnx", dynamo=False, opset_version=17,
        input_names=["image"], output_names=["probs", "cam", "spatial", "channel", "features", "residual"],
        dynamic_axes={"image": {2: "H", 3: "W"}, "cam": {2: "h", 3: "w"}, "spatial": {2: "h", 3: "w"},
                      "features": {2: "h", 3: "w"}, "residual": {1: "H", 2: "W"}},
    )
    cfg = ckpt["config"]
    hist = ckpt.get("history") or []
    info = {
        "model": "Attention CNN (SRM residuals + CNN backbone + CBAM)",
        "checkpoint": Path(args.checkpoint).name,
        "epoch": ckpt["epoch"] + 1,
        "trained_on": cfg.get("data_root"),
        "synthetic": "synthetic" in str(cfg.get("data_root", "")),
        "algorithms": cfg.get("algorithms"),
        "val_weighted_auc": max((h.get("val_weighted_auc", 0) for h in hist), default=None),
        "params": count_parameters(model),
        "width": cfg.get("width", 32),
    }
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {out / 'steganalysis.onnx'} ({(out / 'steganalysis.onnx').stat().st_size / 1e6:.1f} MB) and model_info.json")


if __name__ == "__main__":
    main()
