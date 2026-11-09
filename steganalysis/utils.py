from __future__ import annotations

from pathlib import Path

import torch

from .model import build_model


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    kwargs = {"pretrained": False} if cfg["model"] == "effnet_cbam" else {"width": cfg.get("width", 32)}
    model = build_model(cfg["model"], **kwargs).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt
