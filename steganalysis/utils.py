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
    try:
        model = build_model(cfg["model"], width=cfg.get("width", 32)).to(device)
        model.load_state_dict(ckpt["model"])
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"{path} was saved by an older version of the model ({e.__class__.__name__}). "
                         "Retrain it with train.py.") from None
    model.eval()
    return model, ckpt
