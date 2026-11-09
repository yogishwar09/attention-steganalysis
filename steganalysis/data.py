"""ALASKA2 data loading.

Expected layout (as downloaded from the Kaggle ALASKA2 competition)::

    <root>/Cover/00001.jpg ... 75000.jpg
    <root>/JMiPOD/00001.jpg ...
    <root>/JUNIWARD/00001.jpg ...
    <root>/UERD/00001.jpg ...

The same file name in every folder is the same photograph: the cover and its
three stego versions. Splits are therefore made **by image id**, so a cover and
its stego twin never land in different splits (that would leak the answer).

Images are never resized: resizing interpolates pixels and destroys the +/-1
stego signal. Augmentation uses only lossless flips/rotations, and training may
use random crops for speed.
"""

from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

COVER = "Cover"
ALGORITHMS = ("JMiPOD", "JUNIWARD", "UERD")
IMAGE_EXTS = {".jpg", ".jpeg"}  # the system accepts JPEG images (as ALASKA2 provides)


def index_folder(folder: Path) -> dict[str, Path]:
    """Map file stem -> path for every image in ``folder``."""
    if not folder.is_dir():
        raise FileNotFoundError(f"missing folder: {folder}")
    return {p.stem: p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS}


@dataclass
class AlaskaIndex:
    root: Path
    algorithms: tuple[str, ...]
    paths: dict[str, dict[str, Path]]  # kind -> stem -> path
    ids: list[str]

    @classmethod
    def build(cls, root: str | Path, algorithms: tuple[str, ...] = ALGORITHMS, limit: int | None = None):
        root = Path(root)
        paths = {COVER: index_folder(root / COVER)}
        for alg in algorithms:
            paths[alg] = index_folder(root / alg)
        ids = sorted(set.intersection(*(set(p) for p in paths.values())))
        if not ids:
            raise RuntimeError(f"no image ids are present in Cover and all of {algorithms} under {root}")
        if limit:
            ids = ids[:limit]
        return cls(root, tuple(algorithms), paths, ids)


def split_ids(ids: list[str], val_frac: float = 0.1, test_frac: float = 0.1, seed: int = 42) -> dict[str, list[str]]:
    ids = list(ids)
    random.Random(seed).shuffle(ids)
    n_test = int(round(len(ids) * test_frac))
    n_val = int(round(len(ids) * val_frac))
    return {
        "test": sorted(ids[:n_test]),
        "val": sorted(ids[n_test:n_test + n_val]),
        "train": sorted(ids[n_test + n_val:]),
    }


def save_split(split: dict[str, list[str]], path: Path) -> None:
    path.write_text(json.dumps(split))


def load_split(path: Path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text())


def load_image(path: str | Path) -> torch.Tensor:
    """Image acquisition + decoding: JPEG -> float32 (3,H,W) RGB tensor in 0..255.

    No resizing (it would interpolate away the stego signal). Normalisation to
    [0, 1] is the first stage of the model (model.Preprocess).
    """
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _stable_hash(s: str) -> int:
    return zlib.crc32(s.encode())


class AlaskaDataset(Dataset):
    """Cover (label 0) / stego (label 1) samples.

    mode:
        ``train``     each id gives its cover + one random stego version
                      (re-drawn every epoch via ``set_epoch``): balanced 50/50.
        ``balanced``  like train but the stego algorithm is fixed per id, so
                      validation numbers are reproducible.
        ``all``       cover + every stego version (for per-algorithm reports).
    """

    def __init__(self, index: AlaskaIndex, ids: list[str], mode: str = "balanced",
                 crop: int | None = None, augment: bool = False, seed: int = 0):
        if mode not in {"train", "balanced", "all"}:
            raise ValueError(mode)
        self.index, self.ids, self.mode = index, list(ids), mode
        self.crop, self.augment, self.seed = crop, augment, seed
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        algs = self.index.algorithms
        items: list[tuple[str, str, int]] = []
        rng = random.Random(self.seed * 100003 + epoch)
        for i in self.ids:
            items.append((i, COVER, 0))
            if self.mode == "all":
                items.extend((i, a, 1) for a in algs)
            elif self.mode == "train":
                items.append((i, rng.choice(algs), 1))
            else:
                items.append((i, algs[_stable_hash(i) % len(algs)], 1))
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def _augment(self, x: torch.Tensor, rng: random.Random) -> torch.Tensor:
        if rng.random() < 0.5:
            x = x.flip(2)
        if rng.random() < 0.5:
            x = x.flip(1)
        k = rng.randrange(4)
        return torch.rot90(x, k, dims=(1, 2)) if k else x

    def __getitem__(self, idx: int):
        img_id, kind, label = self.items[idx]
        x = load_image(self.index.paths[kind][img_id])
        rng = random.Random()
        if self.crop and (x.shape[1] > self.crop or x.shape[2] > self.crop):
            h, w = x.shape[1:]
            if self.augment:
                # Align crops to the 8x8 JPEG grid so block statistics are preserved.
                top = rng.randrange(0, (h - self.crop) // 8 + 1) * 8
                left = rng.randrange(0, (w - self.crop) // 8 + 1) * 8
            else:
                top, left = (h - self.crop) // 2 // 8 * 8, (w - self.crop) // 2 // 8 * 8
            x = x[:, top:top + self.crop, left:left + self.crop]
        if self.augment:
            x = self._augment(x, rng)
        return x, torch.tensor(label, dtype=torch.long), kind
