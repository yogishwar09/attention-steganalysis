"""Build a small synthetic dataset with the ALASKA2 folder layout.

Purpose: smoke-test the full pipeline (train -> evaluate -> predict) in minutes,
before the real ALASKA2 download. It is NOT a substitute for ALASKA2 results.

Covers are random textured images. Each "algorithm" makes content-adaptive
+/-1 changes concentrated in textured regions (the principle behind
J-UNIWARD/HILL-style schemes), with a different change rate and cost so the
three stego folders differ. Saved as lossless PNG so the changes survive.

Example:
    python tools/make_synthetic_alaska.py --out data/synthetic --n 400
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

ALGS = {"JMiPOD": 0.25, "JUNIWARD": 0.20, "UERD": 0.30}  # mean change rate per pixel


def make_cover(rng: np.random.Generator, size: int) -> np.ndarray:
    base = np.zeros((size, size, 3))
    for sigma, amp in [(32, 90), (8, 40), (2, 20)]:
        base += gaussian_filter(rng.normal(0, 1, (size, size, 3)), sigma=(sigma, sigma, 0)) * amp * sigma / 4
    yy, xx = np.mgrid[:size, :size]
    for _ in range(rng.integers(2, 6)):
        cy, cx, r = rng.integers(0, size, 2).tolist() + [int(rng.integers(size // 10, size // 3))]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
        base[mask] += rng.normal(0, 40, 3)
    textured = rng.random() < 0.5
    if textured:
        base += rng.normal(0, 6, base.shape)
    img = base - base.mean() + rng.uniform(90, 160)
    return np.clip(img, 0, 255).astype(np.uint8)


def embed(rng: np.random.Generator, cover: np.ndarray, rate: float, cost_power: float) -> np.ndarray:
    x = cover.astype(np.float64)
    gray = x.mean(axis=2)
    local_var = uniform_filter(gray ** 2, 5) - uniform_filter(gray, 5) ** 2
    w = np.maximum(local_var, 0) ** cost_power + 1e-3
    prob = np.clip(w / w.mean() * rate, 0, 0.9)[..., None].repeat(3, axis=2)
    change = rng.random(x.shape) < prob
    sign = rng.choice([-1, 1], size=x.shape)
    y = x + change * sign
    # Respect pixel range: flip direction at saturated pixels.
    y = np.where(y > 255, x - 1, np.where(y < 0, x + 1, y))
    return y.astype(np.uint8)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    out = Path(args.out)
    for d in ["Cover", *ALGS]:
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    powers = {"JMiPOD": 0.5, "JUNIWARD": 0.7, "UERD": 0.3}
    for i in range(1, args.n + 1):
        name = f"{i:05d}.png"
        cover = make_cover(rng, args.size)
        Image.fromarray(cover).save(out / "Cover" / name)
        for alg, rate in ALGS.items():
            Image.fromarray(embed(rng, cover, rate, powers[alg])).save(out / alg / name)
    print(f"wrote {args.n} covers x {1 + len(ALGS)} versions to {out}")


if __name__ == "__main__":
    main()
