"""Build a small synthetic JPEG dataset with the ALASKA2 folder layout.

Purpose: run the whole pipeline (train -> evaluate -> analyse) in minutes before
the real ALASKA2 download. It is NOT a substitute for ALASKA2 results.

Like ALASKA2, every image is a colour JPEG, and the hidden data is embedded in
the JPEG domain: quantised DCT coefficients of the luminance channel are changed
by +/-1. Changes are content-adaptive, concentrated in textured 8x8 blocks where
they are hardest to see. The three folders imitate the cost behaviour of the
real schemes (simplified, not the published algorithms):

    JUNIWARD  non-zero AC coefficients, cost falls steeply with block texture
    UERD      all AC coefficients, cost ~ quantisation step / block energy
    JMiPOD    non-zero AC coefficients, cost from local residual variance

Covers and stego images go through the identical JPEG encoder with the same
quantisation tables, so the embedding changes are the only difference.

Example:
    python tools/make_synthetic_alaska.py --out data/synthetic --n 600
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter

ALGORITHMS = ("JMiPOD", "JUNIWARD", "UERD")


def make_scene(rng: np.random.Generator, size: int) -> np.ndarray:
    """Random natural-looking RGB scene: smooth gradients, shapes and textured areas."""
    base = np.zeros((size, size, 3))
    for sigma, amp in [(32, 90), (8, 40), (2, 20)]:
        base += gaussian_filter(rng.normal(0, 1, (size, size, 3)), sigma=(sigma, sigma, 0)) * amp * sigma / 4
    yy, xx = np.mgrid[:size, :size]
    for _ in range(rng.integers(2, 6)):
        cy, cx = rng.integers(0, size, 2)
        r = int(rng.integers(size // 10, size // 3))
        base[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] += rng.normal(0, 40, 3)
    # Texture in some regions (where content-adaptive schemes prefer to embed).
    mask = gaussian_filter(rng.random((size, size)), 12) > 0.5
    base += (rng.normal(0, rng.uniform(4, 12), base.shape) * mask[..., None])
    img = base - base.mean() + rng.uniform(100, 150)
    return np.clip(img, 8, 247).astype(np.uint8)  # keep away from 0/255 so re-encoding is stable


def _blocks(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    return a.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)


def _unblocks(b: np.ndarray) -> np.ndarray:
    nh, nw = b.shape[:2]
    return b.transpose(0, 2, 1, 3).reshape(nh * 8, nw * 8)


def jpeg_coefficients(jpeg: bytes) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decode to YCbCr (no colour conversion) and return (Y DCT coefficients, YCbCr array, qtables)."""
    im = Image.open(io.BytesIO(jpeg))
    q = im.quantization
    im.draft("YCbCr", im.size)
    ycc = np.asarray(im).copy()
    qy = np.array(q[0], float).reshape(8, 8)
    coef = np.round(dctn(_blocks(ycc[..., 0].astype(float) - 128), axes=(2, 3), norm="ortho") / qy)
    return coef, ycc, q


def encode(coef: np.ndarray, ycc: np.ndarray, qtables: dict) -> bytes:
    qy = np.array(qtables[0], float).reshape(8, 8)
    y = _unblocks(idctn(coef * qy, axes=(2, 3), norm="ortho")) + 128
    out = ycc.copy()
    out[..., 0] = np.clip(np.round(y), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out, "YCbCr").save(buf, "JPEG", qtables=qtables, subsampling=0)
    return buf.getvalue()


def embed(rng: np.random.Generator, coef: np.ndarray, qtables: dict, alg: str, rate: float) -> np.ndarray:
    """Content-adaptive +/-1 changes of quantised luminance DCT coefficients."""
    qy = np.array(qtables[0], float).reshape(8, 8)
    ac = np.ones((8, 8), bool)
    ac[0, 0] = False
    energy = (np.abs(coef) * ac).sum(axis=(2, 3), keepdims=True) + 1e-3  # block texture
    freq = np.add.outer(np.arange(8), np.arange(8))                       # frequency index u+v
    if alg == "JUNIWARD":
        cost = 1 / energy ** 1.5 * np.ones_like(coef)
        allowed = (coef != 0) & ac
    elif alg == "UERD":
        cost = qy / energy * np.ones_like(coef)
        allowed = np.broadcast_to(ac, coef.shape)
    else:  # JMiPOD
        var = (coef ** 2 * ac).mean(axis=(2, 3), keepdims=True) + 1e-3
        cost = (1 + 0.1 * freq) / var * np.ones_like(coef)
        allowed = (coef != 0) & ac
    p = np.where(allowed, 1 / cost, 0.0)
    # Same budget for every scheme: rate x (number of non-zero AC coefficients).
    budget = rate * ((coef != 0) & ac).sum()
    p = np.clip(p / p.sum() * budget, 0, 0.9)
    change = rng.random(coef.shape) < p
    sign = rng.choice([-1.0, 1.0], size=coef.shape)
    # Never turn a non-zero coefficient into zero (keeps the support, as nsF5-style schemes do).
    sign = np.where((coef == 1) & (sign < 0) | (coef == -1) & (sign > 0), -sign, sign)
    return coef + change * sign


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--size", type=int, default=256, help="multiple of 8")
    p.add_argument("--quality", type=int, nargs="+", default=[90], help="JPEG quality factor(s), e.g. 75 90 95")
    p.add_argument("--rate", type=float, default=0.25,
                   help="changes per non-zero AC coefficient (embedding strength, same for every scheme)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    assert args.size % 8 == 0

    out = Path(args.out)
    for d in ["Cover", *ALGORITHMS]:
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    changed = {a: [] for a in ALGORITHMS}
    for i in range(1, args.n + 1):
        name = f"{i:05d}.jpg"
        buf = io.BytesIO()
        Image.fromarray(make_scene(rng, args.size)).save(buf, "JPEG", quality=int(rng.choice(args.quality)), subsampling=0)
        coef, ycc, q = jpeg_coefficients(buf.getvalue())
        (out / "Cover" / name).write_bytes(encode(coef, ycc, q))
        for alg in ALGORITHMS:
            stego = embed(rng, coef, q, alg, args.rate)
            (out / alg / name).write_bytes(encode(stego, ycc, q))
            changed[alg].append(float((stego != coef).mean()))
    summary = ", ".join(f"{a} {np.mean(v) * 100:.1f}% of coefficients" for a, v in changed.items())
    print(f"wrote {args.n} JPEG covers x {1 + len(ALGORITHMS)} versions to {out} ({summary})")


if __name__ == "__main__":
    main()
