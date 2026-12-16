"""Build the browser version of the web app in docs/ (served by GitHub Pages).

Exports the checkpoint to ONNX (tools/export_onnx.py) and copies a few held-out test
JPEGs (never used in training) as samples. Everything else in docs/ is static.

    python tools/build_site.py --checkpoint runs/demo_jpeg/best.pt
    python tools/build_site.py --checkpoint run/best.pt --data-root /path/to/alaska2   # the Kaggle ALASKA2 model
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.data import COVER, index_folder  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=None, help="default: the data_root stored in the checkpoint")
    p.add_argument("--per-kind", type=int, default=2)
    p.add_argument("--out", default=str(ROOT / "docs"))
    args = p.parse_args()
    out = Path(args.out)

    subprocess.run([sys.executable, str(ROOT / "tools/export_onnx.py"), "--checkpoint", args.checkpoint,
                    "--out", str(out / "model")], check=True)

    import torch
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    data_root = Path(args.data_root or cfg.get("data_root", ""))
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    split = Path(args.checkpoint).parent / "split.json"
    samples_dir = out / "samples"
    shutil.rmtree(samples_dir, ignore_errors=True)
    samples_dir.mkdir(parents=True)
    samples = []
    if split.exists() and (data_root / COVER).is_dir():
        test_ids = json.loads(split.read_text())["test"]
        for k_i, kind in enumerate([COVER, *cfg["algorithms"]]):
            idx = index_folder(data_root / kind)
            for img_id in [i for i in test_ids[k_i * args.per_kind:] if i in idx][:args.per_kind]:
                name = f"{kind}_{img_id}.jpg"
                shutil.copyfile(idx[img_id], samples_dir / name)
                samples.append({"key": f"{kind}/{img_id}", "kind": kind, "id": img_id, "file": name})
    else:
        print("no split.json or data folder: building without sample images")
    (samples_dir / "samples.json").write_text(json.dumps(samples, indent=2))
    print(f"{len(samples)} sample images -> {samples_dir}")


if __name__ == "__main__":
    main()
