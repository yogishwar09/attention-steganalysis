"""StegoScope: web prototype for the attention-CNN steganalyser.

Upload an image (or pick a held-out sample) and get the Cover/Stego verdict,
Grad-CAM and CBAM attention heatmaps, the most suspicious regions and a
downloadable forensic report.

    python webapp/app.py --checkpoint runs/demo/best.pt --port 5055
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.data import COVER, index_folder  # noqa: E402
from steganalysis.inference import Analyzer  # noqa: E402

MAX_UPLOAD_MB = 25
MAX_PIXELS = 16_000_000  # full-resolution analysis; refuse huge images rather than resize them


def _png_data_url(arr) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _find_checkpoint() -> Path | None:
    env = os.environ.get("STEG_CHECKPOINT")
    if env:
        return Path(env)
    found = sorted(ROOT.glob("runs/*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def load_samples(analyzer: Analyzer, per_kind: int = 2) -> dict:
    """Held-out test images (never seen in training) for one-click demos."""
    cfg = analyzer.ckpt["config"]
    run_dir = Path(analyzer.checkpoint).parent
    data_root = Path(cfg.get("data_root", ""))
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    split_file = run_dir / "split.json"
    if not split_file.exists() or not (data_root / COVER).is_dir():
        return {}
    test_ids = json.loads(split_file.read_text())["test"]
    kinds = [COVER, *cfg["algorithms"]]
    samples = {}
    for k_i, kind in enumerate(kinds):
        folder = data_root / kind
        if not folder.is_dir():
            continue
        idx = index_folder(folder)
        # Different photos per kind, so the grid isn't the same picture four times.
        chosen = [i for i in test_ids[k_i * per_kind:] if i in idx][:per_kind]
        for img_id in chosen:
            samples[f"{kind}/{img_id}"] = {"kind": kind, "id": img_id, "path": idx[img_id],
                                            "label": "cover" if kind == COVER else "stego"}
    return samples


def create_app(checkpoint: str | Path | None = None, device: str = "auto") -> Flask:
    checkpoint = Path(checkpoint) if checkpoint else _find_checkpoint()
    if not checkpoint or not checkpoint.exists():
        raise SystemExit("No checkpoint found. Train one first (python train.py ...) or pass --checkpoint.")
    analyzer = Analyzer(checkpoint, device)
    samples = load_samples(analyzer)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    def result(img: Image.Image, name: str, raw: bytes, truth: dict | None = None):
        a = analyzer.analyze(img, name, raw)
        return jsonify({
            "report": a.report,
            "truth": truth,
            "images": {
                "input": _png_data_url(a.rgb),
                "gradcam": _png_data_url(a.gradcam_overlay),
                "attention": _png_data_url(a.attention_overlay) if a.attention is not None else None,
            },
        })

    @app.get("/")
    def index():
        return render_template("index.html", info=analyzer.info, max_mb=MAX_UPLOAD_MB)

    @app.get("/api/info")
    def info():
        return jsonify(analyzer.info)

    @app.get("/api/samples")
    def list_samples():
        return jsonify([{"key": k, "kind": s["kind"], "id": s["id"], "label": s["label"],
                         "url": f"/samples/{k}"} for k, s in samples.items()])

    @app.get("/samples/<kind>/<img_id>")
    def sample_image(kind: str, img_id: str):
        s = samples.get(f"{kind}/{img_id}")  # only whitelisted files are served
        if not s:
            abort(404)
        return send_file(s["path"])

    @app.post("/api/analyze")
    def analyze():
        truth = None
        if "image" in request.files:
            f = request.files["image"]
            raw, name = f.read(), f.filename or "upload"
        elif request.is_json and (key := (request.get_json(silent=True) or {}).get("sample")) in samples:
            s = samples[key]
            raw, name = s["path"].read_bytes(), s["path"].name
            truth = {"kind": s["kind"], "label": s["label"]}
        else:
            return jsonify(error="Send an image file (field 'image') or a known sample."), 400
        try:
            img = Image.open(io.BytesIO(raw))
            if img.width * img.height > MAX_PIXELS:
                return jsonify(error=f"Image is {img.width}x{img.height}; the limit is {MAX_PIXELS // 1_000_000} MP."), 413
            img.load()
        except (UnidentifiedImageError, OSError):
            return jsonify(error="That file is not an image this app can read (use JPEG or PNG)."), 400
        return result(img, name, raw, truth)

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify(error=f"File is larger than {MAX_UPLOAD_MB} MB."), 413

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="default: $STEG_CHECKPOINT or the newest runs/*/best.pt")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5055)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    app = create_app(args.checkpoint, args.device)
    print(f"StegoScope on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
