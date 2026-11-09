"""StegoScope: web prototype for the attention-CNN steganalyser.

Tabs (one per step of the proposed methodology):
  Analyse      one image -> verdict, Grad-CAM / CBAM attention / SRM residual layers,
               optional 8-view test-time augmentation, printable forensic report
  Batch        screen many images at once, sortable results, CSV export
  Performance  Accuracy, Precision, Recall, F1, AUC, weighted AUC, ROC, confusion
               matrix and training curves of the loaded checkpoint
  Architecture the pipeline and the CNN layer by layer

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

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.data import COVER, index_folder  # noqa: E402
from steganalysis.inference import Analyzer, change_map  # noqa: E402

MAX_UPLOAD_MB = 25
MAX_PIXELS = 16_000_000  # full-resolution analysis; refuse huge images rather than resize them
HEAT_CMAP = "turbo"


def _png_data_url(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _colorize(heat: np.ndarray, cmap: str = HEAT_CMAP) -> np.ndarray:
    import matplotlib

    return (matplotlib.colormaps[cmap](heat)[..., :3] * 255).astype(np.uint8)


def _find_checkpoint() -> Path | None:
    env = os.environ.get("STEG_CHECKPOINT")
    if env:
        return Path(env)
    found = sorted(ROOT.glob("runs/*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def load_samples(analyzer: Analyzer) -> tuple[dict, list[str]]:
    """All held-out test images (never seen in training), plus a featured subset for the gallery."""
    cfg = analyzer.ckpt["config"]
    run_dir = Path(analyzer.checkpoint).parent
    data_root = Path(cfg.get("data_root", ""))
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    split_file = run_dir / "split.json"
    if not split_file.exists() or not (data_root / COVER).is_dir():
        return {}, []
    test_ids = json.loads(split_file.read_text())["test"]
    kinds = [COVER, *cfg["algorithms"]]
    samples, featured = {}, []
    for k_i, kind in enumerate(kinds):
        folder = data_root / kind
        if not folder.is_dir():
            continue
        idx = index_folder(folder)
        for img_id in test_ids:
            if img_id in idx:
                samples[f"{kind}/{img_id}"] = {"kind": kind, "id": img_id, "path": idx[img_id],
                                                "label": "cover" if kind == COVER else "stego"}
        # Gallery: two different photos per kind.
        featured += [f"{kind}/{i}" for i in [i for i in test_ids[k_i * 2:] if i in idx][:2]]
    return samples, featured


def load_metrics(analyzer: Analyzer) -> dict:
    run_dir = Path(analyzer.checkpoint).parent
    out: dict = {"available": False, "history": analyzer.ckpt.get("history") or []}
    eval_dir = run_dir / "eval_test"
    if (eval_dir / "metrics.json").exists():
        out["metrics"] = json.loads((eval_dir / "metrics.json").read_text())
        out["available"] = True
    if (eval_dir / "roc.json").exists():
        out["roc"] = json.loads((eval_dir / "roc.json").read_text())
    return out


def create_app(checkpoint: str | Path | None = None, device: str = "auto") -> Flask:
    checkpoint = Path(checkpoint) if checkpoint else _find_checkpoint()
    if not checkpoint or not checkpoint.exists():
        raise SystemExit("No checkpoint found. Train one first (python train.py ...) or pass --checkpoint.")
    analyzer = Analyzer(checkpoint, device)
    samples, featured = load_samples(analyzer)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    # Cache-busting stamp for static files, so a browser never runs stale scripts after an update.
    static_version = str(int(max(f.stat().st_mtime for f in (Path(app.root_path) / "static").iterdir())))

    def flag(name: str) -> bool:
        v = request.args.get(name) or (request.get_json(silent=True) or {}).get(name) or request.form.get(name)
        return str(v).lower() in {"1", "true", "yes", "on"}

    def sample_payload(s: dict) -> dict:
        return {"key": f"{s['kind']}/{s['id']}", "kind": s["kind"], "id": s["id"], "label": s["label"],
                "url": f"/samples/{s['kind']}/{s['id']}"}

    @app.get("/")
    def index():
        return render_template("index.html", info=analyzer.info, max_mb=MAX_UPLOAD_MB, v=static_version)

    @app.get("/favicon.ico")
    def favicon():
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><rect width='24' height='24' rx='6' fill='#2f5bd3'/>"
               "<circle cx='11' cy='11' r='5' fill='none' stroke='white' stroke-width='2'/>"
               "<path d='M15 15l4 4' stroke='white' stroke-width='2' stroke-linecap='round'/></svg>")
        return app.response_class(svg, mimetype="image/svg+xml")

    @app.get("/api/info")
    def info():
        return jsonify(analyzer.info)

    @app.get("/api/model")
    def model():
        return jsonify(analyzer.summary())

    @app.get("/api/metrics")
    def metrics():
        return jsonify(load_metrics(analyzer))

    @app.get("/api/samples")
    def list_samples():
        keys = list(samples) if request.args.get("all") else featured
        return jsonify([sample_payload(samples[k]) for k in keys if k in samples])

    @app.get("/samples/<kind>/<img_id>")
    def sample_image(kind: str, img_id: str):
        s = samples.get(f"{kind}/{img_id}")  # only whitelisted files are served
        if not s:
            abort(404)
        return send_file(s["path"])

    @app.post("/api/analyze")
    def analyze():
        sample = None
        if "image" in request.files:
            f = request.files["image"]
            raw, name = f.read(), f.filename or "upload"
        elif request.is_json and (key := (request.get_json(silent=True) or {}).get("sample")) in samples:
            sample = samples[key]
            raw, name = sample["path"].read_bytes(), sample["path"].name
        else:
            return jsonify(error="Send an image file (field 'image') or a known sample."), 400
        try:
            img = Image.open(io.BytesIO(raw))
            if img.width * img.height > MAX_PIXELS:
                return jsonify(error=f"Image is {img.width}x{img.height}; the limit is {MAX_PIXELS // 1_000_000} MP."), 413
            img.load()
        except (UnidentifiedImageError, OSError):
            return jsonify(error="That file is not an image this app can read (use JPEG or PNG)."), 400

        light = flag("light")
        a = analyzer.analyze(img, name, raw, tta=flag("tta"), light=light)
        payload: dict = {"report": a.report,
                         "truth": {"kind": sample["kind"], "label": sample["label"]} if sample else None}
        if light:
            return jsonify(payload)

        payload["images"] = {
            "input": _png_data_url(a.rgb),
            "gradcam": _png_data_url(_colorize(a.gradcam)),
            "attention": _png_data_url(_colorize(a.attention)) if a.attention is not None else None,
            "residual": _png_data_url(a.residual_image),
        }
        # For a stego test sample the cover is known: show where pixels were really changed,
        # and how well the Grad-CAM heatmap lines up with that ground truth.
        if sample and sample["kind"] != COVER:
            cover = samples.get(f"{COVER}/{sample['id']}")
            if cover:
                cover_rgb = np.asarray(Image.open(cover["path"]).convert("RGB"))
                if cover_rgb.shape == a.rgb.shape:
                    density, frac = change_map(a.rgb, cover_rgb)
                    corr = float(np.corrcoef(a.gradcam.ravel(), density.ravel())[0, 1]) if density.std() > 0 else 0.0
                    payload["images"]["changes"] = _png_data_url(_colorize(density, "viridis"))
                    payload["ground_truth"] = {"changed_fraction": round(frac, 6),
                                               "gradcam_correlation": round(corr, 4)}
        return jsonify(payload)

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
