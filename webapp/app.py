"""Image Steganalysis System: web application.

Implements the project's use case diagram:

    User -> Upload Image
         -> Request Steganalysis  (includes Preprocess Image -> Analyse Image -> Classify Image)
         -> View Prediction Result / View Confidence Score / View Attention Heatmap
         -> Generate Forensic Report
         => View Results (results + heatmap + report)

and shows the Proposed System Architecture live: every stage's output for the
analysed image.

    python webapp/app.py --checkpoint runs/demo_jpeg/best.pt --port 5055
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.data import COVER, index_folder  # noqa: E402
from steganalysis.inference import Analysis, Analyzer, NotJPEGError  # noqa: E402
from steganalysis.report import forensic_report_pdf  # noqa: E402

MAX_UPLOAD_MB = 25
MAX_PIXELS = 16_000_000  # analysed at full resolution; refuse huge images rather than resize them
KEEP_RESULTS = 32        # recent analyses kept in memory so their forensic report can be generated


def _png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _cmap(m: np.ndarray, name: str) -> np.ndarray:
    import matplotlib

    return (matplotlib.colormaps[name](m)[..., :3] * 255).astype(np.uint8)


def _upscale(m: np.ndarray, size: int = 128) -> np.ndarray:
    """Nearest-neighbour enlargement of a small map so its cells stay visible."""
    k = max(1, size // max(m.shape))
    return np.kron(m, np.ones((k, k)))


def _find_checkpoint() -> Path | None:
    env = os.environ.get("STEG_CHECKPOINT")
    if env:
        return Path(env)
    found = sorted(ROOT.glob("runs/*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def load_samples(analyzer: Analyzer, per_kind: int = 2) -> list[dict]:
    """A few held-out test JPEGs (never used in training) to try the system with."""
    cfg = analyzer.ckpt["config"]
    run_dir = Path(analyzer.checkpoint).parent
    data_root = Path(cfg.get("data_root", ""))
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    split_file = run_dir / "split.json"
    if not split_file.exists() or not (data_root / COVER).is_dir():
        return []
    test_ids = json.loads(split_file.read_text())["test"]
    out = []
    for k_i, kind in enumerate([COVER, *cfg["algorithms"]]):
        folder = data_root / kind
        if not folder.is_dir():
            continue
        idx = index_folder(folder)
        for img_id in [i for i in test_ids[k_i * per_kind:] if i in idx][:per_kind]:
            out.append({"key": f"{kind}/{img_id}", "kind": kind, "id": img_id, "path": idx[img_id]})
    return out


def payload(a: Analysis, analysis_id: str) -> dict:
    """JSON for the results page: report, every architecture stage's output, and the heatmaps."""
    feats = [_png(_cmap(_upscale(f, 64), "gray")) for f in a.feature_maps[:4]]
    cw = np.sort(a.channel_weights)[::-1]
    stage_images = {
        "input": _png(a.rgb),
        "preprocess": _png(a.rgb),  # normalisation is a linear rescale; it looks identical
        "residual": _png(a.residual_image),
        "backbone": feats,
        "spatial": _png(_cmap(_upscale(_spatial_cells(a)), "turbo")),
    }
    return {
        "id": analysis_id,
        "report": a.report,
        "pipeline": a.pipeline,
        "stages": stage_images,
        "channel_weights": [round(float(v), 4) for v in cw[:: max(1, len(cw) // 64)]],
        "heatmaps": {
            "gradcam": _png(_cmap(a.gradcam, "jet")),
            "attention": _png(_cmap(a.attention, "jet")),
            "gradcam_overlay": _png(a.gradcam_overlay),
        },
    }


def _spatial_cells(a: Analysis) -> np.ndarray:
    """The CBAM spatial map at its native (h, w) cell resolution, for the architecture view."""
    h, w = a.feature_maps[0].shape
    m = a.attention
    ys = (np.arange(h) + 0.5) * m.shape[0] / h
    xs = (np.arange(w) + 0.5) * m.shape[1] / w
    return m[ys.astype(int)][:, xs.astype(int)]


def create_app(checkpoint: str | Path | None = None, device: str = "auto") -> Flask:
    checkpoint = Path(checkpoint) if checkpoint else _find_checkpoint()
    if not checkpoint or not checkpoint.exists():
        raise SystemExit("No checkpoint found. Train one first (python train.py ...) or pass --checkpoint.")
    analyzer = Analyzer(checkpoint, device)
    samples = {s["key"]: s for s in load_samples(analyzer)}
    results: OrderedDict[str, Analysis] = OrderedDict()
    results_lock = threading.Lock()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    static_version = str(int(max(f.stat().st_mtime for f in (Path(app.root_path) / "static").iterdir())))

    @app.get("/")
    def index():
        return render_template("index.html", info=analyzer.info, max_mb=MAX_UPLOAD_MB, v=static_version)

    @app.get("/favicon.ico")
    def favicon():
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><rect width='24' height='24' rx='6' fill='#3b2e7e'/>"
               "<circle cx='11' cy='11' r='5' fill='none' stroke='white' stroke-width='2'/>"
               "<path d='M15 15l4 4' stroke='white' stroke-width='2' stroke-linecap='round'/></svg>")
        return app.response_class(svg, mimetype="image/svg+xml")

    @app.get("/api/info")
    def info():
        return jsonify(analyzer.info)

    @app.get("/api/samples")
    def list_samples():
        return jsonify([{"key": s["key"], "kind": s["kind"], "id": s["id"], "name": s["path"].name,
                         "url": f"/samples/{s['key']}"} for s in samples.values()])

    @app.get("/samples/<kind>/<img_id>")
    def sample_image(kind: str, img_id: str):
        s = samples.get(f"{kind}/{img_id}")  # only whitelisted files are served
        if not s:
            abort(404)
        return send_file(s["path"], mimetype="image/jpeg")

    @app.post("/api/analyze")
    def analyze():
        """Request Steganalysis: preprocess -> analyse -> classify, plus Grad-CAM."""
        if "image" in request.files:
            f = request.files["image"]
            raw, name = f.read(), f.filename or "upload.jpg"
        elif request.is_json and (key := (request.get_json(silent=True) or {}).get("sample")) in samples:
            raw, name = samples[key]["path"].read_bytes(), samples[key]["path"].name
        else:
            return jsonify(error="Upload a JPEG image first."), 400
        try:
            with Image.open(io.BytesIO(raw)) as probe:
                if probe.width * probe.height > MAX_PIXELS:
                    return jsonify(error=f"Image is {probe.width}×{probe.height}; the limit is "
                                         f"{MAX_PIXELS // 1_000_000} megapixels."), 413
        except Exception:  # noqa: BLE001 - reported below by the JPEG check
            pass
        try:
            a = analyzer.analyze_bytes(raw, name)
        except NotJPEGError as e:
            return jsonify(error=str(e)), 415
        analysis_id = uuid.uuid4().hex
        with results_lock:
            results[analysis_id] = a
            while len(results) > KEEP_RESULTS:
                results.popitem(last=False)
        return jsonify(payload(a, analysis_id))

    def _get(analysis_id: str) -> Analysis:
        with results_lock:
            a = results.get(analysis_id)
        if a is None:
            abort(404)
        return a

    @app.get("/api/report/<analysis_id>.pdf")
    def report_pdf(analysis_id: str):
        """Generate Forensic Report: classification summary + heatmap, as a PDF."""
        a = _get(analysis_id)
        stem = Path(a.report["file"]).stem or "image"
        return send_file(io.BytesIO(forensic_report_pdf(a)), mimetype="application/pdf",
                         as_attachment=request.args.get("download") == "1",
                         download_name=f"{stem}_forensic_report.pdf")

    @app.get("/api/report/<analysis_id>.json")
    def report_json(analysis_id: str):
        a = _get(analysis_id)
        stem = Path(a.report["file"]).stem or "image"
        return send_file(io.BytesIO(json.dumps(a.report, indent=2).encode()), mimetype="application/json",
                         as_attachment=True, download_name=f"{stem}_forensic_report.json")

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
    print(f"Image Steganalysis System on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
