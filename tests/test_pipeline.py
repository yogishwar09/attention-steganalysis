import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.data import AlaskaDataset, AlaskaIndex, split_ids  # noqa: E402
from steganalysis.gradcam import GradCAM  # noqa: E402
from steganalysis.metrics import classification_report, weighted_auc  # noqa: E402
from steganalysis.model import CLASSES, build_model  # noqa: E402
from steganalysis.srm import srm_kernels  # noqa: E402


def test_srm_kernels_are_high_pass():
    k = srm_kernels()
    assert k.shape == (30, 5, 5)
    # Every SRM kernel sums to zero, so flat image regions give zero residual.
    assert np.allclose(k.sum(axis=(1, 2)), 0, atol=1e-6)


def test_architecture_follows_the_proposed_system():
    """Preprocessing -> high-pass residual -> CNN backbone -> CBAM -> classification layer (cover/stego)."""
    model = build_model(width=8).eval()
    assert [n for n, _ in model.named_children()] == ["preprocess", "residual", "backbone", "cbam", "classifier"]
    assert not any(p.requires_grad for p in model.residual.parameters())  # fixed high-pass filters
    x = torch.rand(2, 3, 128, 128) * 255
    s = model.stages(x)
    assert 0 <= float(s["normalised"].min()) and float(s["normalised"].max()) <= 1  # normalisation
    assert s["residual"].shape == (2, 90, 128, 128)                                  # 30 SRM x 3 channels
    assert s["features"].shape == (2, 128, 8, 8)                                     # backbone, 16x down
    assert s["channel_weights"].shape == (2, 128) and s["spatial_map"].shape == (2, 1, 8, 8)  # CBAM
    assert s["logits"].shape == (2, len(CLASSES)) and CLASSES == ("cover", "stego")
    assert torch.allclose(s["probabilities"].sum(1), torch.ones(2))
    assert torch.allclose(model(x), s["logits"], atol=1e-5)


def test_gradcam_explains_predicted_class():
    x = torch.rand(2, 3, 128, 128) * 255
    model = build_model(width=8)
    logits, cam, att = GradCAM(model)(x)
    assert logits.shape == (2, 2)
    assert cam.shape == (2, 128, 128) and att.shape == (2, 128, 128)
    assert 0 <= cam.min() and cam.max() <= 1


def test_weighted_auc_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert weighted_auc(y, y.astype(float)) == pytest.approx(1.0)
    r = weighted_auc(y, np.random.default_rng(0).random(100))
    assert 0.2 < r < 0.8
    rep = classification_report(y, y * 0.9)
    assert rep["accuracy"] == 1.0 and rep["f1"] == 1.0


def test_synthetic_jpeg_embedding_survives_encoding(tmp_path):
    from tools.make_synthetic_alaska import jpeg_coefficients
    from tools.make_synthetic_alaska import main as make

    make(["--out", str(tmp_path), "--n", "3", "--size", "64"])
    for name in ["00001.jpg", "00002.jpg"]:
        cover, _, _ = jpeg_coefficients((tmp_path / "Cover" / name).read_bytes())
        for alg in ["JMiPOD", "JUNIWARD", "UERD"]:
            stego, _, _ = jpeg_coefficients((tmp_path / alg / name).read_bytes())
            changed = (stego != cover).mean()
            assert 0 < changed < 0.3, (alg, changed)  # DCT changes are present after JPEG encoding


def test_split_has_no_id_leak(tmp_path):
    from tools.make_synthetic_alaska import main as make

    make(["--out", str(tmp_path), "--n", "20", "--size", "64"])
    index = AlaskaIndex.build(tmp_path)
    split = split_ids(index.ids, 0.2, 0.2)
    assert not set(split["train"]) & set(split["test"])
    assert not set(split["train"]) & set(split["val"])
    ds = AlaskaDataset(index, split["train"], mode="train", crop=32, augment=True)
    labels = [ds.items[i][2] for i in range(len(ds))]
    assert sum(labels) * 2 == len(labels)  # balanced cover / stego
    x, y, kind = ds[1]
    assert x.shape == (3, 32, 32) and y.item() == 1 and kind != "Cover"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from tools.make_synthetic_alaska import main as make
    from train import main as train

    tmp = tmp_path_factory.mktemp("run")
    data, run = tmp / "data", tmp / "run"
    make(["--out", str(data), "--n", "24", "--size", "64"])
    train(["--data-root", str(data), "--epochs", "1", "--batch-size", "8", "--width", "8",
           "--workers", "0", "--device", "cpu", "--out", str(run)])
    return data, run


def test_end_to_end_train_eval_predict(trained, tmp_path):
    from evaluate import main as evaluate
    from predict import main as predict

    data, run = trained
    assert (run / "best.pt").exists()
    evaluate(["--checkpoint", str(run / "best.pt"), "--workers", "0", "--device", "cpu"])
    metrics = json.loads((run / "eval_test" / "metrics.json").read_text())
    assert "cover vs JUNIWARD" in metrics and (run / "eval_test" / "roc.json").exists()

    predict(["--checkpoint", str(run / "best.pt"), "--device", "cpu", "--out", str(tmp_path), str(data / "UERD" / "00001.jpg")])
    report = json.loads((tmp_path / "00001_report.json").read_text())
    assert report["prediction"] in {"COVER", "STEGO"} and report["format"] == "JPEG"
    p = report["probabilities"]
    assert p["cover"] + p["stego"] == pytest.approx(1, abs=1e-5)
    assert report["confidence"] == max(p["cover"], p["stego"])  # confidence = probability of the predicted class
    assert (tmp_path / "00001_report.pdf").read_bytes()[:5] == b"%PDF-"


def test_only_jpeg_is_accepted(trained):
    from PIL import Image

    from steganalysis.inference import Analyzer, NotJPEGError

    _, run = trained
    a = Analyzer(run / "best.pt", device="cpu")
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG")
    with pytest.raises(NotJPEGError):
        a.analyze_bytes(buf.getvalue(), "x.png")
    with pytest.raises(NotJPEGError):
        a.analyze_bytes(b"not an image", "x.jpg")


def test_webapp_use_case(trained):
    """Upload Image -> Request Steganalysis -> View Results -> Generate Forensic Report."""
    from webapp.app import create_app

    data, run = trained
    client = create_app(run / "best.pt", device="cpu").test_client()
    assert client.get("/").status_code == 200
    samples = client.get("/api/samples").get_json()
    assert samples and all(s["name"].endswith(".jpg") for s in samples)
    assert client.get(samples[0]["url"]).mimetype == "image/jpeg"

    with open(data / "UERD" / "00002.jpg", "rb") as fh:
        r = client.post("/api/analyze", data={"image": (fh, "suspect.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 200
    d = r.get_json()
    assert [p["key"] for p in d["pipeline"]] == ["input", "preprocess", "residual", "backbone", "cbam", "classifier", "gradcam"]
    assert {"input", "preprocess", "residual", "backbone", "spatial"} <= set(d["stages"])
    assert d["heatmaps"]["gradcam"].startswith("data:image/png;base64,")
    assert d["report"]["confidence"] >= 0.5

    pdf = client.get(f"/api/report/{d['id']}.pdf")
    assert pdf.status_code == 200 and pdf.data[:5] == b"%PDF-"
    assert client.get(f"/api/report/{d['id']}.json").get_json()["sha256"] == d["report"]["sha256"]
    assert client.get("/api/report/unknown.pdf").status_code == 404

    sample = client.post("/api/analyze", json={"sample": samples[0]["key"]})
    assert sample.status_code == 200

    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(png, "PNG")
    png.seek(0)
    bad = client.post("/api/analyze", data={"image": (png, "x.png")}, content_type="multipart/form-data")
    assert bad.status_code == 415 and "JPEG" in bad.get_json()["error"]
    assert client.get("/samples/Cover/..%2Ftrain.py").status_code == 404
