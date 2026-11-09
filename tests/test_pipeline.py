import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steganalysis.data import AlaskaDataset, AlaskaIndex, split_ids  # noqa: E402
from steganalysis.gradcam import GradCAM  # noqa: E402
from steganalysis.metrics import classification_report, weighted_auc  # noqa: E402
from steganalysis.model import build_model  # noqa: E402
from steganalysis.srm import srm_kernels  # noqa: E402


def test_srm_kernels_are_high_pass():
    k = srm_kernels()
    assert k.shape == (30, 5, 5)
    # Every SRM kernel sums to zero, so flat image regions give zero residual.
    assert np.allclose(k.sum(axis=(1, 2)), 0, atol=1e-6)


def test_models_forward_and_gradcam():
    x = torch.rand(2, 3, 128, 128) * 255
    model = build_model("srm_cbam", width=8)
    logits, cam, att = GradCAM(model)(x)
    assert logits.shape == (2,)
    assert cam.shape == (2, 128, 128) and att.shape == (2, 128, 128)
    assert 0 <= cam.min() and cam.max() <= 1


def test_weighted_auc_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert weighted_auc(y, y.astype(float)) == 1.0
    r = weighted_auc(y, np.random.default_rng(0).random(100))
    assert 0.2 < r < 0.8
    rep = classification_report(y, y * 0.9)
    assert rep["accuracy"] == 1.0 and rep["f1"] == 1.0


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


def test_end_to_end_train_eval_predict(tmp_path):
    from evaluate import main as evaluate
    from tools.make_synthetic_alaska import main as make
    from train import main as train

    data, run = tmp_path / "data", tmp_path / "run"
    make(["--out", str(data), "--n", "24", "--size", "64"])
    train(["--data-root", str(data), "--epochs", "1", "--batch-size", "8", "--width", "8",
           "--workers", "0", "--device", "cpu", "--out", str(run)])
    assert (run / "best.pt").exists()
    evaluate(["--checkpoint", str(run / "best.pt"), "--workers", "0", "--device", "cpu"])
    metrics = json.loads((run / "eval_test" / "metrics.json").read_text())
    assert "cover vs JUNIWARD" in metrics

    from predict import main as predict

    predict(["--checkpoint", str(run / "best.pt"), "--device", "cpu", "--out", str(tmp_path / "pred"),
             str(data / "UERD" / "00001.png")])
    report = json.loads((tmp_path / "pred" / "00001_report.json").read_text())
    assert report["prediction"] in {"COVER", "STEGO"}
    # The checkpoint's calibrated threshold must be used (not a hard-coded 0.5).
    import torch

    calibrated = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["threshold"]
    assert report["threshold"] == round(calibrated, 6)
    assert report["prediction"] == ("STEGO" if report["stego_probability"] >= calibrated else "COVER")
    assert report["threshold_source"] == "calibrated on validation set"


def test_webapp_analyze(tmp_path):
    from tools.make_synthetic_alaska import main as make
    from train import main as train
    from webapp.app import create_app

    data, run = tmp_path / "data", tmp_path / "run"
    make(["--out", str(data), "--n", "24", "--size", "64"])
    train(["--data-root", str(data), "--epochs", "1", "--batch-size", "8", "--width", "8",
           "--workers", "0", "--device", "cpu", "--out", str(run)])
    client = create_app(run / "best.pt", device="cpu").test_client()
    assert client.get("/").status_code == 200
    samples = client.get("/api/samples").get_json()
    assert samples and {s["kind"] for s in samples} >= {"Cover"}
    r = client.post("/api/analyze", json={"sample": samples[0]["key"]}).get_json()
    assert r["report"]["prediction"] in {"COVER", "STEGO"} and r["truth"]["kind"] == samples[0]["kind"]
    assert r["images"]["gradcam"].startswith("data:image/png;base64,")
    with open(data / "Cover" / "00001.png", "rb") as fh:
        up = client.post("/api/analyze", data={"image": (fh, "x.png")}, content_type="multipart/form-data")
    assert up.status_code == 200 and up.get_json()["truth"] is None
    bad = client.post("/api/analyze", data={"image": (__import__("io").BytesIO(b"nope"), "a.txt")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400
    assert client.get("/samples/Cover/..%2Ftrain.py").status_code == 404

    # Batch fast path, test-time augmentation and the ground-truth comparison for stego samples.
    stego_key = next(x["key"] for x in client.get("/api/samples?all=1").get_json() if x["label"] == "stego")
    lite = client.post("/api/analyze", json={"sample": stego_key, "light": True}).get_json()
    assert "images" not in lite and 0 <= lite["report"]["stego_probability"] <= 1
    full = client.post("/api/analyze", json={"sample": stego_key, "tta": True}).get_json()
    assert full["report"]["tta"]["views"] == 8 and len(full["report"]["tta"]["probabilities"]) == 8
    assert {"input", "gradcam", "residual", "changes"} <= set(full["images"])
    assert 0 < full["ground_truth"]["changed_fraction"] < 1

    model = client.get("/api/model").get_json()
    assert model["layers"][0]["name"] == "srm" and len(model["srm_kernels"]) == 30
    assert model["total_params"] == sum(layer["params"] for layer in model["layers"])
    assert client.get("/api/metrics").get_json()["available"] is False  # no evaluate.py run yet

    from evaluate import main as evaluate

    evaluate(["--checkpoint", str(run / "best.pt"), "--workers", "0", "--device", "cpu"])
    metrics = create_app(run / "best.pt", device="cpu").test_client().get("/api/metrics").get_json()
    assert metrics["available"] and set(metrics["roc"]) >= {"all", "JMiPOD", "JUNIWARD", "UERD"}


def test_threshold_calibration():
    from steganalysis.metrics import best_threshold, roc_points

    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.40, 0.42, 0.45, 0.47, 0.60, 0.90])  # scores shifted below 0.5
    t = best_threshold(y, s)
    assert 0.45 < t <= 0.47  # separates perfectly, where 0.5 would miss a stego image
    pts = roc_points(np.repeat(y, 200), np.random.default_rng(0).random(1200), max_points=50)
    assert len(pts["fpr"]) <= 50 and pts["fpr"][0] == 0 and pts["fpr"][-1] == 1
