"""Evaluate a trained checkpoint on the held-out test split.

Reports Accuracy, Precision, Recall, F1, AUC, ALASKA2 weighted AUC and P_E,
overall and per steganographic algorithm, and saves a ROC curve and
confusion matrix.

Example:
    python evaluate.py --checkpoint runs/exp/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from steganalysis.data import COVER, AlaskaDataset, AlaskaIndex, load_split
from steganalysis.metrics import classification_report, roc_points
from steganalysis.utils import load_checkpoint, pick_device
from train import predict_loader


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=None, help="defaults to the one used for training")
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="output folder (default: next to the checkpoint)")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    run_dir = Path(args.checkpoint).parent
    out = Path(args.out) if args.out else run_dir / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    index = AlaskaIndex.build(args.data_root or cfg["data_root"], tuple(cfg["algorithms"]), limit=cfg.get("limit"))
    ids = load_split(run_dir / "split.json")[args.split]
    ds = AlaskaDataset(index, ids, mode="all")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    probs, labels, kinds = predict_loader(model, dl, device, args.split)
    kinds = np.array(kinds)

    # Threshold calibrated on the validation set during training (0.5 for old checkpoints).
    thr = float(ckpt.get("threshold", 0.5))
    print(f"decision threshold: {thr:.4f}" + (" (calibrated on validation)" if "threshold" in ckpt else ""))
    results = {"overall (cover vs all stego)": classification_report(labels, probs, thr)}
    roc = {"all": roc_points(labels, probs)}
    for alg in cfg["algorithms"]:
        m = (kinds == COVER) | (kinds == alg)
        results[f"cover vs {alg}"] = classification_report(labels[m], probs[m], thr)
        roc[alg] = roc_points(labels[m], probs[m])
    results["threshold"] = thr
    results["at_threshold_0.5"] = classification_report(labels, probs, 0.5)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "roc.json").write_text(json.dumps(roc))

    keys = ["accuracy", "precision", "recall", "f1", "auc", "weighted_auc", "pe"]
    print(f"{'':32s}" + "".join(f"{k:>13s}" for k in keys))
    for name, r in results.items():
        if not isinstance(r, dict) or name.startswith("at_"):
            continue
        print(f"{name:32s}" + "".join(f"{r.get(k, float('nan')):13.4f}" for k in keys))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for alg in cfg["algorithms"]:
        m = (kinds == COVER) | (kinds == alg)
        fpr, tpr, _ = roc_curve(labels[m], probs[m])
        ax[0].plot(fpr, tpr, label=f"{alg} (AUC {results[f'cover vs {alg}']['auc']:.3f})")
    fpr, tpr, _ = roc_curve(labels, probs)
    ax[0].plot(fpr, tpr, "k--", label=f"all (AUC {results['overall (cover vs all stego)']['auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], color="grey", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax[0].legend(loc="lower right")
    r = results["overall (cover vs all stego)"]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    ax[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, str(v), ha="center", va="center", color="black", fontsize=12)
    ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Cover", "Stego"], yticklabels=["Cover", "Stego"],
              xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix (threshold {thr:.3f})")
    fig.tight_layout()
    fig.savefig(out / "roc_confusion.png", dpi=150)
    print(f"saved {out / 'metrics.json'} and {out / 'roc_confusion.png'}")


if __name__ == "__main__":
    main()
