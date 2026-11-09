"""Evaluation metrics: accuracy, precision, recall, F1, AUC, plus the two
steganalysis-specific scores reported in the literature:

* ``weighted_auc``: the official ALASKA2 metric (ROC area for TPR in [0, 0.4]
  weighted x2, so low-false-alarm detection counts more).
* ``pe``: minimum average error P_E = min over thresholds of (FPR + FNR) / 2.
"""

from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz


def weighted_auc(y_true: np.ndarray, y_score: np.ndarray,
                 tpr_thresholds=(0.0, 0.4, 1.0), weights=(2, 1)) -> float:
    """ALASKA2 competition metric: area under the ROC curve split into TPR bands,
    band [0, 0.4] weighted 2 and band [0.4, 1] weighted 1, normalised to [0, 1].

    Integrates the piecewise-linear ROC exactly. (The Kaggle reference code
    drops bands with no ROC points strictly inside them, so it scores a
    perfect detector as 0; this version gives 1.)
    """
    fpr, tpr, _ = skm.roc_curve(y_true, y_score, pos_label=1)
    total = norm = 0.0
    for (lo, hi), w in zip(zip(tpr_thresholds[:-1], tpr_thresholds[1:]), weights):
        band = np.clip(tpr, lo, hi) - lo  # height of the ROC inside this TPR band
        total += w * float(_trapezoid(band, fpr))
        norm += w * (hi - lo)
    return total / norm


def min_pe(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = skm.roc_curve(y_true, y_score)
    return float(np.min((fpr + (1 - tpr)) / 2))


def best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Decision threshold at the P_E point (minimum of (FPR + FNR) / 2).

    Chosen on the validation set: the network is trained on crops but analyses
    full images, so its probabilities can shift and a fixed 0.5 is not optimal.
    """
    fpr, tpr, thr = skm.roc_curve(y_true, y_score)
    i = int(np.argmin((fpr + (1 - tpr)) / 2))
    t = float(thr[i])
    return 0.5 if not np.isfinite(t) else float(np.clip(t, 1e-6, 1 - 1e-6))


def roc_points(y_true: np.ndarray, y_score: np.ndarray, max_points: int = 200) -> dict:
    """ROC curve downsampled for plotting (always keeps both ends)."""
    fpr, tpr, _ = skm.roc_curve(y_true, y_score)
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).round().astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return {"fpr": [round(float(v), 5) for v in fpr], "tpr": [round(float(v), 5) for v in tpr]}


def classification_report(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "precision": float(skm.precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(skm.recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(skm.f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        out["auc"] = float(skm.roc_auc_score(y_true, y_prob))
        out["weighted_auc"] = weighted_auc(y_true, y_prob)
        out["pe"] = min_pe(y_true, y_prob)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return out
