"""
metrics.py — Pure NumPy implementations of sklearn-style metrics.
No scipy/sklearn dependency — works regardless of Application Control policies.
"""

from __future__ import annotations
import numpy as np


def accuracy_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, num_classes: int = 2) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def roc_auc_score(y_true, y_prob) -> float:
    """Binary ROC-AUC via trapezoidal rule."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    # Sort by descending probability
    desc_idx = np.argsort(-y_prob)
    y_true   = y_true[desc_idx]
    P = int(y_true.sum())
    N = len(y_true) - P
    if P == 0 or N == 0:
        return float("nan")
    tp = np.cumsum(y_true)
    fp = np.cumsum(1 - y_true)
    tpr = tp / P
    fpr = fp / N
    # Prepend origin
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    # Trapezoidal AUC (works on all numpy versions)
    return float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * np.diff(fpr)))


def roc_curve(y_true, y_prob):
    """Returns (fpr, tpr, thresholds)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.sort(np.unique(y_prob))[::-1]
    fprs, tprs = [], []
    P = int(y_true.sum())
    N = len(y_true) - P
    for thresh in thresholds:
        pred = (y_prob >= thresh).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tprs.append(tp / P if P > 0 else 0.0)
        fprs.append(fp / N if N > 0 else 0.0)
    fpr = np.array([0.0] + fprs + [1.0])
    tpr = np.array([0.0] + tprs + [1.0])
    thresh_out = np.array([1.0] + list(thresholds) + [0.0])
    return fpr, tpr, thresh_out


def auc(x, y) -> float:
    x = np.asarray(x)
    y = np.asarray(y)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def classification_report(
    y_true,
    y_pred,
    target_names: list[str] | None = None,
) -> str:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    classes = sorted(set(y_true) | set(y_pred))
    if target_names is None:
        target_names = [str(c) for c in classes]

    lines = [f"{'':>12}  {'precision':>9}  {'recall':>9}  {'f1-score':>9}  {'support':>7}"]
    all_p, all_r, all_f, all_s = [], [], [], []
    for cls, name in zip(classes, target_names):
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        sup = int((y_true == cls).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        lines.append(f"{name:>12}  {prec:>9.2f}  {rec:>9.2f}  {f1:>9.2f}  {sup:>7}")
        all_p.append(prec); all_r.append(rec); all_f.append(f1); all_s.append(sup)

    acc = accuracy_score(y_true, y_pred)
    lines.append("")
    lines.append(f"{'accuracy':>12}  {'':>9}  {'':>9}  {acc:>9.2f}  {len(y_true):>7}")
    wa_p = np.average(all_p, weights=all_s)
    wa_r = np.average(all_r, weights=all_s)
    wa_f = np.average(all_f, weights=all_s)
    lines.append(f"{'weighted avg':>12}  {wa_p:>9.2f}  {wa_r:>9.2f}  {wa_f:>9.2f}  {sum(all_s):>7}")
    return "\n".join(lines)
