"""
utils.py — Miscellaneous helpers: plotting, metrics, seeds, etc.
"""

from __future__ import annotations

import random
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import torch
from src.metrics import roc_curve, auc, confusion_matrix


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic CuDNN (slightly slower, but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Metrics plots ─────────────────────────────────────────────────────────────

def plot_training_history(
    history: dict[str, list[dict]],
    save_path: str | Path = "checkpoints/training_history.png",
) -> None:
    """
    Plot loss, accuracy, and AUC curves for train/val.

    Args:
        history  : {"train": [{"loss": .., "acc": .., "auc": ..}, ...],
                    "val":   [...]}
        save_path: where to save the PNG.
    """
    epochs = range(1, len(history["train"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#0f0f14")

    metrics = [
        ("loss", "Loss",     "lower is better"),
        ("acc",  "Accuracy", "higher is better"),
        ("auc",  "ROC-AUC",  "higher is better"),
    ]

    colors = {"train": "#7c83fd", "val": "#fd7c7c"}

    for ax, (key, title, note) in zip(axes, metrics):
        ax.set_facecolor("#1a1a24")
        for split in ("train", "val"):
            vals = [m[key] for m in history[split]]
            ax.plot(epochs, vals, label=split, color=colors[split],
                    linewidth=2.0, marker="o", markersize=3)
        ax.set_title(f"{title}\n({note})", color="white", fontsize=12, pad=10)
        ax.set_xlabel("Epoch", color="#aaa")
        ax.set_ylabel(title, color="#aaa")
        ax.tick_params(colors="#aaa")
        ax.spines[:].set_color("#333")
        ax.legend(facecolor="#111", labelcolor="white")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    fig.suptitle("Deepfake Classifier — Training History", color="white",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [plot] Training history → {save_path}")


def plot_roc_curve(
    labels: Sequence,
    probs:  Sequence,
    save_path: str | Path = "checkpoints/roc_curve.png",
) -> None:
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0f0f14")
    ax.set_facecolor("#1a1a24")

    ax.plot(fpr, tpr, color="#7c83fd", lw=2.5, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], color="#555", lw=1.2, linestyle="--", label="Random")

    ax.set_xlabel("False Positive Rate", color="#aaa")
    ax.set_ylabel("True Positive Rate",  color="#aaa")
    ax.set_title("ROC Curve — Test Set", color="white", fontsize=13)
    ax.legend(facecolor="#111", labelcolor="white")
    ax.tick_params(colors="#aaa")
    ax.spines[:].set_color("#333")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [plot]  ROC curve         → {save_path}")


def plot_confusion_matrix(
    labels:    Sequence,
    preds:     Sequence,
    class_names: tuple[str, str] = ("real", "fake"),
    save_path: str | Path = "checkpoints/confusion_matrix.png",
) -> None:
    """Plot and save confusion matrix heatmap."""
    cm  = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0f0f14")
    ax.set_facecolor("#1a1a24")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, color="#aaa")
    ax.set_yticklabels(class_names, color="#aaa")
    ax.set_xlabel("Predicted", color="#aaa")
    ax.set_ylabel("True",      color="#aaa")
    ax.set_title("Confusion Matrix — Test Set", color="white", fontsize=13, pad=12)
    ax.tick_params(colors="#aaa")
    ax.spines[:].set_color("#333")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if cm[i, j] < thresh else "#111")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [plot]  Confusion matrix  → {save_path}")


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(state: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


# ── Formatting ────────────────────────────────────────────────────────────────

def format_params(n: int) -> str:
    """Human-readable parameter count, e.g. 19.3M."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)
