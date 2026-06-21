"""
train.py — Training and evaluation loop.

Usage (from project root):
    python main.py --epochs 30 --batch-size 32 --img-size 224

Checkpoints are saved to `checkpoints/` with the best val-AUC model kept.
"""

from __future__ import annotations

import os
import time
import copy
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from src.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, classification_report
)
import numpy as np

from src.dataset import build_dataloaders
from src.model  import DeepfakeClassifier, count_parameters
from src.utils  import (
    set_seed, plot_training_history, plot_roc_curve, plot_confusion_matrix
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler,
    device: torch.device,
    phase: str,
    scaler,
) -> dict[str, float]:
    """Run one full epoch.  Returns dict of metrics."""
    is_train = phase == "train"
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_labels   = []
    all_preds    = []
    all_probs    = []

    context = torch.enable_grad if is_train else torch.no_grad

    with context():
        for batch in loader:
            batch   = _to_device(batch, device)
            spatial = batch["spatial"]
            freq    = batch["frequency"]
            labels  = batch["label"]

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(spatial, freq)
                loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()

            probs = torch.softmax(logits.detach(), dim=1)[:, 1].cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)
            running_loss += loss.item() * labels.size(0)

    n    = len(all_labels)
    loss = running_loss / n
    acc  = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float("nan")

    return {"loss": loss, "acc": acc, "auc": auc}


# ── Training entry point ──────────────────────────────────────────────────────

def train(
    root: str | Path,
    epochs: int          = 10,
    warmup_epochs: int   = 3,
    batch_size: int      = 32,
    img_size: int        = 224,
    lr: float            = 3e-4,
    weight_decay: float  = 1e-4,
    num_workers: int     = 4,
    freeze_layers: int   = 3,
    checkpoint_dir: str  = "checkpoints",
    device_str: str      = "auto",
    resume: bool         = False,
) -> None:
    """
    Full training pipeline with early stopping (patience=7) on val AUC.

    Args:
        resume: If True and checkpoints/best_model.pt exists, resume training
                from the saved epoch instead of starting from scratch.
    """

    # ── Seed ───────────────────────────────────────────────────────────────
    set_seed(42)

    # ── Device ─────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"\n{'='*60}")
    print(f"  Deepfake Classifier — training on {device}")
    print(f"{'='*60}\n")

    # ── Data ───────────────────────────────────────────────────────────────
    loaders = build_dataloaders(
        root=root, img_size=img_size,
        batch_size=batch_size, num_workers=num_workers,
    )

    # ── Model ──────────────────────────────────────────────────────────────
    model = DeepfakeClassifier(
        backbone_name="efficientnet_b4",
        pretrained=True,
        freeze_layers=freeze_layers,
    ).to(device)

    params = count_parameters(model)
    print(f"\nModel parameters: {params['total']:,} total | "
          f"{params['trainable']:,} trainable | {params['frozen']:,} frozen\n")

    # ── Loss, optimiser, scheduler ─────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    scheduler = OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=len(loaders["train"]),
        epochs=epochs,
        pct_start=warmup_epochs / epochs,
    )

    # ── Checkpoint directory ────────────────────────────────────────────────
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best_model.pt"

    # ── Training loop ──────────────────────────────────────────────────────
    best_auc     = 0.0
    patience     = 7
    patience_cnt = 0
    history      = {"train": [], "val": []}
    start_epoch  = 1

    # ── Resume from checkpoint ─────────────────────────────────────────────
    if resume and best_ckpt.exists():
        print(f"  [resume] Loading checkpoint: {best_ckpt}")
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        best_auc    = ckpt.get("best_auc", 0.0)
        start_epoch = ckpt.get("epoch", 0) + 1
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        print(f"  [resume] Resuming from epoch {start_epoch} (best val AUC so far: {best_auc:.4f})")
    elif resume and not best_ckpt.exists():
        print("  [resume] No checkpoint found — starting fresh.")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # Unfreeze backbone after warm-up
        if epoch == warmup_epochs + 1:
            model.unfreeze_all()
            # Re-create optimiser to include newly unfrozen params
            optimizer = AdamW(model.parameters(), lr=lr / 10, weight_decay=weight_decay)
            scheduler = OneCycleLR(
                optimizer, max_lr=lr / 10,
                steps_per_epoch=len(loaders["train"]),
                epochs=epochs - epoch + 1,
                pct_start=0.1,
            )
            print(f"  [epoch {epoch}] Unfroze all backbone layers — fine-tuning at lr={lr/10:.2e}")

        train_m = run_epoch(model, loaders["train"], criterion, optimizer, scheduler, device, "train", scaler)
        val_m   = run_epoch(model, loaders["val"],   criterion, None,      None,      device, "val",   scaler)

        history["train"].append(train_m)
        history["val"].append(val_m)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train loss={train_m['loss']:.4f}  acc={train_m['acc']:.4f}  auc={train_m['auc']:.4f} | "
            f"val   loss={val_m['loss']:.4f}  acc={val_m['acc']:.4f}  auc={val_m['auc']:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Save best
        if val_m["auc"] > best_auc:
            best_auc  = val_m["auc"]
            patience_cnt = 0
            torch.save({
                "epoch"     : epoch,
                "state_dict": model.state_dict(),
                "optimizer" : optimizer.state_dict(),
                "scaler"    : scaler.state_dict(),
                "best_auc"  : best_auc,
                "cfg"       : {"img_size": img_size, "backbone": "efficientnet_b4"},
            }, best_ckpt)
            print(f"  ✓ New best saved (val AUC={best_auc:.4f}) → {best_ckpt}")
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"\n  Early stopping triggered after {epoch} epochs (no improvement for {patience} epochs).")
                break

    # ── Training curves plot ───────────────────────────────────────────────
    plot_training_history(history, save_path=Path(checkpoint_dir) / "training_history.png")

    # ── Final test evaluation ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Loading best checkpoint: {best_ckpt}")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for batch in loaders["test"]:
            batch   = _to_device(batch, device)
            probs   = model.predict_proba(batch["spatial"], batch["frequency"])[:, 1].cpu().numpy()
            preds   = (probs >= 0.5).astype(int)
            all_labels.extend(batch["label"].cpu().numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)

    print("\n── Test Set Results ──────────────────────────────────────")
    print(classification_report(all_labels, all_preds, target_names=["real", "fake"]))
    print(f"ROC-AUC : {roc_auc_score(all_labels, all_probs):.4f}")
    print(f"Confusion matrix:\n{confusion_matrix(all_labels, all_preds)}")
    print(f"{'='*60}\n")

    # ── Result plots ───────────────────────────────────────────────────────
    plot_roc_curve(
        all_labels, all_probs,
        save_path=Path(checkpoint_dir) / "roc_curve.png"
    )
    plot_confusion_matrix(
        all_labels, all_preds,
        save_path=Path(checkpoint_dir) / "confusion_matrix.png"
    )


# ── Inference helper ──────────────────────────────────────────────────────────

def load_model(checkpoint_path: str | Path, device_str: str = "auto") -> tuple[DeepfakeClassifier, torch.device]:
    """Load a saved checkpoint. Returns (model, device)."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = DeepfakeClassifier(
        backbone_name=ckpt["cfg"].get("backbone", "efficientnet_b4"),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, device
