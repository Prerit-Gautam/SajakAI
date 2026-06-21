"""
dataset.py — Data loading and augmentation pipeline.

Directory layout expected:
    <root>/
        fake/   *.jpg | *.png | ...
        real/   *.jpg | *.png | ...

Each item returned is a dict with:
    "spatial"   : (3, H, W) float tensor, normalised ImageNet stats
    "frequency" : (1, H, W) float tensor, log-magnitude FFT spectrum
    "label"     : 0 (real) | 1 (fake)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

# Allow PIL to load truncated/partially-downloaded image files
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── ImageNet normalisation constants ──────────────────────────────────────────
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ── Augmentation presets ──────────────────────────────────────────────────────

def build_train_transform(img_size: int = 224) -> transforms.Compose:
    """Strong augmentation for training."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])


def build_val_transform(img_size: int = 224) -> transforms.Compose:
    """Deterministic transform for validation / inference."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])


# ── FFT helper ────────────────────────────────────────────────────────────────

def compute_fft_magnitude(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute log-magnitude FFT spectrum of a (C, H, W) tensor.

    Converts to greyscale first, then returns (1, H, W) tensor
    with values in [0, 1] suitable as a CNN input channel.
    """
    # Greyscale: weighted average
    grey = (0.299 * img_tensor[0] + 0.587 * img_tensor[1] + 0.114 * img_tensor[2])  # (H, W)
    f    = torch.fft.fft2(grey)
    f    = torch.fft.fftshift(f)
    mag  = torch.log1p(torch.abs(f))
    # Normalise to [0, 1]
    mag  = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag.unsqueeze(0)  # (1, H, W)


# ── Dataset ───────────────────────────────────────────────────────────────────

class DeepfakeDataset(Dataset):
    """
    Binary dataset: real=0, fake=1.

    Args:
        root        : project root containing `fake/` and `real/` sub-dirs.
        split       : one of "train" | "val" | "test".
        val_frac    : fraction of each class held out for validation.
        test_frac   : fraction of each class held out for test.
        img_size    : spatial resolution fed to the model.
        transform   : override the default transform (optional).
        seed        : random seed for reproducible splits.
    """

    LABEL_MAP = {"real": 0, "fake": 1}

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        val_frac: float = 0.10,
        test_frac: float = 0.10,
        img_size: int = 224,
        transform: Optional[Callable] = None,
        seed: int = 42,
    ) -> None:
        assert split in ("train", "val", "test"), f"Unknown split: {split!r}"
        self.root     = Path(root)
        self.split    = split
        self.img_size = img_size

        # Collect paths
        samples: list[Tuple[Path, int]] = []
        for class_name, label in self.LABEL_MAP.items():
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Expected directory: {class_dir}")
            files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in SUPPORTED_EXTS
            )
            samples.extend((p, label) for p in files)

        # Deterministic split per class
        rng     = np.random.default_rng(seed)
        chosen  = []
        for label in (0, 1):
            cls_samples = [s for s in samples if s[1] == label]
            n           = len(cls_samples)
            idx         = rng.permutation(n)
            
            n_test      = int(n * test_frac) if n > 0 else 0
            n_val       = int(n * val_frac) if n > 0 else 0
            n_train     = n - n_test - n_val if n > 0 else 0
            
            if split == "test":
                actual_test = min(n_test, 500)
                chosen.extend(cls_samples[i] for i in idx[:actual_test])
            elif split == "val":
                chosen.extend(cls_samples[i] for i in idx[n_test: n_test + n_val])
            else:  # train
                actual_train = min(n_train, 1000)
                chosen.extend(cls_samples[i] for i in idx[n_test + n_val: n_test + n_val + actual_train])

        self.samples = chosen
        self.labels  = [s[1] for s in self.samples]

        # Transform
        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = build_train_transform(img_size)
        else:
            self.transform = build_val_transform(img_size)

    # ── Stats helpers ──────────────────────────────────────────────────────

    def class_counts(self) -> dict[str, int]:
        inv = {v: k for k, v in self.LABEL_MAP.items()}
        return {inv[lbl]: self.labels.count(lbl) for lbl in (0, 1)}

    def class_weights(self) -> torch.Tensor:
        """Per-sample weights for WeightedRandomSampler."""
        counts  = [self.labels.count(lbl) for lbl in (0, 1)]
        weights = [1.0 / (c + 1e-8) for c in counts]
        return torch.tensor([weights[lbl] for lbl in self.labels], dtype=torch.float32)

    # ── Dataset protocol ───────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as exc:
            # Gracefully skip corrupt/truncated files — return neighbour instead
            print(f"  [warn] Skipping corrupt image {path}: {exc}")
            return self[max(0, idx - 1)]

        spatial   = self.transform(img)                    # (3, H, W)
        frequency = compute_fft_magnitude(spatial)         # (1, H, W)

        return {
            "spatial"  : spatial,
            "frequency": frequency,
            "label"    : torch.tensor(label, dtype=torch.long),
        }


# ── DataLoader factory ────────────────────────────────────────────────────────

def build_dataloaders(
    root: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """
    Returns {"train": ..., "val": ..., "test": ...} DataLoaders.
    Training uses WeightedRandomSampler to handle class imbalance.
    """
    loaders = {}
    for split in ("train", "val", "test"):
        ds = DeepfakeDataset(
            root=root, split=split,
            val_frac=val_frac, test_frac=test_frac,
            img_size=img_size, seed=seed,
        )
        print(f"[dataset] {split:5s}: {len(ds):5d} samples  {ds.class_counts()}")

        if split == "train":
            sampler = WeightedRandomSampler(
                weights=ds.class_weights(),
                num_samples=len(ds),
                replacement=True,
            )
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, drop_last=True,
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True,
            )

    return loaders
