"""
model.py — Dual-branch deepfake classifier.

Architecture:
    ┌─────────────────────────────────────┐
    │  Spatial branch: EfficientNet-B4    │  (3, H, W)  → 1792-d feature vector
    │  Frequency branch: small CNN        │  (1, H, W)  → 256-d feature vector
    └────────────┬────────────────────────┘
                 │  concat → 2048-d
                 ▼
          BatchNorm1d
          Linear(2048, 512)  + GELU + Dropout(0.4)
          Linear(512,  2)    → logits  (real / fake)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm


# ── Frequency (FFT) CNN branch ────────────────────────────────────────────────

class FrequencyBranch(nn.Module):
    """
    Lightweight CNN operating on the log-magnitude FFT spectrum (1 channel).
    Outputs a 256-d feature vector.
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),           # H/2, W/2

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),           # H/4, W/4

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),           # H/8, W/8

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),   # (256, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)   # (B, 256)


# ── Fusion head ───────────────────────────────────────────────────────────────

class FusionHead(nn.Module):
    """MLP that fuses spatial + frequency features."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, num_classes: int = 2, dropout: float = 0.4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Full ensemble model ───────────────────────────────────────────────────────

class DeepfakeClassifier(nn.Module):
    """
    Dual-branch deepfake classifier.

    Args:
        backbone_name : timm model name for the spatial branch.
        pretrained    : load ImageNet pre-trained weights.
        freeze_layers : number of early blocks to freeze (0 = train all).
        num_classes   : output classes (2 for binary).
        dropout       : dropout rate in the fusion head.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b4",
        pretrained: bool = True,
        freeze_layers: int = 0,
        num_classes: int = 2,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        # ── Spatial branch ──────────────────────────────────────────────────
        self.spatial_branch = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,        # remove classification head → raw features
        )
        spatial_dim = self.spatial_branch.num_features  # e.g. 1792 for B4

        # Optionally freeze the first N blocks (useful early in fine-tuning)
        if freeze_layers > 0:
            self._freeze_early_blocks(freeze_layers)

        # ── Frequency branch ────────────────────────────────────────────────
        self.freq_branch = FrequencyBranch()
        freq_dim = 256

        # ── Fusion head ─────────────────────────────────────────────────────
        self.head = FusionHead(
            in_dim=spatial_dim + freq_dim,
            hidden_dim=512,
            num_classes=num_classes,
            dropout=dropout,
        )

    # ── Internal helpers ───────────────────────────────────────────────────

    def _freeze_early_blocks(self, n: int) -> None:
        """Freeze the first `n` child modules of the spatial backbone."""
        children = list(self.spatial_branch.children())
        for child in children[:n]:
            for param in child.parameters():
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze every parameter (call after warm-up epochs)."""
        for param in self.parameters():
            param.requires_grad = True

    # ── Forward ────────────────────────────────────────────────────────────

    def forward(self, spatial: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spatial   : (B, 3, H, W) spatial image tensor.
            frequency : (B, 1, H, W) log-FFT spectrum tensor.

        Returns:
            logits    : (B, 2) raw (pre-softmax) class scores.
        """
        f_spatial = self.spatial_branch(spatial)          # (B, 1792)
        f_freq    = self.freq_branch(frequency)            # (B, 256)
        fused     = torch.cat([f_spatial, f_freq], dim=1) # (B, 2048)
        return self.head(fused)                            # (B, 2)

    @torch.no_grad()
    def predict_proba(self, spatial: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        """Returns (B, 2) softmax probabilities."""
        self.eval()
        logits = self(spatial, frequency)
        return torch.softmax(logits, dim=1)

    @torch.no_grad()
    def predict(self, spatial: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        """Returns (B,) predicted class indices (0=real, 1=fake)."""
        return self.predict_proba(spatial, frequency).argmax(dim=1)


# ── Utility: model summary ────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict[str, int]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
