"""
infer.py — Single-image or batch inference using a trained checkpoint.

Usage:
    # Single image
    python infer.py --image path/to/photo.jpg

    # Folder of images
    python infer.py --folder path/to/images/ --output results.csv

    # Specify checkpoint
    python infer.py --image photo.jpg --checkpoint checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from src.dataset import build_val_transform, compute_fft_magnitude
from src.train  import load_model


# ── Inference core ────────────────────────────────────────────────────────────

def predict_image(
    image_path: str | Path,
    model: torch.nn.Module,
    device: torch.device,
    img_size: int = 224,
    threshold: float = 0.50,
) -> dict:
    """
    Run inference on a single image file.

    Returns:
        {
            "path"      : str,
            "label"     : "FAKE" | "REAL",
            "confidence": float,           # probability of the predicted class
            "fake_prob" : float,           # raw fake-class probability
        }
    """
    transform = build_val_transform(img_size)
    img       = Image.open(image_path).convert("RGB")
    spatial   = transform(img).unsqueeze(0).to(device)        # (1, 3, H, W)
    frequency = compute_fft_magnitude(spatial.squeeze(0))      # (1, H, W)
    frequency = frequency.unsqueeze(0).to(device)              # (1, 1, H, W)

    with torch.no_grad():
        probs    = model.predict_proba(spatial, frequency)     # (1, 2)
        fake_p   = probs[0, 1].item()
        pred_cls = 1 if fake_p >= threshold else 0
        conf     = fake_p if pred_cls == 1 else (1.0 - fake_p)

    return {
        "path"      : str(image_path),
        "label"     : "FAKE" if pred_cls == 1 else "REAL",
        "confidence": round(conf * 100, 2),
        "fake_prob" : round(fake_p, 6),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run inference with the trained deepfake classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image",  type=str, help="Path to a single image file.")
    g.add_argument("--folder", type=str, help="Path to a folder of images.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    p.add_argument("--img-size",   type=int, default=224)
    p.add_argument("--threshold",  type=float, default=0.50,
                   help="Fake-probability threshold (0–1).")
    p.add_argument("--output", type=str, default=None,
                   help="CSV path to save batch results (folder mode only).")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def main() -> None:
    args  = parse_args()
    model, device = load_model(args.checkpoint, device_str=args.device)

    if args.image:
        result = predict_image(args.image, model, device,
                               img_size=args.img_size, threshold=args.threshold)
        label  = result["label"]
        conf   = result["confidence"]
        fake_p = result["fake_prob"]
        bar    = "█" * int(fake_p * 40) + "░" * (40 - int(fake_p * 40))
        print(f"\n  Image   : {result['path']}")
        print(f"  Result  : {'🔴 FAKE' if label == 'FAKE' else '🟢 REAL'}")
        print(f"  Confidence : {conf:.1f}%")
        print(f"  Fake prob  : [{bar}] {fake_p:.4f}\n")

    else:
        folder  = Path(args.folder)
        images  = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS)
        if not images:
            print(f"No supported images found in {folder}")
            return

        results = []
        for img_path in images:
            r = predict_image(img_path, model, device,
                              img_size=args.img_size, threshold=args.threshold)
            results.append(r)
            print(f"  {'🔴' if r['label']=='FAKE' else '🟢'} {r['label']:4s}  "
                  f"{r['confidence']:6.1f}%  {r['path']}")

        # Summary
        n_fake = sum(1 for r in results if r["label"] == "FAKE")
        n_real = len(results) - n_fake
        print(f"\n  Total: {len(results)} images — FAKE: {n_fake} | REAL: {n_real}")

        if args.output:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["path", "label", "confidence", "fake_prob"])
                writer.writeheader()
                writer.writerows(results)
            print(f"  Results saved → {out}")


if __name__ == "__main__":
    main()
