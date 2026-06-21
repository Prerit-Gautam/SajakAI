"""
Deepfake Image Classifier — Entry Point

Usage:
    # Train (default settings)
    python main.py

    # Custom run
    python main.py --epochs 50 --batch-size 16 --img-size 300 --lr 1e-4

    # Force CPU
    python main.py --device cpu
"""

import argparse
from pathlib import Path

from src.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a dual-branch deepfake image classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--root",           type=str,   default=".",       help="Project root (contains fake/ and real/)")
    p.add_argument("--epochs",         type=int,   default=10,        help="Max training epochs")
    p.add_argument("--warmup-epochs",  type=int,   default=3,         help="Epochs to keep backbone frozen")
    p.add_argument("--batch-size",     type=int,   default=32,        help="Batch size")
    p.add_argument("--img-size",       type=int,   default=224,       help="Input image resolution")
    p.add_argument("--lr",             type=float, default=3e-4,      help="Peak learning rate")
    p.add_argument("--weight-decay",   type=float, default=1e-4,      help="AdamW weight decay")
    p.add_argument("--num-workers",    type=int,   default=4,         help="DataLoader worker threads")
    p.add_argument("--freeze-layers",  type=int,   default=3,         help="Backbone blocks to freeze initially")
    p.add_argument("--checkpoint-dir", type=str,   default="checkpoints", help="Where to save checkpoints")
    p.add_argument("--device",         type=str,   default="auto",    help="cuda | cpu | auto")
    p.add_argument("--resume",         action="store_true",           help="Resume training from checkpoints/best_model.pt")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        root           = Path(args.root),
        epochs         = args.epochs,
        warmup_epochs  = args.warmup_epochs,
        batch_size     = args.batch_size,
        img_size       = args.img_size,
        lr             = args.lr,
        weight_decay   = args.weight_decay,
        num_workers    = args.num_workers,
        freeze_layers  = args.freeze_layers,
        checkpoint_dir = args.checkpoint_dir,
        device_str     = args.device,
        resume         = args.resume,
    )
