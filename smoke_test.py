import sys
sys.path.insert(0, '.')

# --- Module imports ---
from src.dataset import DeepfakeDataset, build_dataloaders
from src.model   import DeepfakeClassifier, count_parameters
from src.utils   import set_seed, plot_training_history
print("All src modules imported OK")

# --- Dataset file counts ---
import os
fake_count = len([f for f in os.listdir('fake') if os.path.isfile(os.path.join('fake', f))])
real_count = len([f for f in os.listdir('real') if os.path.isfile(os.path.join('real', f))])
print(f"fake/: {fake_count} files")
print(f"real/: {real_count} files")

# --- Model architecture ---
import torch
model = DeepfakeClassifier(pretrained=False)
params = count_parameters(model)
total     = params['total']
trainable = params['trainable']
print(f"Model params: {total:,} total | {trainable:,} trainable")

# --- Dummy forward pass ---
spatial = torch.randn(2, 3, 224, 224)
freq    = torch.randn(2, 1, 224, 224)
out     = model(spatial, freq)
print(f"Forward pass OK — output shape: {out.shape}")
print("=" * 40)
print("READY TO TRAIN")
