import torch
import numpy as np

# Load the trained actor
model_path = './onpolicy/scripts/results/mujoco/Reacher-v4/ours/Mujoco_Reacher_test/wandb/offline-run-20251005_155204-p4mhsxqc/files/actor.pt'

actor_weights = torch.load(model_path, map_location='cpu')

print("✓ Model loaded successfully!")
print(f"\nModel contains {len(actor_weights)} parameter tensors:")
for key in actor_weights.keys():
    print(f"  - {key}: {actor_weights[key].shape}")

