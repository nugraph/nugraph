#!/usr/bin/env python3
import torch
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

# Color scheme matching your previous displays
SEMANTIC_COLORS = {
    0: '#1f77b4',  # MIP - blue
    1: '#ff7f0e',  # HIP - orange  
    2: '#2ca02c',  # Shower - green
    3: '#ff69b4',  # Michel - pink
    4: '#9467bd',  # Diffuse - purple
}

SEMANTIC_NAMES = {
    0: 'MIP',
    1: 'HIP',
    2: 'Shower', 
    3: 'Michel',
    4: 'Diffuse',
}

# Load model
model = NuGraph3.load_from_checkpoint(
    '/home/msingh1/nugraph/nugraph/nugraph/improved_training_outputs/baseline_v3_new_instance_arch/checkpoints/last.ckpt',
    map_location='cpu'
)
nudata = H5DataModule('/nugraph/NG2-paper.gnn.h5', batch_size=1, model=NuGraph3)
model.eval()

outdir = Path.home() / 'event_displays_new_arch'
outdir.mkdir(exist_ok=True)

# Create iterator
val_loader = iter(nudata.val_dataloader())

event_idx = 0
# Loop until dataloader is exhausted
while True:
    try:
        batch = next(val_loader)
    except StopIteration:
        print(f"\nDataloader exhausted after {event_idx} events")
        break
    
    with torch.no_grad():
        model(batch, stage='val')
    
    # Get data
    hit = batch.get_node_store('hit')
    pos = hit.pos.numpy()
    y_semantic = hit.y_semantic.numpy()
    x_semantic = hit.x_semantic.argmax(dim=1).numpy()
    y_i = batch.y_i().numpy()
    x_i = batch.x_i().numpy()
    
    # Get metadata
    md = batch['metadata']
    run, subrun, event = md.run.item(), md.subrun.item(), md.event.item()
    tag = f'r{run}_sr{subrun}_evt{event}'
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # True Semantic
    ax = axes[0, 0]
    for sem_class in np.unique(y_semantic):
        if sem_class >= 0:
            mask = y_semantic == sem_class
            ax.scatter(pos[mask, 0], pos[mask, 1], 
                      c=SEMANTIC_COLORS.get(sem_class, 'gray'),
                      s=2, alpha=0.7, label=SEMANTIC_NAMES.get(sem_class, f'Class {sem_class}'))
    ax.set_title(f'{tag}: True Semantic Labels', fontsize=16, fontweight='bold')
    ax.set_xlabel('Wire', fontsize=12)
    ax.set_ylabel('Time', fontsize=12)
    ax.legend(markerscale=3)
    ax.grid(True, alpha=0.3)
    
    # Predicted Semantic
    ax = axes[0, 1]
    for sem_class in np.unique(x_semantic):
        if sem_class >= 0:
            mask = x_semantic == sem_class
            ax.scatter(pos[mask, 0], pos[mask, 1],
                      c=SEMANTIC_COLORS.get(sem_class, 'gray'),
                      s=2, alpha=0.7, label=SEMANTIC_NAMES.get(sem_class, f'Class {sem_class}'))
    ax.set_title(f'{tag}: Predicted Semantic Labels', fontsize=16, fontweight='bold')
    ax.set_xlabel('Wire', fontsize=12)
    ax.set_ylabel('Time', fontsize=12)
    ax.legend(markerscale=3)
    ax.grid(True, alpha=0.3)
    
    # True Instances
    ax = axes[1, 0]
    unique_true = [p for p in np.unique(y_i) if p >= 0]
    n_true = len(unique_true)
    colors = plt.cm.tab20(np.linspace(0, 1, max(n_true, 1)))
    for i, particle_id in enumerate(unique_true):
        mask = y_i == particle_id
        ax.scatter(pos[mask, 0], pos[mask, 1],
                  c=[colors[i]], s=2, alpha=0.7, label=f'Particle {particle_id}')
    ax.set_title(f'{tag}: True Instances ({n_true} particles)', fontsize=16, fontweight='bold')
    ax.set_xlabel('Wire', fontsize=12)
    ax.set_ylabel('Time', fontsize=12)
    if n_true <= 10:
        ax.legend(markerscale=3)
    ax.grid(True, alpha=0.3)
    
    # Predicted Instances
    ax = axes[1, 1]
    unique_pred = [p for p in np.unique(x_i) if p >= 0]
    n_pred = len(unique_pred)
    colors = plt.cm.tab20(np.linspace(0, 1, max(n_pred, 1)))
    for i, particle_id in enumerate(unique_pred):
        mask = x_i == particle_id
        ax.scatter(pos[mask, 0], pos[mask, 1],
                  c=[colors[i]], s=2, alpha=0.7, label=f'Particle {particle_id}')
    ax.set_title(f'{tag}: Predicted Instances ({n_pred} particle{"s" if n_pred != 1 else ""})', 
                fontsize=16, fontweight='bold', color='red' if n_pred == 1 else 'black')
    ax.set_xlabel('Wire', fontsize=12)
    ax.set_ylabel('Time', fontsize=12)
    if n_pred <= 10:
        ax.legend(markerscale=3)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_file = outdir / f'{tag}_display.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Event {event_idx} ({tag}): True={n_true}, Pred={n_pred}")
    event_idx += 1

print(f"\n✓ Generated {event_idx} event displays in {outdir}")

