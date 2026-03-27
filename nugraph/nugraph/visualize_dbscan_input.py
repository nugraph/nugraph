import torch
import sys
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

# Load model and data
model = NuGraph3.load_from_checkpoint(
    'improved_training_outputs/baseline_v3_new_instance_arch/checkpoints/last.ckpt',
    map_location='cpu'
)
nudata = H5DataModule('/nugraph/NG2-paper.gnn.h5', batch_size=1, model=NuGraph3)

model.eval()

# Get one batch
batch = next(iter(nudata.val_dataloader()))

# Run through model
with torch.no_grad():
    model.encoder(batch)
    for _ in range(model.num_iters):
        model.core_net(batch)
    model.semantic_decoder(batch)
    model.filter_decoder(batch)
    
    hit = batch.get_node_store('hit')
    
    # Create mask like instance decoder does
    mask = torch.ones_like(hit.of.squeeze(), dtype=torch.bool)
    if hasattr(hit, "x_filter"):
        mask = mask & (hit.x_filter > 0.5)
    
    # Get coordinates that DBSCAN will see
    ox_for_dbscan = hit.ox[mask].detach().numpy()
    
    print(f"DBSCAN will cluster {ox_for_dbscan.shape[0]} hits in {ox_for_dbscan.shape[1]}D space")
    print(f"Coordinate ranges per dimension:")
    for i in range(ox_for_dbscan.shape[1]):
        print(f"  Dim {i}: [{ox_for_dbscan[:, i].min():.3f}, {ox_for_dbscan[:, i].max():.3f}], std={ox_for_dbscan[:, i].std():.3f}")
    
    # Create 2D scatter plots for first few dimension pairs
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (i, j) in enumerate([(0,1), (2,3), (4,5), (6,7), (0,7), (3,6)]):
        ax = axes[idx]
        ax.scatter(ox_for_dbscan[:, i], ox_for_dbscan[:, j], alpha=0.3, s=1)
        ax.set_xlabel(f'Dimension {i}')
        ax.set_ylabel(f'Dimension {j}')
        ax.set_title(f'Dims {i} vs {j}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    outdir = Path.home() / 'dbscan_visualization'
    outdir.mkdir(exist_ok=True)
    
    plt.savefig(outdir / 'coordinate_scatter.png', dpi=150)
    print(f"\nSaved visualization to {outdir / 'coordinate_scatter.png'}")
    
    # Now run DBSCAN and visualize what it finds
    from cuml import DBSCAN
    dbscan = DBSCAN()
    labels = dbscan.fit_predict(ox_for_dbscan)
    
    unique_labels = np.unique(labels)
    print(f"\nDBSCAN found labels: {unique_labels}")
    print(f"Number of clusters: {len(unique_labels[unique_labels >= 0])}")
    
    # Plot with DBSCAN labels
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (i, j) in enumerate([(0,1), (2,3), (4,5), (6,7), (0,7), (3,6)]):
        ax = axes[idx]
        scatter = ax.scatter(ox_for_dbscan[:, i], ox_for_dbscan[:, j], 
                            c=labels, cmap='tab10', alpha=0.5, s=1)
        ax.set_xlabel(f'Dimension {i}')
        ax.set_ylabel(f'Dimension {j}')
        ax.set_title(f'DBSCAN clusters: Dims {i} vs {j}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(outdir / 'dbscan_clusters.png', dpi=150)
    print(f"Saved DBSCAN visualization to {outdir / 'dbscan_clusters.png'}")

