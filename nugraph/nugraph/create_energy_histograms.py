"""
Create three-panel energy histogram: True, Predicted, and Validated Michel energies
"""
import torch
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

ADC_TO_MEV = 0.00580717

model = NuGraph3.load_from_checkpoint(
    'improved_training_outputs/baseline_v3_new_instance_arch/checkpoints/last.ckpt',
    map_location='cpu'
)
nudata = H5DataModule('/nugraph/NG2-paper.gnn.h5', batch_size=1, model=NuGraph3)
model.eval()

# Storage for energies
true_michel_energies = []      # Ground truth Michel particles
predicted_michel_energies = []  # Predicted instances with Michel
validated_michel_energies = []  # Instances where prediction matches truth

print("Analyzing 100 batches...")

with torch.no_grad():
    for batch_idx, batch in enumerate(nudata.val_dataloader()):
        if batch_idx >= 100:
            break
        
        raw_x = batch.get_node_store('hit').x.clone()
        
        # Fix batch
        for node_type in batch.node_types:
            node_store = batch.get_node_store(node_type)
            if node_type == 'sp':
                if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                    node_store.x = torch.zeros(node_store.num_nodes, 16)
        
        model(batch)
        
        hit = batch.get_node_store('hit')
        y_true = hit.y_semantic
        x_pred = hit.x_semantic.argmax(dim=1)
        
        # 1. TRUE MICHEL ENERGIES (from ground truth particles)
        edge_type = ('hit', 'cluster-truth', 'particle-truth')
        if edge_type in batch.edge_types:
            hit_to_particle = batch[edge_type].edge_index
            hit_indices = hit_to_particle[0]
            particle_indices = hit_to_particle[1]
            
            for particle_id in torch.unique(particle_indices):
                particle_mask = particle_indices == particle_id
                particle_hits = hit_indices[particle_mask]
                hit_semantics = y_true[particle_hits]
                michel_mask = hit_semantics == 3
                
                if michel_mask.any():
                    michel_charges = raw_x[particle_hits[michel_mask], 2]
                    energy = (michel_charges.sum() * ADC_TO_MEV).item()
                    true_michel_energies.append(energy)
        
        # 2. PREDICTED MICHEL ENERGIES (from predicted instances)
        edge_type2 = ('hit', 'cluster', 'particle')
        if edge_type2 in batch.edge_types:
            pred_edge_index = batch[edge_type2].edge_index
            pred_hit_indices = pred_edge_index[0]
            pred_instance_indices = pred_edge_index[1]
            
            for instance_id in torch.unique(pred_instance_indices):
                instance_mask = pred_instance_indices == instance_id
                instance_hits = pred_hit_indices[instance_mask]
                
                instance_pred = x_pred[instance_hits]
                instance_true = y_true[instance_hits]
                
                # Check if instance has predicted Michel
                pred_michel_mask = instance_pred == 3
                if pred_michel_mask.any():
                    pred_michel_charges = raw_x[instance_hits[pred_michel_mask], 2]
                    pred_energy = (pred_michel_charges.sum() * ADC_TO_MEV).item()
                    predicted_michel_energies.append(pred_energy)
                    
                    # 3. VALIDATED: both has true Michel AND predicted Michel
                    true_michel_mask = instance_true == 3
                    if true_michel_mask.any():
                        # Instance correctly identified Michel
                        true_michel_charges = raw_x[instance_hits[true_michel_mask], 2]
                        validated_energy = (true_michel_charges.sum() * ADC_TO_MEV).item()
                        validated_michel_energies.append(validated_energy)

print(f"\nCollected:")
print(f"  True Michel particles: {len(true_michel_energies)}")
print(f"  Predicted Michel instances: {len(predicted_michel_energies)}")
print(f"  Validated Michel instances: {len(validated_michel_energies)}")

# Create three-panel histogram
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel 1: True Michel
ax = axes[0]
if true_michel_energies:
    ax.hist(true_michel_energies, bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(np.mean(true_michel_energies), color='red', linestyle='--', 
               label=f'Mean: {np.mean(true_michel_energies):.1f} MeV')
    ax.axvline(40, color='green', linestyle=':', linewidth=2, label='Expected: 40 MeV')
ax.set_xlabel('Energy (MeV)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title(f'True Michel Particles (Ground Truth)\n{len(true_michel_energies)} particles', 
             fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 2: Predicted Michel
ax = axes[1]
if predicted_michel_energies:
    ax.hist(predicted_michel_energies, bins=30, alpha=0.7, color='orange', edgecolor='black')
    ax.axvline(np.mean(predicted_michel_energies), color='red', linestyle='--',
               label=f'Mean: {np.mean(predicted_michel_energies):.1f} MeV')
    ax.axvline(40, color='green', linestyle=':', linewidth=2, label='Expected: 40 MeV')
ax.set_xlabel('Energy (MeV)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title(f'Predicted Michel Instances\n{len(predicted_michel_energies)} instances', 
             fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Panel 3: Validated Michel
ax = axes[2]
if validated_michel_energies:
    ax.hist(validated_michel_energies, bins=30, alpha=0.7, color='green', edgecolor='black')
    ax.axvline(np.mean(validated_michel_energies), color='red', linestyle='--',
               label=f'Mean: {np.mean(validated_michel_energies):.1f} MeV')
    ax.axvline(40, color='green', linestyle=':', linewidth=2, label='Expected: 40 MeV')
ax.set_xlabel('Energy (MeV)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title(f'Validated Michel Instances\n(True + Predicted overlap)\n{len(validated_michel_energies)} instances', 
             fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle('Michel Electron Energy Distributions - Baseline Model', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()

# Save
output_dir = Path('analysis_results/baseline_v3_complete')
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / 'michel_energy_three_panel.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✓ Saved to {output_path}")

# Print statistics
print(f"\n{'='*70}")
print("ENERGY STATISTICS:")
print(f"{'='*70}")
if true_michel_energies:
    print(f"TRUE Michel (ground truth particles):")
    print(f"  Mean: {np.mean(true_michel_energies):.2f} ± {np.std(true_michel_energies):.2f} MeV")
    print(f"  Median: {np.median(true_michel_energies):.2f} MeV")
if predicted_michel_energies:
    print(f"\nPREDICTED Michel (model instances):")
    print(f"  Mean: {np.mean(predicted_michel_energies):.2f} ± {np.std(predicted_michel_energies):.2f} MeV")
    print(f"  Median: {np.median(predicted_michel_energies):.2f} MeV")
if validated_michel_energies:
    print(f"\nVALIDATED Michel (correct predictions):")
    print(f"  Mean: {np.mean(validated_michel_energies):.2f} ± {np.std(validated_michel_energies):.2f} MeV")
    print(f"  Median: {np.median(validated_michel_energies):.2f} MeV")
print(f"{'='*70}")

