"""
Analyze FULL validation set - for fair comparison with OLD baseline
"""
import torch
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from tqdm import tqdm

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

# Storage
true_michel_energies = []
predicted_michel_energies = []
validated_michel_energies = []
instance_purities_true = []
instance_purities_pred = []

print("Analyzing FULL validation set...")
print("This may take a while...\n")

with torch.no_grad():
    for batch_idx, batch in enumerate(tqdm(nudata.val_dataloader())):
        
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
        
        # 1. TRUE MICHEL ENERGIES (ground truth particles)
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
        
        # 2. PREDICTED MICHEL ENERGIES (model instances)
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
                
                # Predicted Michel
                pred_michel_mask = instance_pred == 3
                if pred_michel_mask.any():
                    pred_michel_charges = raw_x[instance_hits[pred_michel_mask], 2]
                    pred_energy = (pred_michel_charges.sum() * ADC_TO_MEV).item()
                    predicted_michel_energies.append(pred_energy)
                    
                    # Purity (predicted)
                    pred_purity = pred_michel_mask.sum().item() / len(instance_hits)
                    instance_purities_pred.append(pred_purity)
                    
                    # True Michel in this instance
                    true_michel_mask = instance_true == 3
                    if true_michel_mask.any():
                        true_michel_charges = raw_x[instance_hits[true_michel_mask], 2]
                        validated_energy = (true_michel_charges.sum() * ADC_TO_MEV).item()
                        validated_michel_energies.append(validated_energy)
                        
                        # Purity (true)
                        true_purity = true_michel_mask.sum().item() / len(instance_hits)
                        instance_purities_true.append(true_purity)

print(f"\n{'='*80}")
print("FULL VALIDATION SET ANALYSIS - NEW ARCHITECTURE (PR #139)")
print(f"{'='*80}")

print(f"\nINSTANCE COUNTS:")
print(f"  True Michel particles (ground truth): {len(true_michel_energies)}")
print(f"  Predicted Michel instances: {len(predicted_michel_energies)}")
print(f"  Validated Michel instances: {len(validated_michel_energies)}")
print(f"  Over-clustering ratio: {len(predicted_michel_energies)/len(true_michel_energies):.2f}x")
print(f"  Validation rate: {100*len(validated_michel_energies)/len(predicted_michel_energies):.1f}%")

print(f"\nTRUE MICHEL ENERGY (ground truth particles):")
print(f"  Mean: {np.mean(true_michel_energies):.2f} ± {np.std(true_michel_energies):.2f} MeV")
print(f"  Median: {np.median(true_michel_energies):.2f} MeV")
print(f"  Min: {np.min(true_michel_energies):.2f} MeV")
print(f"  Max: {np.max(true_michel_energies):.2f} MeV")
print(f"  Recovery vs 40 MeV: {100*np.mean(true_michel_energies)/40:.1f}%")

print(f"\nPREDICTED MICHEL ENERGY (model instances):")
print(f"  Mean: {np.mean(predicted_michel_energies):.2f} ± {np.std(predicted_michel_energies):.2f} MeV")
print(f"  Median: {np.median(predicted_michel_energies):.2f} MeV")
print(f"  Recovery vs 40 MeV: {100*np.mean(predicted_michel_energies)/40:.1f}%")

print(f"\nVALIDATED MICHEL ENERGY (true + predicted overlap):")
print(f"  Mean: {np.mean(validated_michel_energies):.2f} ± {np.std(validated_michel_energies):.2f} MeV")
print(f"  Median: {np.median(validated_michel_energies):.2f} MeV")
print(f"  Recovery vs 40 MeV: {100*np.mean(validated_michel_energies)/40:.1f}%")

print(f"\nPURITY METRICS:")
print(f"  Mean true purity: {100*np.mean(instance_purities_true):.2f}%")
print(f"  Mean predicted purity: {100*np.mean(instance_purities_pred):.2f}%")

# Purity distribution
purity_bins = {
    'very_high': sum(p >= 0.9 for p in instance_purities_true),
    'high': sum(0.7 <= p < 0.9 for p in instance_purities_true),
    'medium': sum(0.5 <= p < 0.7 for p in instance_purities_true),
    'low': sum(p < 0.5 for p in instance_purities_true)
}
total = len(instance_purities_true)

print(f"  Purity distribution (true labels):")
print(f"    Very high (≥90%): {purity_bins['very_high']} ({100*purity_bins['very_high']/total:.1f}%)")
print(f"    High (70-90%):    {purity_bins['high']} ({100*purity_bins['high']/total:.1f}%)")
print(f"    Medium (50-70%):  {purity_bins['medium']} ({100*purity_bins['medium']/total:.1f}%)")
print(f"    Low (<50%):       {purity_bins['low']} ({100*purity_bins['low']/total:.1f}%)")

print(f"\n{'='*80}")

# Save results
output_dir = Path('analysis_results/baseline_v3_full_validation')
output_dir.mkdir(parents=True, exist_ok=True)

results = {
    'instance_counts': {
        'true_michel_particles': len(true_michel_energies),
        'predicted_instances': len(predicted_michel_energies),
        'validated_instances': len(validated_michel_energies),
    },
    'energy_stats': {
        'true_mean': float(np.mean(true_michel_energies)),
        'true_std': float(np.std(true_michel_energies)),
        'predicted_mean': float(np.mean(predicted_michel_energies)),
        'predicted_std': float(np.std(predicted_michel_energies)),
        'validated_mean': float(np.mean(validated_michel_energies)),
        'validated_std': float(np.std(validated_michel_energies)),
    },
    'purity_stats': {
        'true_mean': float(np.mean(instance_purities_true)),
        'pred_mean': float(np.mean(instance_purities_pred)),
        'purity_distribution': purity_bins
    }
}

with open(output_dir / 'full_validation_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Saved to {output_dir}/full_validation_results.json")

