"""
Compute predicted and validated Michel energy for PR #149 (5-class model)
"""
import torch
import sys
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm

sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

ADC_TO_MEV = 0.00580717
MICHEL_CLASS_IDX = 3  # Michel is at index 3 in 5-class scheme (MIP, HIP, shower, michel, diffuse)

model = NuGraph3.load_from_checkpoint(
    'improved_training_outputs/baseline_v6_uboone_particle_loss/checkpoints/last.ckpt',
    map_location='cpu'
)

nudata = H5DataModule('/nugraph/uboone-opendata-19be46d8.gnn.h5', batch_size=1, model=NuGraph3)
nudata.num_workers = 0
model.eval()

# UBoone data has Michel at index 5 (in 7-class scheme)
UBOONE_MICHEL_IDX = 5

true_michel_energies = []
predicted_michel_energies = []
validated_michel_energies = []
instance_purities_true = []
instance_purities_pred = []

batches_processed = 0
batches_skipped = 0

print("Analyzing PR #149 Michel energy...")
print(f"Michel index in 5-class model: {MICHEL_CLASS_IDX}")
print(f"Michel index in 7-class UBoone data: {UBOONE_MICHEL_IDX}")

with torch.no_grad():
    for batch_idx, batch in enumerate(tqdm(nudata.val_dataloader())):
        if batch_idx >= 5000:
            break
        
        try:
            raw_x = batch.get_node_store('hit').x.clone()
            
            for node_type in batch.node_types:
                node_store = batch.get_node_store(node_type)
                if node_type == 'sp':
                    if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                        node_store.x = torch.zeros(node_store.num_nodes, 16)
            
            edge_type_truth = ('hit', 'cluster-truth', 'particle-truth')
            if edge_type_truth not in batch.edge_types:
                batches_skipped += 1
                continue
            
            try:
                model(batch)
            except RuntimeError as e:
                batches_skipped += 1
                continue
            
            batches_processed += 1
            
            hit = batch.get_node_store('hit')
            y_true = hit.y_semantic  # 7-class true labels
            x_pred = hit.x_semantic.argmax(dim=1)  # 5-class predictions
            
            # TRUE MICHEL - use UBoone's 7-class index
            hit_to_particle = batch[edge_type_truth].edge_index
            hit_indices = hit_to_particle[0]
            particle_indices = hit_to_particle[1]
            
            for particle_id in torch.unique(particle_indices):
                particle_mask = particle_indices == particle_id
                particle_hits = hit_indices[particle_mask]
                hit_semantics = y_true[particle_hits]
                michel_mask = hit_semantics == UBOONE_MICHEL_IDX  # 7-class index
                
                if michel_mask.any():
                    michel_charges = raw_x[particle_hits[michel_mask], 2]
                    energy = (michel_charges.sum() * ADC_TO_MEV).item()
                    true_michel_energies.append(energy)
            
            # PREDICTED MICHEL - use 5-class model's index
            edge_type_pred = ('hit', 'cluster', 'particle')
            if edge_type_pred in batch.edge_types:
                pred_edge_index = batch[edge_type_pred].edge_index
                pred_hit_indices = pred_edge_index[0]
                pred_instance_indices = pred_edge_index[1]
                
                for instance_id in torch.unique(pred_instance_indices):
                    instance_mask = pred_instance_indices == instance_id
                    instance_hits = pred_hit_indices[instance_mask]
                    
                    if len(instance_hits) == 0:
                        continue
                    
                    instance_pred = x_pred[instance_hits]  # 5-class predictions
                    instance_true = y_true[instance_hits]  # 7-class true
                    
                    pred_michel_mask = instance_pred == MICHEL_CLASS_IDX  # 5-class michel
                    if pred_michel_mask.any():
                        pred_michel_charges = raw_x[instance_hits[pred_michel_mask], 2]
                        pred_energy = (pred_michel_charges.sum() * ADC_TO_MEV).item()
                        predicted_michel_energies.append(pred_energy)
                        
                        pred_purity = pred_michel_mask.sum().item() / len(instance_hits)
                        instance_purities_pred.append(pred_purity)
                        
                        # Validate using UBoone's 7-class michel index
                        true_michel_mask = instance_true == UBOONE_MICHEL_IDX
                        if true_michel_mask.any():
                            true_michel_charges = raw_x[instance_hits[true_michel_mask], 2]
                            validated_energy = (true_michel_charges.sum() * ADC_TO_MEV).item()
                            validated_michel_energies.append(validated_energy)
                            
                            true_purity = true_michel_mask.sum().item() / len(instance_hits)
                            instance_purities_true.append(true_purity)
            
        except Exception as e:
            batches_skipped += 1
            continue

# Save results
output_dir = Path('analysis_results/baseline_v6_uboone_particle_loss')
output_dir.mkdir(parents=True, exist_ok=True)

purity_bins = {
    'very_high': sum(p >= 0.9 for p in instance_purities_true),
    'high': sum(0.7 <= p < 0.9 for p in instance_purities_true),
    'medium': sum(0.5 <= p < 0.7 for p in instance_purities_true),
    'low': sum(p < 0.5 for p in instance_purities_true)
}

results = {
    'dataset': 'UBoone opendata',
    'pr_version': 'PR #149 (particle-loss, 5-class model)',
    'batches_info': {
        'processed': batches_processed,
        'skipped': batches_skipped,
    },
    'instance_counts': {
        'true_michel_particles': len(true_michel_energies),
        'predicted_instances': len(predicted_michel_energies),
        'validated_instances': len(validated_michel_energies),
    },
    'energy_stats': {
        'true_mean': float(np.mean(true_michel_energies)) if true_michel_energies else 0,
        'true_std': float(np.std(true_michel_energies)) if true_michel_energies else 0,
        'predicted_mean': float(np.mean(predicted_michel_energies)) if predicted_michel_energies else 0,
        'predicted_std': float(np.std(predicted_michel_energies)) if predicted_michel_energies else 0,
        'validated_mean': float(np.mean(validated_michel_energies)) if validated_michel_energies else 0,
        'validated_std': float(np.std(validated_michel_energies)) if validated_michel_energies else 0,
    },
    'purity_stats': {
        'true_mean': float(np.mean(instance_purities_true)) if instance_purities_true else 0,
        'pred_mean': float(np.mean(instance_purities_pred)) if instance_purities_pred else 0,
        'purity_distribution': purity_bins
    }
}

with open(output_dir / 'pr149_michel_energy_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*80}")
print("PR #149 (PARTICLE-LOSS) MICHEL ENERGY ANALYSIS")
print(f"{'='*80}")
print(f"True Michel particles: {len(true_michel_energies)}")
print(f"Predicted instances with Michel: {len(predicted_michel_energies)}")
print(f"Validated instances: {len(validated_michel_energies)}")
print(f"\nEnergy stats:")
print(f"  True Michel:      {results['energy_stats']['true_mean']:.2f} ± {results['energy_stats']['true_std']:.2f} MeV")
print(f"  Predicted Michel: {results['energy_stats']['predicted_mean']:.2f} ± {results['energy_stats']['predicted_std']:.2f} MeV")
print(f"  Validated Michel: {results['energy_stats']['validated_mean']:.2f} ± {results['energy_stats']['validated_std']:.2f} MeV")
print(f"\nPurity stats:")
print(f"  Mean true purity: {100*results['purity_stats']['true_mean']:.2f}%")
print(f"  Mean predicted purity: {100*results['purity_stats']['pred_mean']:.2f}%")
print(f"\nResults saved to {output_dir / 'pr149_michel_energy_results.json'}")
print(f"{'='*80}")

