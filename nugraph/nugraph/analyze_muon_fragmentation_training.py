"""
Compute muon fragmentation on TRAINING set (to match Michel analysis)
"""
import torch
import sys
sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

model = NuGraph3.load_from_checkpoint(
    'improved_training_outputs/baseline_v5_uboone_pr145/checkpoints/last.ckpt',
    map_location='cpu'
)

nudata = H5DataModule('/nugraph/uboone-opendata-19be46d8.gnn.h5', batch_size=1, model=NuGraph3)
nudata.num_workers = 0
model.eval()

MUON_CLASS_IDX = 1

fragmentation_stats = {
    'total_true_muon_particles': 0,
    'total_instances_used': 0,
    'fragmentation_ratios': []
}

print("Analyzing muon fragmentation on TRAINING set...")
print("(This matches the Michel fragmentation analysis methodology)")

with torch.no_grad():
    for batch_idx, batch in enumerate(nudata.train_dataloader()):  # TRAINING SET
        
        try:
            for node_type in batch.node_types:
                node_store = batch.get_node_store(node_type)
                if node_type == 'sp':
                    if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                        node_store.x = torch.zeros(node_store.num_nodes, 16)
            
            edge_type_truth = ('hit', 'cluster-truth', 'particle-truth')
            if edge_type_truth not in batch.edge_types:
                continue
            
            model(batch)
            
            hit = batch.get_node_store('hit')
            y_true = hit.y_semantic
            
            true_edges = batch[edge_type_truth].edge_index
            true_hit_indices = true_edges[0]
            true_particle_indices = true_edges[1]
            
            edge_type_pred = ('hit', 'cluster', 'particle')
            if edge_type_pred not in batch.edge_types:
                continue
            
            pred_edges = batch[edge_type_pred].edge_index
            pred_hit_indices = pred_edges[0]
            pred_instance_indices = pred_edges[1]
            
            unique_particles = torch.unique(true_particle_indices)
            
            for particle_id in unique_particles:
                particle_mask = true_particle_indices == particle_id
                particle_hits = true_hit_indices[particle_mask]
                
                particle_semantics = y_true[particle_hits]
                muon_hits = (particle_semantics == MUON_CLASS_IDX).sum().item()
                
                # Consider it a muon particle if >50% of hits are muon
                if muon_hits > len(particle_hits) * 0.5:
                    instance_assignments = []
                    for true_hit in particle_hits:
                        pred_mask = pred_hit_indices == true_hit
                        if torch.any(pred_mask):
                            assigned_instance = pred_instance_indices[pred_mask][0]
                            instance_assignments.append(assigned_instance.item())
                    
                    if len(instance_assignments) > 0:
                        num_instances = len(set(instance_assignments))
                        fragmentation_stats['total_true_muon_particles'] += 1
                        fragmentation_stats['total_instances_used'] += num_instances
                        fragmentation_stats['fragmentation_ratios'].append(num_instances)
            
            # Progress update every 10000 batches
            if (batch_idx + 1) % 10000 == 0:
                print(f"Processed {batch_idx + 1} batches, found {fragmentation_stats['total_true_muon_particles']} muon particles so far...")
            
        except Exception as e:
            continue

# Calculate statistics
total_particles = fragmentation_stats['total_true_muon_particles']
total_instances = fragmentation_stats['total_instances_used']

print(f"\n{'='*80}")
print("MUON FRAGMENTATION ANALYSIS - TRAINING SET")
print(f"{'='*80}")
print(f"Total true muon particles: {total_particles:,}")
print(f"Average instances per muon particle: {total_instances/total_particles:.2f}")
print(f"Perfect clustering would be: 1.0")

# Distribution
from collections import Counter
dist = Counter(fragmentation_stats['fragmentation_ratios'])

print(f"\nFragmentation distribution:")
print(f"  1 instance:  {dist[1]:,} ({100*dist[1]/total_particles:.1f}%)")
print(f"  2 instances: {dist[2]:,} ({100*dist[2]/total_particles:.1f}%)")
print(f"  3 instances: {dist[3]:,} ({100*dist[3]/total_particles:.1f}%)")
four_plus = sum(count for instances, count in dist.items() if instances >= 4)
print(f"  4+ instances: {four_plus:,} ({100*four_plus/total_particles:.1f}%)")

print(f"\nComparison (both on TRAINING set):")
print(f"  Michel fragmentation: 1.48")
print(f"  Muon fragmentation:   {total_instances/total_particles:.2f}")
print(f"{'='*80}")

# Save results
import json
from pathlib import Path

results = {
    'dataset': 'training',
    'total_true_muon_particles': total_particles,
    'average_instances_per_particle': total_instances/total_particles,
    'fragmentation_distribution': {
        '1_instance': dist[1],
        '2_instances': dist[2],
        '3_instances': dist[3],
        '4+_instances': four_plus
    }
}

output_dir = Path('improved_training_outputs/baseline_v5_uboone_pr145')
with open(output_dir / 'muon_fragmentation_training.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {output_dir / 'muon_fragmentation_training.json'}")

