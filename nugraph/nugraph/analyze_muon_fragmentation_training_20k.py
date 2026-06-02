"""
Muon fragmentation analysis on TRAINING set (20,000 batches) with 10% threshold
"""
import torch
import sys
import json
from pathlib import Path
from collections import Counter, defaultdict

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
FRAG_THRESHOLD = 0.10  # 10% threshold
MAX_BATCHES = 20000

fragmentation_stats = {
    'total_true_muon_particles': 0,
    'total_instances_used': 0,
    'fragmentation_ratios': [],
    'secondary_cluster_purities': [],
    'secondary_cluster_fractions': []
}

print(f"Analyzing muon fragmentation on TRAINING set ({MAX_BATCHES} batches, 10% threshold)...")

with torch.no_grad():
    for batch_idx, batch in enumerate(nudata.train_dataloader()):
        
        if batch_idx >= MAX_BATCHES:
            break
        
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
                total_muon_hits = (particle_semantics == MUON_CLASS_IDX).sum().item()
                
                if total_muon_hits > len(particle_hits) * 0.5:
                    
                    instance_to_muon_hits = defaultdict(int)
                    instance_to_total_hits = defaultdict(int)
                    
                    for true_hit in particle_hits:
                        pred_mask = pred_hit_indices == true_hit
                        if torch.any(pred_mask):
                            assigned_instance = pred_instance_indices[pred_mask][0].item()
                            instance_to_total_hits[assigned_instance] += 1
                            
                            if y_true[true_hit] == MUON_CLASS_IDX:
                                instance_to_muon_hits[assigned_instance] += 1
                    
                    if len(instance_to_muon_hits) == 0:
                        continue
                    
                    significant_instances = []
                    for instance_id, muon_hit_count in instance_to_muon_hits.items():
                        fraction = muon_hit_count / total_muon_hits
                        if fraction >= FRAG_THRESHOLD:
                            significant_instances.append(instance_id)
                            
                            if len(significant_instances) > 1:
                                total_cluster_hits = instance_to_total_hits[instance_id]
                                purity = muon_hit_count / total_cluster_hits
                                fragmentation_stats['secondary_cluster_purities'].append(purity)
                                fragmentation_stats['secondary_cluster_fractions'].append(fraction)
                    
                    num_instances = len(significant_instances)
                    fragmentation_stats['total_true_muon_particles'] += 1
                    fragmentation_stats['total_instances_used'] += num_instances
                    fragmentation_stats['fragmentation_ratios'].append(num_instances)
            
            if (batch_idx + 1) % 1000 == 0:
                print(f"Processed {batch_idx + 1}/{MAX_BATCHES} batches, found {fragmentation_stats['total_true_muon_particles']} muon particles...")
            
        except Exception as e:
            continue

# Results
total_particles = fragmentation_stats['total_true_muon_particles']
total_instances = fragmentation_stats['total_instances_used']

print(f"\n{'='*80}")
print(f"MUON FRAGMENTATION - TRAINING SET ({MAX_BATCHES} batches, 10% threshold)")
print(f"{'='*80}")
print(f"Total true muon particles: {total_particles:,}")
print(f"Average instances per muon particle: {total_instances/total_particles:.2f}")

dist = Counter(fragmentation_stats['fragmentation_ratios'])

print(f"\nFragmentation distribution:")
print(f"  1 instance:  {dist[1]:,} ({100*dist[1]/total_particles:.1f}%)")
print(f"  2 instances: {dist[2]:,} ({100*dist[2]/total_particles:.1f}%)")
print(f"  3 instances: {dist[3]:,} ({100*dist[3]/total_particles:.1f}%)")
four_plus = sum(count for instances, count in dist.items() if instances >= 4)
print(f"  4+ instances: {four_plus:,} ({100*four_plus/total_particles:.1f}%)")

if fragmentation_stats['secondary_cluster_purities']:
    import numpy as np
    avg_purity = np.mean(fragmentation_stats['secondary_cluster_purities'])
    avg_fraction = np.mean(fragmentation_stats['secondary_cluster_fractions'])
    
    print(f"\nSecondary cluster metrics:")
    print(f"  Average purity (N_muon_hit_cluster/N_hit_cluster): {100*avg_purity:.1f}%")
    print(f"  Average fraction (N_muon_hit_cluster/N_muon_hit_total): {100*avg_fraction:.1f}%")

print(f"\nComparison:")
print(f"  Michel fragmentation (training): 1.48")
print(f"  Muon fragmentation (training, 20k batches): {total_instances/total_particles:.2f}")
print(f"{'='*80}")

