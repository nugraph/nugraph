"""
Verify the semantic/instance labeling inconsistency claim
"""
import torch
import sys
sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

nudata = H5DataModule('/nugraph/uboone-opendata-19be46d8.gnn.h5', batch_size=1, model=NuGraph3)

MICHEL_CLASS_IDX = 5

# Analyze first event with Michel
for batch_idx, batch in enumerate(nudata.val_dataloader()):
    
    if batch_idx > 200:
        break
    
    hit = batch.get_node_store('hit')
    y_semantic = hit.y_semantic
    
    # Check if has Michel
    if not (y_semantic == MICHEL_CLASS_IDX).any():
        continue
    
    print(f"\n{'='*80}")
    print(f"BATCH {batch_idx} - Event with Michel electrons")
    print(f"{'='*80}")
    
    # Get true instances
    edge_type = ('hit', 'cluster-truth', 'particle-truth')
    if edge_type not in batch.edge_types:
        continue
    
    edge_index = batch[edge_type].edge_index
    hit_indices = edge_index[0].cpu().numpy()
    particle_indices = edge_index[1].cpu().numpy()
    
    # For each particle, check its semantic composition
    unique_particles = set(particle_indices)
    
    print(f"\nTotal hits in event: {len(y_semantic)}")
    print(f"Hits in instance ground truth: {len(set(hit_indices))}")
    print(f"Number of ground truth particles: {len(unique_particles)}")
    
    print(f"\nParticle composition:")
    for particle_id in sorted(unique_particles):
        particle_mask = particle_indices == particle_id
        particle_hit_ids = hit_indices[particle_mask]
        
        # Get semantic labels for these hits
        semantic_labels = y_semantic[particle_hit_ids].cpu().numpy()
        
        # Count each semantic class
        from collections import Counter
        label_counts = Counter(semantic_labels[semantic_labels >= 0])  # Exclude -1
        
        print(f"\n  Particle {particle_id}:")
        print(f"    Total hits: {len(particle_hit_ids)}")
        print(f"    Semantic composition:")
        for label, count in sorted(label_counts.items()):
            class_names = ['pion', 'muon', 'kaon', 'hadron', 'shower', 'michel', 'diffuse']
            print(f"      {class_names[label]:8s}: {count:4d} hits ({100*count/len(particle_hit_ids):.1f}%)")
        
        # Check if this particle has multiple semantic types with significant fractions
        if len(label_counts) > 1:
            max_fraction = max(label_counts.values()) / len(particle_hit_ids)
            if max_fraction < 0.95:  # Not dominated by one class
                print(f"    ⚠️  MIXED PARTICLE: No single semantic class dominates (max {100*max_fraction:.1f}%)")
    
    # Only show first event with Michel
    break

