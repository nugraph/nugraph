"""
Check the specific event from the display (batch 118)
"""
import torch
import sys
sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

nudata = H5DataModule('/nugraph/uboone-opendata-19be46d8.gnn.h5', batch_size=1, model=NuGraph3)

MICHEL_CLASS_IDX = 5

# Go to batch 118
for batch_idx, batch in enumerate(nudata.val_dataloader()):
    
    if batch_idx != 118:
        continue
    
    print(f"\nBATCH 118 - The event from your display")
    print(f"{'='*80}")
    
    hit = batch.get_node_store('hit')
    y_semantic = hit.y_semantic
    
    # Get true instances
    edge_type = ('hit', 'cluster-truth', 'particle-truth')
    if edge_type not in batch.edge_types:
        print("No instance ground truth!")
        break
    
    edge_index = batch[edge_type].edge_index
    hit_indices = edge_index[0].cpu().numpy()
    particle_indices = edge_index[1].cpu().numpy()
    
    unique_particles = set(particle_indices)
    
    print(f"\nTotal hits in event: {len(y_semantic)}")
    print(f"Hits in instance ground truth: {len(set(hit_indices))}")
    print(f"Number of ground truth particles: {len(unique_particles)}")
    
    print(f"\nParticle composition:")
    for particle_id in sorted(unique_particles):
        particle_mask = particle_indices == particle_id
        particle_hit_ids = hit_indices[particle_mask]
        
        semantic_labels = y_semantic[particle_hit_ids].cpu().numpy()
        
        from collections import Counter
        label_counts = Counter(semantic_labels[semantic_labels >= 0])
        
        print(f"\n  Particle {particle_id}:")
        print(f"    Total hits: {len(particle_hit_ids)}")
        print(f"    Semantic composition:")
        for label, count in sorted(label_counts.items()):
            class_names = ['pion', 'muon', 'kaon', 'hadron', 'shower', 'michel', 'diffuse']
            print(f"      {class_names[label]:8s}: {count:4d} hits ({100*count/len(particle_hit_ids):.1f}%)")
    
    break

