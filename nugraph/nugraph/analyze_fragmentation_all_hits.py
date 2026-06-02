"""
Complete fragmentation analysis with predicted cluster purity
(based on ALL hits in predicted cluster, not just from true particle)
"""
import torch
import sys
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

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
MICHEL_CLASS_IDX = 5
FRAG_THRESHOLD = 0.10
MAX_BATCHES = 20000

stats = {
    'muon': {
        'total_particles': 0,
        'total_instances': 0,
        'fragmentation_ratios': [],
        'primary_true_purities': [],
        'primary_pred_purities': [],
        'primary_fractions': [],
        'secondary_true_purities': [],
        'secondary_pred_purities': [],
        'secondary_fractions': []
    },
    'michel': {
        'total_particles': 0,
        'total_instances': 0,
        'fragmentation_ratios': [],
        'primary_true_purities': [],
        'primary_pred_purities': [],
        'primary_fractions': [],
        'secondary_true_purities': [],
        'secondary_pred_purities': [],
        'secondary_fractions': []
    }
}

print(f"Analyzing fragmentation with TRUE and PREDICTED cluster purity")
print(f"Batches: {MAX_BATCHES}, Threshold: {FRAG_THRESHOLD*100}%")
print("="*80)

def analyze_particle(particle_hits, y_true, pred_hit_indices, pred_instance_indices,
                     target_class_idx, particle_type, all_hits_semantic):
    """
    Analyze fragmentation with both true and predicted purity
    
    TRUE purity: target_hits_in_cluster / hits_from_true_particle_in_cluster
    PREDICTED purity: target_hits_in_cluster / ALL_hits_in_predicted_cluster
    """
    
    particle_semantics = y_true[particle_hits]
    total_target_hits = (particle_semantics == target_class_idx).sum().item()
    
    if total_target_hits <= len(particle_hits) * 0.5:
        return
    
    # Map predicted instances
    instance_to_target_hits = defaultdict(int)
    instance_from_particle_hits = defaultdict(int)
    instance_all_hit_ids = defaultdict(set)  # Store ALL hit IDs in each instance
    
    # First, collect hits from this true particle in each instance
    for true_hit in particle_hits:
        pred_mask = pred_hit_indices == true_hit
        if torch.any(pred_mask):
            assigned_instance = pred_instance_indices[pred_mask][0].item()
            instance_from_particle_hits[assigned_instance] += 1
            instance_all_hit_ids[assigned_instance].add(true_hit.item())
            
            if y_true[true_hit] == target_class_idx:
                instance_to_target_hits[assigned_instance] += 1
    
    if len(instance_to_target_hits) == 0:
        return
    
    # Find significant instances
    significant_instances = []
    instance_metrics = {}
    
    for instance_id, target_hit_count in instance_to_target_hits.items():
        fraction = target_hit_count / total_target_hits
        if fraction >= FRAG_THRESHOLD:
            significant_instances.append(instance_id)
            
            # TRUE purity: target hits / hits from this particle in cluster
            total_from_particle = instance_from_particle_hits[instance_id]
            true_purity = target_hit_count / total_from_particle if total_from_particle > 0 else 0
            
            # PREDICTED purity will be computed after collecting ALL hits
            instance_metrics[instance_id] = {
                'true_purity': true_purity,
                'target_hits': target_hit_count,
                'from_particle_hits': total_from_particle,
                'all_hit_ids': instance_all_hit_ids[instance_id],
                'fraction': fraction
            }
    
    if len(significant_instances) == 0:
        return
    
    # Now compute PREDICTED purity by checking ALL hits in each instance
    for instance_id in significant_instances:
        all_hits = instance_metrics[instance_id]['all_hit_ids']
        
        # Count target class hits among ALL hits in this instance
        target_count_in_all = 0
        for hit_id in all_hits:
            if all_hits_semantic[hit_id] == target_class_idx:
                target_count_in_all += 1
        
        pred_purity = target_count_in_all / len(all_hits) if len(all_hits) > 0 else 0
        instance_metrics[instance_id]['pred_purity'] = pred_purity
        instance_metrics[instance_id]['total_all_hits'] = len(all_hits)
    
    # Sort by fraction to identify primary
    sorted_instances = sorted(significant_instances,
                             key=lambda x: instance_metrics[x]['fraction'],
                             reverse=True)
    
    # Primary cluster
    primary_id = sorted_instances[0]
    primary_metrics = instance_metrics[primary_id]
    stats[particle_type]['primary_true_purities'].append(primary_metrics['true_purity'])
    stats[particle_type]['primary_pred_purities'].append(primary_metrics['pred_purity'])
    stats[particle_type]['primary_fractions'].append(primary_metrics['fraction'])
    
    # Secondary clusters
    for secondary_id in sorted_instances[1:]:
        secondary_metrics = instance_metrics[secondary_id]
        stats[particle_type]['secondary_true_purities'].append(secondary_metrics['true_purity'])
        stats[particle_type]['secondary_pred_purities'].append(secondary_metrics['pred_purity'])
        stats[particle_type]['secondary_fractions'].append(secondary_metrics['fraction'])
    
    # Record fragmentation
    num_instances = len(significant_instances)
    stats[particle_type]['total_particles'] += 1
    stats[particle_type]['total_instances'] += num_instances
    stats[particle_type]['fragmentation_ratios'].append(num_instances)

print("Processing validation set...")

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
            
            # Store all hits' semantic labels for this batch
            all_hits_semantic = y_true.cpu().numpy()
            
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
                
                analyze_particle(particle_hits, y_true, pred_hit_indices,
                               pred_instance_indices, MUON_CLASS_IDX, 'muon',
                               all_hits_semantic)
                
                analyze_particle(particle_hits, y_true, pred_hit_indices,
                               pred_instance_indices, MICHEL_CLASS_IDX, 'michel',
                               all_hits_semantic)
            
            if (batch_idx + 1) % 2000 == 0:
                print(f"Processed {batch_idx + 1}/{MAX_BATCHES} batches...")
        
        except Exception as e:
            continue

# Print results
print("\n" + "="*80)
print("FRAGMENTATION ANALYSIS - TRUE vs PREDICTED PURITY (10% threshold)")
print("="*80)
print("\nTRUE purity: target_hits / hits_from_true_particle")
print("PREDICTED purity: target_hits / ALL_hits_in_cluster")
print("="*80)

for particle_type in ['muon', 'michel']:
    s = stats[particle_type]
    total_particles = s['total_particles']
    total_instances = s['total_instances']
    
    if total_particles == 0:
        continue
    
    print(f"\n{particle_type.upper()} FRAGMENTATION:")
    print("-"*80)
    print(f"Total particles: {total_particles:,}")
    print(f"Average fragmentation: {total_instances/total_particles:.2f}")
    
    dist = Counter(s['fragmentation_ratios'])
    print(f"\nFragmentation distribution:")
    print(f"  1 instance:  {dist[1]:,} ({100*dist[1]/total_particles:.1f}%)")
    print(f"  2 instances: {dist[2]:,} ({100*dist[2]/total_particles:.1f}%)")
    print(f"  3 instances: {dist[3]:,} ({100*dist[3]/total_particles:.1f}%)")
    four_plus = sum(count for instances, count in dist.items() if instances >= 4)
    print(f"  4+ instances: {four_plus:,} ({100*four_plus/total_particles:.1f}%)")
    
    if s['primary_true_purities']:
        print(f"\nPRIMARY cluster metrics ({len(s['primary_true_purities']):,} clusters):")
        print(f"  True purity:      {100*np.mean(s['primary_true_purities']):.1f}%")
        print(f"  Predicted purity: {100*np.mean(s['primary_pred_purities']):.1f}%")
        print(f"  Average fraction: {100*np.mean(s['primary_fractions']):.1f}%")
    
    if s['secondary_true_purities']:
        print(f"\nSECONDARY cluster metrics ({len(s['secondary_true_purities']):,} clusters):")
        print(f"  True purity:      {100*np.mean(s['secondary_true_purities']):.1f}%")
        print(f"  Predicted purity: {100*np.mean(s['secondary_pred_purities']):.1f}%")
        print(f"  Average fraction: {100*np.mean(s['secondary_fractions']):.1f}%")

print("\n" + "="*80)
print("COMPARISON:")
print(f"  Muon fragmentation:   {stats['muon']['total_instances']/stats['muon']['total_particles']:.2f}")
print(f"  Michel fragmentation: {stats['michel']['total_instances']/stats['michel']['total_particles']:.2f}")
print("="*80)

# Save results
results = {}
for particle_type in ['muon', 'michel']:
    s = stats[particle_type]
    if s['total_particles'] > 0:
        dist = Counter(s['fragmentation_ratios'])
        four_plus = sum(count for instances, count in dist.items() if instances >= 4)
        
        results[particle_type] = {
            'total_particles': s['total_particles'],
            'average_fragmentation': s['total_instances']/s['total_particles'],
            'distribution': {
                '1_instance': dist[1],
                '2_instances': dist[2],
                '3_instances': dist[3],
                '4+_instances': four_plus
            },
            'primary_cluster': {
                'true_purity': float(np.mean(s['primary_true_purities'])) if s['primary_true_purities'] else 0,
                'predicted_purity': float(np.mean(s['primary_pred_purities'])) if s['primary_pred_purities'] else 0,
                'average_fraction': float(np.mean(s['primary_fractions'])) if s['primary_fractions'] else 0,
                'count': len(s['primary_true_purities'])
            },
            'secondary_clusters': {
                'true_purity': float(np.mean(s['secondary_true_purities'])) if s['secondary_true_purities'] else 0,
                'predicted_purity': float(np.mean(s['secondary_pred_purities'])) if s['secondary_pred_purities'] else 0,
                'average_fraction': float(np.mean(s['secondary_fractions'])) if s['secondary_fractions'] else 0,
                'count': len(s['secondary_true_purities'])
            }
        }

output_dir = Path('improved_training_outputs/baseline_v5_uboone_pr145')
with open(output_dir / 'fragmentation_true_vs_predicted.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {output_dir / 'fragmentation_true_vs_predicted.json'}")

