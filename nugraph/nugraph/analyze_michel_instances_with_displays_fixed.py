"""
Michel Instance Analysis with Event Displays - FIXED VERSION

Key fix: Changed Michel instance identification logic
OLD: Required average probability across ALL hits to be highest for Michel (never happens - Michel is <1%)
NEW: Identifies instances containing ANY Michel hits (predicted or true), then extracts Michel-specific energies

Tracks: total energy, Michel-only energy, purity, hit-level predictions.
Creates event displays for visual comparison.
"""
import os
import sys
os.environ['NUGRAPH_DIR'] = '/home/msingh1/nugraph'
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = '/home/msingh1/nugraph/logs'

sys.path.insert(0, '/home/msingh1/nugraph')

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import json
from tqdm import tqdm
from collections import defaultdict

from nugraph.data import H5DataModule
from nugraph.models import NuGraph3


def fix_batch_structure(batch):
    """Fix SP and event node features for compatibility"""
    for node_type in batch.node_types:
        node_store = batch.get_node_store(node_type)
        
        if node_type == 'sp':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                device = batch.get_node_store('hit').x.device if 'hit' in batch.node_types else 'cpu'
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        elif node_type == 'evt':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                device = batch.get_node_store('hit').x.device if 'hit' in batch.node_types else 'cpu'
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        elif node_type == 'particle-truth':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                device = batch.get_node_store('hit').x.device if 'hit' in batch.node_types else 'cpu'
                node_store.x = torch.zeros(node_store.num_nodes, 8, device=device)
    
    return batch


def analyze_michel_instances(model, batch):
    """
    Analyze Michel electrons within instances - FIXED VERSION
    
    NEW APPROACH: Find instances containing ANY Michel hits (predicted or true),
    then extract Michel-specific energy from those hits.
    
    OLD APPROACH: Required average probability to be highest for Michel (never worked!)
    
    Returns:
        dict with keys:
        - total_energies: list of total instance energies
        - michel_only_energies: list of Michel-only energies
        - purities: list of purities (Michel hits / total hits)
        - hit_level_michel_fractions: list of hit-level prediction rates
        - num_instances: number of instances containing Michel
        - instance_details: detailed info for each instance
    """
    
    results = {
        'total_energies': [],
        'michel_only_energies': [],
        'purities': [],
        'hit_level_michel_fractions': [],
        'num_instances': 0,
        'instance_details': []
    }
    
    try:
        hit_store = batch.get_node_store('hit')
        
        # Get predictions
        if 'x_semantic' not in hit_store:
            return results
            
        predictions = hit_store['x_semantic']
        probabilities = torch.softmax(predictions, dim=1)  # [N_hits, 5]
        hit_level_preds = torch.argmax(probabilities, dim=1)
        
        # Get ground truth
        if 'y_semantic' not in hit_store:
            return results
        y_true = hit_store['y_semantic']
        
        # Get instance decoder edges
        edge_type = ('hit', 'cluster', 'particle')
        if edge_type not in batch.edge_types:
            return results
            
        edge_index = batch[edge_type].edge_index
        hit_indices = edge_index[0]
        instance_indices = edge_index[1]
        
        unique_instances = torch.unique(instance_indices)
        michel_class_idx = 3
        
        for instance_id in unique_instances:
            instance_mask = instance_indices == instance_id
            instance_hits = hit_indices[instance_mask]
            
            # Skip if empty
            if len(instance_hits) == 0:
                continue
            
            # NEW APPROACH: Check if instance contains ANY Michel hits (predicted OR true)
            instance_gt = y_true[instance_hits]
            instance_pred = hit_level_preds[instance_hits]
            
            has_true_michel = torch.any(instance_gt == michel_class_idx)
            has_pred_michel = torch.any(instance_pred == michel_class_idx)
            
            # Only analyze instances containing Michel hits
            if has_true_michel or has_pred_michel:
                results['num_instances'] += 1
                
                # 1. TOTAL INSTANCE ENERGY (all hits in the instance)
                instance_energies = hit_store['x_raw'][instance_hits, 2]
                total_energy_mev = torch.sum(instance_energies).item() * 0.00580717
                results['total_energies'].append(total_energy_mev)
                
                # 2. MICHEL-ONLY ENERGY (only true Michel hits)
                michel_hit_mask = instance_gt == michel_class_idx
                num_michel_hits = torch.sum(michel_hit_mask).item()
                
                if num_michel_hits > 0:
                    michel_energies = hit_store['x_raw'][instance_hits[michel_hit_mask], 2]
                    michel_only_energy_mev = torch.sum(michel_energies).item() * 0.00580717
                else:
                    michel_only_energy_mev = 0.0
                results['michel_only_energies'].append(michel_only_energy_mev)
                
                # 3. PURITY (fraction of hits that are truly Michel)
                purity = num_michel_hits / len(instance_hits) if len(instance_hits) > 0 else 0.0
                results['purities'].append(purity)
                
                # 4. HIT-LEVEL MICHEL FRACTION (fraction predicted as Michel at hit level)
                num_predicted_michel = torch.sum(instance_pred == michel_class_idx).item()
                hit_level_fraction = num_predicted_michel / len(instance_hits) if len(instance_hits) > 0 else 0.0
                results['hit_level_michel_fractions'].append(hit_level_fraction)
                
                # Store detailed info for this instance
                instance_probs = probabilities[instance_hits]
                avg_michel_prob = torch.mean(instance_probs[:, michel_class_idx]).item()
                
                instance_detail = {
                    'instance_id': instance_id.item(),
                    'num_hits': len(instance_hits),
                    'num_true_michel_hits': num_michel_hits,
                    'num_predicted_michel_hits': num_predicted_michel,
                    'total_energy_mev': total_energy_mev,
                    'michel_only_energy_mev': michel_only_energy_mev,
                    'purity': purity,
                    'hit_level_michel_fraction': hit_level_fraction,
                    'avg_michel_prob': avg_michel_prob,
                    'contamination_energy_mev': total_energy_mev - michel_only_energy_mev,
                    'has_true_michel': has_true_michel.item(),
                    'has_pred_michel': has_pred_michel.item()
                }
                results['instance_details'].append(instance_detail)
    
    except Exception as e:
        print(f"Warning: Batch analysis failed: {e}")
        import traceback
        traceback.print_exc()
    
    return results


def run_analysis(checkpoint_path, data_path, output_dir, max_batches=None):
    """Run full analysis on validation set"""
    
    print("Loading model...")
    model = NuGraph3.load_from_checkpoint(checkpoint_path, map_location='cpu')
    model.eval()
    
    print("Loading data...")
    nudata = H5DataModule(data_path, batch_size=1, model=NuGraph3)
    
    print(f"Running analysis...")
    
    all_results = []
    
    val_loader = nudata.val_dataloader()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader)):
            if max_batches and batch_idx >= max_batches:
                break
            
            batch = fix_batch_structure(batch)
            
            # Forward pass
            _ = model(batch)
            
            # Analyze
            results = analyze_michel_instances(model, batch)
            all_results.append(results)
    
    return all_results


def compute_statistics(all_results):
    """Compute summary statistics"""
    
    # Aggregate across all batches
    all_energies = []
    all_michel_energies = []
    all_purities = []
    all_fractions = []
    total_instances = 0
    
    for results in all_results:
        all_energies.extend(results['total_energies'])
        all_michel_energies.extend(results['michel_only_energies'])
        all_purities.extend(results['purities'])
        all_fractions.extend(results['hit_level_michel_fractions'])
        total_instances += results['num_instances']
    
    stats = {
        'total_instances': total_instances,
        'mean_total_energy': float(np.mean(all_energies)) if all_energies else 0,
        'mean_michel_energy': float(np.mean(all_michel_energies)) if all_michel_energies else 0,
        'mean_purity': float(np.mean(all_purities)) if all_purities else 0,
        'mean_hit_fraction': float(np.mean(all_fractions)) if all_fractions else 0,
    }
    
    return stats


def save_results(all_results, stats, output_dir):
    """Save results to JSON"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / 'analysis_results.json', 'w') as f:
        json.dump({
            'statistics': stats,
            'batch_results': [
                {
                    'num_instances': r['num_instances'],
                    'instance_details': r['instance_details']
                }
                for r in all_results
            ]
        }, f, indent=2)
    
    print(f"Saved results to {output_dir / 'analysis_results.json'}")


def plot_results(all_results, stats, output_dir):
    """Create summary plots"""
    output_dir = Path(output_dir)
    
    # Aggregate data
    all_michel_energies = []
    for results in all_results:
        all_michel_energies.extend(results['michel_only_energies'])
    
    if not all_michel_energies:
        print("No Michel instances found - skipping plots")
        return
    
    # Create histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(all_michel_energies, bins=50, alpha=0.7, edgecolor='black')
    ax.set_xlabel('Michel Energy (MeV)')
    ax.set_ylabel('Count')
    ax.set_title(f'Michel Energy Distribution\n({stats["total_instances"]} instances)')
    ax.axvline(np.mean(all_michel_energies), color='r', linestyle='--', label=f'Mean: {np.mean(all_michel_energies):.1f} MeV')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'michel_energy_histogram.png', dpi=150)
    plt.close()
    
    print(f"Saved plot to {output_dir / 'michel_energy_histogram.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--data-path', default='/nugraph/NG2-paper.gnn.h5', help='Path to data file')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--max-batches', type=int, default=None, help='Max batches to process')
    args = parser.parse_args()
    
    # Run analysis
    all_results = run_analysis(args.checkpoint, args.data_path, args.output_dir, args.max_batches)
    
    # Compute statistics
    stats = compute_statistics(all_results)
    
    # Print summary
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)
    print(f"Total instances with Michel: {stats['total_instances']}")
    print(f"Mean total energy: {stats['mean_total_energy']:.2f} MeV")
    print(f"Mean Michel-only energy: {stats['mean_michel_energy']:.2f} MeV")
    print(f"Mean purity: {stats['mean_purity']:.2%}")
    print(f"Mean hit-level Michel fraction: {stats['mean_hit_fraction']:.2%}")
    print("="*60)
    
    # Save results
    save_results(all_results, stats, args.output_dir)
    
    # Plot
    plot_results(all_results, stats, args.output_dir)
    
    print(f"\n✓ Analysis complete! Results in {args.output_dir}")


if __name__ == '__main__':
    main()
