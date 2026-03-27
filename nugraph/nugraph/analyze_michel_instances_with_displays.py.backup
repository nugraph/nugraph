"""
analyze_michel_instances_with_displays.py

Analyzes Michel electron reconstruction quality on validation/test set.
Tracks: total energy, Michel-only energy, purity, hit-level predictions.
Creates event displays for visual comparison.

Usage:
    python analyze_michel_instances_with_displays.py \
        --checkpoint improved_training_outputs/baseline_v1/checkpoints/last.ckpt \
        --output-dir analysis_results/baseline_v1
"""

import os
import sys

os.environ['NUGRAPH_DIR'] = '/home/msingh1/nugraph'
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = '/home/msingh1/nugraph/logs'

sys.path.insert(0, '/home/msingh1/nugraph')
sys.path.insert(0, '/home/msingh1/nugraph/nugraph')

# NOW import everything else
import torch
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from tqdm import tqdm
import argparse


# NuGraph imports - AFTER environment is set
import nugraph
from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3
import pynuml.plot

def fix_batch_structure(batch):
    """Fix SP node features and batch metadata"""
    
    device = batch.get_node_store('hit').x.device if 'hit' in batch.node_types else 'cpu'
    
    for node_type in batch.node_types:
        node_store = batch.get_node_store(node_type)
        
        if node_type == 'sp':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
            
            # Fix slice_dict and inc_dict
            if hasattr(batch, '_slice_dict') and 'sp' not in batch._slice_dict:
                if hasattr(node_store, 'ptr'):
                    batch._slice_dict['sp'] = {'x': node_store.ptr}
                else:
                    batch._slice_dict['sp'] = {'x': torch.tensor([0, node_store.num_nodes], device=device)}
            
            if hasattr(batch, '_inc_dict') and 'sp' not in batch._inc_dict:
                num_graphs = batch.num_graphs if hasattr(batch, 'num_graphs') else 1
                batch._inc_dict['sp'] = {'x': torch.zeros(num_graphs, device=device, dtype=torch.long)}
        
        elif node_type == 'evt':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        
        elif node_type == 'particle-truth':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                node_store.x = torch.zeros(node_store.num_nodes, 8, device=device)
    
    return batch


def analyze_michel_instances(model, batch):
    """
    Analyze Michel instances in a batch.
    
    Returns:
        dict with keys:
        - total_energies: list of total instance energies
        - michel_only_energies: list of Michel-only energies
        - purities: list of purities (Michel hits / total hits)
        - hit_level_michel_fractions: list of hit-level prediction rates
        - num_instances: number of Michel instances found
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
        
        for instance_id in unique_instances:
            instance_mask = instance_indices == instance_id
            instance_hits = hit_indices[instance_mask]
            
            # Skip if empty
            if len(instance_hits) == 0:
                continue
            
            # Get average class probabilities for this instance
            instance_probs = probabilities[instance_hits]
            avg_class_probs = torch.mean(instance_probs, dim=0)
            
            # Check if Michel has max average probability
            max_prob_class = torch.argmax(avg_class_probs)
            michel_class_idx = 3
            
            if max_prob_class == michel_class_idx:
                # This is a "predicted Michel instance"
                results['num_instances'] += 1
                
                # 1. TOTAL INSTANCE ENERGY (all hits in the instance)
                instance_energies = hit_store['x_raw'][instance_hits, 2]
                total_energy_mev = torch.sum(instance_energies).item() * 0.00580717
                results['total_energies'].append(total_energy_mev)
                
                # 2. MICHEL-ONLY ENERGY (only true Michel hits)
                instance_gt = y_true[instance_hits]
                michel_hit_mask = instance_gt == 3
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
                hit_level_preds = torch.argmax(instance_probs, dim=1)
                num_predicted_michel = torch.sum(hit_level_preds == 3).item()
                hit_level_fraction = num_predicted_michel / len(instance_hits) if len(instance_hits) > 0 else 0.0
                results['hit_level_michel_fractions'].append(hit_level_fraction)
                
                # Store detailed info for this instance
                instance_detail = {
                    'instance_id': instance_id.item(),
                    'num_hits': len(instance_hits),
                    'num_true_michel_hits': num_michel_hits,
                    'num_predicted_michel_hits': num_predicted_michel,
                    'total_energy_mev': total_energy_mev,
                    'michel_only_energy_mev': michel_only_energy_mev,
                    'purity': purity,
                    'hit_level_michel_fraction': hit_level_fraction,
                    'avg_michel_prob': avg_class_probs[3].item(),
                    'contamination_energy_mev': total_energy_mev - michel_only_energy_mev
                }
                results['instance_details'].append(instance_detail)
    
    except Exception as e:
        print(f"Warning: Batch analysis failed: {e}")
    
    return results


def create_event_displays(batch, output_dir, batch_idx, planes, semantic_classes):
    """Create event display visualizations for a batch"""
    
    # Ensure output_dir is a Path object
    output_dir = Path(output_dir)
    display_dir = output_dir / "event_displays"
    display_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Create plot object
        plot = pynuml.plot.GraphPlot(planes=planes, classes=semantic_classes)
        
        # Move batch to CPU for plotting
        batch_cpu = batch.cpu()
        
        # Convert batch to list of individual events
        from torch_geometric.data import Batch
        
        # Get number of graphs in batch
        num_graphs = batch_cpu.num_graphs if hasattr(batch_cpu, 'num_graphs') else 1
        
        if num_graphs == 1:
            # Single event, plot directly
            events = [batch_cpu]
        else:
            # Split batch into individual events
            events = batch_cpu.to_data_list()
        
        # Plot only the first event from the batch (to save time/space)
        for i, event in enumerate(events[:1]):  # Only plot first event
            # Get metadata for filename
            md = event['metadata'] if 'metadata' in event else None
            if md and hasattr(md, 'run'):
                run = md.run.item() if md.run.dim() == 0 else md.run[0].item()
                subrun = md.subrun.item() if md.subrun.dim() == 0 else md.subrun[0].item()
                evt_num = md.event.item() if md.event.dim() == 0 else md.event[0].item()
            else:
                run = batch_idx
                subrun = 0
                evt_num = i
            
            tag = f'batch{batch_idx:04d}_r{run}_sr{subrun}_evt{evt_num}'
            
            # Ground truth semantic
            fig1 = plot.plot(event, target='semantic', how='true', filter='true')
            fig1.write_image(str(display_dir / f'{tag}_semantic_true.pdf'))
            
            # Predicted semantic
            fig2 = plot.plot(event, target='semantic', how='pred', filter='true')
            fig2.write_image(str(display_dir / f'{tag}_semantic_pred.pdf'))
            
            # Ground truth instances
            fig3 = plot.plot(event, target='instance', how='true', filter='true')
            fig3.write_image(str(display_dir / f'{tag}_instance_true.pdf'))
            
            # Predicted instances
            fig4 = plot.plot(event, target='instance', how='pred', filter='true')
            fig4.write_image(str(display_dir / f'{tag}_instance_pred.pdf'))
            
            print(f"  Created event displays for {tag}")
        
    except Exception as e:
        print(f"Warning: Event display creation failed for batch {batch_idx}: {e}")


def run_analysis(checkpoint_path, data_path, output_dir, max_batches=None, 
                 create_displays=True, display_every_n_batches=100):
    """
    Run full analysis on validation set.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_path: Path to data file
        output_dir: Where to save results
        max_batches: Optional limit on number of batches (for testing)
        create_displays: Whether to create event displays
        display_every_n_batches: Create displays every N batches
    """
    
    print(f"Loading model from: {checkpoint_path}")
    print(f"Loading data from: {data_path}")
    
    # Load data
    nudata = H5DataModule(data_path, batch_size=4)
    transform = NuGraph3.transform(nudata.planes)
    nudata.transform = transform
    
    # Load model
    model = NuGraph3.load_from_checkpoint(
        checkpoint_path,
        in_features=5,
        hit_features=64,
        nexus_features=16,
        interaction_features=16,
        instance_features=8,
        planes=nudata.planes,
        semantic_classes=nudata.semantic_classes,
        event_classes=nudata.event_classes,
        num_iters=3,
        event_head=False,
        semantic_head=True,
        filter_head=True,
        vertex_head=False,
        instance_head=True,
        spacepoint_head=False,
        use_checkpointing=True
    )
    
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    model.freeze()
    
    print("Model loaded successfully")
    
    # Accumulate results
    all_results = {
        'total_energies': [],
        'michel_only_energies': [],
        'purities': [],
        'hit_level_michel_fractions': [],
        'num_instances': 0,
        'all_instance_details': []
    }
    
    # Run on validation set
    val_loader = nudata.val_dataloader()
    
    batch_count = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Analyzing batches"):
            try:
                # Fix batch structure BEFORE moving to GPU
                batch = fix_batch_structure(batch)
                
                if torch.cuda.is_available():
                    batch = batch.cuda()
                
                # Forward pass to get predictions
                _ = model(batch)
                
            except Exception as e:
                print(f"Warning: Batch {batch_count} failed: {e}")
                batch_count += 1
                continue
            
            # Analyze this batch (only if forward pass succeeded)
            try:
                batch_results = analyze_michel_instances(model, batch)
                
                # Accumulate
                all_results['total_energies'].extend(batch_results['total_energies'])
                all_results['michel_only_energies'].extend(batch_results['michel_only_energies'])
                all_results['purities'].extend(batch_results['purities'])
                all_results['hit_level_michel_fractions'].extend(batch_results['hit_level_michel_fractions'])
                all_results['num_instances'] += batch_results['num_instances']
                all_results['all_instance_details'].extend(batch_results['instance_details'])
                
                # Create event displays for selected batches
                if create_displays and (batch_count % display_every_n_batches == 0 or batch_count < 5):
                    create_event_displays(batch, Path(output_dir), batch_count, 
                                         nudata.planes, nudata.semantic_classes)
            
            except Exception as e:
                print(f"Warning: Analysis failed for batch {batch_count}: {e}")
            
            batch_count += 1
            if max_batches and batch_count >= max_batches:
                break
    
    print(f"\nAnalyzed {batch_count} batches")
    print(f"Found {all_results['num_instances']} Michel instances")
    
    # Compute statistics
    stats = compute_statistics(all_results)
    
    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    save_results(all_results, stats, output_dir)
    plot_results(all_results, stats, output_dir)
    
    return all_results, stats


def compute_statistics(results):
    """Compute summary statistics"""
    
    stats = {}
    
    if results['total_energies']:
        stats['total_energy'] = {
            'mean': np.mean(results['total_energies']),
            'std': np.std(results['total_energies']),
            'median': np.median(results['total_energies']),
            'min': np.min(results['total_energies']),
            'max': np.max(results['total_energies'])
        }
    
    if results['michel_only_energies']:
        stats['michel_only_energy'] = {
            'mean': np.mean(results['michel_only_energies']),
            'std': np.std(results['michel_only_energies']),
            'median': np.median(results['michel_only_energies']),
            'min': np.min(results['michel_only_energies']),
            'max': np.max(results['michel_only_energies'])
        }
    
    if results['purities']:
        stats['purity'] = {
            'mean': np.mean(results['purities']),
            'std': np.std(results['purities']),
            'median': np.median(results['purities']),
            'min': np.min(results['purities']),
            'max': np.max(results['purities'])
        }
        
        # Purity distribution
        purities_array = np.array(results['purities'])
        stats['purity_distribution'] = {
            'very_high_purity_90+': int(np.sum(purities_array >= 0.9)),
            'high_purity_70-90': int(np.sum((purities_array >= 0.7) & (purities_array < 0.9))),
            'medium_purity_50-70': int(np.sum((purities_array >= 0.5) & (purities_array < 0.7))),
            'low_purity_0-50': int(np.sum(purities_array < 0.5))
        }
    
    if results['hit_level_michel_fractions']:
        stats['hit_level_michel'] = {
            'mean': np.mean(results['hit_level_michel_fractions']),
            'std': np.std(results['hit_level_michel_fractions']),
            'median': np.median(results['hit_level_michel_fractions']),
            'min': np.min(results['hit_level_michel_fractions']),
            'max': np.max(results['hit_level_michel_fractions'])
        }
    
    # Energy gap (contamination estimate)
    if results['total_energies'] and results['michel_only_energies']:
        energy_gaps = np.array(results['total_energies']) - np.array(results['michel_only_energies'])
        stats['energy_gap'] = {
            'mean': np.mean(energy_gaps),
            'std': np.std(energy_gaps),
            'median': np.median(energy_gaps),
            'min': np.min(energy_gaps),
            'max': np.max(energy_gaps)
        }
        
        # Percentage contamination
        contamination_fractions = energy_gaps / np.array(results['total_energies'])
        contamination_fractions = contamination_fractions[np.isfinite(contamination_fractions)]
        if len(contamination_fractions) > 0:
            stats['contamination_fraction'] = {
                'mean': np.mean(contamination_fractions),
                'std': np.std(contamination_fractions),
                'median': np.median(contamination_fractions)
            }
    
    stats['num_instances'] = results['num_instances']
    
    return stats


def save_results(results, stats, output_dir):
    """Save results to JSON"""
    
    # Save statistics
    stats_file = output_dir / 'michel_instance_statistics.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to: {stats_file}")
    
    # Save detailed instance info (sample if too large)
    instance_details_sample = results['all_instance_details'][:1000] if len(results['all_instance_details']) > 1000 else results['all_instance_details']
    
    detailed_file = output_dir / 'michel_instance_details_sample.json'
    with open(detailed_file, 'w') as f:
        json.dump({
            'num_instances_total': results['num_instances'],
            'num_instances_in_sample': len(instance_details_sample),
            'instances': instance_details_sample
        }, f, indent=2)
    print(f"Instance details saved to: {detailed_file}")


def plot_results(results, stats, output_dir):
    """Create visualization plots"""
    
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Energy comparison histogram
    ax1 = plt.subplot(2, 3, 1)
    if results['total_energies']:
        ax1.hist(results['total_energies'], bins=50, alpha=0.6, label='Total Instance', 
                color='blue', range=(0, 150))
    if results['michel_only_energies']:
        ax1.hist(results['michel_only_energies'], bins=50, alpha=0.6, label='Michel-Only', 
                color='orange', range=(0, 150))
    ax1.axvline(40, color='r', linestyle='--', linewidth=2, label='Target (40 MeV)')
    ax1.set_xlabel('Energy (MeV)', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Energy Distributions', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Add statistics text
    if 'total_energy' in stats and 'michel_only_energy' in stats:
        text = f"Total: {stats['total_energy']['mean']:.1f} ± {stats['total_energy']['std']:.1f} MeV\n"
        text += f"Michel-only: {stats['michel_only_energy']['mean']:.1f} ± {stats['michel_only_energy']['std']:.1f} MeV\n"
        if 'energy_gap' in stats:
            text += f"Gap: {stats['energy_gap']['mean']:.1f} MeV"
        ax1.text(0.95, 0.95, text, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. Purity distribution
    ax2 = plt.subplot(2, 3, 2)
    if results['purities']:
        ax2.hist(results['purities'], bins=50, alpha=0.7, color='green', range=(0, 1))
        ax2.axvline(stats['purity']['mean'], color='r', linestyle='--', linewidth=2,
                   label=f"Mean: {stats['purity']['mean']:.2f}")
        ax2.axvline(0.7, color='orange', linestyle=':', linewidth=1, alpha=0.5,
                   label='Threshold (0.7)')
    ax2.set_xlabel('Purity (True Michel Hits / Total Hits)', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Instance Purity Distribution', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Hit-level Michel fraction
    ax3 = plt.subplot(2, 3, 3)
    if results['hit_level_michel_fractions']:
        ax3.hist(results['hit_level_michel_fractions'], bins=50, alpha=0.7, 
                color='purple', range=(0, 1))
        ax3.axvline(stats['hit_level_michel']['mean'], color='r', linestyle='--', linewidth=2,
                   label=f"Mean: {stats['hit_level_michel']['mean']:.2f}")
    ax3.set_xlabel('Hit-Level Michel Fraction\n(Predicted Michel / Total Hits)', fontsize=12)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.set_title('Semantic Decoder Performance', fontsize=14)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 4. Energy gap (contamination)
    ax4 = plt.subplot(2, 3, 4)
    if results['total_energies'] and results['michel_only_energies']:
        energy_gaps = np.array(results['total_energies']) - np.array(results['michel_only_energies'])
        ax4.hist(energy_gaps, bins=50, alpha=0.7, color='red', range=(0, 100))
        ax4.axvline(stats['energy_gap']['mean'], color='k', linestyle='--', linewidth=2,
                   label=f"Mean: {stats['energy_gap']['mean']:.1f} MeV")
        ax4.axvline(0, color='g', linestyle=':', linewidth=1, label='No contamination')
    ax4.set_xlabel('Energy Gap (Total - Michel-only) [MeV]', fontsize=12)
    ax4.set_ylabel('Count', fontsize=12)
    ax4.set_title('Contamination Energy', fontsize=14)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # 5. Purity vs Total Energy scatter
    ax5 = plt.subplot(2, 3, 5)
    if results['purities'] and results['total_energies']:
        scatter = ax5.scatter(results['purities'], results['total_energies'], 
                            alpha=0.3, s=10, c=results['total_energies'], 
                            cmap='viridis', vmin=0, vmax=100)
        ax5.axhline(40, color='r', linestyle='--', alpha=0.7, linewidth=2, label='Target Energy')
        ax5.axvline(0.7, color='orange', linestyle=':', alpha=0.5, linewidth=1, label='Purity 0.7')
        plt.colorbar(scatter, ax=ax5, label='Energy (MeV)')
    ax5.set_xlabel('Purity', fontsize=12)
    ax5.set_ylabel('Total Instance Energy (MeV)', fontsize=12)
    ax5.set_title('Purity vs Energy', fontsize=14)
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 150)
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # 6. Purity categories pie chart
    ax6 = plt.subplot(2, 3, 6)
    if 'purity_distribution' in stats:
        labels = ['Very High\n(≥90%)', 'High\n(70-90%)', 'Medium\n(50-70%)', 'Low\n(<50%)']
        sizes = [
            stats['purity_distribution']['very_high_purity_90+'],
            stats['purity_distribution']['high_purity_70-90'],
            stats['purity_distribution']['medium_purity_50-70'],
            stats['purity_distribution']['low_purity_0-50']
        ]
        colors = ['darkgreen', 'lightgreen', 'yellow', 'red']
        explode = (0.05, 0, 0, 0)  # Highlight very high purity
        
        wedges, texts, autotexts = ax6.pie(sizes, labels=labels, colors=colors, 
                                           autopct='%1.1f%%', startangle=90,
                                           explode=explode, textprops={'fontsize': 10})
        ax6.set_title('Purity Categories', fontsize=14)
        
        # Add count annotation
        total_instances = sum(sizes)
        ax6.text(0, -1.3, f'Total instances: {total_instances}', 
                ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plot_file = output_dir / 'michel_instance_analysis.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Plots saved to: {plot_file}")
    plt.close()
    
    # Create a summary comparison plot
    create_summary_comparison(results, stats, output_dir)


def create_summary_comparison(results, stats, output_dir):
    """Create a focused comparison plot"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Energy comparison
    ax = axes[0]
    x_pos = [0, 1, 2]
    energies = [
        40.0,  # Target
        stats['total_energy']['mean'],
        stats['michel_only_energy']['mean']
    ]
    colors = ['red', 'blue', 'orange']
    labels = ['Target\n(40 MeV)', 
             f'Total\n({stats["total_energy"]["mean"]:.1f} MeV)', 
             f'Michel-Only\n({stats["michel_only_energy"]["mean"]:.1f} MeV)']
    
    bars = ax.bar(x_pos, energies, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Energy (MeV)', fontsize=14)
    ax.set_title('Energy Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, max(energies) * 1.2)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, energies)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Right: Key metrics table
    ax = axes[1]
    ax.axis('off')
    
    table_data = [
        ['Metric', 'Value'],
        ['', ''],
        ['Number of Instances', f"{stats['num_instances']:,}"],
        ['', ''],
        ['Total Energy (mean)', f"{stats['total_energy']['mean']:.1f} MeV"],
        ['Michel-Only Energy (mean)', f"{stats['michel_only_energy']['mean']:.1f} MeV"],
        ['Energy Gap (mean)', f"{stats['energy_gap']['mean']:.1f} MeV"],
        ['', ''],
        ['Purity (mean)', f"{stats['purity']['mean']:.2f}"],
        ['Hit-Level Michel (mean)', f"{stats['hit_level_michel']['mean']:.2f}"],
        ['', ''],
        ['High Purity (≥70%)', f"{stats['purity_distribution']['high_purity_70-90'] + stats['purity_distribution']['very_high_purity_90+']:,}"],
        ['Low Purity (<50%)', f"{stats['purity_distribution']['low_purity_0-50']:,}"],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                    colWidths=[0.5, 0.35])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style data rows
    for i in range(1, len(table_data)):
        for j in range(2):
            if table_data[i][0] == '':  # Empty rows for spacing
                table[(i, j)].set_facecolor('white')
            elif i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    ax.set_title('Summary Statistics', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    summary_file = output_dir / 'summary_comparison.png'
    plt.savefig(summary_file, dpi=300, bbox_inches='tight')
    print(f"Summary comparison saved to: {summary_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Analyze Michel electron instances with event displays')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data-path', type=str, 
                       default='/nugraph/NG2-paper.gnn.h5',
                       help='Path to data file')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Output directory for results')
    parser.add_argument('--max-batches', type=int, default=None,
                       help='Maximum number of batches to analyze (for testing)')
    parser.add_argument('--no-displays', action='store_true',
                       help='Skip creating event displays (faster)')
    parser.add_argument('--display-every-n', type=int, default=100,
                       help='Create event displays every N batches')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Michel Electron Instance Analysis")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data: {args.data_path}")
    print(f"Output: {args.output_dir}")
    if args.max_batches:
        print(f"Max batches: {args.max_batches} (test mode)")
    print(f"Event displays: {'Disabled' if args.no_displays else f'Every {args.display_every_n} batches'}")
    print("="*80)
    
    results, stats = run_analysis(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        output_dir=args.output_dir,
        max_batches=args.max_batches,
        create_displays=not args.no_displays,
        display_every_n_batches=args.display_every_n
    )
    
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    # Print formatted statistics
    print(f"\nInstances analyzed: {stats['num_instances']:,}")
    print("\nEnergy Metrics:")
    print(f"  Total instance energy:    {stats['total_energy']['mean']:.1f} ± {stats['total_energy']['std']:.1f} MeV")
    print(f"  Michel-only energy:       {stats['michel_only_energy']['mean']:.1f} ± {stats['michel_only_energy']['std']:.1f} MeV")
    print(f"  Energy gap (contamination): {stats['energy_gap']['mean']:.1f} ± {stats['energy_gap']['std']:.1f} MeV")
    
    print("\nPurity Metrics:")
    print(f"  Mean purity: {stats['purity']['mean']:.2f} ± {stats['purity']['std']:.2f}")
    print(f"  Purity distribution:")
    print(f"    Very high (≥90%): {stats['purity_distribution']['very_high_purity_90+']} ({100*stats['purity_distribution']['very_high_purity_90+']/stats['num_instances']:.1f}%)")
    print(f"    High (70-90%):    {stats['purity_distribution']['high_purity_70-90']} ({100*stats['purity_distribution']['high_purity_70-90']/stats['num_instances']:.1f}%)")
    print(f"    Medium (50-70%):  {stats['purity_distribution']['medium_purity_50-70']} ({100*stats['purity_distribution']['medium_purity_50-70']/stats['num_instances']:.1f}%)")
    print(f"    Low (<50%):       {stats['purity_distribution']['low_purity_0-50']} ({100*stats['purity_distribution']['low_purity_0-50']/stats['num_instances']:.1f}%)")
    
    print("\nSemantic Decoder Performance:")
    print(f"  Mean hit-level Michel fraction: {stats['hit_level_michel']['mean']:.2f} ± {stats['hit_level_michel']['std']:.2f}")
    
    print("="*80)
    print(f"\nResults saved to: {args.output_dir}")
    print("  - michel_instance_statistics.json")
    print("  - michel_instance_details_sample.json")
    print("  - michel_instance_analysis.png")
    print("  - summary_comparison.png")
    if not args.no_displays:
        print("  - event_displays/ (PDF files)")
    print("="*80)


if __name__ == '__main__':
    main()
