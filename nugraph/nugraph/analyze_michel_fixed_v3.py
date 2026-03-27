"""
Michel Analysis - Version 3: Extract BOTH true and predicted Michel energies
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

def analyze_michel_instances(batch, raw_features):
    """
    Analyze Michel instances - extract BOTH true and predicted energies
    """
    results = {
        'true_michel_energies': [],
        'pred_michel_energies': [],
        'total_energies': [],
        'true_purities': [],
        'pred_purities': [],
        'num_instances': 0,
        'instance_details': []
    }
    
    try:
        hit_store = batch.get_node_store('hit')
        
        if 'x_semantic' not in hit_store:
            return results
        
        probabilities = torch.softmax(hit_store['x_semantic'], dim=1)
        hit_level_preds = torch.argmax(probabilities, dim=1)
        y_true = hit_store['y_semantic']
        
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
            
            if len(instance_hits) == 0:
                continue
            
            instance_gt = y_true[instance_hits]
            instance_pred = hit_level_preds[instance_hits]
            
            has_true_michel = torch.any(instance_gt == michel_class_idx)
            has_pred_michel = torch.any(instance_pred == michel_class_idx)
            
            if has_true_michel or has_pred_michel:
                results['num_instances'] += 1
                
                # TOTAL ENERGY (all hits)
                instance_charges = raw_features[instance_hits, 2]
                total_energy_mev = torch.sum(instance_charges).item() * ADC_TO_MEV
                results['total_energies'].append(total_energy_mev)
                
                # TRUE MICHEL ENERGY (ground truth Michel hits)
                true_michel_mask = instance_gt == michel_class_idx
                num_true_michel = torch.sum(true_michel_mask).item()
                
                if num_true_michel > 0:
                    true_michel_charges = raw_features[instance_hits[true_michel_mask], 2]
                    true_michel_energy = torch.sum(true_michel_charges).item() * ADC_TO_MEV
                else:
                    true_michel_energy = 0.0
                results['true_michel_energies'].append(true_michel_energy)
                
                # PREDICTED MICHEL ENERGY (model's Michel predictions)
                pred_michel_mask = instance_pred == michel_class_idx
                num_pred_michel = torch.sum(pred_michel_mask).item()
                
                if num_pred_michel > 0:
                    pred_michel_charges = raw_features[instance_hits[pred_michel_mask], 2]
                    pred_michel_energy = torch.sum(pred_michel_charges).item() * ADC_TO_MEV
                else:
                    pred_michel_energy = 0.0
                results['pred_michel_energies'].append(pred_michel_energy)
                
                # PURITIES
                true_purity = num_true_michel / len(instance_hits) if len(instance_hits) > 0 else 0.0
                pred_purity = num_pred_michel / len(instance_hits) if len(instance_hits) > 0 else 0.0
                results['true_purities'].append(true_purity)
                results['pred_purities'].append(pred_purity)
                
                # DETAILS
                avg_michel_prob = torch.mean(probabilities[instance_hits, michel_class_idx]).item()
                
                instance_detail = {
                    'instance_id': instance_id.item(),
                    'num_hits': len(instance_hits),
                    'num_true_michel_hits': num_true_michel,
                    'num_pred_michel_hits': num_pred_michel,
                    'total_energy_mev': total_energy_mev,
                    'true_michel_energy_mev': true_michel_energy,
                    'pred_michel_energy_mev': pred_michel_energy,
                    'true_purity': true_purity,
                    'pred_purity': pred_purity,
                    'avg_michel_prob': avg_michel_prob,
                }
                results['instance_details'].append(instance_detail)
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    return results


def main():
    print("Loading model...")
    model = NuGraph3.load_from_checkpoint(
        'improved_training_outputs/baseline_v3_new_instance_arch/checkpoints/last.ckpt',
        map_location='cpu'
    )
    model.eval()
    
    print("Loading data...")
    nudata = H5DataModule('/nugraph/NG2-paper.gnn.h5', batch_size=1, model=NuGraph3)
    
    all_results = []
    
    print("Analyzing 100 batches...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(nudata.val_dataloader(), total=100)):
            if batch_idx >= 100:
                break
            
            raw_x = batch.get_node_store('hit').x.clone()
            
            # Fix batch structure
            for node_type in batch.node_types:
                node_store = batch.get_node_store(node_type)
                if node_type == 'sp':
                    if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                        node_store.x = torch.zeros(node_store.num_nodes, 16)
            
            model(batch)
            results = analyze_michel_instances(batch, raw_x)
            all_results.append(results)
    
    # Aggregate
    all_true_energies = []
    all_pred_energies = []
    all_total_energies = []
    all_true_purities = []
    all_pred_purities = []
    total_instances = 0
    
    for r in all_results:
        all_true_energies.extend(r['true_michel_energies'])
        all_pred_energies.extend(r['pred_michel_energies'])
        all_total_energies.extend(r['total_energies'])
        all_true_purities.extend(r['true_purities'])
        all_pred_purities.extend(r['pred_purities'])
        total_instances += r['num_instances']
    
    print(f"\n{'='*70}")
    print("MICHEL ENERGY ANALYSIS - BASELINE MODEL")
    print(f"{'='*70}")
    print(f"Instances containing Michel: {total_instances}")
    print(f"\nTRUE MICHEL ENERGY (ground truth labels):")
    print(f"  Mean: {np.mean(all_true_energies):.2f} MeV")
    print(f"  Std:  {np.std(all_true_energies):.2f} MeV")
    print(f"  Total: {np.sum(all_true_energies):.2f} MeV")
    print(f"\nPREDICTED MICHEL ENERGY (model predictions):")
    print(f"  Mean: {np.mean(all_pred_energies):.2f} MeV")
    print(f"  Std:  {np.std(all_pred_energies):.2f} MeV")
    print(f"  Total: {np.sum(all_pred_energies):.2f} MeV")
    print(f"\nENERGY COMPARISON:")
    print(f"  Predicted / True ratio: {np.sum(all_pred_energies)/np.sum(all_true_energies):.2f}x")
    print(f"  Expected Michel energy: ~40 MeV")
    print(f"  True Michel recovery: {100*np.mean(all_true_energies)/40:.1f}%")
    print(f"  Pred Michel recovery: {100*np.mean(all_pred_energies)/40:.1f}%")
    print(f"\nPURITY:")
    print(f"  Mean true purity: {100*np.mean(all_true_purities):.2f}%")
    print(f"  Mean pred purity: {100*np.mean(all_pred_purities):.2f}%")
    print(f"{'='*70}")
    
    # Save
    output_dir = Path('analysis_results/baseline_v3_complete')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / 'michel_energy_analysis.json', 'w') as f:
        json.dump({
            'summary': {
                'total_instances': total_instances,
                'true_michel_mean_mev': float(np.mean(all_true_energies)),
                'true_michel_std_mev': float(np.std(all_true_energies)),
                'pred_michel_mean_mev': float(np.mean(all_pred_energies)),
                'pred_michel_std_mev': float(np.std(all_pred_energies)),
                'true_purity_mean': float(np.mean(all_true_purities)),
                'pred_purity_mean': float(np.mean(all_pred_purities)),
                'pred_true_ratio': float(np.sum(all_pred_energies)/np.sum(all_true_energies)),
            },
            'all_instance_details': [r['instance_details'] for r in all_results]
        }, f, indent=2)
    
    print(f"\nSaved to {output_dir}/michel_energy_analysis.json")

if __name__ == '__main__':
    main()
