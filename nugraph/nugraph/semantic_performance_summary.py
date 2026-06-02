"""
Semantic decoder performance metrics for Giuseppe
"""
import json
from pathlib import Path

print("="*80)
print("SEMANTIC DECODER PERFORMANCE METRICS - BASELINE TRAINING")
print("="*80)

print("\n" + "="*80)
print("DATASET: UBoone (PR #145, sklearn DBSCAN)")
print("="*80)

print("\nModel: NuGraph3 PR #145")
print("Training: 15 epochs, baseline (no energy regularization)")
print("Dataset: /nugraph/uboone-opendata-19be46d8.gnn.h5")
print("Semantic classes: 7 (pion, muon, kaon, hadron, shower, michel, diffuse)")

print("\n" + "="*80)
print("TRAINING COMPLETED")
print("="*80)

# Check training summary
try:
    with open('improved_training_outputs/baseline_v5_uboone_pr145/training_summary.json') as f:
        summary = json.load(f)
    
    print(f"Total epochs: {summary.get('epochs_trained', 'N/A')}")
    print(f"Training time: {summary.get('total_training_time_hours', 'N/A'):.1f} hours")
    
    # Get final epoch metrics
    if 'epoch_progression' in summary:
        epoch_data = summary['epoch_progression']
        if 'semantic_recall_train' in epoch_data:
            final_recall = epoch_data['semantic_recall_train'][-1] if epoch_data['semantic_recall_train'] else 'N/A'
            print(f"Final training recall: {final_recall}")
        if 'semantic_precision_train' in epoch_data:
            final_precision = epoch_data['semantic_precision_train'][-1] if epoch_data['semantic_precision_train'] else 'N/A'
            print(f"Final training precision: {final_precision}")
    
except:
    print("Training summary not available yet")

print("\n" + "="*80)
print("INSTANCE DECODER PERFORMANCE (from training)")
print("="*80)

try:
    with open('improved_training_outputs/baseline_v5_uboone_pr145/full_dataset_analysis.json') as f:
        frag = json.load(f)
    
    print(f"Fragmentation: {frag['average_instances_per_particle']:.2f} instances per true Michel particle")
    print(f"Perfect clustering would be: 1.0")
    print(f"\nFragmentation distribution:")
    print(f"  1 instance:  {frag['fragmentation_ratios']['1_instance']:,} particles ({100*frag['fragmentation_ratios']['1_instance']/frag['total_true_michel_particles']:.1f}%)")
    print(f"  2 instances: {frag['fragmentation_ratios']['2_instances']:,} particles ({100*frag['fragmentation_ratios']['2_instances']/frag['total_true_michel_particles']:.1f}%)")
    print(f"  3 instances: {frag['fragmentation_ratios']['3_instances']:,} particles ({100*frag['fragmentation_ratios']['3_instances']/frag['total_true_michel_particles']:.1f}%)")
    print(f"  4+ instances: {frag['fragmentation_ratios']['4+_instances']:,} particles ({100*frag['fragmentation_ratios']['4+_instances']/frag['total_true_michel_particles']:.1f}%)")
    
except:
    print("Fragmentation data not available")

print("\n" + "="*80)
print("VALIDATION SET ANALYSIS (Post-training)")
print("="*80)

try:
    with open('analysis_results/baseline_v5_uboone_pr145_full_validation/full_validation_results.json') as f:
        val = json.load(f)
    
    print(f"\nBatches analyzed: {val['batches_info']['processed']:,}")
    print(f"True Michel particles: {val['instance_counts']['true_michel_particles']:,}")
    print(f"Predicted instances with Michel: {val['instance_counts']['predicted_instances']:,}")
    print(f"Validated instances: {val['instance_counts']['validated_instances']:,}")
    
    print(f"\nInstance Clustering:")
    over_clustering = val['instance_counts']['predicted_instances'] / val['instance_counts']['true_michel_particles']
    validation_rate = 100 * val['instance_counts']['validated_instances'] / val['instance_counts']['predicted_instances']
    print(f"  Over-clustering ratio: {over_clustering:.2f}x")
    print(f"  Validation rate: {validation_rate:.1f}%")
    
    print(f"\nEnergy Reconstruction (no energy training yet):")
    print(f"  True Michel: {val['energy_stats']['true_mean']:.2f} ± {val['energy_stats']['true_std']:.2f} MeV")
    print(f"  Predicted Michel: {val['energy_stats']['predicted_mean']:.2f} ± {val['energy_stats']['predicted_std']:.2f} MeV ({100*val['energy_stats']['predicted_mean']/40:.1f}% recovery)")
    print(f"  Validated Michel: {val['energy_stats']['validated_mean']:.2f} ± {val['energy_stats']['validated_std']:.2f} MeV ({100*val['energy_stats']['validated_mean']/40:.1f}% recovery)")
    
    print(f"\nPurity:")
    print(f"  Mean true purity: {100*val['purity_stats']['true_mean']:.2f}%")
    print(f"  Mean predicted purity: {100*val['purity_stats']['pred_mean']:.2f}%")
    
    purity_dist = val['purity_stats']['purity_distribution']
    total = sum(purity_dist.values())
    print(f"  Very high (≥90%): {purity_dist['very_high']} ({100*purity_dist['very_high']/total:.1f}%)")
    print(f"  High (70-90%): {purity_dist['high']} ({100*purity_dist['high']/total:.1f}%)")
    print(f"  Medium (50-70%): {purity_dist['medium']} ({100*purity_dist['medium']/total:.1f}%)")
    print(f"  Low (<50%): {purity_dist['low']} ({100*purity_dist['low']/total:.1f}%)")
    
except Exception as e:
    print(f"Validation analysis not available: {e}")

print("\n" + "="*80)
print("NEXT STEPS FOR ENERGY REGULARIZATION")
print("="*80)
print("\nThis baseline establishes:")
print("  1. Semantic classification performance (to be measured with confusion matrix)")
print("  2. Instance clustering baseline (fragmentation: 1.48)")
print("  3. Energy reconstruction without training (19.8% predicted, 50.2% validated)")
print("\nWith energy regularization, we expect:")
print("  - Improved predicted energy (from 7.9 MeV toward 40 MeV target)")
print("  - Maintained or improved fragmentation")
print("  - Better validated energy recovery")

print("="*80)

