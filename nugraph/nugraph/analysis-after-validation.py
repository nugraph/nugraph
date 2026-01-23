#!/usr/bin/env python
"""
Standalone script to inspect Michel cluster data from training
This script loads a trained model and analyzes cluster information
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Add your nugraph path if needed
sys.path.insert(0, '/home/msingh1/nugraph/nugraph/nugraph')

def setup_nugraph_environment():
    """Setup nugraph environment variables"""
    try:
        current_file = os.path.abspath(__file__)
        nugraph_dir = '/home/msingh1/nugraph/nugraph/nugraph'  # Adjust this path
        
        if nugraph_dir not in sys.path:
            sys.path.insert(0, nugraph_dir)
        
        if 'NUGRAPH_DIR' not in os.environ:
            os.environ['NUGRAPH_DIR'] = nugraph_dir
        if 'NUGRAPH_DATA' not in os.environ:
            os.environ['NUGRAPH_DATA'] = '/nugraph'
        if 'NUGRAPH_LOG' not in os.environ:
            os.environ['NUGRAPH_LOG'] = os.path.join(nugraph_dir, 'logs')
            
        print(f"NuGraph environment setup: {nugraph_dir}")
        return True
        
    except Exception as e:
        print(f"NuGraph environment setup failed: {e}")
        return False

setup_nugraph_environment()

def fix_batch_structure(batch):
    """Fix batch structure for all node types including sp"""
    try:
        for node_type in batch.node_types:
            node_store = batch.get_node_store(node_type)
            
            # Skip if node store has no nodes
            if node_store.num_nodes == 0:
                continue
        
            # Initialize features for empty node types
            if node_type == 'sp' and (not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0):
                device = batch.get_node_store('hit').x.device
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        
            elif node_type == 'evt' and (not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0):
                device = batch.get_node_store('hit').x.device  
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
            
            elif node_type == 'particle-truth' and (not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0):
                device = batch.get_node_store('hit').x.device
                node_store.x = torch.zeros(node_store.num_nodes, 8, device=device)
        
            # Ensure proper batch slicing
            if hasattr(batch, '_slice_dict') and node_type not in batch._slice_dict:
                if hasattr(node_store, 'ptr') and node_store.ptr is not None:
                    batch._slice_dict[node_type] = {'x': node_store.ptr}
                else:
                    device = batch.get_node_store('hit').x.device
                    # Safer ptr calculation
                    if batch.num_graphs > 0:
                        step_size = max(1, node_store.num_nodes // batch.num_graphs)
                        node_store.ptr = torch.arange(0, node_store.num_nodes + step_size, step_size, 
                                                     device=device, dtype=torch.long)
                        # Ensure the last element is exactly num_nodes
                        if node_store.ptr[-1] != node_store.num_nodes:
                            node_store.ptr[-1] = node_store.num_nodes
                    else:
                        node_store.ptr = torch.tensor([0, node_store.num_nodes], device=device, dtype=torch.long)
                    batch._slice_dict[node_type] = {'x': node_store.ptr}
        
            # Ensure proper increment dict
            if hasattr(batch, '_inc_dict') and node_type not in batch._inc_dict:
                device = batch.get_node_store('hit').x.device
                batch._inc_dict[node_type] = {'x': torch.zeros(batch.num_graphs, device=device, dtype=torch.long)}
                    
    except Exception as e:
        print(f"Batch fixing error: {e}")

    return batch

class ClusterDataInspector:
    """Inspect and analyze cluster data from a batch"""
    
    def __init__(self, michel_threshold=0.28, overlap_threshold=0.5):
        self.michel_threshold = michel_threshold
        self.overlap_threshold = overlap_threshold
        self.cluster_data = []
        
    def analyze_single_batch(self, batch, predictions):
        """Analyze a single batch and return cluster information"""
        
        if ('hit', 'cluster-truth', 'particle-truth') not in batch.edge_types:
            print("No ground truth clustering edges found")
            return []
        
        hit_store = batch.get_node_store('hit')
        if 'y_semantic' not in hit_store:
            print("No semantic labels found")
            return []
        
        # Get ground truth clustering
        truth_edge_type = ('hit', 'cluster-truth', 'particle-truth')
        y_semantic = hit_store['y_semantic']
        edge_index = batch[truth_edge_type].edge_index
        hit_indices = edge_index[0]
        particle_indices = edge_index[1]
        
        # Get predicted Michel probabilities
        probabilities = torch.softmax(predictions, dim=1)
        michel_probs = probabilities[:, 3]
        
        # Find particles with Michel hits
        michel_mask = y_semantic == 3
        michel_hit_indices = torch.where(michel_mask)[0]
        
        if len(michel_hit_indices) == 0:
            print("No Michel hits found in this batch")
            return []
        
        michel_particles = set()
        for hit_idx in michel_hit_indices:
            particle_mask = hit_indices == hit_idx
            if torch.any(particle_mask):
                particle_id = particle_indices[particle_mask][0]
                michel_particles.add(particle_id.item())
        
        cluster_info_list = []
        
        for particle_id in michel_particles:
            particle_mask = particle_indices == particle_id
            particle_hit_indices = hit_indices[particle_mask]
            
            # Calculate energy
            particle_energies = hit_store['x_raw'][particle_hit_indices, 2]
            total_energy_mev = torch.sum(particle_energies) * 0.00580717
            
            # Calculate Michel fraction
            particle_semantic_labels = y_semantic[particle_hit_indices]
            michel_fraction = torch.sum(particle_semantic_labels == 3).float() / len(particle_hit_indices)
            
            # Get all semantic labels for this particle
            semantic_counts = {}
            for i in range(5):  # 0=MIP, 1=HIP, 2=Shower, 3=Michel, 4=Diffuse
                count = torch.sum(particle_semantic_labels == i).item()
                semantic_counts[f'label_{i}_count'] = count
            
            # Calculate predicted Michel probability
            particle_michel_probs = michel_probs[particle_hit_indices]
            predicted_avg_michel_prob = torch.mean(particle_michel_probs).item()
            predicted_max_michel_prob = torch.max(particle_michel_probs).item()
            predicted_min_michel_prob = torch.min(particle_michel_probs).item()
            predicted_std_michel_prob = torch.std(particle_michel_probs).item()
            
            would_be_predicted = predicted_avg_michel_prob > self.michel_threshold
            
            cluster_info = {
                'cluster_id': f'true_{particle_id}',
                'particle_id': particle_id,
                'energy_mev': total_energy_mev.item(),
                'num_hits': len(particle_hit_indices),
                'michel_fraction': michel_fraction.item(),
                'predicted_avg_michel_prob': predicted_avg_michel_prob,
                'predicted_max_michel_prob': predicted_max_michel_prob,
                'predicted_min_michel_prob': predicted_min_michel_prob,
                'predicted_std_michel_prob': predicted_std_michel_prob,
                'would_be_predicted': would_be_predicted,
                'cluster_type': 'true',
                **semantic_counts  # Add individual label counts
            }
            
            cluster_info_list.append(cluster_info)
        
        return cluster_info_list
    
    def load_and_analyze_data(self, data_path, checkpoint_path=None, num_batches=10):
        """Load model and data, then analyze cluster information"""
        
        # Import nugraph components
        import nugraph
        from nugraph.data import H5DataModule
        from nugraph.models.nugraph3.decoders.spacepoint import SpacepointDecoder
        import nugraph.models.nugraph3.decoders
        nugraph.models.nugraph3.decoders.SpacepointDecoder = SpacepointDecoder
        from nugraph.models.nugraph3.nugraph3 import NuGraph3
        
        # Load data
        print(f"Loading data from: {data_path}")
        nudata = H5DataModule(data_path, batch_size=1)  # Use batch_size=1 for easier analysis
        
        # Create model
        model = NuGraph3(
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
            use_checkpointing=False,  # Disable for inference
            lr=0.001
        )
        
        # Load checkpoint if provided
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['state_dict'])
        
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        
        # Add SP node fixes to the model
        def fix_sp_node_features(batch):
            try:
                sp_store = batch.get_node_store('sp')
                if not hasattr(sp_store, 'x') or sp_store.x is None or sp_store.x.size(1) == 0:
                    device = batch.get_node_store('hit').x.device
                    sp_store.x = torch.zeros(sp_store.num_nodes, 16, device=device)
            except Exception as e:
                print(f"Warning: Could not fix sp node features: {e}")
            return batch
        
        original_forward = model.forward
        
        def fixed_forward(data, stage=None):
            data = fix_sp_node_features(data)
            return original_forward(data, stage)
        
        model.forward = fixed_forward
        
        # Apply transform
        transform = NuGraph3.transform(nudata.planes)
        nudata.transform = transform
        
        # Get validation dataloader
        val_loader = nudata.val_dataloader()
        
        print(f"Analyzing {num_batches} batches...")
        all_cluster_data = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx >= num_batches:
                    break
                
                print(f"Processing batch {batch_idx + 1}/{num_batches}")
                
                # Apply batch structure fixes
                batch = fix_batch_structure(batch)
                
                if torch.cuda.is_available():
                    batch = batch.cuda()
                
                # Run model inference
                output = model(batch)
                
                # Get semantic predictions
                hit_store = batch.get_node_store('hit')
                if 'x_semantic' in hit_store:
                    predictions = hit_store['x_semantic']
                    
                    # Analyze this batch
                    batch_clusters = self.analyze_single_batch(batch, predictions)
                    all_cluster_data.extend(batch_clusters)
                    
                    print(f"  Found {len(batch_clusters)} Michel particles in this batch")
        
        self.cluster_data = all_cluster_data
        print(f"\nTotal Michel particles analyzed: {len(all_cluster_data)}")
        return all_cluster_data
    
    def save_cluster_data(self, output_path):
        """Save cluster data to JSON and CSV files"""
        if not self.cluster_data:
            print("No cluster data to save")
            return
        
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        json_path = output_path.replace('.csv', '.json')
        with open(json_path, 'w') as f:
            json.dump(self.cluster_data, f, indent=2)
        print(f"Cluster data saved to: {json_path}")
        
        # Save as CSV
        df = pd.DataFrame(self.cluster_data)
        df.to_csv(output_path, index=False)
        print(f"Cluster data saved to: {output_path}")
        
        return df
    
    def print_cluster_summary(self):
        """Print summary statistics of cluster data"""
        if not self.cluster_data:
            print("No cluster data available")
            return
        
        df = pd.DataFrame(self.cluster_data)
        
        print("\n" + "="*60)
        print("MICHEL CLUSTER ANALYSIS SUMMARY")
        print("="*60)
        
        print(f"\nTotal Michel particles: {len(df)}")
        
        # Energy statistics
        print(f"\nEnergy Statistics:")
        print(f"  Mean energy: {df['energy_mev'].mean():.2f} MeV")
        print(f"  Std energy: {df['energy_mev'].std():.2f} MeV")
        print(f"  Min energy: {df['energy_mev'].min():.2f} MeV")
        print(f"  Max energy: {df['energy_mev'].max():.2f} MeV")
        
        # Prediction statistics
        print(f"\nPrediction Statistics:")
        print(f"  Mean predicted prob: {df['predicted_avg_michel_prob'].mean():.3f}")
        print(f"  Std predicted prob: {df['predicted_avg_michel_prob'].std():.3f}")
        print(f"  Would be predicted (>{self.michel_threshold}): {df['would_be_predicted'].sum()}/{len(df)} ({100*df['would_be_predicted'].mean():.1f}%)")
        
        # Michel fraction statistics
        print(f"\nPurity Statistics:")
        print(f"  Mean Michel fraction: {df['michel_fraction'].mean():.3f}")
        print(f"  Particles with >90% Michel hits: {(df['michel_fraction'] > 0.9).sum()}")
        print(f"  Particles with >50% Michel hits: {(df['michel_fraction'] > 0.5).sum()}")
        
        # Hit count statistics
        print(f"\nHit Count Statistics:")
        print(f"  Mean hits per particle: {df['num_hits'].mean():.1f}")
        print(f"  Min hits: {df['num_hits'].min()}")
        print(f"  Max hits: {df['num_hits'].max()}")
        
        # Show some individual examples
        print(f"\n" + "="*40)
        print("EXAMPLE PARTICLES")
        print("="*40)
        
        # Highest energy
        highest_energy = df.loc[df['energy_mev'].idxmax()]
        print(f"\nHighest Energy Particle:")
        print(f"  ID: {highest_energy['particle_id']}")
        print(f"  Energy: {highest_energy['energy_mev']:.1f} MeV")
        print(f"  Predicted prob: {highest_energy['predicted_avg_michel_prob']:.3f}")
        print(f"  Michel fraction: {highest_energy['michel_fraction']:.3f}")
        print(f"  Hits: {highest_energy['num_hits']}")
        
        # Highest prediction probability
        highest_prob = df.loc[df['predicted_avg_michel_prob'].idxmax()]
        print(f"\nHighest Predicted Probability Particle:")
        print(f"  ID: {highest_prob['particle_id']}")
        print(f"  Energy: {highest_prob['energy_mev']:.1f} MeV")
        print(f"  Predicted prob: {highest_prob['predicted_avg_michel_prob']:.3f}")
        print(f"  Michel fraction: {highest_prob['michel_fraction']:.3f}")
        print(f"  Hits: {highest_prob['num_hits']}")
        
        # Lowest prediction probability
        lowest_prob = df.loc[df['predicted_avg_michel_prob'].idxmin()]
        print(f"\nLowest Predicted Probability Particle:")
        print(f"  ID: {lowest_prob['particle_id']}")
        print(f"  Energy: {lowest_prob['energy_mev']:.1f} MeV")
        print(f"  Predicted prob: {lowest_prob['predicted_avg_michel_prob']:.3f}")
        print(f"  Michel fraction: {lowest_prob['michel_fraction']:.3f}")
        print(f"  Hits: {lowest_prob['num_hits']}")
        
        print("="*60)

def main():
    """Main function to run cluster analysis"""
    
    # Configuration - adjust these paths
    DATA_PATH = '/nugraph/NG2-paper.gnn.h5'
    CHECKPOINT_PATH = '/home/msingh1/nugraph/nugraph/nugraph/improved_training_outputs/michel_analysis_v1/checkpoints/last.ckpt'
    OUTPUT_PATH = './cluster_analysis_results.csv'
    NUM_BATCHES = 20  # Number of batches to analyze
    
    # Create inspector
    inspector = ClusterDataInspector(michel_threshold=0.28, overlap_threshold=0.5)
    
    # Load and analyze data
    try:
        cluster_data = inspector.load_and_analyze_data(
            data_path=DATA_PATH,
            checkpoint_path=CHECKPOINT_PATH,
            num_batches=NUM_BATCHES
        )
        
        # Print summary
        inspector.print_cluster_summary()
        
        # Save data
        df = inspector.save_cluster_data(OUTPUT_PATH)
        
        # Optional: Create some plots
        if len(cluster_data) > 0:
            plt.figure(figsize=(15, 5))
            
            # Energy vs prediction probability
            plt.subplot(1, 3, 1)
            plt.scatter(df['energy_mev'], df['predicted_avg_michel_prob'], alpha=0.6)
            plt.axhline(y=0.28, color='red', linestyle='--', label='Threshold')
            plt.axvline(x=40, color='green', linestyle='--', label='Target Energy')
            plt.xlabel('Energy (MeV)')
            plt.ylabel('Predicted Michel Prob')
            plt.title('Energy vs Prediction Probability')
            plt.legend()
            
            # Michel fraction vs prediction probability
            plt.subplot(1, 3, 2)
            plt.scatter(df['michel_fraction'], df['predicted_avg_michel_prob'], alpha=0.6)
            plt.axhline(y=0.28, color='red', linestyle='--', label='Threshold')
            plt.xlabel('Michel Fraction')
            plt.ylabel('Predicted Michel Prob')
            plt.title('Purity vs Prediction Probability')
            plt.legend()
            
            # Energy distribution
            plt.subplot(1, 3, 3)
            plt.hist(df['energy_mev'], bins=30, alpha=0.7, edgecolor='black')
            plt.axvline(x=40, color='green', linestyle='--', label='Target: 40 MeV')
            plt.xlabel('Energy (MeV)')
            plt.ylabel('Count')
            plt.title('True Michel Energy Distribution')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig('cluster_analysis_plots.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("Plots saved to: cluster_analysis_plots.png")
        
    except Exception as e:
        print(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()