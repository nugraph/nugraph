#!/usr/bin/env python
"""
True vs Predicted Michel Energy Spectrum Comparison
Generates three-panel plot comparing true and predicted Michel cluster energy distributions
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set environment variables
os.environ['WANDB_MODE'] = 'disabled'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

def setup_nugraph_environment():
    """Setup nugraph environment variables"""
    try:
        current_file = os.path.abspath(__file__)
        nugraph_dir = os.path.dirname(current_file)
        
        if nugraph_dir not in sys.path:
            sys.path.insert(0, nugraph_dir)
        
        if 'NUGRAPH_DIR' not in os.environ:
            os.environ['NUGRAPH_DIR'] = nugraph_dir
        if 'NUGRAPH_DATA' not in os.environ:
            os.environ['NUGRAPH_DATA'] = '/nugraph'
        if 'NUGRAPH_LOG' not in os.environ:
            os.environ['NUGRAPH_LOG'] = os.path.join(nugraph_dir, 'logs')
            
        print(f"✅ NuGraph environment setup: {nugraph_dir}")
        return True
        
    except Exception as e:
        print(f"⚠️  NuGraph environment setup failed: {e}")
        return False

# Setup environment
setup_nugraph_environment()
plt.switch_backend('Agg')

def fix_batch_structure(batch):
    """Fix batch structure for all node types"""
    try:
        for node_type in batch.node_types:
            node_store = batch.get_node_store(node_type)
        
            if node_type == 'sp' and (not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0):
                device = batch.get_node_store('hit').x.device
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        
            elif node_type == 'evt' and (not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0):
                device = batch.get_node_store('hit').x.device  
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
            
            elif node_type == 'particle-truth' and (not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0):
                device = batch.get_node_store('hit').x.device
                node_store.x = torch.zeros(node_store.num_nodes, 8, device=device)
        
            if hasattr(batch, '_slice_dict') and node_type not in batch._slice_dict:
                if hasattr(node_store, 'ptr'):
                    batch._slice_dict[node_type] = {'x': node_store.ptr}
                else:
                    device = batch.get_node_store('hit').x.device
                    node_store.ptr = torch.arange(0, node_store.num_nodes + 1, 
                                                 node_store.num_nodes // batch.num_graphs, 
                                                 device=device, dtype=torch.long)
                    batch._slice_dict[node_type] = {'x': node_store.ptr}
        
            if hasattr(batch, '_inc_dict') and node_type not in batch._inc_dict:
                device = batch.get_node_store('hit').x.device
                batch._inc_dict[node_type] = {'x': torch.zeros(batch.num_graphs, device=device, dtype=torch.long)}
                    
    except Exception as e:
        print(f"Batch fixing error: {e}")

    return batch

def fix_sp_node_features(batch):
    """Initialize empty sp node features"""
    try:
        sp_store = batch.get_node_store('sp')
        if not hasattr(sp_store, 'x') or sp_store.x is None or sp_store.x.size(1) == 0:
            device = batch.get_node_store('hit').x.device
            sp_store.x = torch.zeros(sp_store.num_nodes, 16, device=device)
    except Exception as e:
        print(f"Warning: Could not fix sp node features: {e}")
    return batch

class CorrectedMichelEnergyAnalyzer:
   """Corrected analyzer using instance decoder for predicted and truth edges for true clusters"""
   
   def __init__(self, michel_threshold=0.15, verbose=False):
       self.michel_threshold = michel_threshold
       self.verbose = verbose
       self.true_clusters = []
       self.predicted_clusters = []
       
   def analyze_batch(self, batch, predictions=None):
       """Analyze both true and predicted Michel clusters"""
       
       # Analyze true Michel clusters using ground truth edges
       true_clusters = self._analyze_true_clusters_with_truth_edges(batch)
       self.true_clusters.extend(true_clusters)
       
       # Analyze predicted Michel clusters using instance decoder + predictions
       if predictions is not None:
           pred_clusters = self._analyze_predicted_clusters_with_instance_decoder(batch, predictions)
           self.predicted_clusters.extend(pred_clusters)
       
       if self.verbose:
           print(f"   True Michel clusters: {len(true_clusters)}")
           print(f"   Predicted Michel clusters: {len(pred_clusters) if predictions is not None else 0}")
   
   def _analyze_true_clusters_with_truth_edges(self, batch):
       """Analyze true Michel clusters using ground truth cluster edges"""
       try:
           hit_store = batch.get_node_store('hit')
           
           # Check if ground truth clustering edges are available
           truth_edge_type = ('hit', 'cluster-truth', 'particle-truth')
           if truth_edge_type not in batch.edge_types:
               if self.verbose:
                   print("   Missing ground truth clustering edges")
               return []
           
           # Check if semantic labels are available
           if 'y_semantic' not in hit_store:
               if self.verbose:
                   print("   Missing semantic labels")
               return []
           
           y_semantic = hit_store['y_semantic']
           
           # Get ground truth clustering from edges
           edge_index = batch[truth_edge_type].edge_index
           hit_indices = edge_index[0]
           particle_indices = edge_index[1]
           
           # Find Michel hits in ground truth
           michel_mask = y_semantic == 3
           michel_hit_indices = torch.where(michel_mask)[0]
           
           if len(michel_hit_indices) == 0:
               return []
           
           # Find which particles contain Michel hits
           michel_particles = set()
           for hit_idx in michel_hit_indices:
               # Find which particle this Michel hit belongs to
               particle_mask = hit_indices == hit_idx
               if torch.any(particle_mask):
                   particle_id = particle_indices[particle_mask][0]
                   michel_particles.add(particle_id.item())
           
           clusters = []
           
           # For each particle that contains Michel hits
           for particle_id in michel_particles:
               # Get ALL hits belonging to this particle
               particle_mask = particle_indices == particle_id
               particle_hit_indices = hit_indices[particle_mask]
               
               # Calculate total energy for this particle
               particle_energies = hit_store['x_raw'][particle_hit_indices, 2]
               total_energy_raw = torch.sum(particle_energies)
               total_energy_mev = total_energy_raw * 0.00580717
               
               # Check purity: what fraction is actually Michel
               particle_semantic_labels = y_semantic[particle_hit_indices]
               michel_fraction = torch.sum(particle_semantic_labels == 3).float() / len(particle_hit_indices)
               
               cluster_info = {
                   'cluster_id': f'true_{particle_id}',
                   'energy_mev': total_energy_mev.item(),
                   'num_hits': len(particle_hit_indices),
                   'michel_fraction': michel_fraction.item(),
                   'cluster_type': 'true'
               }
               
               clusters.append(cluster_info)
           
           return clusters
           
       except Exception as e:
           if self.verbose:
               print(f"True cluster analysis error: {e}")
           return []
   
   def _analyze_predicted_clusters_with_instance_decoder(self, batch, predictions):
       """Analyze predicted Michel clusters using instance decoder"""
       try:
           hit_store = batch.get_node_store('hit')
           
           # Check if instance decoder edges are available
           edge_type = ('hit', 'cluster', 'particle')
           if edge_type not in batch.edge_types:
               if self.verbose:
                   print("   No instance decoder edges found")
               return []
           
           # Get instance decoder clustering
           edge_index = batch[edge_type].edge_index
           hit_indices = edge_index[0]
           instance_indices = edge_index[1]
           
           # Safety check for valid indices
           max_hit_index = hit_store['x_raw'].size(0) - 1
           valid_mask = hit_indices <= max_hit_index
           if not torch.all(valid_mask):
               if self.verbose:
                   print("   Filtering invalid hit indices")
               hit_indices = hit_indices[valid_mask]
               instance_indices = instance_indices[valid_mask]
           
           # Get Michel probabilities from model predictions
           probabilities = torch.softmax(predictions, dim=1)
           michel_probs = probabilities[:, 3]  # Michel class probability
           
           # Process each predicted instance
           unique_instances = torch.unique(instance_indices)
           clusters = []
           
           for instance_id in unique_instances:
               instance_mask = instance_indices == instance_id
               instance_hits = hit_indices[instance_mask]
               
               if torch.any(instance_hits >= hit_store['x_raw'].size(0)):
                   continue
               
               # Calculate average Michel probability for this cluster
               instance_michel_probs = michel_probs[instance_hits]
               avg_michel_prob = torch.mean(instance_michel_probs)
               
               # Only consider clusters with sufficient Michel confidence
               if avg_michel_prob > self.michel_threshold:
                   # Calculate total energy for this predicted Michel cluster
                   instance_energies = hit_store['x_raw'][instance_hits, 2]
                   total_energy_raw = torch.sum(instance_energies)
                   total_energy_mev = total_energy_raw * 0.00580717
                   
                   # Check ground truth for validation (if available)
                   true_michel_fraction = 0.0
                   if 'y_semantic' in hit_store:
                       instance_gt_labels = hit_store['y_semantic'][instance_hits]
                       true_michel_fraction = torch.sum(instance_gt_labels == 3).float() / len(instance_hits)
                   
                   cluster_info = {
                       'cluster_id': f'pred_{instance_id.item()}',
                       'energy_mev': total_energy_mev.item(),
                       'num_hits': len(instance_hits),
                       'avg_michel_prob': avg_michel_prob.item(),
                       'true_michel_fraction': true_michel_fraction.item(),
                       'cluster_type': 'predicted'
                   }
                   
                   clusters.append(cluster_info)
           
           return clusters
           
       except Exception as e:
           if self.verbose:
               print(f"Predicted cluster analysis error: {e}")
           return []
   
   def get_energy_data(self):
       """Get energy data for plotting"""
       true_energies = [c['energy_mev'] for c in self.true_clusters]
       pred_energies = [c['energy_mev'] for c in self.predicted_clusters]
       
       return true_energies, pred_energies
   
   def set_michel_threshold(self, threshold):
       """Update Michel probability threshold"""
       self.michel_threshold = threshold
       # Refilter predicted clusters with new threshold
       filtered_clusters = []
       for cluster in self.predicted_clusters:
           if cluster.get('avg_michel_prob', 1.0) > threshold:
               filtered_clusters.append(cluster)
       self.predicted_clusters = filtered_clusters

def evaluate_energy_spectra(checkpoint_path, data_path, output_dir, num_batches=50, use_train_data=False):
    """Evaluate and compare true vs predicted Michel energy spectra"""
    
    print(f"🔍 Michel Energy Spectrum Analysis")
    print(f"📁 Checkpoint: {checkpoint_path}")
    print(f"📊 Data: {data_path}")
    print(f"🎯 Using {'training' if use_train_data else 'validation'} data")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Import libraries
        import nugraph
        from nugraph.data import H5DataModule
        from nugraph.models.nugraph3.decoders.spacepoint import SpacepointDecoder
        import nugraph.models.nugraph3.decoders
        nugraph.models.nugraph3.decoders.SpacepointDecoder = SpacepointDecoder
        from nugraph.models.nugraph3.nugraph3 import NuGraph3
        
        # Load data
        print('📊 Loading data module...')
        nudata = H5DataModule(data_path, batch_size=1)
        transform = NuGraph3.transform(nudata.planes)
        nudata.transform = transform
        
        # Apply batch fixes
        if use_train_data:
            original_dataloader = nudata.train_dataloader
        else:
            original_dataloader = nudata.val_dataloader

        def fixed_dataloader():
            loader = original_dataloader()
            class FixedLoader:
                def __init__(self, original_loader):
                    self.original_loader = original_loader
                def __iter__(self):
                    for batch in self.original_loader:
                        yield fix_batch_structure(batch)
                def __len__(self):
                    return len(self.original_loader)
            return FixedLoader(loader)

        if use_train_data:
            nudata.train_dataloader = fixed_dataloader
            data_loader_func = nudata.train_dataloader
        else:
            nudata.val_dataloader = fixed_dataloader
            data_loader_func = nudata.val_dataloader
        
        # Load model
        print('🧠 Loading model from checkpoint...')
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
        
        # Apply sp fixes
        original_forward = model.forward
        
        def fixed_forward(data, stage=None):
            data = fix_sp_node_features(data)
            return original_forward(data, stage)
        
        model.forward = fixed_forward
        
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
            print("✅ Model on GPU")
        
        # Initialize analyzer
        michel_analyzer = CorrectedMichelEnergyAnalyzer(verbose=True)
        
        print(f"🔍 Analyzing {num_batches} batches...")
        
        # Process batches
        data_loader = data_loader_func()
        processed_batches = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                if processed_batches >= num_batches:
                    break
                
                try:
                    if torch.cuda.is_available():
                        batch = batch.to('cuda')
                    
                    # Get model predictions
                    outputs = model(batch)
                    
                    # Handle different output formats
                    predictions = None
                    if isinstance(outputs, tuple):
                        if len(outputs) >= 2:
                            loss, metrics = outputs[:2]
                            if hasattr(metrics, 'keys') and 'x_semantic' in metrics:
                                predictions = metrics['x_semantic']
                            else:
                                hit_store = batch.get_node_store('hit')
                                if 'x_semantic' in hit_store:
                                    predictions = hit_store['x_semantic']
                    elif isinstance(outputs, dict) and 'x_semantic' in outputs:
                        predictions = outputs['x_semantic']
                    
                    # Analyze both true and predicted clusters
                    michel_analyzer.analyze_batch(batch, predictions)
                    
                    if batch_idx % 10 == 0:
                        print(f"   Processed batch {batch_idx}")
                    
                    processed_batches += 1
                    
                except Exception as e:
                    print(f"   Error processing batch {batch_idx}: {e}")
                    continue
        
        print(f"✅ Analysis complete!")
        print(f"   True Michel clusters: {len(michel_analyzer.true_clusters)}")
        print(f"   Predicted Michel clusters: {len(michel_analyzer.predicted_clusters)}")
        
        # Generate three-panel energy spectrum plot
        generate_three_panel_plot(michel_analyzer, output_dir)
        
        # Save detailed results
        save_energy_data(michel_analyzer, output_dir)
        
        print(f"📊 Results saved to: {output_dir}")
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()

def generate_three_panel_plot(michel_analyzer, output_dir):
    """Generate three-panel energy spectrum comparison plot"""
    print("📊 Generating three-panel energy spectrum plot...")
    
    true_energies, pred_energies = michel_analyzer.get_energy_data()
    
    if len(true_energies) == 0 and len(pred_energies) == 0:
        print("⚠️  No energy data found for plotting")
        return
    
    # Create figure with three panels
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Energy bins
    bins = np.linspace(0, 100, 51)  # 0-100 MeV in 2 MeV bins
    
    # Panel 1: True Michel Energy Spectrum
    ax1 = axes[0]
    if len(true_energies) > 0:
        true_energies = np.array(true_energies)
        ax1.hist(true_energies, bins=bins, alpha=0.7, color='green', 
                 edgecolor='black', label=f'True Michel (n={len(true_energies)})')
    
    ax1.set_xlabel('Energy (MeV)')
    ax1.set_ylabel('Number of Clusters')
    ax1.set_title('True Michel Clusters\n(Ground Truth Labels)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Predicted Michel Energy Spectrum
    ax2 = axes[1]
    if len(pred_energies) > 0:
        pred_energies = np.array(pred_energies)
        ax2.hist(pred_energies, bins=bins, alpha=0.7, color='blue', 
                 edgecolor='black', label=f'Predicted Michel (n={len(pred_energies)})')
    
    ax2.set_xlabel('Energy (MeV)')
    ax2.set_ylabel('Number of Clusters')
    ax2.set_title('Predicted Michel Clusters\n(Model Predictions)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Overlay Comparison
    ax3 = axes[2]
    if len(true_energies) > 0:
        ax3.hist(true_energies, bins=bins, alpha=0.6, color='green', 
                 edgecolor='black', label=f'True Michel (n={len(true_energies)})')
    if len(pred_energies) > 0:
        ax3.hist(pred_energies, bins=bins, alpha=0.6, color='blue', 
                 edgecolor='black', label=f'Predicted Michel (n={len(pred_energies)})')
    
    ax3.set_xlabel('Energy (MeV)')
    ax3.set_ylabel('Number of Clusters')
    ax3.set_title('True vs Predicted Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = output_dir / "michel_energy_spectrum_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Three-panel plot saved: {plot_path}")
    
    # Print statistics
    print(f"\n📊 Energy Statistics:")
    if len(true_energies) > 0:
        print(f"   True Michel - Mean: {np.mean(true_energies):.2f} MeV, Median: {np.median(true_energies):.2f} MeV")
        print(f"   True Michel - Range: {np.min(true_energies):.2f} - {np.max(true_energies):.2f} MeV")
    if len(pred_energies) > 0:
        print(f"   Predicted Michel - Mean: {np.mean(pred_energies):.2f} MeV, Median: {np.median(pred_energies):.2f} MeV")
        print(f"   Predicted Michel - Range: {np.min(pred_energies):.2f} - {np.max(pred_energies):.2f} MeV")

def save_energy_data(michel_analyzer, output_dir):
    """Save detailed energy data to CSV"""
    print("💾 Saving energy data...")
    
    # Save true clusters
    if michel_analyzer.true_clusters:
        true_df = pd.DataFrame(michel_analyzer.true_clusters)
        true_path = output_dir / "true_michel_clusters.csv"
        true_df.to_csv(true_path, index=False)
        print(f"✅ True clusters saved: {true_path}")
    
    # Save predicted clusters
    if michel_analyzer.predicted_clusters:
        pred_df = pd.DataFrame(michel_analyzer.predicted_clusters)
        pred_path = output_dir / "predicted_michel_clusters.csv"
        pred_df.to_csv(pred_path, index=False)
        print(f"✅ Predicted clusters saved: {pred_path}")

def configure():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Compare true vs predicted Michel energy spectra")
    parser.add_argument('--checkpoint-path', type=str, required=True,
                        help='Path to the model checkpoint')
    parser.add_argument('--data-path', type=str, default='/nugraph/NG2-paper.gnn.h5',
                        help='Path to the evaluation dataset')
    parser.add_argument('--use-train-data', action='store_true',
                        help='Use training data for evaluation')
    parser.add_argument('--output-dir', type=str, default='./energy_analysis',
                        help='Directory to save analysis results')
    parser.add_argument('--num-batches', type=int, default=50,
                        help='Number of batches to analyze')
    return parser.parse_args()

if __name__ == '__main__':
    print("🔍 True vs Predicted Michel Energy Spectrum Analysis")
    print("=" * 70)
    print("📊 Generating three-panel comparison:")
    print("   1. True Michel clusters (ground truth)")
    print("   2. Predicted Michel clusters (model)")
    print("   3. Overlay comparison")
    print("=" * 70)
    
    try:
        args = configure()
        
        print(f"📁 Checkpoint: {args.checkpoint_path}")
        print(f"🎯 Mode: {'Training data' if args.use_train_data else 'Validation data'}")
        print("=" * 70)
        
        # Check checkpoint exists
        if not Path(args.checkpoint_path).exists():
            print(f"❌ Checkpoint not found: {args.checkpoint_path}")
            sys.exit(1)
        
        # Run analysis
        evaluate_energy_spectra(args.checkpoint_path, args.data_path, args.output_dir, 
                               args.num_batches, args.use_train_data)
        
        print("\n🎉 Analysis completed!")
        print(f"📁 Check results in: {args.output_dir}")
        print("\n📊 Generated files:")
        print("   - michel_energy_spectrum_comparison.png (three-panel plot)")
        print("   - true_michel_clusters.csv (ground truth data)")
        print("   - predicted_michel_clusters.csv (model predictions)")
        
    except KeyboardInterrupt:
        print("\n⏹️  Analysis interrupted by user")
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()