#!/usr/bin/env python
"""
Improved Michel Electron Training with Comprehensive Energy Analysis
- Updated target energy to 40 MeV (matches actual data distribution)
- Max probability approach (NO THRESHOLDS)
- Ground truth validation penalty
- Three-way energy spectrum analysis (true/predicted/validated)
- Confusion matrix analysis
- SP node fixes included
"""

import os
import sys
import argparse
import torch
import pytorch_lightning as pl
import json
import time
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns
from sklearn.metrics import confusion_matrix
import gc

# Environment setup
os.environ['WANDB_MODE'] = 'disabled'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

def cleanup_memory():
    """Comprehensive memory cleanup"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()

def cleanup_batch_memory(batch):
    """Clean up batch-specific memory"""
    try:
        # Clear any cached gradients
        for node_type in batch.node_types:
            node_store = batch.get_node_store(node_type)
            if hasattr(node_store, 'x') and node_store.x is not None:
                if node_store.x.grad is not None:
                    node_store.x.grad = None
        
        # Clear edge gradients
        for edge_type in batch.edge_types:
            edge_store = batch.get_edge_store(*edge_type)
            if hasattr(edge_store, 'edge_index') and edge_store.edge_index.grad is not None:
                edge_store.edge_index.grad = None
                
    except Exception as e:
        print(f"Batch cleanup warning: {e}")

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
            
        print(f"NuGraph environment setup: {nugraph_dir}")
        return True
        
    except Exception as e:
        print(f"NuGraph environment setup failed: {e}")
        return False

setup_nugraph_environment()
plt.switch_backend('Agg')

# Deterministic training
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class MemoryCleanupCallback(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        cleanup_memory()
        print(f"Epoch {trainer.current_epoch} completed - memory cleaned")
    
    def on_validation_epoch_end(self, trainer, pl_module):
        cleanup_memory()

class CorrectedMichelEnergyAnalyzer:
    """Analyzer with overlap filtering and diagnostics - NO THRESHOLDS"""
    
    def __init__(self, overlap_threshold=0.5, verbose=False):
        self.overlap_threshold = overlap_threshold
        self.verbose = verbose
        self.true_clusters = []
        self.predicted_clusters = []
        self.validated_predicted_clusters = []
        
        # For confusion matrix
        self.all_true_labels = []
        self.all_pred_labels = []
        
    def analyze_batch(self, batch, predictions=None):
        """Analyze true, predicted, and validated predicted Michel clusters"""
        
        # Collect labels for confusion matrix
        if predictions is not None:
            self._collect_labels_for_confusion_matrix(batch, predictions)
        
        if ('hit', 'cluster-truth', 'particle-truth') not in batch.edge_types:
            if self.verbose:
                print("   No ground truth clustering edges found")
            return
        
        # Analyze true Michel clusters with diagnostics
        true_clusters = self._analyze_true_clusters_with_diagnostics(batch, predictions)
        self.true_clusters.extend(true_clusters)
        
        # Analyze predicted Michel clusters
        if predictions is not None:
            pred_clusters = self._analyze_predicted_clusters_with_instance_decoder(batch, predictions)
            self.predicted_clusters.extend(pred_clusters)
            
            # Filter predicted clusters by overlap with true Michel particles
            validated_clusters = self._filter_predicted_by_overlap(batch, pred_clusters, true_clusters)
            self.validated_predicted_clusters.extend(validated_clusters)
        
        if self.verbose:
            print(f"   True: {len(true_clusters)}, "
                  f"Predicted: {len(pred_clusters) if predictions is not None else 0}, "
                  f"Validated: {len(validated_clusters) if predictions is not None else 0}")
    
    def _collect_labels_for_confusion_matrix(self, batch, predictions):
        """Collect true and predicted labels for confusion matrix"""
        try:
            hit_store = batch.get_node_store('hit')
            
            if 'y_semantic' not in hit_store:
                return
                
            y_true = hit_store['y_semantic'].cpu().numpy()
            y_pred = torch.argmax(predictions, dim=1).cpu().numpy()
            
            self.all_true_labels.extend(y_true.tolist())
            self.all_pred_labels.extend(y_pred.tolist())
            
        except Exception as e:
            if self.verbose:
                print(f"Label collection error: {e}")
    
    def _analyze_true_clusters_with_diagnostics(self, batch, predictions=None):
        """Analyze true Michel clusters and track their predicted probabilities"""
        try:
            hit_store = batch.get_node_store('hit')
            
            # Get ground truth clustering
            truth_edge_type = ('hit', 'cluster-truth', 'particle-truth')
            if 'y_semantic' not in hit_store:
                return []
            
            y_semantic = hit_store['y_semantic']
            edge_index = batch[truth_edge_type].edge_index
            hit_indices = edge_index[0]
            particle_indices = edge_index[1]
            
            # Get predicted probabilities if available
            if predictions is not None:
                probabilities = torch.softmax(predictions, dim=1)
            else:
                probabilities = None
            
            # Find particles with Michel hits
            michel_mask = y_semantic == 3
            michel_hit_indices = torch.where(michel_mask)[0]
            
            if len(michel_hit_indices) == 0:
                return []
            
            michel_particles = set()
            for hit_idx in michel_hit_indices:
                particle_mask = hit_indices == hit_idx
                if torch.any(particle_mask):
                    particle_id = particle_indices[particle_mask][0]
                    michel_particles.add(particle_id.item())
            
            clusters = []
            
            for particle_id in michel_particles:
                particle_mask = particle_indices == particle_id
                particle_hit_indices = hit_indices[particle_mask]
                
                # Calculate energy
                particle_energies = hit_store['x_raw'][particle_hit_indices, 2]
                total_energy_mev = torch.sum(particle_energies) * 0.00580717
                
                # Calculate Michel fraction
                particle_semantic_labels = y_semantic[particle_hit_indices]
                michel_fraction = torch.sum(particle_semantic_labels == 3).float() / len(particle_hit_indices)
                
                # DIAGNOSTIC: Calculate predicted probabilities for all classes
                predicted_class_probs = {'MIP': 0.0, 'HIP': 0.0, 'Shower': 0.0, 'Michel': 0.0, 'Diffuse': 0.0}
                predicted_max_class = 'Unknown'
                would_be_predicted = False
                
                if probabilities is not None:
                    particle_probs = probabilities[particle_hit_indices]  # Shape: [num_hits, 5]
                    avg_class_probs = torch.mean(particle_probs, dim=0)  # Shape: [5]
                    
                    predicted_class_probs = {
                        'MIP': avg_class_probs[0].item(),
                        'HIP': avg_class_probs[1].item(),
                        'Shower': avg_class_probs[2].item(),
                        'Michel': avg_class_probs[3].item(),
                        'Diffuse': avg_class_probs[4].item()
                    }
                    
                    max_prob_class_idx = torch.argmax(avg_class_probs)
                    class_names = ['MIP', 'HIP', 'Shower', 'Michel', 'Diffuse']
                    predicted_max_class = class_names[max_prob_class_idx.item()]
                    would_be_predicted = (max_prob_class_idx == 3)  # Michel is class 3
                
                cluster_info = {
                    'cluster_id': f'true_{particle_id}',
                    'energy_mev': total_energy_mev.item(),
                    'num_hits': len(particle_hit_indices),
                    'michel_fraction': michel_fraction.item(),
                    'predicted_class_probs': predicted_class_probs,
                    'predicted_max_class': predicted_max_class,
                    'would_be_predicted': would_be_predicted,
                    'cluster_type': 'true',
                    'hit_indices': particle_hit_indices.cpu().numpy()
                }
                
                clusters.append(cluster_info)
                
                if self.verbose:
                    status = "WOULD predict as Michel" if would_be_predicted else f"would predict as {predicted_max_class}"
                    print(f"   True Michel particle {particle_id}: "
                          f"energy={total_energy_mev:.1f} MeV, "
                          f"purity={michel_fraction:.2f}, "
                          f"predicted_class={predicted_max_class} -> {status}")
                    print(f"     Class probs: {predicted_class_probs}")
            
            return clusters
            
        except Exception as e:
            if self.verbose:
                print(f"True cluster analysis error: {e}")
            return []
    
    def _filter_predicted_by_overlap(self, batch, pred_clusters, true_clusters_in_batch):
        """Filter predicted clusters by overlap with true Michel particles"""
        try:
            if not pred_clusters or not true_clusters_in_batch:
                return []
            
            # Get all true Michel hit indices from current batch's true clusters
            current_batch_true_michel_hits = set()
            for true_cluster in true_clusters_in_batch:
                if 'hit_indices' in true_cluster:
                    current_batch_true_michel_hits.update(true_cluster['hit_indices'])

            validated_clusters = []
            
            for pred_cluster in pred_clusters:
                if 'hit_indices' not in pred_cluster:
                    continue
                
                pred_hits = set(pred_cluster['hit_indices'])
                
                # Calculate overlap with true Michel hits from current batch
                overlap_hits = pred_hits.intersection(current_batch_true_michel_hits)
                overlap_fraction = len(overlap_hits) / len(pred_hits) if len(pred_hits) > 0 else 0.0
                
                # Only include if overlap exceeds threshold
                if overlap_fraction >= self.overlap_threshold:
                    validated_cluster = pred_cluster.copy()
                    validated_cluster['overlap_fraction'] = overlap_fraction
                    validated_cluster['cluster_type'] = 'validated_predicted'
                    validated_clusters.append(validated_cluster)
            
            return validated_clusters
            
        except Exception as e:
            if self.verbose:
                print(f"Overlap filtering error: {e}")
            return []
    
    def _analyze_predicted_clusters_with_instance_decoder(self, batch, predictions):
        """Analyze predicted Michel clusters using max probability approach"""
        try:
            hit_store = batch.get_node_store('hit')
            
            edge_type = ('hit', 'cluster', 'particle')
            if edge_type not in batch.edge_types:
                return []
                
            edge_index = batch[edge_type].edge_index
            hit_indices = edge_index[0]
            instance_indices = edge_index[1]
            
            # Safety check with comprehensive bounds checking
            max_hit_index = hit_store['x_raw'].size(0) - 1
            if hit_indices.numel() == 0 or instance_indices.numel() == 0:
                return []
                
            # Filter out invalid indices
            valid_hit_mask = (hit_indices >= 0) & (hit_indices <= max_hit_index)
            if not torch.all(valid_hit_mask):
                hit_indices = hit_indices[valid_hit_mask]
                instance_indices = instance_indices[valid_hit_mask]
                
            if hit_indices.numel() == 0:
                return []
            
            probabilities = torch.softmax(predictions, dim=1)
            
            unique_instances = torch.unique(instance_indices)
            clusters = []
            
            for instance_id in unique_instances:
                instance_mask = instance_indices == instance_id
                instance_hits = hit_indices[instance_mask]
                
                if torch.any(instance_hits >= hit_store['x_raw'].size(0)):
                    continue
                
                # Get average probabilities for all semantic classes
                instance_probs = probabilities[instance_hits]  # Shape: [num_hits, 5]
                avg_class_probs = torch.mean(instance_probs, dim=0)  # Shape: [5]
                
                # Check if Michel has highest average probability
                max_prob_class = torch.argmax(avg_class_probs)
                michel_class_idx = 3  # Michel is class 3
                
                # ONLY include if Michel has highest probability (NO THRESHOLD)
                if max_prob_class == michel_class_idx:
                    avg_michel_prob = avg_class_probs[michel_class_idx]
                    
                    instance_energies = hit_store['x_raw'][instance_hits, 2]
                    total_energy_raw = torch.sum(instance_energies)
                    total_energy_mev = total_energy_raw * 0.00580717
                    
                    true_michel_fraction = 0.0
                    if 'y_semantic' in hit_store:
                        instance_gt_labels = hit_store['y_semantic'][instance_hits]
                        true_michel_fraction = torch.sum(instance_gt_labels == 3).float() / len(instance_hits)
                    
                    cluster_info = {
                        'cluster_id': f'pred_{instance_id.item()}',
                        'energy_mev': total_energy_mev.item(),
                        'num_hits': len(instance_hits),
                        'avg_michel_prob': avg_michel_prob.item(),
                        'all_class_probs': {
                            'MIP': avg_class_probs[0].item(),
                            'HIP': avg_class_probs[1].item(), 
                            'Shower': avg_class_probs[2].item(),
                            'Michel': avg_class_probs[3].item(),
                            'Diffuse': avg_class_probs[4].item()
                        },
                        'true_michel_fraction': true_michel_fraction.item(),
                        'cluster_type': 'predicted',
                        'hit_indices': instance_hits.cpu().numpy()
                    }
                    
                    clusters.append(cluster_info)
            
            return clusters
            
        except Exception as e:
            if self.verbose:
                print(f"Predicted cluster analysis error: {e}")
            return []
    
    def get_energy_data(self):
        """Get energy data for three-way plotting"""
        true_energies = [c['energy_mev'] for c in self.true_clusters]
        pred_energies = [c['energy_mev'] for c in self.predicted_clusters]
        validated_energies = [c['energy_mev'] for c in self.validated_predicted_clusters]
        
        return true_energies, pred_energies, validated_energies
    
    def plot_energy_spectra(self, output_dir):
        """Create three-panel energy spectrum plot"""
        true_energies, pred_energies, validated_energies = self.get_energy_data()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Panel 1: True Michel energy spectrum
        if true_energies:
            axes[0].hist(true_energies, bins=50, alpha=0.7, color='blue', edgecolor='black')
            axes[0].axvline(40, color='red', linestyle='--', linewidth=2, label='Target: 40 MeV')
            axes[0].set_xlabel('Energy (MeV)')
            axes[0].set_ylabel('Count')
            axes[0].set_title(f'True Michel Energy Spectrum\n(n={len(true_energies)})')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Add statistics
            mean_energy = np.mean(true_energies)
            std_energy = np.std(true_energies)
            axes[0].text(0.05, 0.95, f'Mean: {mean_energy:.1f} MeV\nStd: {std_energy:.1f} MeV', 
                        transform=axes[0].transAxes, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            axes[0].text(0.5, 0.5, 'No true Michel clusters', 
                        transform=axes[0].transAxes, ha='center', va='center')
            axes[0].set_title('True Michel Energy Spectrum\n(n=0)')
        
        # Panel 2: Predicted Michel energy spectrum
        if pred_energies:
            axes[1].hist(pred_energies, bins=50, alpha=0.7, color='orange', edgecolor='black')
            axes[1].axvline(40, color='red', linestyle='--', linewidth=2, label='Target: 40 MeV')
            axes[1].set_xlabel('Energy (MeV)')
            axes[1].set_ylabel('Count')
            axes[1].set_title(f'Predicted Michel Energy Spectrum\n(n={len(pred_energies)})')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # Add statistics
            mean_energy = np.mean(pred_energies)
            std_energy = np.std(pred_energies)
            axes[1].text(0.05, 0.95, f'Mean: {mean_energy:.1f} MeV\nStd: {std_energy:.1f} MeV', 
                        transform=axes[1].transAxes, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            axes[1].text(0.5, 0.5, 'No predicted Michel clusters', 
                        transform=axes[1].transAxes, ha='center', va='center')
            axes[1].set_title('Predicted Michel Energy Spectrum\n(n=0)')
        
        # Panel 3: Validated Michel energy spectrum (≥50% overlap)
        if validated_energies:
            axes[2].hist(validated_energies, bins=50, alpha=0.7, color='green', edgecolor='black')
            axes[2].axvline(40, color='red', linestyle='--', linewidth=2, label='Target: 40 MeV')
            axes[2].set_xlabel('Energy (MeV)')
            axes[2].set_ylabel('Count')
            axes[2].set_title(f'Validated Michel Energy Spectrum\n(≥{self.overlap_threshold*100:.0f}% overlap, n={len(validated_energies)})')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
            
            # Add statistics
            mean_energy = np.mean(validated_energies)
            std_energy = np.std(validated_energies)
            axes[2].text(0.05, 0.95, f'Mean: {mean_energy:.1f} MeV\nStd: {std_energy:.1f} MeV', 
                        transform=axes[2].transAxes, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            axes[2].text(0.5, 0.5, 'No validated Michel clusters', 
                        transform=axes[2].transAxes, ha='center', va='center')
            axes[2].set_title(f'Validated Michel Energy Spectrum\n(≥{self.overlap_threshold*100:.0f}% overlap, n=0)')
        
        plt.tight_layout()
        
        # Save plot
        energy_plot_path = Path(output_dir) / "michel_energy_spectra.png"
        plt.savefig(energy_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Energy spectra plot saved: {energy_plot_path}")
        return energy_plot_path
    
    def plot_confusion_matrix(self, output_dir):
        """Create confusion matrix plot"""
        if not self.all_true_labels or not self.all_pred_labels:
            print("No labels available for confusion matrix")
            return None
        
        # Class names
        class_names = ['MIP', 'HIP', 'Shower', 'Michel', 'Diffuse']
        
        # Create confusion matrix
        cm = confusion_matrix(self.all_true_labels, self.all_pred_labels, 
                            labels=list(range(len(class_names))))
        
        # Normalize by true class (rows)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', 
                   xticklabels=class_names, yticklabels=class_names,
                   cmap='Blues', cbar_kws={'label': 'Fraction'})
        
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Semantic Classification Confusion Matrix\n(Normalized by True Class)')
        
        # Add counts in each cell
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                plt.text(j+0.5, i+0.7, f'({cm[i,j]})', 
                        ha='center', va='center', fontsize=8, color='gray')
        
        plt.tight_layout()
        
        # Save plot
        cm_plot_path = Path(output_dir) / "confusion_matrix.png"
        plt.savefig(cm_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix plot saved: {cm_plot_path}")
        return cm_plot_path
    
    def print_diagnostics(self):
        """Print comprehensive diagnostic information"""
        print(f"\nMichel Cluster Diagnostics:")
        print(f"   Total true Michel particles: {len(self.true_clusters)}")
        print(f"   Total predicted clusters: {len(self.predicted_clusters)}")
        print(f"   Validated predicted clusters: {len(self.validated_predicted_clusters)}")
        
        if self.true_clusters:
            would_predict = [c['would_be_predicted'] for c in self.true_clusters]
            predicted_classes = [c['predicted_max_class'] for c in self.true_clusters]
            
            print(f"\nTrue Michel Prediction Analysis:")
            print(f"   Would be predicted as Michel: {sum(would_predict)}/{len(would_predict)} ({100*sum(would_predict)/len(would_predict):.1f}%)")
            
            # Count predictions by class
            from collections import Counter
            class_counts = Counter(predicted_classes)
            print(f"   Predicted classes for true Michel particles:")
            for class_name, count in class_counts.items():
                percentage = 100 * count / len(predicted_classes)
                print(f"     {class_name}: {count}/{len(predicted_classes)} ({percentage:.1f}%)")
            
            # Average Michel probabilities
            michel_probs = [c['predicted_class_probs']['Michel'] for c in self.true_clusters]
            print(f"   Average Michel probability for true Michel particles: {np.mean(michel_probs):.3f}")
            
        if self.validated_predicted_clusters:
            overlaps = [c['overlap_fraction'] for c in self.validated_predicted_clusters]
            print(f"\nValidated Cluster Overlap Analysis:")
            print(f"   Average overlap: {np.mean(overlaps):.2f}")
            print(f"   Overlap range: {np.min(overlaps):.2f} - {np.max(overlaps):.2f}")

class ImprovedMichelRegularizer:
    """
    Improved Michel regularizer with corrected physics constraints
    - Target energy: 40 MeV (matches actual data)
    - Ground truth validation
    - Max probability approach (NO THRESHOLDS ANYWHERE)
    - Strong penalty for high-energy clusters (≥100 MeV)
    """
    def __init__(self, lambda_param=0.1, target_energy=40.0, high_energy_threshold=100.0, verbose=False):
        self.lambda_param = lambda_param
        self.target_energy = target_energy
        self.high_energy_threshold = high_energy_threshold
        self.verbose = verbose

    def __call__(self, batch):
        """Apply improved Michel physics regularization"""
        try:
            hit_store = batch.get_node_store('hit')
            
            # Use instance decoder output edges
            if ('hit', 'cluster', 'particle') in batch.edge_types:
                return self._improved_regularization(batch, ('hit', 'cluster', 'particle'))
            
            device = hit_store['x_raw'].device
            return torch.tensor(0.0, device=device, requires_grad=True)
            
        except Exception as e:
            if self.verbose:
                print(f"   Regularization error: {e}")
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            return torch.tensor(0.0, device=device, requires_grad=True)
    
    def _improved_regularization(self, batch, edge_type):
        """Apply improved physics constraints with max probability approach"""
        try:
            hit_store = batch.get_node_store('hit')
        
            # Get clustering from instance decoder
            edge_index = batch[edge_type].edge_index
            hit_indices = edge_index[0]
            instance_indices = edge_index[1]

            # Safety bounds check
            max_hit_index = hit_store['x_raw'].size(0) - 1
            valid_mask = hit_indices <= max_hit_index
            if not torch.all(valid_mask):
                hit_indices = hit_indices[valid_mask]
                instance_indices = instance_indices[valid_mask]
        
            # Get all semantic probabilities (MIP, HIP, Shower, Michel, Diffuse)
            probabilities = torch.softmax(hit_store['x_semantic'], dim=1)
            
            # Get ground truth for validation
            y_true = hit_store.get('y_semantic', None)
        
            # Process each instance
            unique_instances = torch.unique(instance_indices)
            total_reg_loss = torch.tensor(0.0, device=hit_store['x_raw'].device, requires_grad=True)
            michel_instances_processed = 0
        
            for instance_id in unique_instances:
                instance_mask = instance_indices == instance_id
                instance_hits = hit_indices[instance_mask]

                # Safety checks
                if instance_hits.numel() == 0:
                    continue
                    
                if torch.any(instance_hits >= hit_store['x_raw'].size(0)) or torch.any(instance_hits < 0):
                    continue

                if torch.any(instance_hits >= probabilities.size(0)) or torch.any(instance_hits < 0):
                    continue
                    
                # Get average probabilities for all semantic classes
                instance_probs = probabilities[instance_hits]  # Shape: [num_hits, 5]
                avg_class_probs = torch.mean(instance_probs, dim=0)  # Shape: [5]
                
                # Check if Michel has highest average probability
                max_prob_class = torch.argmax(avg_class_probs)
                michel_class_idx = 3  # Michel is class 3
                
                # ONLY apply regularization if Michel has highest probability
                if max_prob_class == michel_class_idx:
                    michel_instances_processed += 1
                    avg_michel_prob = avg_class_probs[michel_class_idx]
                    
                    # Calculate energy
                    try:
                        instance_energies = hit_store['x_raw'][instance_hits, 2]
                        total_energy_raw = torch.sum(instance_energies)
                        total_energy_mev = total_energy_raw * 0.00580717
                    except (IndexError, RuntimeError) as e:
                        if self.verbose:
                            print(f"Energy calculation error for instance {instance_id}: {e}")
                        continue
                
                    # Check ground truth validation
                    is_true_michel = False
                    if y_true is not None:
                        instance_gt = y_true[instance_hits]
                        true_michel_fraction = torch.sum(instance_gt == 3).float() / len(instance_hits)
                        is_true_michel = true_michel_fraction > 0.5
                
                    # Energy-based penalty (40 MeV target, sigma=10)
                    sigma = 10.0
                    energy_diff = total_energy_mev - self.target_energy
                    gaussian_penalty = torch.exp(-0.5 * (energy_diff / sigma)**2)
                    
                    # Strong penalty for very high energy clusters (≥100 MeV)
                    high_energy_penalty = torch.tensor(0.0, device=hit_store['x_raw'].device)
                    if total_energy_mev >= self.high_energy_threshold:
                        high_energy_penalty = self.lambda_param * avg_michel_prob * 10.0
                    
                    # Ground truth validation penalty
                    if y_true is not None:
                        if is_true_michel:
                            # Reward correct Michel identification with proper energy
                            energy_loss = self.lambda_param * avg_michel_prob * (1 - gaussian_penalty)
                        else:
                            # Heavily penalize false positive Michel predictions
                            false_positive_penalty = self.lambda_param * avg_michel_prob * 5.0
                            energy_loss = false_positive_penalty
                    else:
                        # Standard energy penalty when no ground truth available
                        energy_loss = self.lambda_param * avg_michel_prob * (1 - gaussian_penalty)
                    
                    # Combine penalties
                    total_instance_loss = energy_loss + high_energy_penalty
                    total_reg_loss = total_reg_loss + total_instance_loss
                    
                    if self.verbose and michel_instances_processed <= 3:
                        print(f"     Instance {instance_id}: {len(instance_hits)} hits")
                        print(f"     Class probs: MIP={avg_class_probs[0]:.3f}, HIP={avg_class_probs[1]:.3f}, "
                              f"Shower={avg_class_probs[2]:.3f}, Michel={avg_class_probs[3]:.3f}, "
                              f"Diffuse={avg_class_probs[4]:.3f}")
                        print(f"     Energy: {total_energy_mev:.2f} MeV, True Michel: {is_true_michel}")
                        print(f"     Energy loss: {energy_loss.item():.6f}, High-E penalty: {high_energy_penalty.item():.6f}")
        
            if self.verbose:
                print(f"   Processed {michel_instances_processed} Michel instances")
                print(f"   Total regularization loss: {total_reg_loss.item():.6f}")
        
            return total_reg_loss
        
        except Exception as e:
            if self.verbose:
                print(f"   Regularization error: {e}")
            device = hit_store['x_raw'].device
            return torch.tensor(0.0, device=device, requires_grad=True)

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

class SimpleMetricsLogger:
    """Simplified metrics logging"""
    
    def __init__(self, output_dir, experiment_name):
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        self.metrics_dir = self.output_dir / "metrics"
        self.logs_dir = self.output_dir / "logs"
        
        # Create directories
        for dir_path in [self.metrics_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        self.setup_logging()
        
        # Tracking counters
        self.counters = {
            'total_batches': 0,
            'total_michel_pred': 0,
            'total_michel_gt': 0
        }

        self.fragmentation_stats = {
            'total_true_michel_particles': 0,
            'total_instances_used': 0,
            'fragmentation_ratios': []  #instance per true particle
        }
        
        # Energy analyzer - NO THRESHOLDS
        self.energy_analyzer = CorrectedMichelEnergyAnalyzer(
            overlap_threshold=0.5, 
            verbose=False
        )

    def track_fragmentation(self, batch):
        """Track how fragmented true Michel particles are across predicted instances"""
        try:
            hit_store = batch.get_node_store('hit')
            
            # Need both ground truth clustering and predicted clustering
            if ('hit', 'cluster-truth', 'particle-truth') not in batch.edge_types:
                return
            if ('hit', 'cluster', 'particle') not in batch.edge_types:
                return
            if 'y_semantic' not in hit_store:
                return
            
            y_true = hit_store['y_semantic']
            
            # Get ground truth clustering
            truth_edge_type = ('hit', 'cluster-truth', 'particle-truth')
            truth_edge_index = batch[truth_edge_type].edge_index
            truth_hit_indices = truth_edge_index[0]
            truth_particle_indices = truth_edge_index[1]
            
            # Get predicted clustering
            pred_edge_type = ('hit', 'cluster', 'particle')
            pred_edge_index = batch[pred_edge_type].edge_index
            pred_hit_indices = pred_edge_index[0]
            pred_instance_indices = pred_edge_index[1]
            
            # Find true Michel particles
            michel_mask = y_true == 3
            michel_hit_indices_set = set(torch.where(michel_mask)[0].cpu().numpy())
            
            michel_particles = set()
            for hit_idx in michel_hit_indices_set:
                hit_idx_tensor = torch.tensor([hit_idx], device=truth_hit_indices.device)
                particle_mask = truth_hit_indices == hit_idx_tensor
                if torch.any(particle_mask):
                    particle_id = truth_particle_indices[particle_mask][0]
                    michel_particles.add(particle_id.item())
            
            # For each true Michel particle, count instances it's split across
            for true_particle_id in michel_particles:
                particle_mask = truth_particle_indices == true_particle_id
                true_particle_hit_indices = truth_hit_indices[particle_mask]
                
                if len(true_particle_hit_indices) == 0:
                    continue
                
                # Find which predicted instances these hits belong to
                instance_assignments = []
                for true_hit in true_particle_hit_indices:
                    pred_mask = pred_hit_indices == true_hit
                    if torch.any(pred_mask):
                        assigned_instance = pred_instance_indices[pred_mask][0]
                        instance_assignments.append(assigned_instance.item())
                
                if len(instance_assignments) > 0:
                    num_instances = len(set(instance_assignments))
                    self.fragmentation_stats['total_true_michel_particles'] += 1
                    self.fragmentation_stats['total_instances_used'] += num_instances
                    self.fragmentation_stats['fragmentation_ratios'].append(num_instances)
                    
        except Exception as e:
            self.logger.warning(f"Fragmentation tracking failed: {e}")
        
    def setup_logging(self):
        """Setup logging"""
        log_file = self.logs_dir / f"{self.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ],
            force=True
        )
        self.logger = logging.getLogger(__name__)
    
    def log_batch_metrics(self, epoch, batch_idx, train_loss, michel_reg_loss, total_loss, batch=None):
        """Log batch metrics and analyze energy spectra"""
        self.counters['total_batches'] += 1
        
        michel_pred = 0
        michel_gt = 0
        
        if batch is not None:
            try:
                hit_store = batch.get_node_store('hit')
                
                with torch.no_grad():
                    predictions = None
                    if 'x_semantic' in hit_store:
                        y_pred = torch.argmax(hit_store['x_semantic'], dim=1)
                        michel_pred = torch.sum(y_pred == 3).item()
                        predictions = hit_store['x_semantic']
                    
                    if 'y_semantic' in hit_store:
                        y_true = hit_store['y_semantic']
                        michel_gt = torch.sum(y_true == 3).item()
                        
                        self.counters['total_michel_pred'] += michel_pred
                        self.counters['total_michel_gt'] += michel_gt
                    
                    # Analyze energy spectra
                    self.energy_analyzer.analyze_batch(batch, predictions)

                    #Track fragmentation
                    self.track_fragmentation(batch)

                    # MEMORY CLEANUP
                    if self.counters['total_batches'] % 50 == 0:
                        # Limit stored cluster data to prevent memory buildup
                        if len(self.energy_analyzer.true_clusters) > 1000:
                            self.energy_analyzer.true_clusters = self.energy_analyzer.true_clusters[-500:]
                        if len(self.energy_analyzer.predicted_clusters) > 1000:
                            self.energy_analyzer.predicted_clusters = self.energy_analyzer.predicted_clusters[-500:]
                        if len(self.energy_analyzer.validated_predicted_clusters) > 1000:
                            self.energy_analyzer.validated_predicted_clusters = self.energy_analyzer.validated_predicted_clusters[-500:]
                    
                        # Clean up confusion matrix data
                        if len(self.energy_analyzer.all_true_labels) > 10000:
                            self.energy_analyzer.all_true_labels = self.energy_analyzer.all_true_labels[-5000:]
                            self.energy_analyzer.all_pred_labels = self.energy_analyzer.all_pred_labels[-5000:]
                        
            except Exception as e:
                self.logger.warning(f"Batch analysis failed: {e}")
        
        # Log progress
        if batch_idx % 20 == 0:
            self.logger.info(
                f"Epoch {epoch}, Batch {batch_idx}: "
                f"Loss={train_loss:.4f}, Michel reg={michel_reg_loss:.6f}, "
                f"Total={total_loss:.4f}, Michel pred/gt={michel_pred}/{michel_gt}"
            )
    
    def create_final_plots(self):
        """Create energy spectra and confusion matrix plots"""
        try:
            # Create energy spectra plot
            energy_plot = self.energy_analyzer.plot_energy_spectra(self.output_dir)
            
            # Create confusion matrix plot
            cm_plot = self.energy_analyzer.plot_confusion_matrix(self.output_dir)
            
            # Print diagnostics
            self.energy_analyzer.print_diagnostics()
            
            return energy_plot, cm_plot
            
        except Exception as e:
            self.logger.error(f"Plot creation failed: {e}")
            return None, None
    
    def save_final_summary(self, model_info):
        """Save final training summary with energy analysis"""
        # Get energy data
        true_energies, pred_energies, validated_energies = self.energy_analyzer.get_energy_data()

        #calculate fragmentation metrics
        avg_fragmentation = 1.0
        if self.fragmentation_stats['total_true_michel_particles] > 0:
            avg_fragmentation = (self.fragmentation_stats['total_instances_used']/self.fragmentation_stats['total_true_michel_particles'])
        
        summary = {
            'experiment_name': self.experiment_name,
            'training_completed_at': datetime.now().isoformat(),
            'model_info': model_info,
            'physics_validation': {
                'total_michel_predicted': self.counters['total_michel_pred'],
                'total_michel_ground_truth': self.counters['total_michel_gt'],
                'detection_ratio': self.counters['total_michel_pred'] / max(self.counters['total_michel_gt'], 1)
            },
            'energy_analysis': {
                'true_michel_clusters': len(true_energies),
                'predicted_michel_clusters': len(pred_energies),
                'validated_michel_clusters': len(validated_energies),
                'true_energy_stats': {
                    'mean': np.mean(true_energies) if true_energies else 0,
                    'std': np.std(true_energies) if true_energies else 0,
                    'min': np.min(true_energies) if true_energies else 0,
                    'max': np.max(true_energies) if true_energies else 0
                },
                'fragmentation_analysis': {  # ADD THIS HERE
                    'total_true_michel_particles': self.fragmentation_stats['total_true_michel_particles'],
                    'average_instances_per_particle': avg_fragmentation,
                    'perfect_clustering_would_be': 1.0,
                    'fragmentation_ratios': {
                        '1_instance': sum(1 for r in self.fragmentation_stats['fragmentation_ratios'] if r == 1),
                        '2_instances': sum(1 for r in self.fragmentation_stats['fragmentation_ratios'] if r == 2),
                        '3_instances': sum(1 for r in self.fragmentation_stats['fragmentation_ratios'] if r == 3),
                        '4+_instances': sum(1 for r in self.fragmentation_stats['fragmentation_ratios'] if r >= 4)
                    }
                },
                'predicted_energy_stats': {
                    'mean': np.mean(pred_energies) if pred_energies else 0,
                    'std': np.std(pred_energies) if pred_energies else 0,
                    'min': np.min(pred_energies) if pred_energies else 0,
                    'max': np.max(pred_energies) if pred_energies else 0
                },
                'validated_energy_stats': {
                    'mean': np.mean(validated_energies) if validated_energies else 0,
                    'std': np.std(validated_energies) if validated_energies else 0,
                    'min': np.min(validated_energies) if validated_energies else 0,
                    'max': np.max(validated_energies) if validated_energies else 0
                }
            },
            'improvements_applied': [
                'Updated target energy to 40 MeV (matches actual data)',
                'REMOVED all hard thresholds - pure max probability approach',
                'Added ground truth validation penalty',
                'Stronger false positive penalties',
                'Comprehensive SP node fixes',
                'Three-way energy spectrum analysis',
                'Confusion matrix generation',
                'Overlap-based validation filtering',
                'Reduced sigma to 10.0 for tighter energy constraint',
                'Added strong penalty for clusters ≥100 MeV',
                'Consistent max probability approach throughout'
            ]
        }
        
        summary_file = self.output_dir / "training_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Summary saved: {summary_file}")
        return summary

def configure():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='/nugraph/NG2-paper.gnn.h5')
    parser.add_argument('--output-dir', type=str, default='./improved_training_outputs')
    parser.add_argument('--experiment-name', type=str, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--michel-reg-lambda', type=float, default=0.1)
    parser.add_argument('--target-energy', type=float, default=40.0)
    parser.add_argument('--baseline', action='store_true', 
                       help='Run baseline training without energy regularization')
    return parser.parse_args()

def train(args):
    """Main training function with improved Michel physics and energy analysis"""
    try:
        # Create experiment directory
        experiment_dir = Path(args.output_dir) / args.experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logging
        metrics_logger = SimpleMetricsLogger(experiment_dir, args.experiment_name)
        
        metrics_logger.logger.info(f"Training mode: {'BASELINE (no regularization)' if args.baseline else 'REGULARIZED'}")
        metrics_logger.logger.info(f"Improved Michel training: {args.experiment_name}")
        metrics_logger.logger.info(f"Target energy: {args.target_energy} MeV")
        if not args.baseline:
            metrics_logger.logger.info(f"Regularization strength: {args.michel_reg_lambda}")
        else:
            metrics_logger.logger.info("Regularization: DISABLED for baseline")
        
        # Import libraries
        import nugraph
        from nugraph.data import H5DataModule
        from nugraph.models.nugraph3.decoders.spacepoint import SpacepointDecoder
        import nugraph.models.nugraph3.decoders
        nugraph.models.nugraph3.decoders.SpacepointDecoder = SpacepointDecoder
        from nugraph.models.nugraph3.nugraph3 import NuGraph3
        
        # Load data
        metrics_logger.logger.info(f'Loading data: {args.data_path}')
        nudata = H5DataModule(args.data_path, batch_size=args.batch_size)
        transform = NuGraph3.transform(nudata.planes)
        nudata.transform = transform
        
        # Apply batch fixes to all dataloaders
        original_train_dataloader = nudata.train_dataloader
        original_val_dataloader = nudata.val_dataloader

        def fixed_train_dataloader():
            loader = original_train_dataloader()
            class FixedLoader:
                def __init__(self, original_loader):
                    self.original_loader = original_loader
                def __iter__(self):
                    for batch in self.original_loader:
                        yield fix_batch_structure(batch)
                def __len__(self):
                    return len(self.original_loader)
            return FixedLoader(loader)

        def fixed_val_dataloader():
            loader = original_val_dataloader()
            class FixedLoader:
                def __init__(self, original_loader):
                    self.original_loader = original_loader
                def __iter__(self):
                    for batch in self.original_loader:
                        yield fix_batch_structure(batch)
                def __len__(self):
                    return len(self.original_loader)
            return FixedLoader(loader)

        nudata.train_dataloader = fixed_train_dataloader
        nudata.val_dataloader = fixed_val_dataloader

        # Create model
        metrics_logger.logger.info('Creating NuGraph3 model')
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
            instance_head=True,  # Required for clustering
            spacepoint_head=False,
            use_checkpointing=True,
            lr=args.learning_rate
        )
        
        # SP node fix for forward pass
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

        # SP fix for validation step
        original_validation_step = model.validation_step

        def fixed_validation_step(batch, batch_idx):
            try:
                sp_store = batch.get_node_store('sp')
                
                if not hasattr(sp_store, 'x') or sp_store.x is None or sp_store.x.size(1) == 0:
                    device = batch.get_node_store('hit').x.device
                    sp_store.x = torch.zeros(sp_store.num_nodes, 16, device=device)
                
                if hasattr(batch, '_slice_dict') and 'sp' not in batch._slice_dict:
                    batch._slice_dict['sp'] = {'x': sp_store.ptr if hasattr(sp_store, 'ptr') else torch.tensor([0, sp_store.num_nodes], device=device)}
                    
                if hasattr(batch, '_inc_dict') and 'sp' not in batch._inc_dict:
                    batch._inc_dict['sp'] = {'x': torch.zeros(batch.num_graphs, device=device, dtype=torch.long)}
                
                return original_validation_step(batch, batch_idx)
                
            except Exception as e:
                print(f"Validation step error: {e}")
                return torch.tensor(0.0, device=batch.get_node_store('hit').x.device)
        
        model.validation_step = fixed_validation_step
        
        if torch.cuda.is_available():
            model = model.cuda()
            metrics_logger.logger.info("Model on GPU")
        
        # Setup improved Michel regularization (only if not baseline)
        michel_reg = None
        if not args.baseline:
            michel_reg = ImprovedMichelRegularizer(
                lambda_param=args.michel_reg_lambda,
                target_energy=args.target_energy,
                verbose=False
            )
            
        # Enhanced training step
        batch_losses = []
        michel_losses = []
        original_training_step = model.training_step
        
        def enhanced_training_step(batch, batch_idx):
            nonlocal batch_losses, michel_losses
            try:
                if torch.cuda.is_available():
                    batch = batch.to('cuda')
                
                # Standard loss
                loss = original_training_step(batch, batch_idx)
                
                # Apply improved Michel regularization (only if not baseline)
                if michel_reg is not None:
                    reg_loss = michel_reg(batch)
                    total_loss = loss + reg_loss
                else:
                    reg_loss = torch.tensor(0.0, device=loss.device)
                    total_loss = loss
                
                # Log losses
                model.log('michel_reg_loss', reg_loss, batch_size=getattr(batch, 'num_graphs', 1))
                model.log('total_loss', total_loss, batch_size=getattr(batch, 'num_graphs', 1))
                
                # Track metrics
                loss_val = loss.item() if hasattr(loss, 'item') else float(loss)
                reg_loss_val = reg_loss.item() if hasattr(reg_loss, 'item') else float(reg_loss)
                total_loss_val = total_loss.item() if hasattr(total_loss, 'item') else float(total_loss)
                
                batch_losses.append(loss_val)
                michel_losses.append(reg_loss_val)
                
                current_epoch = getattr(model.trainer, 'current_epoch', 0) if hasattr(model, 'trainer') else 0
                
                metrics_logger.log_batch_metrics(
                    current_epoch, batch_idx, loss_val, reg_loss_val, total_loss_val, batch
                )

                # MEMORY CLEANUP
                cleanup_batch_memory(batch)

                if batch_idx % 10 == 0:
                    cleanup_memory()

                if len(batch_losses) > 100:
                    batch_losses = batch_losses[-50:]  # Keep only recent losses
                if len(michel_losses) > 100:
                    michel_losses = michel_losses[-50:]
                
                return total_loss
                
            except Exception as e:
                metrics_logger.logger.error(f"Training step failed: {e}")
                cleanup_memory()
                return torch.tensor(1.0, device=next(model.parameters()).device, requires_grad=True)
        
        # Replace training step
        model.training_step = enhanced_training_step
        
        # Setup checkpointing
        checkpoint_dir = experiment_dir / "checkpoints"
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename='{epoch}-{loss/train:.4f}',
            save_top_k=3,
            monitor='loss/train',
            mode='min',
            save_last=True
        )
        
        # Create trainer
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=[checkpoint_callback, MemoryCleanupCallback()],
            logger=False,
            enable_progress_bar=True,
            deterministic=True
        )
        
        # Start training
        metrics_logger.logger.info(f"Starting improved training for {args.epochs} epochs")
        start_time = time.time()
        
        trainer.fit(model, nudata)
        
        total_time = time.time() - start_time
        metrics_logger.logger.info(f"Training completed in {total_time/3600:.2f} hours")
        
        # Create final plots
        metrics_logger.logger.info("Creating energy spectra and confusion matrix plots...")
        energy_plot, cm_plot = metrics_logger.create_final_plots()
        
        # Save summary
        model_info = {
            'model_type': f'NuGraph3_{"Baseline" if args.baseline else "MaxProbability_NoThresholds"}',
            'training_mode': 'baseline' if args.baseline else 'regularized',
            'epochs_trained': args.epochs,
            'target_energy_mev': args.target_energy,
            'regularization_lambda': 0.0 if args.baseline else args.michel_reg_lambda,
            'total_training_time_hours': total_time / 3600,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'approach': 'none' if args.baseline else 'max_probability_no_thresholds',
            'sigma': 10.0 if not args.baseline else 'not_applicable',
            'high_energy_penalty': 100.0 if not args.baseline else 'not_applicable'
        }
        
        final_summary = metrics_logger.save_final_summary(model_info)
        
        metrics_logger.logger.info("TRAINING SUMMARY:")
        metrics_logger.logger.info("=" * 50)
        physics_val = final_summary.get('physics_validation', {})
        energy_analysis = final_summary.get('energy_analysis', {})
        
        metrics_logger.logger.info(f"Total Michel predicted: {physics_val.get('total_michel_predicted', 0)}")
        metrics_logger.logger.info(f"Total Michel ground truth: {physics_val.get('total_michel_gt', 0)}")
        metrics_logger.logger.info(f"Detection ratio: {physics_val.get('detection_ratio', 0):.3f}")
        
        metrics_logger.logger.info("\nEnergy Analysis:")
        metrics_logger.logger.info(f"True Michel clusters: {energy_analysis.get('true_michel_clusters', 0)}")
        metrics_logger.logger.info(f"Predicted Michel clusters: {energy_analysis.get('predicted_michel_clusters', 0)}")
        metrics_logger.logger.info(f"Validated Michel clusters: {energy_analysis.get('validated_michel_clusters', 0)}")
        
        true_stats = energy_analysis.get('true_energy_stats', {})
        pred_stats = energy_analysis.get('predicted_energy_stats', {})
        val_stats = energy_analysis.get('validated_energy_stats', {})
        
        if true_stats.get('mean', 0) > 0:
            metrics_logger.logger.info(f"True Michel energy: {true_stats['mean']:.1f}±{true_stats['std']:.1f} MeV")
        if pred_stats.get('mean', 0) > 0:
            metrics_logger.logger.info(f"Predicted Michel energy: {pred_stats['mean']:.1f}±{pred_stats['std']:.1f} MeV")
        if val_stats.get('mean', 0) > 0:
            metrics_logger.logger.info(f"Validated Michel energy: {val_stats['mean']:.1f}±{val_stats['std']:.1f} MeV")

        frag_analysis = final_summary.get('fragmentation_analysis', {})
        metrics_logger.logger.info("\nFragmentation Analysis:")
        metrics_logger.logger.info(f"Average instances per true Michel particle: {frag_analysis.get('average_instances_per_particle', 0):.2f}")
        metrics_logger.logger.info(f"Perfect clustering would be: 1.0")
        
        frag_ratios = frag_analysis.get('fragmentation_ratios', {})
        metrics_logger.logger.info("Fragmentation distribution:")
        metrics_logger.logger.info(f"  1 instance (perfect): {frag_ratios.get('1_instance', 0)}")
        metrics_logger.logger.info(f"  2 instances: {frag_ratios.get('2_instances', 0)}")
        metrics_logger.logger.info(f"  3 instances: {frag_ratios.get('3_instances', 0)}")
        metrics_logger.logger.info(f"  4+ instances: {frag_ratios.get('4+_instances', 0)}")
        
        metrics_logger.logger.info("=" * 50)
        
        if energy_plot:
            metrics_logger.logger.info(f"Energy spectra plot: {energy_plot}")
        if cm_plot:
            metrics_logger.logger.info(f"Confusion matrix plot: {cm_plot}")
        
        metrics_logger.logger.info(f"All outputs saved to: {experiment_dir}")
        return model, trainer
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

if __name__ == '__main__':
    print("Michel Electron Training with Energy Analysis")
    print("=" * 60)
    
    try:
        args = configure()
        
        if args.baseline:
            print("BASELINE MODE - No Energy Regularization")
            print("This will train the standard model without physics constraints")
        else:
            print("REGULARIZED MODE - Max Probability Approach (NO THRESHOLDS)")
            print("Improvements:")
            print("   - Target energy: 40 MeV (matches actual data)")
            print("   - REMOVED all hard thresholds completely")
            print("   - Pure max probability approach")
            print("   - Ground truth validation penalties")
            print("   - Comprehensive SP node fixes")
            print("   - Three-way energy spectrum analysis")
            print("   - Confusion matrix generation")
            print("   - Overlap-based validation filtering (50% threshold)")
            print("   - Reduced sigma to 10.0 for tighter energy constraint")
            print("   - Strong penalty for clusters ≥100 MeV")
        
        print("=" * 60)
        print(f"Experiment: {args.experiment_name}")
        print(f"Target energy: {args.target_energy} MeV")
        if not args.baseline:
            print(f"Regularization: λ={args.michel_reg_lambda}")
        else:
            print("Regularization: DISABLED")
        print(f"Epochs: {args.epochs}")
        print("=" * 60)
        
        model, trainer = train(args)
        
        if model is not None and trainer is not None:
            print("Training completed successfully!")
            print(f"Check results in: {args.output_dir}/{args.experiment_name}/")
            print("Key outputs generated:")
            print("   - michel_energy_spectra.png (three-panel energy plot)")
            print("   - confusion_matrix.png (semantic classification)")
            print("   - training_summary.json (comprehensive metrics)")
            print("   - Checkpoints and logs")
            
            if args.baseline:
                print("\nBASELINE RESULTS: Use these to compare against regularized training")
            else:
                print("\nREGULARIZED RESULTS: Compare these against baseline training")
        else:
            print("Training failed - check logs for details")
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()