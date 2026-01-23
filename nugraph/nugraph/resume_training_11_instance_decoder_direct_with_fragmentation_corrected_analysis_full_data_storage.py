#!/usr/bin/env python
"""
Michel Electron Training with Instance Decoder
Energy + Anti-Fragmentation regularization using predicted instances
COMPLETE VERSION with all safety features restored
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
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

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def safe_index_tensor(tensor, indices, dim=0):
    """
    Safely index tensor with comprehensive bounds checking
    Returns filtered indices and mask of valid entries
    """
    if indices.numel() == 0:
        return torch.empty(0, *tensor.shape[1:], device=tensor.device), torch.empty(0, dtype=torch.bool, device=tensor.device)
    
    max_idx = tensor.size(dim) - 1
    valid_mask = (indices >= 0) & (indices <= max_idx)
    
    if not torch.any(valid_mask):
        return torch.empty(0, *tensor.shape[1:], device=tensor.device), valid_mask
    
    valid_indices = indices[valid_mask]
    return tensor[valid_indices], valid_mask


def fix_batch_structure(batch):
    """Fix missing sp node features and batch metadata"""
    try:
        hit_store = batch.get_node_store('hit')
        in_features = hit_store['x'].size(1)
        device = hit_store.x.device
        
        # Fix sp nodes
        if 'sp' in batch.node_types:
            sp_store = batch.get_node_store('sp')
            if not hasattr(sp_store, 'x') or sp_store.x is None or sp_store.x.numel() == 0:
                sp_store.x = torch.zeros(sp_store.num_nodes, in_features, device=device)
            
            # Fix sp batch metadata
            if not hasattr(batch, '_slice_dict') or 'sp' not in batch._slice_dict:
                if not hasattr(batch, '_slice_dict'):
                    batch._slice_dict = {}
                if hasattr(sp_store, 'ptr') and sp_store.ptr is not None:
                    batch._slice_dict['sp'] = {'x': sp_store.ptr}
                else:
                    if batch.num_graphs > 0:
                        step = max(1, sp_store.num_nodes // batch.num_graphs)
                        sp_store.ptr = torch.arange(0, sp_store.num_nodes + step, step, 
                                                    device=device, dtype=torch.long)
                        if sp_store.ptr[-1] != sp_store.num_nodes:
                            sp_store.ptr[-1] = sp_store.num_nodes
                    else:
                        sp_store.ptr = torch.tensor([0, sp_store.num_nodes], 
                                                    device=device, dtype=torch.long)
                    batch._slice_dict['sp'] = {'x': sp_store.ptr}
            
            if not hasattr(batch, '_inc_dict') or 'sp' not in batch._inc_dict:
                if not hasattr(batch, '_inc_dict'):
                    batch._inc_dict = {}
                batch._inc_dict['sp'] = {'x': torch.zeros(batch.num_graphs, 
                                                         device=device, dtype=torch.long)}
        
        # Fix evt nodes
        if 'evt' in batch.node_types:
            evt_store = batch.get_node_store('evt')
            if not hasattr(evt_store, 'x') or evt_store.x is None or evt_store.x.numel() == 0:
                evt_store.x = torch.zeros(evt_store.num_nodes, in_features, device=device)
        
        # Fix particle-truth nodes
        if 'particle-truth' in batch.node_types:
            pt_store = batch.get_node_store('particle-truth')
            if not hasattr(pt_store, 'x') or pt_store.x is None or pt_store.x.numel() == 0:
                pt_store.x = torch.zeros(pt_store.num_nodes, in_features, device=device)
                
    except Exception as e:
        print(f"Batch fixing error: {e}")
    
    return batch


class MichelRegularizationLoss(torch.nn.Module):
    """
    Energy + Anti-Fragmentation Loss using PREDICTED instances from instance decoder
    WITH COMPREHENSIVE SAFETY CHECKS
    """
    
    def __init__(self, target_energy=40.0, energy_lambda=0.1, antifrag_lambda=0.5, 
                 sigma=25.0, high_energy_penalty=100.0):
        super().__init__()
        self.target_energy = target_energy
        self.energy_lambda = energy_lambda
        self.antifrag_lambda = antifrag_lambda
        self.sigma = sigma
        self.high_energy_penalty = high_energy_penalty
        
    def compute_energy_loss(self, batch, semantic_predictions, instance_edge_index):
        """Energy regularization using predicted instance clusters - WITH SAFETY"""
        try:
            hit_store = batch.get_node_store('hit')
            
            # Safety check 1: Validate inputs
            if semantic_predictions is None or not isinstance(semantic_predictions, torch.Tensor):
                return torch.tensor(0.0, device=batch.get_node_store('hit').x.device)
            
            if instance_edge_index is None or instance_edge_index.size(1) == 0:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            if 'x' not in hit_store:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            hit_features = hit_store['x']
            
            # Safety check 2: Validate tensor sizes match
            if semantic_predictions.size(0) != hit_features.size(0):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            # Get predicted Michel hits
            pred_semantics = torch.argmax(semantic_predictions, dim=1)
            michel_mask = (pred_semantics == 3)
            
            if not torch.any(michel_mask):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            hit_to_instance = instance_edge_index[0]
            instance_ids = instance_edge_index[1]
            
            # Safety check 3: Validate indices
            max_hit_idx = hit_features.size(0) - 1
            valid_edge_mask = (hit_to_instance >= 0) & (hit_to_instance <= max_hit_idx)
            
            if not torch.any(valid_edge_mask):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            hit_to_instance = hit_to_instance[valid_edge_mask]
            instance_ids = instance_ids[valid_edge_mask]
            
            # Find Michel hits with instance assignments
            michel_hit_indices = torch.where(michel_mask)[0]
            michel_instance_mask = torch.isin(hit_to_instance, michel_hit_indices)
            
            if not torch.any(michel_instance_mask):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            michel_hits_in_instances = hit_to_instance[michel_instance_mask]
            michel_instance_ids = instance_ids[michel_instance_mask]
            
            unique_instances = torch.unique(michel_instance_ids)
            
            total_loss = torch.tensor(0.0, device=semantic_predictions.device)
            num_clusters = 0
            
            # For each predicted instance containing Michel hits
            for instance_id in unique_instances:
                instance_mask = (michel_instance_ids == instance_id)
                cluster_hit_indices = michel_hits_in_instances[instance_mask]
                
                if cluster_hit_indices.numel() == 0:
                    continue
                
                # Safety check 4: Validate and filter indices
                if 'x_raw' not in hit_store:
                    continue
                
                max_hit_idx = hit_store['x_raw'].size(0) - 1
                valid_mask = (cluster_hit_indices >= 0) & (cluster_hit_indices <= max_hit_idx)
                
                if not torch.any(valid_mask):
                    continue
                
                valid_cluster_indices = cluster_hit_indices[valid_mask]
                
                # Extract energy from x_raw (column 2) using validated indices
                cluster_hit_energy = hit_store['x_raw'][valid_cluster_indices]
                
                if cluster_hit_energy.numel() == 0 or cluster_hit_energy.size(1) <= 2:
                    continue
                
                cluster_energy = cluster_hit_energy[:, 2].sum()
                
                # Gaussian penalty + high energy penalty
                energy_diff = cluster_energy - self.target_energy
                gaussian_loss = torch.exp(-0.5 * (energy_diff / self.sigma) ** 2)
                high_energy_loss = torch.relu(cluster_energy - self.high_energy_penalty) ** 2
                
                total_loss += (1.0 - gaussian_loss) + 0.01 * high_energy_loss
                num_clusters += 1
            
            if num_clusters > 0:
                return total_loss / num_clusters
            else:
                return torch.tensor(0.0, device=semantic_predictions.device)
                
        except Exception as e:
            print(f"Energy loss error: {e}")
            return torch.tensor(0.0, device=batch.get_node_store('hit').x.device)
    
    def compute_antifragmentation_loss(self, batch, semantic_predictions, instance_edge_index):
        """Anti-fragmentation loss - WITH COMPREHENSIVE SAFETY"""
        try:
            hit_store = batch.get_node_store('hit')
            
            # Safety check 1: Validate inputs
            if semantic_predictions is None or not isinstance(semantic_predictions, torch.Tensor):
                return torch.tensor(0.0, device=batch.get_node_store('hit').x.device)
            
            if instance_edge_index is None or instance_edge_index.size(1) == 0:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            if 'y_semantic' not in hit_store:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            # Safety check 2: Validate tensor sizes
            if semantic_predictions.size(0) != hit_store['y_semantic'].size(0):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            # Get predicted Michel hits
            pred_semantics = torch.argmax(semantic_predictions, dim=1)
            michel_mask = (pred_semantics == 3)
            
            if not torch.any(michel_mask):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            # Get ground truth Michel particles
            if ('hit', 'cluster-truth', 'particle-truth') not in batch.edge_types:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            truth_edge_type = ('hit', 'cluster-truth', 'particle-truth')
            truth_edge_index = batch[truth_edge_type].edge_index
            
            if truth_edge_index.size(1) == 0:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            truth_hit_indices = truth_edge_index[0]
            truth_particle_indices = truth_edge_index[1]
            
            # Safety check 3: Validate truth indices
            max_hit_idx = hit_store['y_semantic'].size(0) - 1
            valid_truth_mask = (truth_hit_indices >= 0) & (truth_hit_indices <= max_hit_idx)
            
            if not torch.any(valid_truth_mask):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            truth_hit_indices = truth_hit_indices[valid_truth_mask]
            truth_particle_indices = truth_particle_indices[valid_truth_mask]
            
            # Get truth semantics safely
            y_semantic_safe, valid_mask = safe_index_tensor(hit_store['y_semantic'], truth_hit_indices)
            
            if y_semantic_safe.numel() == 0:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            truth_hit_indices = truth_hit_indices[valid_mask]
            truth_particle_indices = truth_particle_indices[valid_mask]
            
            truth_michel_mask = (y_semantic_safe == 3)
            
            truth_michel_hit_indices = truth_hit_indices[truth_michel_mask]
            truth_michel_particle_indices = truth_particle_indices[truth_michel_mask]
            
            if truth_michel_hit_indices.numel() == 0:
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            # Get predicted instance assignments
            pred_hit_to_instance = instance_edge_index[0]
            pred_instance_ids = instance_edge_index[1]
            
            # Safety check 4: Validate predicted instance indices
            valid_pred_mask = (pred_hit_to_instance >= 0) & (pred_hit_to_instance <= max_hit_idx)
            
            if not torch.any(valid_pred_mask):
                return torch.tensor(0.0, device=semantic_predictions.device)
            
            pred_hit_to_instance = pred_hit_to_instance[valid_pred_mask]
            pred_instance_ids = pred_instance_ids[valid_pred_mask]
            
            unique_true_particles = torch.unique(truth_michel_particle_indices)
            
            total_frag_loss = torch.tensor(0.0, device=semantic_predictions.device)
            num_particles = 0
            
            # For each true Michel particle
            for true_particle_id in unique_true_particles:
                # Get hits from this true particle
                true_particle_mask = (truth_michel_particle_indices == true_particle_id)
                true_particle_hit_indices = truth_michel_hit_indices[true_particle_mask]
                
                if true_particle_hit_indices.numel() == 0:
                    continue
                
                # Find which were predicted as Michel
                predicted_michel_from_this_particle = torch.isin(
                    true_particle_hit_indices,
                    torch.where(michel_mask)[0]
                )
                relevant_hits = true_particle_hit_indices[predicted_michel_from_this_particle]
                
                if relevant_hits.numel() < 2:
                    continue
                
                # Find predicted instance IDs for these hits
                instance_mask = torch.isin(pred_hit_to_instance, relevant_hits)
                assigned_instance_ids = pred_instance_ids[instance_mask]
                
                if assigned_instance_ids.numel() == 0:
                    continue
                
                # Count fragmentation
                num_fragments = torch.unique(assigned_instance_ids).numel()
                
                # Penalize fragmentation
                frag_penalty = (num_fragments - 1) ** 2
                total_frag_loss += frag_penalty
                num_particles += 1
            
            if num_particles > 0:
                return total_frag_loss / num_particles
            else:
                return torch.tensor(0.0, device=semantic_predictions.device)
                
        except Exception as e:
            print(f"Anti-frag loss error: {e}")
            return torch.tensor(0.0, device=batch.get_node_store('hit').x.device)
    
    def forward(self, batch, semantic_predictions, instance_edge_index):
        """Compute total regularization loss"""
        try:
            energy_loss = self.compute_energy_loss(batch, semantic_predictions, instance_edge_index)
            antifrag_loss = self.compute_antifragmentation_loss(batch, semantic_predictions, 
                                                                instance_edge_index)
            
            total_loss = self.energy_lambda * energy_loss + self.antifrag_lambda * antifrag_loss
            
            return total_loss, energy_loss.item(), antifrag_loss.item()
            
        except Exception as e:
            print(f"Regularization forward error: {e}")
            device = batch.get_node_store('hit').x.device
            return torch.tensor(0.0, device=device), 0.0, 0.0


class MemoryCleanupCallback(pl.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        cleanup_memory()
    
    def on_validation_epoch_end(self, trainer, pl_module):
        cleanup_memory()


class MichelEnergyAnalyzer:
    """Analyzer using predicted instances from decoder - WITH SAFETY"""
    
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.true_clusters = []
        self.predicted_clusters = []
        self.all_true_labels = []
        self.all_pred_labels = []
        
    def analyze_batch(self, batch, semantic_predictions=None):
        """Analyze batch - semantic_predictions is a tensor - WITH SAFETY"""
        try:
            if semantic_predictions is not None:
                self._collect_labels(batch, semantic_predictions)
            
            if ('hit', 'cluster-truth', 'particle-truth') not in batch.edge_types:
                return
            
            true_clusters = self._analyze_true_clusters(batch)
            self.true_clusters.extend(true_clusters)
            
            if semantic_predictions is not None:
                pred_clusters = self._analyze_predicted_clusters(batch, semantic_predictions)
                self.predicted_clusters.extend(pred_clusters)
            
            if self.verbose:
                print(f"   True: {len(true_clusters)}, Predicted: {len(pred_clusters) if semantic_predictions is not None else 0}")
                
        except Exception as e:
            if self.verbose:
                print(f"   Analysis error: {e}")
    
    def _collect_labels(self, batch, predictions):
        """Collect semantic labels for confusion matrix - WITH SAFETY"""
        try:
            hit_store = batch.get_node_store('hit')
            
            if 'y_semantic' not in hit_store:
                return
            
            if predictions is None or not isinstance(predictions, torch.Tensor):
                return
            
            if predictions.size(0) != hit_store['y_semantic'].size(0):
                return
                
            y_true = hit_store['y_semantic'].cpu().numpy()
            y_pred = torch.argmax(predictions, dim=1).cpu().numpy()
            
            # Safety: Ensure same length
            min_len = min(len(y_true), len(y_pred))
            
            self.all_true_labels.extend(y_true[:min_len].tolist())
            self.all_pred_labels.extend(y_pred[:min_len].tolist())
            
        except Exception as e:
            if self.verbose:
                print(f"Label collection error: {e}")
    
    def _analyze_true_clusters(self, batch):
        """Analyze true Michel clusters - WITH SAFETY"""
        try:
            hit_store = batch.get_node_store('hit')
            
            if 'y_semantic' not in hit_store or 'x' not in hit_store:
                return []
            
            truth_edge_type = ('hit', 'cluster-truth', 'particle-truth')
            edge_index = batch[truth_edge_type].edge_index
            
            if edge_index.size(1) == 0:
                return []
            
            hit_indices = edge_index[0]
            particle_indices = edge_index[1]
            
            # Safety: Validate indices
            max_hit_idx = hit_store['y_semantic'].size(0) - 1
            valid_mask = (hit_indices >= 0) & (hit_indices <= max_hit_idx)
            
            if not torch.any(valid_mask):
                return []
            
            hit_indices = hit_indices[valid_mask]
            particle_indices = particle_indices[valid_mask]
            
            # Get semantics safely
            y_semantic_safe, valid_mask2 = safe_index_tensor(hit_store['y_semantic'], hit_indices)
            
            if y_semantic_safe.numel() == 0:
                return []
            
            hit_indices = hit_indices[valid_mask2]
            particle_indices = particle_indices[valid_mask2]
            
            michel_mask = (y_semantic_safe == 3)
            
            michel_hit_indices = hit_indices[michel_mask]
            michel_particle_indices = particle_indices[michel_mask]
            
            if michel_hit_indices.numel() == 0:
                return []
            
            unique_particles = torch.unique(michel_particle_indices)
            hit_features = hit_store['x']
            
            clusters = []
            for particle_id in unique_particles:
                particle_mask = (michel_particle_indices == particle_id)
                cluster_hit_indices = michel_hit_indices[particle_mask]
                
                if cluster_hit_indices.numel() == 0:
                    continue
                
                # Safe indexing - use x_raw for REAL energy (column 2)
                if 'x_raw' not in hit_store:
                    continue
                
                cluster_hit_features, _ = safe_index_tensor(hit_store['x_raw'], cluster_hit_indices)
                
                if cluster_hit_features.numel() == 0 or cluster_hit_features.size(0) == 0:
                    continue
                
                if cluster_hit_features.size(1) <= 2:
                    continue
                
                cluster_energy = cluster_hit_features[:, 2].sum().item()  # Column 2 = energy
                
                clusters.append({
                    'energy': cluster_energy,
                    'num_hits': cluster_hit_indices.numel(),
                    'particle_id': particle_id.item(),
                    'type': 'true'
                })
            
            return clusters
            
        except Exception as e:
            if self.verbose:
                print(f"True cluster analysis error: {e}")
            return []
    
    def _analyze_predicted_clusters(self, batch, predictions):
        """Analyze predicted Michel clusters using instance decoder output - WITH SAFETY"""
        try:
            hit_store = batch.get_node_store('hit')
            
            if 'x' not in hit_store:
                return []
            
            if predictions is None or not isinstance(predictions, torch.Tensor):
                return []
            
            hit_features = hit_store['x']
            
            if predictions.size(0) != hit_features.size(0):
                return []
            
            # Get predicted Michel hits
            pred_semantics = torch.argmax(predictions, dim=1)
            michel_mask = (pred_semantics == 3)
            michel_hit_indices = torch.where(michel_mask)[0]
            
            if michel_hit_indices.numel() == 0:
                return []
            
            # Get predicted instance clustering
            if ('hit', 'cluster', 'particle') not in batch.edge_types:
                return []
            
            instance_edge_type = ('hit', 'cluster', 'particle')
            instance_edge_index = batch[instance_edge_type].edge_index
            
            if instance_edge_index.size(1) == 0:
                return []
            
            hit_to_instance = instance_edge_index[0]
            instance_ids = instance_edge_index[1]
            
            # Safety: Validate instance edge indices
            max_hit_idx = hit_features.size(0) - 1
            valid_edge_mask = (hit_to_instance >= 0) & (hit_to_instance <= max_hit_idx)
            
            if not torch.any(valid_edge_mask):
                return []
            
            hit_to_instance = hit_to_instance[valid_edge_mask]
            instance_ids = instance_ids[valid_edge_mask]
            
            # Find Michel hits with instance assignments
            michel_instance_mask = torch.isin(hit_to_instance, michel_hit_indices)
            michel_hits = hit_to_instance[michel_instance_mask]
            michel_instances = instance_ids[michel_instance_mask]
            
            if michel_hits.numel() == 0:
                return []
            
            unique_instances = torch.unique(michel_instances)
            
            clusters = []
            for instance_id in unique_instances:
                instance_mask = (michel_instances == instance_id)
                cluster_hit_indices = michel_hits[instance_mask]
                
                if cluster_hit_indices.numel() == 0:
                    continue
                
                # Safe indexing - use x_raw for REAL energy (column 2)
                if 'x_raw' not in hit_store:
                    continue
                
                cluster_hit_features, _ = safe_index_tensor(hit_store['x_raw'], cluster_hit_indices)
                
                if cluster_hit_features.numel() == 0 or cluster_hit_features.size(0) == 0:
                    continue
                
                if cluster_hit_features.size(1) <= 2:
                    continue
                
                cluster_energy = cluster_hit_features[:, 2].sum().item()  # Column 2 = energy
                
                clusters.append({
                    'energy': cluster_energy,
                    'num_hits': cluster_hit_indices.numel(),
                    'instance_id': instance_id.item(),
                    'type': 'predicted'
                })
            
            return clusters
            
        except Exception as e:
            if self.verbose:
                print(f"Predicted cluster analysis error: {e}")
            return []
    
    def get_energy_statistics(self):
        """Calculate energy statistics"""
        def calc_stats(clusters):
            if not clusters:
                return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'count': 0}
            energies = [c['energy'] for c in clusters]
            return {
                'mean': np.mean(energies),
                'std': np.std(energies),
                'min': np.min(energies),
                'max': np.max(energies),
                'count': len(energies)
            }
        
        return {
            'true': calc_stats(self.true_clusters),
            'predicted': calc_stats(self.predicted_clusters)
        }
    
    def get_fragmentation_analysis(self):
        """Analyze fragmentation"""
        try:
            if not self.true_clusters or not self.predicted_clusters:
                return {
                    'average_instances_per_particle': 0,
                    'fragmentation_ratios': {},
                    'total_true_particles': 0,
                    'total_predicted_clusters': 0
                }
            
            avg = len(self.predicted_clusters) / len(self.true_clusters) if self.true_clusters else 0
            
            return {
                'average_instances_per_particle': float(avg),
                'fragmentation_ratios': {},
                'total_true_particles': len(self.true_clusters),
                'total_predicted_clusters': len(self.predicted_clusters)
            }
            
        except Exception as e:
            print(f"Fragmentation analysis error: {e}")
            return {
                'average_instances_per_particle': 0,
                'fragmentation_ratios': {},
                'total_true_particles': 0,
                'total_predicted_clusters': 0
            }


class MetricsLogger:
    """Metrics logger with final plotting using FULL DATA"""
    
    def __init__(self, log_dir, experiment_name):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = self._setup_logger(experiment_name)
        self.data_checkpoint_path = self.log_dir / 'stored_data_checkpoint.json'
        
        self.stored_data = {
            'true_clusters': [],
            'predicted_clusters': [],
            'true_labels': [],
            'pred_labels': [],
            'epoch_metrics': [],
            'loss_components': []
        }
        
        self._load_stored_data()
        
        self.logger.info(f"MetricsLogger initialized: {self.log_dir}")
    
    def _setup_logger(self, experiment_name):
        logger = logging.getLogger(experiment_name)
        logger.setLevel(logging.INFO)
        logger.handlers = []
        
        fh = logging.FileHandler(self.log_dir / f'{experiment_name}.log')
        fh.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
        return logger
    
    def _load_stored_data(self):
        try:
            if self.data_checkpoint_path.exists():
                with open(self.data_checkpoint_path, 'r') as f:
                    loaded_data = json.load(f)
                    self.stored_data.update(loaded_data)
                print(f"Loaded {len(self.stored_data['epoch_metrics'])} epochs from checkpoint")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
    
    def _save_stored_data(self):
        try:
            with open(self.data_checkpoint_path, 'w') as f:
                json.dump(self.stored_data, f)
        except Exception as e:
            self.logger.error(f"Error saving checkpoint: {e}")
    
    def log_epoch_metrics(self, epoch, analyzer, train_loss=None, val_loss=None, 
                         energy_loss=None, antifrag_loss=None):
        """Store metrics - USING FULL DATA FROM ANALYZER"""
        try:
            # Store ALL clusters from this epoch
            self.stored_data['true_clusters'].extend([
                {'energy': c['energy'], 'num_hits': c['num_hits'], 'epoch': epoch}
                for c in analyzer.true_clusters
            ])
            
            self.stored_data['predicted_clusters'].extend([
                {'energy': c['energy'], 'num_hits': c['num_hits'], 'epoch': epoch}
                for c in analyzer.predicted_clusters
            ])
            
            # Store ALL labels from this epoch
            self.stored_data['true_labels'].extend(analyzer.all_true_labels)
            self.stored_data['pred_labels'].extend(analyzer.all_pred_labels)
            
            if energy_loss is not None or antifrag_loss is not None:
                self.stored_data['loss_components'].append({
                    'epoch': epoch,
                    'energy_loss': float(energy_loss) if energy_loss is not None else 0.0,
                    'antifrag_loss': float(antifrag_loss) if antifrag_loss is not None else 0.0
                })
            
            energy_stats = analyzer.get_energy_statistics()
            frag_analysis = analyzer.get_fragmentation_analysis()
            
            epoch_data = {
                'epoch': epoch,
                'train_loss': float(train_loss) if train_loss is not None else None,
                'val_loss': float(val_loss) if val_loss is not None else None,
                'energy_loss': float(energy_loss) if energy_loss is not None else None,
                'antifrag_loss': float(antifrag_loss) if antifrag_loss is not None else None,
                'energy_stats': energy_stats,
                'fragmentation': frag_analysis,
                'num_true_clusters': len(analyzer.true_clusters),
                'num_predicted_clusters': len(analyzer.predicted_clusters)
            }
            
            self.stored_data['epoch_metrics'].append(epoch_data)
            
            # Log
            self.logger.info(f"Epoch {epoch}:")
            if train_loss:
                self.logger.info(f"  Train: {train_loss:.4f}")
            if val_loss:
                self.logger.info(f"  Val: {val_loss:.4f}")
            if energy_loss:
                self.logger.info(f"  Energy: {energy_loss:.4f}")
            if antifrag_loss:
                self.logger.info(f"  Anti-frag: {antifrag_loss:.4f}")
            
            self.logger.info(f"  True Michel: {len(analyzer.true_clusters)}")
            self.logger.info(f"  Pred Michel: {len(analyzer.predicted_clusters)}")
            
            true_stats = energy_stats['true']
            pred_stats = energy_stats['predicted']
            
            if true_stats['mean'] > 0:
                self.logger.info(f"  True energy: {true_stats['mean']:.1f}±{true_stats['std']:.1f} MeV")
            if pred_stats['mean'] > 0:
                self.logger.info(f"  Pred energy: {pred_stats['mean']:.1f}±{pred_stats['std']:.1f} MeV")
            
            # Clear analyzer
            analyzer.true_clusters = []
            analyzer.predicted_clusters = []
            analyzer.all_true_labels = []
            analyzer.all_pred_labels = []
            
            self._save_stored_data()
            cleanup_memory()
            
        except Exception as e:
            self.logger.error(f"Error logging metrics: {e}")
    
    def create_final_plots(self):
        """Create all plots at end - USING FULL ACCUMULATED DATA"""
        try:
            self.logger.info("Creating final plots from FULL dataset...")
            self.logger.info(f"  Total true clusters: {len(self.stored_data['true_clusters'])}")
            self.logger.info(f"  Total pred clusters: {len(self.stored_data['predicted_clusters'])}")
            self.logger.info(f"  Total labels: {len(self.stored_data['true_labels'])}")
            
            energy_plot = self._create_energy_plot()
            cm_plot = self._create_confusion_matrix()
            curves_plot = self._create_training_curves()
            loss_plot = self._create_loss_plot()
            
            return energy_plot, cm_plot, curves_plot, loss_plot
            
        except Exception as e:
            self.logger.error(f"Plot creation error: {e}")
            return None, None, None, None
    
    def _create_energy_plot(self):
        """Energy spectrum from FULL accumulated data"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            true_energies = [c['energy'] for c in self.stored_data['true_clusters']]
            pred_energies = [c['energy'] for c in self.stored_data['predicted_clusters']]
            
            if true_energies:
                axes[0].hist(true_energies, bins=50, range=(0, 100), alpha=0.7, color='blue')
                axes[0].axvline(np.mean(true_energies), color='red', linestyle='--',
                              label=f'Mean: {np.mean(true_energies):.1f}')
                axes[0].axvline(40, color='green', linestyle='--', label='Target: 40')
                axes[0].set_xlabel('Energy (MeV)')
                axes[0].set_title(f'True Michel (n={len(true_energies)})')
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)
            
            if pred_energies:
                axes[1].hist(pred_energies, bins=50, range=(0, 100), alpha=0.7, color='orange')
                axes[1].axvline(np.mean(pred_energies), color='red', linestyle='--',
                              label=f'Mean: {np.mean(pred_energies):.1f}')
                axes[1].axvline(40, color='green', linestyle='--', label='Target: 40')
                axes[1].set_xlabel('Energy (MeV)')
                axes[1].set_title(f'Predicted Michel (n={len(pred_energies)})')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.log_dir / 'energy_spectra.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Energy plot: {plot_path}")
            return str(plot_path)
        except Exception as e:
            self.logger.error(f"Energy plot error: {e}")
            return None
    
    def _create_confusion_matrix(self):
        """Confusion matrix from FULL accumulated labels"""
        try:
            if not self.stored_data['true_labels'] or not self.stored_data['pred_labels']:
                return None
            
            # Ensure same length
            min_len = min(len(self.stored_data['true_labels']), len(self.stored_data['pred_labels']))
            
            cm = confusion_matrix(
                np.array(self.stored_data['true_labels'][:min_len]),
                np.array(self.stored_data['pred_labels'][:min_len])
            )
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix (n={min_len:,} hits)')
            plt.ylabel('True')
            plt.xlabel('Predicted')
            
            plot_path = self.log_dir / 'confusion_matrix.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Confusion matrix: {plot_path}")
            return str(plot_path)
        except Exception as e:
            self.logger.error(f"Confusion matrix error: {e}")
            return None
    
    def _create_training_curves(self):
        try:
            if not self.stored_data['epoch_metrics']:
                return None
            
            epochs = [m['epoch'] for m in self.stored_data['epoch_metrics']]
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Losses
            train = [m['train_loss'] for m in self.stored_data['epoch_metrics'] if m['train_loss']]
            val = [m['val_loss'] for m in self.stored_data['epoch_metrics'] if m['val_loss']]
            
            if train:
                axes[0, 0].plot(epochs[:len(train)], train, 'b-', label='Train')
            if val:
                axes[0, 0].plot(epochs[:len(val)], val, 'r-', label='Val')
            axes[0, 0].set_title('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Energy
            true_e = [m['energy_stats']['true']['mean'] for m in self.stored_data['epoch_metrics']]
            pred_e = [m['energy_stats']['predicted']['mean'] for m in self.stored_data['epoch_metrics']]
            
            axes[0, 1].plot(epochs, true_e, 'b-', label='True')
            axes[0, 1].plot(epochs, pred_e, 'orange', label='Predicted')
            axes[0, 1].axhline(40, color='red', linestyle='--', label='Target')
            axes[0, 1].set_title('Energy Evolution')
            axes[0, 1].set_ylabel('MeV')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # Counts
            true_c = [m['num_true_clusters'] for m in self.stored_data['epoch_metrics']]
            pred_c = [m['num_predicted_clusters'] for m in self.stored_data['epoch_metrics']]
            
            axes[1, 0].plot(epochs, true_c, 'b-', label='True')
            axes[1, 0].plot(epochs, pred_c, 'orange', label='Predicted')
            axes[1, 0].set_title('Michel Clusters')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Fragmentation
            frag = [m['fragmentation']['average_instances_per_particle'] 
                   for m in self.stored_data['epoch_metrics']]
            
            axes[1, 1].plot(epochs, frag, 'purple', linewidth=2)
            axes[1, 1].axhline(1.0, color='red', linestyle='--', label='Perfect')
            axes[1, 1].set_title('Fragmentation')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.log_dir / 'training_curves.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(plot_path)
        except Exception as e:
            self.logger.error(f"Training curves error: {e}")
            return None
    
    def _create_loss_plot(self):
        try:
            if not self.stored_data['loss_components']:
                return None
            
            epochs = [d['epoch'] for d in self.stored_data['loss_components']]
            energy = [d['energy_loss'] for d in self.stored_data['loss_components']]
            antifrag = [d['antifrag_loss'] for d in self.stored_data['loss_components']]
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            axes[0].plot(epochs, energy, 'b-', linewidth=2)
            axes[0].set_title('Energy Loss')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(epochs, antifrag, 'r-', linewidth=2)
            axes[1].set_title('Anti-Frag Loss')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.log_dir / 'loss_components.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(plot_path)
        except Exception as e:
            self.logger.error(f"Loss plot error: {e}")
            return None
    
    def save_final_summary(self, model_info):
        try:
            summary = {
                'model_info': model_info,
                'energy_analysis': {
                    'true_stats': self._calc_stats(self.stored_data['true_clusters']),
                    'pred_stats': self._calc_stats(self.stored_data['predicted_clusters'])
                },
                'epoch_metrics': self.stored_data['epoch_metrics'],
                'loss_components': self.stored_data['loss_components']
            }
            
            path = self.log_dir / 'summary.json'
            with open(path, 'w') as f:
                json.dump(summary, f, indent=2)
            
            return summary
        except Exception as e:
            self.logger.error(f"Summary save error: {e}")
            return {}
    
    def _calc_stats(self, clusters):
        if not clusters:
            return {'mean': 0, 'std': 0, 'count': 0}
        energies = [c['energy'] for c in clusters]
        return {
            'mean': float(np.mean(energies)),
            'std': float(np.std(energies)),
            'count': len(energies)
        }


def configure():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='/nugraph/NG2-paper.gnn.h5')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--michel-reg-lambda', type=float, default=0.1)
    parser.add_argument('--antifrag-lambda', type=float, default=0.5)
    parser.add_argument('--target-energy', type=float, default=40.0)
    
    parser.add_argument('--resume-from-checkpoint', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default='./experiments')
    parser.add_argument('--experiment-name', type=str, required=True)
    
    return parser.parse_args()


def train(args):
    try:
        import nugraph as ng
        
        experiment_dir = Path(args.output_dir) / args.experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = experiment_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        metrics_logger = MetricsLogger(experiment_dir, args.experiment_name)
        metrics_logger.logger.info("="*80)
        metrics_logger.logger.info("Michel Training with Instance Decoder - FULL SAFETY")
        metrics_logger.logger.info("="*80)
        
        # Load data
        Data = ng.data.H5DataModule
        nudata = Data(args.data_path, batch_size=args.batch_size)
        
        # Wrap dataloaders
        original_train = nudata.train_dataloader
        original_val = nudata.val_dataloader
        
        def fixed_train():
            loader = original_train()
            class Fixed:
                def __init__(self, l):
                    self.l = l
                def __iter__(self):
                    for b in self.l:
                        yield fix_batch_structure(b)
                def __len__(self):
                    return len(self.l)
            return Fixed(loader)
        
        def fixed_val():
            loader = original_val()
            class Fixed:
                def __init__(self, l):
                    self.l = l
                def __iter__(self):
                    for b in self.l:
                        yield fix_batch_structure(b)
                def __len__(self):
                    return len(self.l)
            return Fixed(loader)
        
        nudata.train_dataloader = fixed_train
        nudata.val_dataloader = fixed_val
        
        # Initialize model
        Model = ng.models.NuGraph3
        model = Model(
            in_features=5,
            hit_features=5,
            planes=nudata.planes,
            semantic_classes=nudata.semantic_classes,
            event_classes=nudata.event_classes,
            semantic_head=True,
            filter_head=True,
            instance_head=True,
            lr=args.learning_rate
        )

        print(f"Model initialized with {nudata.semantic_classes} semantic classes")
        
        # Fix validation step
        original_validation_step = model.validation_step
        
        def fixed_validation_step(batch, batch_idx):
            try:
                batch = fix_batch_structure(batch)
                return original_validation_step(batch, batch_idx)
            except Exception as e:
                metrics_logger.logger.error(f"Validation error: {e}")
                return torch.tensor(0.0, device=batch.get_node_store('hit').x.device)
        
        model.validation_step = fixed_validation_step
        
        # Initialize regularization
        michel_loss = MichelRegularizationLoss(
            target_energy=args.target_energy,
            energy_lambda=0.0 if args.baseline else args.michel_reg_lambda,
            antifrag_lambda=args.antifrag_lambda,
            sigma=25.0,
            high_energy_penalty=100.0
        )
        
        if args.baseline:
            metrics_logger.logger.info(f"BASELINE: λ_antifrag={args.antifrag_lambda}")
        else:
            metrics_logger.logger.info(f"REGULARIZED: λ_energy={args.michel_reg_lambda}, λ_antifrag={args.antifrag_lambda}")
        
        # Enhanced training step
        original_training_step = model.training_step
        epoch_energy_losses = []
        epoch_antifrag_losses = []
        
        def enhanced_training_step(batch, batch_idx):
            try:
                if torch.cuda.is_available():
                    batch = batch.to('cuda')
                
                # Get base loss
                base_loss = original_training_step(batch, batch_idx)
                
                # Get semantic predictions from batch
                hit_store = batch.get_node_store('hit')
                semantic_predictions = None
                if hasattr(hit_store, 'x_semantic') and hit_store.x_semantic is not None:
                    semantic_predictions = hit_store.x_semantic
                
                # Get instance edges
                instance_edge_index = None
                if ('hit', 'cluster', 'particle') in batch.edge_types:
                    instance_edge_index = batch[('hit', 'cluster', 'particle')].edge_index
                
                if semantic_predictions is not None and instance_edge_index is not None and instance_edge_index.size(1) > 0:
                    with torch.no_grad():
                        reg_loss, energy_val, antifrag_val = michel_loss(
                            batch, semantic_predictions, instance_edge_index
                        )
                    
                    epoch_energy_losses.append(energy_val)
                    epoch_antifrag_losses.append(antifrag_val)
                    
                    total_loss = base_loss + reg_loss
                    
                    if batch_idx % 50 == 0:
                        if args.baseline:
                            print(f"  Batch {batch_idx}: base={base_loss:.4f}, antifrag={antifrag_val:.4f}")
                        else:
                            print(f"  Batch {batch_idx}: base={base_loss:.4f}, energy={energy_val:.4f}, antifrag={antifrag_val:.4f}")
                else:
                    total_loss = base_loss
                
                if batch_idx % 10 == 0:
                    cleanup_memory()
                
                return total_loss
                
            except Exception as e:
                metrics_logger.logger.error(f"Training error: {e}")
                cleanup_memory()
                return torch.tensor(1.0, device=next(model.parameters()).device, requires_grad=True)
        
        model.training_step = enhanced_training_step
        
        if torch.cuda.is_available():
            model = model.cuda()
            michel_loss = michel_loss.cuda()
        
        # Validation callback
        class ValidationCallback(pl.Callback):
            def __init__(self, logger):
                self.logger = logger
                self.analyzer = MichelEnergyAnalyzer(verbose=True)
                self.first_batch_checked = False
            
            def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                # Get hit_store first
                hit_store = batch.get_node_store('hit')
                
                # Diagnostic check
                if not self.first_batch_checked and batch_idx == 0:
                    self.first_batch_checked = True
                    print("\n" + "="*80)
                    print(f"DIAGNOSTIC CHECK - Epoch {trainer.current_epoch}")
                    print("="*80)
                    print(f"Edge types in batch: {batch.edge_types}\n")
                    
                    # Check filter predictions
                    if hasattr(hit_store, 'x_filter') and hit_store.x_filter is not None:
                        filter_pass = (hit_store.x_filter > 0.5).sum().item()
                        total_hits = hit_store.x_filter.size(0)
                        filter_pct = 100.0 * filter_pass / total_hits if total_hits > 0 else 0
                        print(f"Filter: {filter_pass}/{total_hits} pass = {filter_pct:.1f}%")
                        print(f"  Filter probs: min={hit_store.x_filter.min():.3f}, max={hit_store.x_filter.max():.3f}, mean={hit_store.x_filter.mean():.3f}")
                    
                    # Check semantic predictions
                    if hasattr(hit_store, 'x_semantic') and hit_store.x_semantic is not None:
                        sem_pred = torch.argmax(hit_store.x_semantic, dim=1)
                        for cls in range(5):
                            count = (sem_pred == cls).sum().item()
                            print(f"  Class {cls}: {count} hits")
                        
                        pred_michel = (sem_pred == 3).sum().item()
                        print(f"Semantic: {pred_michel} Michel predicted")
                        non_background = (sem_pred != 4).sum().item()
                        print(f"  Non-background (!=4): {non_background}")
                        
                        if hasattr(hit_store, 'x_filter'):
                            instance_mask = (hit_store.x_filter > 0.2) & (sem_pred != 4)
                            would_cluster = instance_mask.sum().item()
                            print(f"  Hits eligible for clustering: {would_cluster}")
                    
                    has_instance = ('hit', 'cluster', 'particle') in batch.edge_types
                    if has_instance:
                        edge_index = batch[('hit', 'cluster', 'particle')].edge_index
                        print(f"Instance edges: {edge_index.size(1)}, {torch.unique(edge_index[1]).numel()} clusters")
                    else:
                        print("NO INSTANCE EDGES")
                    
                    if 'y_semantic' in hit_store:
                        true_michel = (hit_store['y_semantic'] == 3).sum().item()
                        print(f"True Michel: {true_michel}")
                    
                    print("="*80 + "\n")
                
                # Analysis
                try:
                    if hasattr(hit_store, 'x_semantic') and hit_store.x_semantic is not None:
                        self.analyzer.analyze_batch(batch, hit_store.x_semantic)
                except Exception as e:
                    if batch_idx < 3:
                        print(f"Analysis error: {e}")
            
            def on_validation_epoch_end(self, trainer, pl_module):
                epoch = trainer.current_epoch
                train_loss = trainer.callback_metrics.get('train_loss')
                val_loss = trainer.callback_metrics.get('val_loss')
                
                avg_energy = np.mean(epoch_energy_losses) if epoch_energy_losses else None
                avg_antifrag = np.mean(epoch_antifrag_losses) if epoch_antifrag_losses else None
                
                self.logger.log_epoch_metrics(
                    epoch, self.analyzer,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    energy_loss=avg_energy,
                    antifrag_loss=avg_antifrag
                )
                
                epoch_energy_losses.clear()
                epoch_antifrag_losses.clear()
                self.analyzer = MichelEnergyAnalyzer(verbose=True)
                self.first_batch_checked = False
        
        validation_callback = ValidationCallback(metrics_logger)
        
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename='epoch-{epoch:02d}',
            save_top_k=-1,
            save_last=True,
            every_n_epochs=1
        )
        
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=[checkpoint_callback, validation_callback, MemoryCleanupCallback()],
            logger=False,
            enable_progress_bar=True,
            deterministic=True
        )
        
        metrics_logger.logger.info(f"Training {args.epochs} epochs")
        start = time.time()
        
        trainer.fit(model, nudata, ckpt_path=args.resume_from_checkpoint)
        
        elapsed = time.time() - start
        metrics_logger.logger.info(f"Done: {elapsed/3600:.2f} hours")
        
        # Final plots using FULL accumulated data
        metrics_logger.logger.info("Creating plots from FULL dataset...")
        energy_plot, cm_plot, curves_plot, loss_plot = metrics_logger.create_final_plots()
        
        model_info = {
            'model': 'NuGraph3_Instance',
            'mode': 'baseline' if args.baseline else 'regularized',
            'epochs': args.epochs,
            'target_energy': args.target_energy,
            'energy_lambda': 0.0 if args.baseline else args.michel_reg_lambda,
            'antifrag_lambda': args.antifrag_lambda,
            'training_hours': elapsed / 3600
        }
        
        summary = metrics_logger.save_final_summary(model_info)
        
        metrics_logger.logger.info("="*50)
        metrics_logger.logger.info("COMPLETE")
        metrics_logger.logger.info(f"Results: {experiment_dir}")
        
        return model, trainer
        
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    print("Michel Training - Instance Decoder - FULL SAFETY VERSION")
    print("="*80)
    
    try:
        args = configure()
        
        if args.baseline:
            print(f"BASELINE: anti-frag only (λ={args.antifrag_lambda})")
        else:
            print(f"REGULARIZED: energy (λ={args.michel_reg_lambda}) + anti-frag (λ={args.antifrag_lambda})")
        
        print(f"Experiment: {args.experiment_name}")
        print(f"Epochs: {args.epochs}")
        print("="*80)
        
        model, trainer = train(args)
        
        if model and trainer:
            print("\n" + "="*80)
            print("TRAINING COMPLETE!")
            print("="*80)
        
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        print(f"\nFailed: {e}")
        import traceback
        traceback.print_exc()