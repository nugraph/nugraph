#!/usr/bin/env python
"""
Improved Michel Electron Training with Corrected Physics
- Updated target energy to 40 MeV (matches actual data distribution)
- Stronger regularization to reduce false positives
- Ground truth validation penalty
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

# Environment setup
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

class ImprovedMichelRegularizer:
    """
    Improved Michel regularizer with corrected physics constraints
    - Target energy: 40 MeV (matches actual data)
    - Ground truth validation
    - Stronger penalty for false positives
    """
    def __init__(self, lambda_param=0.1, target_energy=40.0, verbose=False):
        self.lambda_param = lambda_param
        self.target_energy = target_energy  # Updated to 40 MeV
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
        """Apply improved physics constraints with ground truth validation"""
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
        
            # Get Michel probabilities
            probabilities = torch.softmax(hit_store['x_semantic'], dim=1)
            michel_probs = probabilities[:, 3]
        
            # Get ground truth for validation
            y_true = hit_store.get('y_semantic', None)
        
            # Process each instance
            unique_instances = torch.unique(instance_indices)
            total_reg_loss = torch.tensor(0.0, device=hit_store['x_raw'].device, requires_grad=True)
            michel_instances_processed = 0
        
            for instance_id in unique_instances:
                instance_mask = instance_indices == instance_id
                instance_hits = hit_indices[instance_mask]

                if torch.any(instance_hits >= hit_store['x_raw'].size(0)):
                    continue
            
                # Calculate Michel probability for this cluster
                instance_michel_probs = michel_probs[instance_hits]
                avg_michel_prob = torch.mean(instance_michel_probs)

                # Higher threshold to reduce false positives
                if avg_michel_prob > 0.25:  # Increased from 0.15
                    michel_instances_processed += 1
                    
                    # Calculate energy
                    instance_energies = hit_store['x_raw'][instance_hits, 2]
                    total_energy_raw = torch.sum(instance_energies)
                    total_energy_mev = total_energy_raw * 0.00580717
                
                    # Check ground truth validation
                    is_true_michel = False
                    if y_true is not None:
                        instance_gt = y_true[instance_hits]
                        true_michel_fraction = torch.sum(instance_gt == 3).float() / len(instance_hits)
                        is_true_michel = true_michel_fraction > 0.5
                
                    # Energy-based penalty (40 MeV target)
                    if total_energy_mev > 5.0:
                        sigma = 15.0  # Wider tolerance for realistic energy spread
                        energy_diff = total_energy_mev - self.target_energy
                        gaussian_penalty = torch.exp(-0.5 * (energy_diff / sigma)**2)
                        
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
                        
                        total_reg_loss = total_reg_loss + energy_loss
                        
                        if self.verbose and michel_instances_processed <= 3:
                            print(f"     Instance {instance_id}: {len(instance_hits)} hits")
                            print(f"     Michel prob: {avg_michel_prob:.3f}, Energy: {total_energy_mev:.2f} MeV")
                            print(f"     True Michel: {is_true_michel}, Loss: {energy_loss.item():.6f}")
        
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
                if hasattr(node_store, 'ptr'):
                    batch._slice_dict[node_type] = {'x': node_store.ptr}
                else:
                    device = batch.get_node_store('hit').x.device
                    node_store.ptr = torch.arange(0, node_store.num_nodes + 1, 
                                                 node_store.num_nodes // batch.num_graphs, 
                                                 device=device, dtype=torch.long)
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
        """Log batch metrics"""
        self.counters['total_batches'] += 1
        
        michel_pred = 0
        michel_gt = 0
        
        if batch is not None:
            try:
                hit_store = batch.get_node_store('hit')
                
                with torch.no_grad():
                    if 'x_semantic' in hit_store:
                        y_pred = torch.argmax(hit_store['x_semantic'], dim=1)
                        michel_pred = torch.sum(y_pred == 3).item()
                    
                    if 'y_semantic' in hit_store:
                        y_true = hit_store['y_semantic']
                        michel_gt = torch.sum(y_true == 3).item()
                        
                        self.counters['total_michel_pred'] += michel_pred
                        self.counters['total_michel_gt'] += michel_gt
                        
            except Exception as e:
                self.logger.warning(f"Batch analysis failed: {e}")
        
        # Log progress
        if batch_idx % 20 == 0:
            self.logger.info(
                f"Epoch {epoch}, Batch {batch_idx}: "
                f"Loss={train_loss:.4f}, Michel reg={michel_reg_loss:.6f}, "
                f"Total={total_loss:.4f}, Michel pred/gt={michel_pred}/{michel_gt}"
            )
    
    def save_final_summary(self, model_info):
        """Save final training summary"""
        summary = {
            'experiment_name': self.experiment_name,
            'training_completed_at': datetime.now().isoformat(),
            'model_info': model_info,
            'physics_validation': {
                'total_michel_predicted': self.counters['total_michel_pred'],
                'total_michel_ground_truth': self.counters['total_michel_gt'],
                'detection_ratio': self.counters['total_michel_pred'] / max(self.counters['total_michel_gt'], 1)
            },
            'improvements_applied': [
                'Updated target energy to 40 MeV (matches actual data)',
                'Increased Michel probability threshold to 0.25',
                'Added ground truth validation penalty',
                'Stronger false positive penalties',
                'Comprehensive SP node fixes'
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
    parser.add_argument('--michel-reg-lambda', type=float, default=1.0)
    parser.add_argument('--target-energy', type=float, default=40.0)
    return parser.parse_args()

def train(args):
    """Main training function with improved Michel physics"""
    try:
        # Create experiment directory
        experiment_dir = Path(args.output_dir) / args.experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logging
        metrics_logger = SimpleMetricsLogger(experiment_dir, args.experiment_name)
        
        metrics_logger.logger.info(f"Improved Michel training: {args.experiment_name}")
        metrics_logger.logger.info(f"Target energy: {args.target_energy} MeV")
        metrics_logger.logger.info(f"Regularization strength: {args.michel_reg_lambda}")
        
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
        
        # Setup improved Michel regularization
        michel_reg = ImprovedMichelRegularizer(
            lambda_param=args.michel_reg_lambda,
            target_energy=args.target_energy,
            verbose=False
        )
        
        # Enhanced training step
        original_training_step = model.training_step
        batch_losses = []
        michel_losses = []
        
        def enhanced_training_step(batch, batch_idx):
            try:
                if torch.cuda.is_available():
                    batch = batch.to('cuda')
                
                # Standard loss
                loss = original_training_step(batch, batch_idx)
                
                # Apply improved Michel regularization
                reg_loss = michel_reg(batch)
                total_loss = loss + reg_loss
                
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
                
                return total_loss
                
            except Exception as e:
                metrics_logger.logger.error(f"Training step failed: {e}")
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
            callbacks=[checkpoint_callback],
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
        
        # Save summary
        model_info = {
            'model_type': 'NuGraph3_Improved',
            'epochs_trained': args.epochs,
            'target_energy_mev': args.target_energy,
            'regularization_lambda': args.michel_reg_lambda,
            'total_training_time_hours': total_time / 3600,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate
        }
        
        final_summary = metrics_logger.save_final_summary(model_info)
        
        metrics_logger.logger.info("IMPROVED TRAINING SUMMARY:")
        metrics_logger.logger.info("=" * 50)
        physics_val = final_summary.get('physics_validation', {})
        metrics_logger.logger.info(f"Total Michel predicted: {physics_val.get('total_michel_predicted', 0)}")
        metrics_logger.logger.info(f"Total Michel ground truth: {physics_val.get('total_michel_ground_truth', 0)}")
        metrics_logger.logger.info(f"Detection ratio: {physics_val.get('detection_ratio', 0):.3f}")
        metrics_logger.logger.info("=" * 50)
        
        metrics_logger.logger.info(f"All outputs saved to: {experiment_dir}")
        return model, trainer
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

if __name__ == '__main__':
    print("Improved Michel Electron Training")
    print("=" * 50)
    print("Improvements:")
    print("   - Target energy: 40 MeV (matches actual data)")
    print("   - Stronger regularization (λ=1.0)")
    print("   - Ground truth validation penalties")
    print("   - Higher Michel probability threshold (0.25)")
    print("   - Comprehensive SP node fixes")
    print("=" * 50)
    
    try:
        args = configure()
        
        print(f"Experiment: {args.experiment_name}")
        print(f"Target energy: {args.target_energy} MeV")
        print(f"Regularization: λ={args.michel_reg_lambda}")
        print(f"Epochs: {args.epochs}")
        print("=" * 50)
        
        model, trainer = train(args)
        
        if model is not None and trainer is not None:
            print("Training completed successfully!")
            print(f"Check results in: improved_training_outputs/{args.experiment_name}/")
            print("Key improvements applied:")
            print("   - Physics target corrected to 40 MeV")
            print("   - False positive penalties increased")
            print("   - Ground truth validation added")
        else:
            print("Training failed - check logs for details")
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()