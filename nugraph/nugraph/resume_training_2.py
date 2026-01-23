#!/usr/bin/env python3
"""
Original resume_training_2.py with GPU forcing fix
Based on your working script, just fixed the GPU detection issue
"""

import os
import sys
import time
import psutil
import json
import argparse
from datetime import datetime
from pathlib import Path
import logging

# Set up environment before imports
os.environ['WANDB_MODE'] = 'disabled'

# Add nugraph path
nugraph_dir = os.path.dirname(os.path.abspath(__file__))
if nugraph_dir not in sys.path:
    sys.path.insert(0, nugraph_dir)

os.environ['NUGRAPH_DIR'] = nugraph_dir
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = os.path.join(nugraph_dir, 'logs')

# Import your original classes
from train_michel import LocalMetricsLogger, MichelRegularizer, ConfusionMatrixTracker

class KillPredictor:
    """Simple kill predictor"""
    
    def __init__(self, checkpoint_path=None):
        self.start_time = time.time()
        self.memory_history = []
        self.checkpoint_training_hours = 0
        
        # Estimate previous training time from checkpoint
        if checkpoint_path and Path(checkpoint_path).exists():
            try:
                checkpoint_name = Path(checkpoint_path).name
                if "epoch=1" in checkpoint_name:
                    self.checkpoint_training_hours = 11.0  # From your logs
                    print(f"🕐 Estimated previous training time: {self.checkpoint_training_hours:.1f} hours")
            except Exception:
                self.checkpoint_training_hours = 0
    
    def calculate_kill_risk(self, batch_idx, epoch):
        """Calculate kill risk"""
        current_session_hours = (time.time() - self.start_time) / 3600
        total_runtime_hours = self.checkpoint_training_hours + current_session_hours
        
        # Simple risk calculation
        risk_percent = 0
        if total_runtime_hours > 20:
            risk_percent = min(100, (total_runtime_hours - 20) * 5)
        
        return {
            'risk_percent': risk_percent,
            'runtime_hours': total_runtime_hours,
            'current_session_hours': current_session_hours,
            'should_warn': risk_percent > 30
        }

def configure():
    """Configuration with defaults"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='/nugraph/NG2-paper.gnn.h5')
    parser.add_argument('--output-dir', type=str, default='./training_outputs')
    parser.add_argument('--experiment-name', type=str, default='complete_michel_resume')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--enable-michel-reg', action='store_true')
    parser.add_argument('--michel-reg-lambda', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--log-interval', type=int, default=50)
    parser.add_argument('--resume-from', type=str, 
                        default="training_outputs/baseline_15epoch_no_reg/checkpoints/epoch=1-loss/train=-1.3652.ckpt")
    
    # Handle both command line and interactive use
    import sys
    if len(sys.argv) == 1:
        return argparse.Namespace(
            data_path='/nugraph/NG2-paper.gnn.h5',
            output_dir='./training_outputs',
            experiment_name='complete_michel_resume',
            batch_size=1,
            enable_michel_reg=False,
            michel_reg_lambda=0.1,
            epochs=15,
            learning_rate=0.001,
            log_interval=50,
            resume_from="training_outputs/complete_michel_resume/checkpoints/epoch=4-loss/train=-2.7805.ckpt"
        )
    else:
        return parser.parse_args()

def resume_training(args):
    """Resume training with Giuseppe's theory test"""
    
    experiment_dir = None
    metrics_logger = None
    kill_predictor = KillPredictor(checkpoint_path=args.resume_from)
    
    try:
        # Create experiment directory
        experiment_dir = Path(args.output_dir) / args.experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logging
        metrics_logger = LocalMetricsLogger(experiment_dir, args.experiment_name)
        
        metrics_logger.logger.info(f"🚀 Starting resume training: {args.experiment_name}")
        metrics_logger.logger.info(f"📂 Resuming from: {args.resume_from}")
        metrics_logger.logger.info(f"🎯 Testing Giuseppe's training-state theory")
        
        # Import libraries
        import torch
        import pytorch_lightning as pl
        
        # GPU DETECTION AND FORCING
        cuda_available = torch.cuda.is_available()
        metrics_logger.logger.info(f"🔍 CUDA available: {cuda_available}")
        
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            metrics_logger.logger.info(f"🎮 GPU: {gpu_name}")
        
        import nugraph
        from nugraph.data import H5DataModule
        from nugraph.models.nugraph3.decoders.spacepoint import SpacepointDecoder
        import nugraph.models.nugraph3.decoders
        nugraph.models.nugraph3.decoders.SpacepointDecoder = SpacepointDecoder
        from nugraph.models.nugraph3.nugraph3 import NuGraph3
        
        metrics_logger.logger.info("✅ Libraries imported")
        
        # Load data
        metrics_logger.logger.info(f'📊 Loading data from: {args.data_path}')
        nudata = H5DataModule(args.data_path, batch_size=args.batch_size)
        metrics_logger.logger.info("✅ Data loaded")
        
        # Create model
        metrics_logger.logger.info('🧠 Creating NuGraph3 model')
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
            instance_head=False,
            spacepoint_head=False,
            use_checkpointing=True,
            lr=args.learning_rate
        )
        
        metrics_logger.logger.info("✅ Model created")

        if torch.cuda.is_available():
            model = model.cuda()
            metrics_logger.logger.info("🚀 Model moved to GPU explicitly")
        
        # Setup Michel regularization
        if args.enable_michel_reg:
            michel_reg = MichelRegularizer(lambda_param=args.michel_reg_lambda, verbose=True)
            metrics_logger.logger.info(f'⚗️  Michel regularization enabled (λ={args.michel_reg_lambda})')
        else:
            michel_reg = None
            metrics_logger.logger.info('📏 Baseline training (no Michel regularization)')
        
        # Enhanced training step with monitoring
        original_training_step = model.training_step
        batch_losses = []
        batch_michel_losses = []
        
        def enhanced_training_step(batch, batch_idx):
            """Enhanced training step with monitoring"""
            try:
                # Call original training step
                loss = original_training_step(batch, batch_idx)
                
                # Apply Michel regularization if enabled
                reg_loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
                if args.enable_michel_reg and michel_reg:
                    try:
                        reg_loss = michel_reg(batch)
                        total_loss = loss + reg_loss
                        model.log('michel_reg_loss', reg_loss, batch_size=getattr(batch, 'num_graphs', 1))
                    except Exception as e:
                        metrics_logger.logger.warning(f"⚠️  Regularization failed: {e}")
                        total_loss = loss
                else:
                    total_loss = loss
                
                # Safe loss extraction
                try:
                    loss_val = loss.item() if hasattr(loss, 'item') else float(loss)
                    reg_loss_val = reg_loss.item() if hasattr(reg_loss, 'item') else float(reg_loss)
                    total_loss_val = total_loss.item() if hasattr(total_loss, 'item') else float(total_loss)
                except Exception:
                    loss_val = reg_loss_val = total_loss_val = 0.0
                
                # Track metrics
                batch_losses.append(loss_val)
                batch_michel_losses.append(reg_loss_val)
                
                # Get current epoch
                current_epoch = 0
                try:
                    if hasattr(model, 'trainer') and model.trainer:
                        current_epoch = model.trainer.current_epoch
                except Exception:
                    pass
                
                # Log batch metrics
                try:
                    metrics_logger.log_batch_metrics(
                        current_epoch, batch_idx, loss_val, reg_loss_val, total_loss_val, batch
                    )
                except Exception as e:
                    metrics_logger.logger.warning(f"⚠️  Batch logging failed: {e}")
                
                # Kill risk monitoring (every 1000 batches)
                if batch_idx % 1000 == 0:
                    try:
                        prediction = kill_predictor.calculate_kill_risk(batch_idx, current_epoch)
                        if prediction['should_warn']:
                            metrics_logger.logger.warning(f"🔮 Kill Risk: {prediction['risk_percent']:.1f}% "
                                                         f"(Total: {prediction['runtime_hours']:.1f}h)")
                    except Exception:
                        pass
                
                # Giuseppe's theory test points
                if batch_idx == 33105:
                    metrics_logger.logger.info("🎯 GIUSEPPE'S THEORY TEST POINT 1: Batch 33,105 - SURVIVED!")
                if batch_idx == 206400:
                    metrics_logger.logger.info("🎯 GIUSEPPE'S THEORY TEST POINT 2: Batch 206,400 - SURVIVED!")
                
                # Detailed logging
                if batch_idx % args.log_interval == 0:
                    try:
                        latest_batch = metrics_logger.batch_metrics[-1] if metrics_logger.batch_metrics else {}
                        michel_pred = latest_batch.get('michel_count_pred', 0)
                        michel_gt = latest_batch.get('michel_count_gt', 0)
                        total_hits = latest_batch.get('total_hits', 0)
                        
                        if args.enable_michel_reg:
                            metrics_logger.logger.info(
                                f"Epoch {current_epoch}, Batch {batch_idx}: "
                                f"Loss = {loss_val:.4f}, Michel reg = {reg_loss_val:.4f}, "
                                f"Michel pred/gt = {michel_pred}/{michel_gt}"
                            )
                        else:
                            metrics_logger.logger.info(
                                f"Epoch {current_epoch}, Batch {batch_idx}: "
                                f"Loss = {loss_val:.4f}, Total hits = {total_hits}, "
                                f"Michel pred/gt = {michel_pred}/{michel_gt}"
                            )
                        
                        # Memory cleanup
                        if batch_idx % 50 == 0 and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    
                    except Exception as e:
                        metrics_logger.logger.warning(f"⚠️  Detailed logging failed: {e}")
                
                return total_loss
                
            except Exception as e:
                metrics_logger.logger.error(f"❌ Training step failed at batch {batch_idx}: {e}")
                device = next(model.parameters()).device
                return torch.tensor(1.0, device=device, requires_grad=True)
        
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
            save_last=True,
            verbose=True
        )
        
        # TRAINER CONFIGURATION WITH GPU FORCING
        trainer_kwargs = {
            'max_epochs': args.epochs,
            'callbacks': [checkpoint_callback],
            'logger': False,
            'enable_progress_bar': True,
            'log_every_n_steps': args.log_interval,
            'deterministic': False,
            'enable_checkpointing': True
        }
        
        # COLLABORATOR'S FIX - FORCE GPU REGARDLESS OF DETECTION
        
        trainer = pl.Trainer(accelerator='gpu', devices=1, **trainer_kwargs)
        metrics_logger.logger.info("✅ Trainer created")
        
        # Verify checkpoint exists
        if not Path(args.resume_from).exists():
            metrics_logger.logger.error(f"❌ Checkpoint not found: {args.resume_from}")
            return None, None
        
        # Start training
        metrics_logger.logger.info("🚀 Starting resume training")
        start_time = time.time()
        
        trainer.fit(model, nudata, ckpt_path=args.resume_from)
        
        total_time = time.time() - start_time
        metrics_logger.logger.info(f"✅ Training completed in {total_time/3600:.2f} hours")
        
        return model, trainer
        
    except Exception as e:
        if metrics_logger:
            metrics_logger.logger.error(f"❌ Training failed: {e}")
        raise

if __name__ == '__main__':
    print("🎯 RESUME TRAINING WITH GPU FIX")
    print("=" * 50)
    print("🚀 Original script with collaborator's GPU forcing fix")
    print("🎯 Will resume from epoch 1 checkpoint")
    print("⚡ Forces GPU usage regardless of detection")
    print("=" * 50)
    
    try:
        args = configure()
        
        print(f"📊 Experiment: {args.experiment_name}")
        print(f"📂 Resume from: {args.resume_from}")
        print(f"🚀 Forcing GPU usage")
        print("=" * 50)
        
        # Verify checkpoint before starting
        if not Path(args.resume_from).exists():
            print(f"❌ ERROR: Checkpoint not found: {args.resume_from}")
            sys.exit(1)
        
        print("✅ Starting training...")
        
        model, trainer = resume_training(args)
        
        if model is not None:
            print("🎉 Training completed successfully!")
            print("🏆 Giuseppe's theory fully tested!")
        else:
            print("❌ Training failed")
            
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()