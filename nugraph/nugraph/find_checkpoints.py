#!/usr/bin/env python3
"""
Script to find and list available checkpoint files from your training
"""

import os
from pathlib import Path
import glob

def find_checkpoints():
    """Find all checkpoint files in training outputs"""
    
    print("🔍 Searching for checkpoint files...")
    print("=" * 50)
    
    # Common checkpoint locations based on your training script
    search_paths = [
        "./training_outputs",
        "./training_outputs/complete_michel_resume",
        "./training_outputs/baseline_15epoch_no_reg", 
        "./training_outputs/complete_michel_resume/checkpoints",
        "./training_outputs/baseline_15epoch_no_reg/checkpoints",
        ".",
        "./checkpoints"
    ]
    
    all_checkpoints = []
    
    for search_path in search_paths:
        if os.path.exists(search_path):
            print(f"\n📂 Searching in: {search_path}")
            
            # Find .ckpt files
            ckpt_pattern = os.path.join(search_path, "**/*.ckpt")
            checkpoints = glob.glob(ckpt_pattern, recursive=True)
            
            if checkpoints:
                print(f"   Found {len(checkpoints)} checkpoint(s):")
                for i, ckpt in enumerate(sorted(checkpoints), 1):
                    file_size = os.path.getsize(ckpt) / (1024**3)  # GB
                    mod_time = os.path.getmtime(ckpt)
                    import datetime
                    mod_time_str = datetime.datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M:%S')
                    
                    print(f"   {i}. {ckpt}")
                    print(f"      Size: {file_size:.2f} GB, Modified: {mod_time_str}")
                    
                    all_checkpoints.append({
                        'path': ckpt,
                        'size_gb': file_size,
                        'modified': mod_time,
                        'modified_str': mod_time_str
                    })
            else:
                print(f"   No checkpoints found")
    
    return all_checkpoints

def recommend_checkpoint(checkpoints):
    """Recommend which checkpoint to use"""
    
    if not checkpoints:
        print("\n❌ No checkpoint files found!")
        print("Make sure you have run training and have .ckpt files in your training_outputs directory.")
        return None
    
    print(f"\n📋 Summary: Found {len(checkpoints)} total checkpoint(s)")
    print("=" * 50)
    
    # Sort by modification time (most recent first)
    checkpoints_sorted = sorted(checkpoints, key=lambda x: x['modified'], reverse=True)
    
    # Look for specific types
    last_ckpts = [c for c in checkpoints_sorted if 'last.ckpt' in c['path']]
    epoch_ckpts = [c for c in checkpoints_sorted if 'epoch=' in c['path']]
    
    print("🎯 Recommendations:")
    
    if last_ckpts:
        latest_last = last_ckpts[0]
        print(f"\n1. LATEST CHECKPOINT (Recommended):")
        print(f"   {latest_last['path']}")
        print(f"   Modified: {latest_last['modified_str']}")
        print(f"   Size: {latest_last['size_gb']:.2f} GB")
    
    if epoch_ckpts:
        # Find the highest epoch
        best_epoch = None
        best_epoch_num = -1
        
        for ckpt in epoch_ckpts:
            try:
                # Extract epoch number from filename
                filename = os.path.basename(ckpt['path'])
                if 'epoch=' in filename:
                    epoch_part = filename.split('epoch=')[1].split('-')[0]
                    epoch_num = int(epoch_part)
                    if epoch_num > best_epoch_num:
                        best_epoch_num = epoch_num
                        best_epoch = ckpt
            except:
                continue
        
        if best_epoch:
            print(f"\n2. HIGHEST EPOCH CHECKPOINT:")
            print(f"   {best_epoch['path']}")
            print(f"   Epoch: {best_epoch_num}")
            print(f"   Modified: {best_epoch['modified_str']}")
            print(f"   Size: {best_epoch['size_gb']:.2f} GB")
    
    # Return the recommended checkpoint
    if last_ckpts:
        return last_ckpts[0]['path']
    elif epoch_ckpts:
        return checkpoints_sorted[0]['path']
    else:
        return checkpoints_sorted[0]['path']

def generate_command(checkpoint_path):
    """Generate the exact command to run evaluation"""
    
    if not checkpoint_path:
        return
    
    print(f"\n🚀 COMMANDS TO RUN:")
    print("=" * 50)
    
    # Basic command
    basic_cmd = f'python corrected_evaluation.py --checkpoint "{checkpoint_path}"'
    
    # Debug command
    debug_cmd = f'python corrected_evaluation.py --checkpoint "{checkpoint_path}" --debug-energy'
    
    # Custom output command
    custom_cmd = f'python corrected_evaluation.py --checkpoint "{checkpoint_path}" --output-dir ./evaluation_results_latest --debug-energy'
    
    print("1. BASIC EVALUATION:")
    print(f"   {basic_cmd}")
    print("")
    
    print("2. WITH ENERGY DEBUGGING (Recommended first run):")
    print(f"   {debug_cmd}")
    print("")
    
    print("3. CUSTOM OUTPUT DIRECTORY:")
    print(f"   {custom_cmd}")
    print("")
    
    print("💡 TIPS:")
    print("   - Use option 2 first to debug energy conversion issues")
    print("   - The script will automatically find energy data and apply proper conversion")
    print("   - Results will be saved in ./evaluation_results/ by default")
    print("   - Look for michel_electron_energies.png to see if energies are in 10-50 MeV range")

if __name__ == "__main__":
    print("🎯 CHECKPOINT FINDER")
    print("Finding your trained model checkpoints...")
    
    checkpoints = find_checkpoints()
    recommended = recommend_checkpoint(checkpoints)
    generate_command(recommended)
    
    print(f"\n✅ Done! Use one of the commands above to evaluate your model.")
