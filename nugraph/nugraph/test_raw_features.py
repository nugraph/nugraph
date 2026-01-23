#!/usr/bin/env python
import sys
import os

os.environ['WANDB_MODE'] = 'disabled'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

def setup_nugraph_environment():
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

import torch
import nugraph as ng

# Load data
print("\nTesting energy extraction fix...\n")
Data = ng.data.H5DataModule
nudata = Data('/nugraph/NG2-paper.gnn.h5', batch_size=1)
dataloader = nudata.val_dataloader()

for i, batch in enumerate(dataloader):
    if i >= 3:
        break
    
    hit_store = batch.get_node_store('hit')
    
    print(f"Batch {i}:")
    
    # OLD WAY (wrong - was using normalized x[:, 4] which is plane index)
    old_energies = hit_store.x[:10, 4]
    print(f"  OLD (x[:, 4]): {old_energies.tolist()}")
    print(f"    Range: [{old_energies.min():.3f}, {old_energies.max():.3f}]")
    
    # NEW WAY (correct - use x_raw[:, 2] which is actual energy)
    new_energies = hit_store.x_raw[:10, 2]
    print(f"  NEW (x_raw[:, 2]): {new_energies.tolist()}")
    print(f"    Range: [{new_energies.min():.3f}, {new_energies.max():.3f}]")
    
    # Check statistics
    all_new = hit_store.x_raw[:, 2]
    neg_count = (all_new < 0).sum().item()
    pos_count = (all_new > 0).sum().item()
    zero_count = (all_new == 0).sum().item()
    
    print(f"  Energy stats: {neg_count} negative, {pos_count} positive, {zero_count} zero")
    print(f"  Mean energy: {all_new.mean():.1f} MeV")
    
    if pos_count > 0 and neg_count == 0:
        print(f"  ✓ GOOD: All energies are positive!\n")
    else:
        print(f"  ✗ PROBLEM: Found negative energies\n")

print("Test complete!")
print("\nIf all tests show '✓ GOOD', the fix will work!")