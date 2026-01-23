#!/usr/bin/env python
"""Quick data structure verification"""
import sys
import os

# Setup environment FIRST
os.environ['NUGRAPH_DIR'] = '/app/nugraph'  # Adjust to your nugraph installation path
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = '/app/nugraph/logs'

# Setup nugraph environment
current_file = os.path.abspath(__file__)
nugraph_dir = os.path.dirname(current_file)
if nugraph_dir not in sys.path:
    sys.path.insert(0, nugraph_dir)

import torch
import nugraph as ng

data_path = '/nugraph/NG2-paper.gnn.h5'

print("="*80)
print("DATA STRUCTURE VERIFICATION")
print("="*80)

# Load data
Data = ng.data.H5DataModule
nudata = Data(data_path, batch_size=1)
train_loader = nudata.train_dataloader()

print("\nChecking first 3 batches...\n")

for i, batch in enumerate(train_loader):
    if i >= 3:
        break
    
    print(f"--- Batch {i} ---")
    print(f"Node types: {batch.node_types}")
    print(f"Edge types: {batch.edge_types}")
    
    hit_store = batch.get_node_store('hit')
    
    # Check semantic ground truth
    if 'y_semantic' in hit_store:
        y_semantic = hit_store['y_semantic']
        michel_count = (y_semantic == 3).sum().item()
        print(f"✓ Semantic GT found: {michel_count} Michel hits")
    else:
        print("✗ No semantic ground truth")
    
    # Check instance ground truth
    print("\nChecking for instance ground truth...")
    try:
        y_instance = batch.y_i()
        print(f"✓ Instance GT found: {y_instance.shape}")
        print(f"  Unique instances: {torch.unique(y_instance).numel()}")
    except Exception as e:
        print(f"✗ No instance ground truth: {e}")
    
    # Check for instance-truth edges
    has_instance_truth = False
    for edge_type in batch.edge_types:
        if 'instance' in str(edge_type) or 'particle-truth' in str(edge_type):
            print(f"✓ Found edge: {edge_type}")
            has_instance_truth = True
    
    if not has_instance_truth:
        print("✗ No instance-related edges found")
    
    print()

print("="*80)
print("VERDICT:")
print("="*80)
print("If you see '✓ Instance GT found' above, your data supports instance decoder.")
print("If you see '✗ No instance ground truth', you need the ground-truth-only version.")
print("="*80)