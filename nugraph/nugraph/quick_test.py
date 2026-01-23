#!/usr/bin/env python
"""Quick test - just 1 epoch, 10 batches"""
import os
import sys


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

Data = ng.data.H5DataModule
nudata = Data(data_path, batch_size=1)

Model = ng.models.NuGraph3
model = Model(
    in_features=5,
    hit_features=5,
    planes=nudata.planes,
    semantic_classes=nudata.semantic_classes,
    event_classes=nudata.event_classes,
    semantic_head=True,
    filter_head=True,
    instance_head=True,  # CRITICAL
    lr=0.001
)

if torch.cuda.is_available():
    model = model.cuda()

model.eval()

print("Testing instance decoder on 10 batches...")
print("="*80)

train_loader = nudata.train_dataloader()

michel_found_count = 0
instance_edges_count = 0

for i, batch in enumerate(train_loader):
    if i >= 10:
        break
    
    if torch.cuda.is_available():
        batch = batch.to('cuda')
    
    with torch.no_grad():
        predictions = model(batch)
    
    print(f"\nBatch {i}:")
    
    # Check semantic predictions
    if hasattr(predictions, 'semantic'):
        pred_sem = torch.argmax(predictions.semantic, dim=1)
        michel_count = (pred_sem == 3).sum().item()
        print(f"  Predicted Michel hits: {michel_count}")
        if michel_count > 0:
            michel_found_count += 1
    
    # CHECK INSTANCE DECODER OUTPUT
    if ('hit', 'cluster', 'instance') in batch.edge_types:
        instance_edges = batch[('hit', 'cluster', 'instance')].edge_index
        num_edges = instance_edges.size(1)
        num_instances = torch.unique(instance_edges[1]).numel()
        print(f"  ✓ Instance edges: {num_edges}, Unique instances: {num_instances}")
        instance_edges_count += 1
    else:
        print(f"  ✗ NO instance edges created")
    
    # Check if Michel hits got clustered
    if hasattr(predictions, 'semantic') and ('hit', 'cluster', 'instance') in batch.edge_types:
        pred_sem = torch.argmax(predictions.semantic, dim=1)
        michel_mask = (pred_sem == 3)
        
        if torch.any(michel_mask):
            instance_edges = batch[('hit', 'cluster', 'instance')].edge_index
            michel_indices = torch.where(michel_mask)[0]
            
            # Check if Michel hits are in instance edges
            michel_clustered = torch.isin(instance_edges[0], michel_indices).sum().item()
            print(f"  Michel hits in clusters: {michel_clustered}/{michel_mask.sum().item()}")

print("\n" + "="*80)
print("SUMMARY:")
print(f"Batches with Michel predictions: {michel_found_count}/10")
print(f"Batches with instance edges: {instance_edges_count}/10")

if instance_edges_count == 0:
    print("\n⚠️  PROBLEM: Instance decoder not creating edges!")
    print("   Check if instance_head=True in model initialization")
elif instance_edges_count < 10:
    print("\n⚠️  Instance decoder working partially")
else:
    print("\n✓ Instance decoder working correctly!")
