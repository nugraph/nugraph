#!/usr/bin/env python
"""
Discover what edge types actually exist in the dataset
"""
import os
os.environ['NUGRAPH_DIR'] = '/path/to/nugraph'  # Directory where nugraph code is
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = '/tmp/nugraph_logs'
import sys
import torch

def setup_nugraph_environment():
    current_file = os.path.abspath(__file__)
    nugraph_dir = os.path.dirname(current_file)
    if nugraph_dir not in sys.path:
        sys.path.insert(0, nugraph_dir)
    if 'NUGRAPH_DIR' not in os.environ:
        os.environ['NUGRAPH_DIR'] = nugraph_dir
    if 'NUGRAPH_DATA' not in os.environ:
        os.environ['NUGRAPH_DATA'] = '/nugraph'

setup_nugraph_environment()

def discover_edge_types(data_path):
    """Check what edge types are actually in the data"""
    
    import nugraph as ng
    
    print("="*80)
    print("EDGE TYPE DISCOVERY")
    print("="*80)
    
    # Load data
    Data = ng.data.H5DataModule
    nudata = Data(data_path, batch_size=1)
    
    # Check first 5 batches
    train_loader = nudata.train_dataloader()
    
    all_edge_types = set()
    
    for i, batch in enumerate(train_loader):
        if i >= 5:
            break
        
        print(f"\n--- Batch {i} ---")
        print(f"Node types: {batch.node_types}")
        print(f"Edge types: {batch.edge_types}")
        
        # Add to set
        all_edge_types.update(batch.edge_types)
        
        # Show edge index shapes
        for edge_type in batch.edge_types:
            edge_index = batch[edge_type].edge_index
            print(f"  {edge_type}: shape={edge_index.shape}")
    
    print("\n" + "="*80)
    print("ALL UNIQUE EDGE TYPES FOUND:")
    print("="*80)
    for edge_type in sorted(all_edge_types, key=str):
        print(f"  {edge_type}")
    
    print("\n" + "="*80)
    print("LOOKING FOR INSTANCE-RELATED EDGES:")
    print("="*80)
    
    instance_edges = [et for et in all_edge_types if 'instance' in str(et).lower()]
    cluster_edges = [et for et in all_edge_types if 'cluster' in str(et).lower()]
    
    if instance_edges:
        print("✅ Found instance edges:")
        for et in instance_edges:
            print(f"   {et}")
    else:
        print("❌ NO instance edges found")
    
    if cluster_edges:
        print("\n✅ Found cluster edges:")
        for et in cluster_edges:
            print(f"   {et}")
    else:
        print("❌ NO cluster edges found")
    
    print("\n" + "="*80)
    print("RECOMMENDATIONS:")
    print("="*80)
    
    if not instance_edges and not cluster_edges:
        print("⚠️  This dataset does NOT have predicted instance/cluster edges!")
        print("   This means the instance decoder output is not in the batch.")
        print("   You need to either:")
        print("   1. Use a different dataset that includes instance predictions")
        print("   2. Modify the data loading to include instance decoder output")
        print("   3. The model needs to generate these edges during forward pass")
    elif cluster_edges and not instance_edges:
        print("✅ Found cluster edges. Use these for instance clustering.")
        print(f"   Correct edge type to use: {cluster_edges[0]}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        data_path = '/nugraph/NG2-paper.gnn.h5'
        print(f"Using default data path: {data_path}")
    else:
        data_path = sys.argv[1]
    
    discover_edge_types(data_path)