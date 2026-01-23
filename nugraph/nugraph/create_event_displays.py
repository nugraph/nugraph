"""
create_event_displays.py
Simple event display creator - HTML version (fast!)
"""

import os
import sys

os.environ['NUGRAPH_DIR'] = '/home/msingh1/nugraph'
os.environ['NUGRAPH_DATA'] = '/nugraph'
os.environ['NUGRAPH_LOG'] = '/home/msingh1/nugraph/logs'

sys.path.insert(0, '/home/msingh1/nugraph')
sys.path.insert(0, '/home/msingh1/nugraph/nugraph')

import torch
import pynuml.plot
import argparse
from pathlib import Path
from tqdm import tqdm

import nugraph
from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3


def fix_sp_nodes(data):
    """Fix SP node features for a single event"""
    for node_type in data.node_types:
        node_store = data.get_node_store(node_type)
        
        if node_type == 'sp':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                device = data.get_node_store('hit').x.device if 'hit' in data.node_types else 'cpu'
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        elif node_type == 'evt':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                device = data.get_node_store('hit').x.device if 'hit' in data.node_types else 'cpu'
                node_store.x = torch.zeros(node_store.num_nodes, 16, device=device)
        elif node_type == 'particle-truth':
            if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                device = data.get_node_store('hit').x.device if 'hit' in data.node_types else 'cpu'
                node_store.x = torch.zeros(node_store.num_nodes, 8, device=device)
    
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-path', default='/nugraph/NG2-paper.gnn.h5')
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--limit', type=int, default=5)
    args = parser.parse_args()
    
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    nudata = H5DataModule(args.data_path, batch_size=1)
    transform = NuGraph3.transform(nudata.planes)
    nudata.transform = transform
    
    print("Loading model...")
    model = NuGraph3.load_from_checkpoint(
        args.checkpoint,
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
    
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    model.freeze()
    
    print("Creating plot object...")
    plot = pynuml.plot.GraphPlot(planes=nudata.planes, classes=nudata.semantic_classes)
    
    print(f"Generating {args.limit} event displays as HTML (fast!)...")
    
    dataset = nudata.val_dataset
    
    count = 0
    with torch.no_grad():
        for idx in tqdm(range(min(args.limit, len(dataset)))):
            try:
                # Get single event
                data = dataset[idx]
                data = fix_sp_nodes(data)
                
                if torch.cuda.is_available():
                    data = data.cuda()
                
                # Forward pass
                _ = model(data)
                
                # Move to CPU
                data = data.cpu()
                
                # Get metadata
                md = data['metadata']
                run = md.run.item()
                subrun = md.subrun.item()
                event = md.event.item()
                tag = f'r{run}_sr{subrun}_evt{event}'
                
                print(f"Creating HTML displays for {tag}...")
                
                # Create HTML plots (MUCH FASTER - no Chrome needed)
                fig = plot.plot(data, target='semantic', how='true', filter='true')
                fig.write_html(str(outdir / f'{tag}_semantic_true.html'))
                
                fig = plot.plot(data, target='semantic', how='pred', filter='true')
                fig.write_html(str(outdir / f'{tag}_semantic_pred.html'))
                
                fig = plot.plot(data, target='instance', how='true', filter='true')
                fig.write_html(str(outdir / f'{tag}_instance_true.html'))
                
                fig = plot.plot(data, target='instance', how='pred', filter='true')
                fig.write_html(str(outdir / f'{tag}_instance_pred.html'))
                
                print(f"  ✓ Created 4 HTML files for {tag}")
                count += 1
                
            except Exception as e:
                print(f"Failed for event {idx}: {e}")
                continue
    
    print(f"\n✓ Done! Created {count} events × 4 displays = {count*4} HTML files in {outdir}")
    print(f"\nOpen any .html file in your browser to view (interactive, zoomable!)")


if __name__ == '__main__':
    main()