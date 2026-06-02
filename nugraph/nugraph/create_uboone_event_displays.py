"""
Create event displays for UBoone dataset showing true vs predicted instances
"""
import torch
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

MICHEL_CLASS_IDX = 5

model = NuGraph3.load_from_checkpoint(
    'improved_training_outputs/baseline_v5_uboone_pr145/checkpoints/last.ckpt',
    map_location='cpu'
)
nudata = H5DataModule('/nugraph/uboone-opendata-19be46d8.gnn.h5', batch_size=1, model=NuGraph3)
nudata.num_workers = 0
model.eval()

output_dir = Path('event_displays_uboone_pr145')
output_dir.mkdir(exist_ok=True)

# Color maps
semantic_colors = {
    0: 'blue',      # pion
    1: 'green',     # muon
    2: 'cyan',      # kaon
    3: 'yellow',    # hadron
    4: 'orange',    # shower
    5: 'magenta',   # michel
    6: 'gray'       # diffuse
}

instance_colors = plt.cm.tab20.colors

print("Creating event displays...")

events_saved = 0
max_events = 20

with torch.no_grad():
    for batch_idx, batch in enumerate(nudata.val_dataloader()):
        
        if events_saved >= max_events:
            break
        
        try:
            raw_x = batch.get_node_store('hit').x.clone()
            
            for node_type in batch.node_types:
                node_store = batch.get_node_store(node_type)
                if node_type == 'sp':
                    if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                        node_store.x = torch.zeros(node_store.num_nodes, 16)
            
            edge_type_truth = ('hit', 'cluster-truth', 'particle-truth')
            if edge_type_truth not in batch.edge_types:
                continue
            
            try:
                model(batch)
            except:
                continue
            
            hit = batch.get_node_store('hit')
            pos = hit.pos.cpu().numpy()
            y_semantic = hit.y_semantic.cpu().numpy()
            x_semantic_pred = hit.x_semantic.argmax(dim=1).cpu().numpy()
            
            # Check if this event has Michel
            has_michel = (y_semantic == MICHEL_CLASS_IDX).any()
            if not has_michel:
                continue
            
            # Get true instances
            true_edge = batch[edge_type_truth].edge_index.cpu()
            true_hit_to_particle = {}
            for i in range(true_edge.shape[1]):
                hit_idx = true_edge[0, i].item()
                particle_idx = true_edge[1, i].item()
                true_hit_to_particle[hit_idx] = particle_idx
            
            # Get predicted instances
            edge_type_pred = ('hit', 'cluster', 'particle')
            pred_hit_to_instance = {}
            if edge_type_pred in batch.edge_types:
                pred_edge = batch[edge_type_pred].edge_index.cpu()
                for i in range(pred_edge.shape[1]):
                    hit_idx = pred_edge[0, i].item()
                    instance_idx = pred_edge[1, i].item()
                    pred_hit_to_instance[hit_idx] = instance_idx
            
            # Create 2x2 figure
            fig, axes = plt.subplots(2, 2, figsize=(16, 16))
            
            # Top-left: True semantic labels
            ax = axes[0, 0]
            for hit_idx in range(len(pos)):
                sem_label = y_semantic[hit_idx]
                if sem_label >= 0:
                    ax.scatter(pos[hit_idx, 0], pos[hit_idx, 1], 
                             c=semantic_colors.get(sem_label, 'black'), 
                             s=1, alpha=0.6)
            ax.set_title('True Semantic Labels', fontsize=14, fontweight='bold')
            ax.set_xlabel('Wire')
            ax.set_ylabel('Time')
            
            # Top-right: Predicted semantic labels
            ax = axes[0, 1]
            for hit_idx in range(len(pos)):
                sem_pred = x_semantic_pred[hit_idx]
                ax.scatter(pos[hit_idx, 0], pos[hit_idx, 1],
                         c=semantic_colors.get(sem_pred, 'black'),
                         s=1, alpha=0.6)
            ax.set_title('Predicted Semantic Labels', fontsize=14, fontweight='bold')
            ax.set_xlabel('Wire')
            ax.set_ylabel('Time')
            
            # Bottom-left: True instances
            ax = axes[1, 0]
            unique_particles = set(true_hit_to_particle.values())
            for hit_idx in range(len(pos)):
                if hit_idx in true_hit_to_particle:
                    particle_idx = true_hit_to_particle[hit_idx]
                    color_idx = list(unique_particles).index(particle_idx) % len(instance_colors)
                    ax.scatter(pos[hit_idx, 0], pos[hit_idx, 1],
                             c=[instance_colors[color_idx]], s=1, alpha=0.6)
            ax.set_title(f'True Instances ({len(unique_particles)} particles)', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Wire')
            ax.set_ylabel('Time')
            
            # Bottom-right: Predicted instances
            ax = axes[1, 1]
            unique_instances = set(pred_hit_to_instance.values())
            for hit_idx in range(len(pos)):
                if hit_idx in pred_hit_to_instance:
                    instance_idx = pred_hit_to_instance[hit_idx]
                    color_idx = list(unique_instances).index(instance_idx) % len(instance_colors)
                    ax.scatter(pos[hit_idx, 0], pos[hit_idx, 1],
                             c=[instance_colors[color_idx]], s=1, alpha=0.6)
            ax.set_title(f'Predicted Instances ({len(unique_instances)} instances)',
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Wire')
            ax.set_ylabel('Time')
            
            plt.suptitle(f'UBoone Event (batch {batch_idx})', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            output_file = output_dir / f'event_batch_{batch_idx}.png'
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            plt.close()
            
            events_saved += 1
            print(f"Saved event {events_saved}/{max_events}: {output_file}")
            
        except Exception as e:
            print(f"Error on batch {batch_idx}: {e}")
            continue

print(f"\nCreated {events_saved} event displays in {output_dir}/")

