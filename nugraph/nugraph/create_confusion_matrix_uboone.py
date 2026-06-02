"""
Create confusion matrix for UBoone dataset (7 semantic classes)
"""
import torch
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path

sys.path.insert(0, '/home/msingh1/nugraph')

from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph3 import NuGraph3

model = NuGraph3.load_from_checkpoint(
    'improved_training_outputs/baseline_v5_uboone_pr145/checkpoints/last.ckpt',
    map_location='cpu'
)

nudata = H5DataModule('/nugraph/uboone-opendata-19be46d8.gnn.h5', batch_size=1, model=NuGraph3)
nudata.num_workers = 0
model.eval()

semantic_classes = ['pion', 'muon', 'kaon', 'hadron', 'shower', 'michel', 'diffuse']

all_true = []
all_pred = []

print("Collecting predictions from validation set...")

with torch.no_grad():
    for batch_idx, batch in enumerate(nudata.val_dataloader()):
        
        if batch_idx >= 1000:  # Process 1000 batches for speed
            break
        
        try:
            for node_type in batch.node_types:
                node_store = batch.get_node_store(node_type)
                if node_type == 'sp':
                    if not hasattr(node_store, 'x') or node_store.x is None or node_store.x.size(1) == 0:
                        node_store.x = torch.zeros(node_store.num_nodes, 16)
            
            model(batch)
            
            hit = batch.get_node_store('hit')
            y_true = hit.y_semantic.cpu().numpy()
            y_pred = hit.x_semantic.argmax(dim=1).cpu().numpy()
            
            # Only include labeled hits (ignore -1)
            mask = y_true >= 0
            all_true.extend(y_true[mask])
            all_pred.extend(y_pred[mask])
            
        except Exception as e:
            print(f"Error on batch {batch_idx}: {e}")
            continue

print(f"Collected {len(all_true):,} labeled hits")

# Create confusion matrix
cm = confusion_matrix(all_true, all_pred, labels=range(7))

# Normalize by true labels (recall)
cm_recall = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Confusion matrix (counts)
ax = axes[0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=semantic_classes, yticklabels=semantic_classes,
            ax=ax, cbar_kws={'label': 'Count'})
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('True', fontsize=12)
ax.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')

# Confusion matrix (normalized - recall)
ax = axes[1]
sns.heatmap(cm_recall, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=semantic_classes, yticklabels=semantic_classes,
            ax=ax, vmin=0, vmax=1, cbar_kws={'label': 'Recall'})
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('True', fontsize=12)
ax.set_title('Confusion Matrix (Normalized by True - Recall)', fontsize=14, fontweight='bold')

plt.suptitle('UBoone Dataset - PR #145 Baseline (1000 batches)', fontsize=16, fontweight='bold')
plt.tight_layout()

output_dir = Path('analysis_results/baseline_v5_uboone_pr145_full_validation')
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / 'confusion_matrix.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')

print(f"\nSaved confusion matrix to {output_file}")

# Print per-class recall
print("\nPer-class Recall:")
for i, cls in enumerate(semantic_classes):
    recall = cm_recall[i, i]
    print(f"  {cls:8s}: {100*recall:.1f}%")

# Print overall accuracy
accuracy = np.trace(cm) / np.sum(cm)
print(f"\nOverall Accuracy: {100*accuracy:.2f}%")

