import json
from pathlib import Path

# Load the checkpoint data
data_file = Path('./experiments/baseline_antifrag_v1/stored_data_checkpoint.json')
with open(data_file, 'r') as f:
    data = json.load(f)

# Check predicted clusters
pred_clusters = data['predicted_clusters']
print(f"Total predicted clusters: {len(pred_clusters)}")

if pred_clusters:
    # Show first few
    for i, c in enumerate(pred_clusters[:5]):
        print(f"Cluster {i}: energy={c['energy']}, hits={c['num_hits']}, epoch={c['epoch']}")
    
    # Check if energies are valid
    energies = [c['energy'] for c in pred_clusters]
    print(f"\nEnergy range: [{min(energies):.1f}, {max(energies):.1f}] MeV")
    print(f"Mean energy: {sum(energies)/len(energies):.1f} MeV")
    
    # Epoch 2 specifically
    pred_e2 = [c['energy'] for c in pred_clusters if c['epoch']==2]
    if pred_e2:
        print(f"\nEpoch 2: {len(pred_e2)} clusters, mean={sum(pred_e2)/len(pred_e2):.1f} MeV")