import argparse, json, os, sys
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--data-path', required=True)
p.add_argument('--out-dir', required=True)
p.add_argument('--batch-size', type=int, default=4)
p.add_argument('--max-batches', type=int, default=0, help='0 = full validation set')
a = p.parse_args()

assert torch.cuda.is_available(), "No GPU visible - switch to a GPU node"
assert os.path.exists(a.data_path), f"Data file missing: {a.data_path}"
assert os.path.exists(a.ckpt), f"Checkpoint missing: {a.ckpt}"

# load only the definitions from the training file (it runs train() at module level)
here = Path(__file__).resolve().parent
src_path = here / 'last-current-file-for-training.py'
src = src_path.read_text()
cut = src.index('\ndef configure():')
ns = {'__name__': 'trainfile', '__file__': str(src_path)}
sys.path.insert(0, str(here))
exec(compile(src[:cut], str(src_path), 'exec'), ns)

# show how train() applies the batch fix, so we mirror it
lines = src.splitlines()
start = src[:src.index('\ndef train(args):')].count('\n') + 1
print("--- fix usage inside train() ---")
for i, l in enumerate(lines[start:start + 140], start + 1):
    if 'fix_batch_structure' in l:
        print(f"{i}: {l.strip()}")
print("--------------------------------")

NuGraph3 = ns.get('NuGraph3')
if NuGraph3 is None:
    from nugraph.models.nugraph3 import NuGraph3
from nugraph.data import H5DataModule

fix = ns['fix_batch_structure']
def apply_fix(b):
    r = fix(b)
    return b if r is None else r

nudata = H5DataModule(a.data_path, batch_size=a.batch_size, model=NuGraph3)
print("Semantic classes:", nudata.semantic_classes)

model = NuGraph3.load_from_checkpoint(a.ckpt, map_location='cuda')
model = model.cuda().eval()
hp = dict(model.hparams)
print("energy_head:", hp.get('energy_head'), "| in_features:", hp.get('in_features'))

orig_forward = model.forward
def fixed_forward(data, stage=None):
    return orig_forward(apply_fix(data), stage)
model.forward = fixed_forward

class Loader:
    def __init__(self, dl, n):
        self.dl, self.n = dl, n
    def __iter__(self):
        for i, b in enumerate(self.dl):
            if self.n and i >= self.n:
                break
            yield apply_fix(b)
    def __len__(self):
        return min(len(self.dl), self.n) if self.n else len(self.dl)

loader = Loader(nudata.val_dataloader(), a.max_batches)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
print(f"Analyzing {len(loader)} validation batches -> {out}")

res = ns['analyze_full_dataset'](model, loader, out, 'reanalysis_xraw')

print("\n=== energy section ===")
if isinstance(res, dict):
    for k, v in res.items():
        if 'energy' in k.lower():
            print(k, ':', json.dumps(v, indent=2, default=str) if isinstance(v, dict) else v)
print("Done. Outputs in", out)
