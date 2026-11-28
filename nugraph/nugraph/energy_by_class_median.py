"""
Per-particle-class energy (momentum) spectra: true vs decoder-predicted.

For every true particle in the validation set:
  true  = data['particle-truth'].momentum[particle]
  pred  = mean of the energy decoder's per-hit output (h.x_energy) over the
          hits truth-linked to that particle (E_H_IT edges)
  class = majority y_semantic over those hits (hits with label -1 ignored)

Place this file next to last-current-file-for-training.py (same as
reanalyze_energy.py) and run it with the same python environment.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--data-path', required=True)
p.add_argument('--out-dir', required=True)
p.add_argument('--batch-size', type=int, default=4)
p.add_argument('--max-batches', type=int, default=0, help='0 = whole validation set')
p.add_argument('--min-particles', type=int, default=20,
               help='skip plotting classes with fewer particles than this')
a = p.parse_args()

out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)

# load only the definitions from the training file (it runs training at module level)
here = Path(__file__).resolve().parent
src_path = here / 'last-current-file-for-training.py'
src = src_path.read_text()
cut = src.index('\ndef configure():')
ns = {'__name__': 'trainfile', '__file__': str(src_path)}
sys.path.insert(0, str(here))
exec(compile(src[:cut], str(src_path), 'exec'), ns)

import nugraph as ng
NuGraph3 = ng.models.NuGraph3
from nugraph.data import H5DataModule
from nugraph.models.nugraph3.nugraph_types import E_H_IT

fix = ns['fix_batch_structure']


def apply_fix(b):
    r = fix(b)
    return b if r is None else r


dev = 'cuda' if torch.cuda.is_available() else 'cpu'
nudata = H5DataModule(a.data_path, batch_size=a.batch_size, model=NuGraph3)
classes = list(nudata.semantic_classes)
n_cls = len(classes)

model = NuGraph3.load_from_checkpoint(a.ckpt, map_location=dev)
model = model.to(dev).eval()
if not model.hparams.get('energy_head', False):
    sys.exit('This checkpoint has no energy head - nothing to plot.')

true_all, pred_all, cls_all, nhit_all = [], [], [], []
pred_med_all = []
loader = nudata.val_dataloader()
n_batches = len(loader) if not a.max_batches else min(len(loader), a.max_batches)

with torch.no_grad():
    for i, b in enumerate(loader):
        if a.max_batches and i >= a.max_batches:
            break
        batch = apply_fix(b).to(dev)
        model(batch)

        h = batch['hit']
        e_h, e_p = batch[E_H_IT].edge_index
        mom = batch['particle-truth'].momentum
        n_part = mom.size(0)

        labels = h.y_semantic[e_h]
        valid = labels >= 0
        if not valid.any():
            continue
        eh, ep, lab = e_h[valid], e_p[valid], labels[valid]

        # majority semantic class per particle
        counts = torch.zeros(n_part, n_cls, device=dev)
        counts.index_put_((ep, lab), torch.ones_like(lab, dtype=torch.float), accumulate=True)
        has = counts.sum(1) > 0
        cls = counts.argmax(1)

        # mean predicted per-hit energy over each particle's hits
        pred_sum = torch.zeros(n_part, device=dev).index_add_(0, ep, h.x_energy[eh, 0])
        n_hit = torch.zeros(n_part, device=dev).index_add_(0, ep, torch.ones_like(ep, dtype=torch.float))
        pred = pred_sum / n_hit.clamp(min=1)

        # median predicted per-hit energy over each particle's hits (middle two averaged)
        vals = h.x_energy[eh, 0].detach()
        o1 = torch.argsort(vals)
        o2 = o1[torch.argsort(ep[o1], stable=True)]
        sv = vals[o2]
        cnt_m = torch.bincount(ep, minlength=n_part)
        start = torch.cumsum(cnt_m, 0) - cnt_m
        lo = (start + torch.div((cnt_m - 1).clamp(min=0), 2, rounding_mode='floor')).clamp(max=sv.numel() - 1)
        hi = (start + torch.div(cnt_m, 2, rounding_mode='floor')).clamp(max=sv.numel() - 1)
        pred_med = 0.5 * (sv[lo] + sv[hi])
        pred_med = torch.where(cnt_m > 0, pred_med, torch.zeros_like(pred_med))

        true_all.append(mom[has].float().cpu())
        pred_all.append(pred[has].cpu())
        pred_med_all.append(pred_med[has].cpu())
        cls_all.append(cls[has].cpu())
        nhit_all.append(n_hit[has].cpu())

        if (i + 1) % 50 == 0:
            print(f'  batch {i + 1}/{n_batches}', flush=True)

true = torch.cat(true_all).numpy()
pred = torch.cat(pred_all).numpy()
pred_med = torch.cat(pred_med_all).numpy()
cls = torch.cat(cls_all).numpy()
nhit = torch.cat(nhit_all).numpy()
np.savez(out / 'per_particle_energy.npz', true=true, pred=pred, pred_median=pred_med, cls=cls, nhit=nhit, classes=np.array(classes))
mm = (cls == 5) & (true <= 0.055)
for _name, _p in (('mean', pred), ('median', pred_med)):
    print(f'[{_name}-over-hits] michel<=55MeV n={mm.sum()} med_pred={np.median(_p[mm]):.3f} '
          f'>55MeV {100*(_p[mm]>0.055).mean():.1f}% >100MeV {100*(_p[mm]>0.1).mean():.1f}% <20MeV {100*(_p[mm]<0.02).mean():.1f}%')

print(f'\n{len(true)} particles analysed.  momentum range: {true.min():.4g} .. {true.max():.4g} '
      f'(check units: values near ~0.04 would be GeV for a Michel)')
print(f'{"class":10s} {"n":>7s} {"true mean":>10s} {"pred mean":>10s} {"med (p-t)/t":>12s}')
for c, name in enumerate(classes):
    m = cls == c
    if m.sum() == 0:
        continue
    rel = (pred[m] - true[m]) / np.clip(true[m], 1e-3, None)
    print(f'{name:10s} {m.sum():7d} {true[m].mean():10.4g} {pred[m].mean():10.4g} {np.median(rel):12.3f}')

# ---- plots ----
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plot_cls = [c for c in range(n_cls) if (cls == c).sum() >= a.min_particles]
ncol = 4
nrow = int(np.ceil(len(plot_cls) / ncol))

# 1) true vs predicted spectrum per class
fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.6 * nrow), squeeze=False)
for ax in axes.ravel():
    ax.axis('off')
for k, c in enumerate(plot_cls):
    ax = axes.ravel()[k]
    ax.axis('on')
    m = cls == c
    hi = np.percentile(np.concatenate([true[m], pred[m]]), 99)
    bins = np.linspace(min(0, true[m].min()), hi, 50)
    ax.hist(true[m], bins=bins, alpha=0.6, color='tab:blue', label=f'true (mean {true[m].mean():.3g})')
    ax.hist(pred[m], bins=bins, alpha=0.6, color='tab:orange', label=f'pred (mean {pred[m].mean():.3g})')
    ax.set_title(f'{classes[c]}  (n={m.sum()})')
    ax.set_xlabel('momentum (units as stored)')
    ax.set_ylabel('particles')
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / 'energy_spectra_by_class.png', dpi=150)

# 2) predicted vs true scatter per class
fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4.2 * nrow), squeeze=False)
for ax in axes.ravel():
    ax.axis('off')
for k, c in enumerate(plot_cls):
    ax = axes.ravel()[k]
    ax.axis('on')
    m = cls == c
    hi = np.percentile(np.concatenate([true[m], pred[m]]), 99)
    ax.hexbin(true[m], pred[m], gridsize=40, extent=(0, hi, 0, hi), bins='log', cmap='viridis', mincnt=1)
    ax.plot([0, hi], [0, hi], 'r--', lw=1)
    ax.set_title(f'{classes[c]}  (n={m.sum()})')
    ax.set_xlabel('true momentum')
    ax.set_ylabel('predicted momentum')
fig.tight_layout()
fig.savefig(out / 'energy_pred_vs_true_by_class.png', dpi=150)

print(f'\nsaved to {out}')
