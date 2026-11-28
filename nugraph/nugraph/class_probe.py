"""Offline probe: does adding semantic class probabilities help an energy head?
Frozen epoch-80 network. Fit two fresh per-plane linear heads on hit features:
  A: h.x (embedding only)      B: h.x + class probabilities
Evaluate per particle (mean over hits) on the validation set.
No penalties and no truth Michel label are used."""
import argparse, sys
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--data-path', required=True)
p.add_argument('--out-dir', required=True)
p.add_argument('--batch-size', type=int, default=4)
p.add_argument('--train-hits', type=int, default=3000000, help='stop collecting training hits after this many')
p.add_argument('--val-batches', type=int, default=0, help='0 = whole validation set')
p.add_argument('--fit-epochs', type=int, default=30)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

# load only the definitions from the training file (same trick as energy_by_class_median.py)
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
classes = list(nudata.semantic_classes); n_cls = len(classes)
michel = classes.index('michel') if 'michel' in classes else 5
model = NuGraph3.load_from_checkpoint(a.ckpt, map_location=dev).to(dev).eval()
if not model.hparams.get('energy_head', False):
    sys.exit('no energy head in checkpoint')
planes = len(model.energy_decoder.net)

def collect(loader, max_batches=0, max_hits=0):
    X, P, PL, Y, PID, LAB, EM = [], [], [], [], [], [], []
    offset, nh = 0, 0
    with torch.no_grad():
        for i, b in enumerate(loader):
            if max_batches and i >= max_batches: break
            batch = apply_fix(b).to(dev)
            model(batch)
            h = batch['hit']
            e_h, e_p = batch[E_H_IT].edge_index
            mom = batch['particle-truth'].momentum
            lab = h.y_semantic[e_h]
            valid = lab >= 0
            if valid.any():
                eh, ep, lb = e_h[valid], e_p[valid], lab[valid]
                X.append(h.x[eh].float().cpu()); P.append(h.x_semantic[eh].float().cpu())
                PL.append(h.plane[eh].cpu()); Y.append(mom[ep].float().cpu())
                PID.append((ep + offset).cpu()); LAB.append(lb.cpu())
                EM.append(h.x_energy[eh, 0].float().cpu())
                nh += int(valid.sum())
            offset += mom.size(0)
            if max_hits and nh >= max_hits: break
            if (i + 1) % 100 == 0: print(f'  batch {i + 1}  hits {nh}', flush=True)
    cat = torch.cat
    return dict(x=cat(X), p=cat(P), plane=cat(PL).long(), y=cat(Y), pid=cat(PID).long(), lab=cat(LAB).long(), em=cat(EM))

def feats_of(d, use_probs):
    return torch.cat([d['x'], d['p']], 1) if use_probs else d['x']

def head_out(heads, f, pl):
    pr = torch.zeros(f.shape[0], device=dev)
    for k in range(planes):
        m = pl == k
        if m.any(): pr[m] = heads[k](f[m]).squeeze(-1)
    return pr

def fit_head(tr, use_probs):
    feats = feats_of(tr, use_probs)
    mu, sd = feats.mean(0), feats.std(0).clamp(min=1e-6)
    heads = torch.nn.ModuleList([torch.nn.Linear(feats.shape[1], 1) for _ in range(planes)]).to(dev)
    opt = torch.optim.Adam(heads.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.9)
    n, bs = feats.shape[0], 65536
    tag = 'B' if use_probs else 'A'
    for ep in range(a.fit_epochs):
        perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            f = ((feats[idx] - mu) / sd).to(dev); y = tr['y'][idx].to(dev); pl = tr['plane'][idx].to(dev)
            d = (head_out(heads, f, pl) - y).abs()
            loss = (d + torch.nn.functional.softplus(-2 * d) - np.log(2)).mean()   # log-cosh
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
        sched.step()
        if ep % 5 == 0 or ep == a.fit_epochs - 1: print(f'  fit {tag} epoch {ep} loss {tot / n:.4f}', flush=True)
    return heads, mu, sd

def predict(heads, mu, sd, d, use_probs):
    feats = feats_of(d, use_probs)
    outp = torch.zeros(feats.shape[0])
    with torch.no_grad():
        for s in range(0, feats.shape[0], 262144):
            f = ((feats[s:s + 262144] - mu) / sd).to(dev)
            outp[s:s + 262144] = head_out(heads, f, d['plane'][s:s + 262144].to(dev)).cpu()
    return outp.numpy()

def per_particle(d, hit_pred):
    pid = d['pid'].numpy(); n = pid.max() + 1
    cnt = np.bincount(pid, minlength=n); has = cnt > 0
    pred = np.bincount(pid, weights=hit_pred.astype(np.float64), minlength=n)[has] / cnt[has]
    true = np.bincount(pid, weights=d['y'].numpy().astype(np.float64), minlength=n)[has] / cnt[has]
    counts = np.bincount(pid * n_cls + d['lab'].numpy(), minlength=n * n_cls).reshape(n, n_cls)[has]
    return true, pred, counts.argmax(1)

def report(name, true, pred, cls):
    print(f'=== {name}')
    mm = (cls == michel) & (true <= 0.055)
    print(f'  michel(true<=55MeV) n={mm.sum()} med_pred={np.median(pred[mm]):.3f} '
          f'>55MeV {100*(pred[mm]>0.055).mean():.1f}% >100MeV {100*(pred[mm]>0.1).mean():.1f}% '
          f'<20MeV {100*(pred[mm]<0.02).mean():.1f}% corr {np.corrcoef(true[mm], pred[mm])[0, 1]:.3f}')
    for c, cn in enumerate(classes):
        m = cls == c
        if m.sum() < 20: continue
        corr = np.corrcoef(true[m], pred[m])[0, 1] if true[m].std() > 0 else float('nan')
        print(f'  {cn:8s} n={m.sum():6d} true med {np.median(true[m]):.3f} pred med {np.median(pred[m]):.3f} '
              f'MAE {np.abs(pred[m] - true[m]).mean():.3f} corr {corr:.3f}')

print('collecting training hits ...')
try:
    tr_loader = nudata.train_dataloader()
except Exception:
    nudata.setup('fit'); tr_loader = nudata.train_dataloader()
tr = collect(tr_loader, max_hits=a.train_hits)
print('collecting validation hits ...')
va = collect(nudata.val_dataloader(), max_batches=a.val_batches)
print(f'train hits {tr["y"].numel()}  val hits {va["y"].numel()}')

res = {}
t, pm, c = per_particle(va, va['em'].numpy()); res['model_head'] = pm
report('C: epoch-80 model own energy head', t, pm, c)
for nm, up in (('A_embedding_only', False), ('B_embedding_plus_class_probs', True)):
    heads, mu, sd = fit_head(tr, up)
    t, pa, c = per_particle(va, predict(heads, mu, sd, va, up))
    res[nm] = pa
    report(nm, t, pa, c)
np.savez(out / 'class_probe.npz', true=t, cls=c, classes=np.array(classes), **res)
print('saved', out / 'class_probe.npz')
