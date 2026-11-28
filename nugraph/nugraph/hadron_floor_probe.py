"""Does the hadron class (truth floor 0.2 GeV/c) push Michel / other-class predictions?
Refit the linear energy head on the cached frozen features, with and without hadron hits in training,
each with and without the Michel-only penalty. Evaluation always uses all validation hits."""
import argparse
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--cache', required=True, help='features.pt saved by leak_probe.py --cache')
p.add_argument('--npz', required=True, help='leak_probe.npz (for class names)')
p.add_argument('--out-dir', required=True)
p.add_argument('--fit-epochs', type=int, default=25)
p.add_argument('--cap', type=float, default=0.06)
p.add_argument('--main-weight', type=float, default=14.48)
p.add_argument('--lam', type=float, default=1.0)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

classes = [str(c) for c in np.load(a.npz, allow_pickle=True)['classes']]
n_cls = len(classes); michel = classes.index('michel'); hadron = classes.index('hadron')
tr, va = torch.load(a.cache, weights_only=False)
mu, sd = tr['x'].mean(0), tr['x'].std(0).clamp(min=1e-6)
for d in (tr, va):
    d['x'] = (d['x'] - mu) / sd
planes = int(max(tr['plane'].max(), va['plane'].max())) + 1
n_in = tr['x'].shape[1]
print(f'train hits {tr["y"].numel()}  val hits {va["y"].numel()}  hadron hits in train {(tr["lab"] == hadron).sum().item()}')

class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.ModuleList([torch.nn.Linear(n_in, 1) for _ in range(planes)])
    def forward(self, x, pl):
        o = torch.zeros(x.shape[0], device=x.device)
        for k in range(planes):
            m = pl == k
            if m.any():
                o[m] = self.lin[k](x[m]).squeeze(-1)
        return o

def fit(use_hadron, lam):
    keep = torch.ones_like(tr['lab'], dtype=torch.bool) if use_hadron else (tr['lab'] != hadron)
    x_all, pl_all, y_all, lab_all = tr['x'][keep], tr['plane'][keep], tr['y'][keep], tr['lab'][keep]
    head = Head().to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.9)
    n, bs, tot = y_all.numel(), 65536, 0.0
    for ep in range(a.fit_epochs):
        perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            x = x_all[idx].to(dev); pl = pl_all[idx].to(dev); y = y_all[idx].to(dev); isM = lab_all[idx].to(dev) == michel
            pred = head(x, pl)
            dd = (pred - y).abs()
            main = (dd + torch.nn.functional.softplus(-2 * dd) - np.log(2)).mean()
            loss = a.main_weight * main
            if lam > 0 and isM.any():
                loss = loss + lam * torch.relu(pred[isM] - a.cap).mean() + lam * torch.relu(-pred[isM]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(main) * len(idx)
        sched.step()
    print(f'  fit hadron_in_training={use_hadron} lam={lam}: final train log-cosh {tot / n:.4f}', flush=True)
    return head

def per_particle(head):
    o = np.zeros(va['y'].numel(), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, o.size, 262144):
            sl = slice(s, s + 262144)
            o[sl] = head(va['x'][sl].to(dev), va['plane'][sl].to(dev)).cpu().numpy()
    pid = va['pid'].numpy(); n = pid.max() + 1
    cnt = np.bincount(pid, minlength=n); has = cnt > 0
    pred = np.bincount(pid, weights=o.astype(np.float64), minlength=n)[has] / cnt[has]
    true = np.bincount(pid, weights=va['y'].numpy().astype(np.float64), minlength=n)[has] / cnt[has]
    counts = np.bincount(pid * n_cls + va['lab'].numpy(), minlength=n * n_cls).reshape(n, n_cls)[has]
    return true, pred, counts.argmax(1)

variants = [('A', True, 0.0), ('B', False, 0.0), ('C', True, a.lam), ('D', False, a.lam)]
res = {}
for name, use_h, lam in variants:
    true, res[name], cls = per_particle(fit(use_h, lam))

cls_list = [c for c in range(n_cls) if (cls == c).sum() >= 20]
print('\nA = all hits, no penalty | B = no hadron hits, no penalty | C = all hits, penalty | D = no hadron hits, penalty')
print('median predicted momentum (GeV) per true class')
print(f'{"class":8s}{"n":>7s}{"A":>8s}{"B":>8s}{"C":>8s}{"D":>8s}{"true":>8s}')
for c in cls_list:
    m = cls == c
    print(f'{classes[c]:8s}{m.sum():7d}' + ''.join(f'{np.median(res[k][m]):8.3f}' for k in 'ABCD') + f'{np.median(true[m]):8.3f}')
mm = (cls == michel) & (true <= 0.055)
print(f'\nMichel (true<=55MeV, n={mm.sum()}): share >100 MeV / <20 MeV')
for k in 'ABCD':
    pr = res[k][mm]
    print(f'  {k}: >100MeV {100*(pr>0.1).mean():5.1f}%  <20MeV {100*(pr<0.02).mean():5.1f}%')
print('\nshift from removing hadron hits from training (B - A, no penalty), GeV:')
for c in cls_list:
    m = cls == c
    print(f'  {classes[c]:8s} {np.median(res["B"][m]) - np.median(res["A"][m]):+.3f}')
others = [c for c in cls_list if c not in (michel, hadron)]
print('\nleakage of the Michel penalty (median shift vs same head without penalty, GeV):')
for name, base, pen in (('all hits', 'A', 'C'), ('no hadron hits', 'B', 'D')):
    dm = np.median(res[pen][cls == michel]) - np.median(res[base][cls == michel])
    do = [np.median(res[pen][cls == c]) - np.median(res[base][cls == c]) for c in others]
    detail = '  '.join(f'{classes[c]} {d:+.3f}' for c, d in zip(others, do))
    print(f'  {name:15s} michel {dm:+.3f} | {detail} | mean|other|/|michel| = {np.mean(np.abs(do)) / max(abs(dm), 1e-6):.2f}')
np.savez(out / 'hadron_floor_probe.npz', true=true, cls=cls, classes=np.array(classes), **res)
print('saved', out / 'hadron_floor_probe.npz')
