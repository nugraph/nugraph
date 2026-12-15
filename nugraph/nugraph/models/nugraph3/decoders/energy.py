"""NuGraph3 energy decoder"""
from typing import Any
import os
import torch
from torch_geometric.data import Batch
from pytorch_lightning.loggers import WandbLogger
from pynuml.data import NuGraphData
from ....util import LogCoshLoss
from ..nugraph_types import E_H_IT


class _ClassEnergyDecoder(torch.nn.Module):
    """Energy decoder of a single class: per-plane linear nets and its own loss temperature."""
    def __init__(self, hit_features: int, num_planes: int):
        super().__init__()
        self.temp = torch.nn.Parameter(torch.tensor(0.))
        self.net = torch.nn.ModuleList(
            [torch.nn.Linear(hit_features, 1) for _ in range(num_planes)])


class EnergyDecoder(torch.nn.Module):
    """
    NuGraph3 energy decoder module

    Convolve planar node embedding down to a single energy value per hit.
    Each hit is trained to predict the momentum of the true particle it
    belongs to.

    Args:
        hit_features: Number of planar hit node features
        num_planes: Number of detector planes
    """
    def __init__(self, hit_features: int, num_planes: int, num_classes: int = 7):
        super().__init__()

        # loss function
        self.loss = LogCoshLoss()

        # temperature parameter
        self.temp = torch.nn.Parameter(torch.tensor(0.))

        # network
        self.net = torch.nn.ModuleList(
            [torch.nn.Linear(hit_features, 1) for _ in range(num_planes)])

        # optional: one linear head per (plane, class); only used when ENERGY_PER_CLASS=1
        self.per_class = os.environ.get("ENERGY_PER_CLASS", "0") == "1"
        if self.per_class:
            n_cls = int(os.environ.get("ENERGY_NUM_CLASSES", str(num_classes)))
            self.W = torch.nn.Parameter(torch.zeros(num_planes, n_cls, hit_features))
            self.b = torch.nn.Parameter(torch.zeros(num_planes, n_cls))

        # optional: one complete decoder per class; only used when ENERGY_SEPARATE_DECODERS=1
        self.separate = os.environ.get("ENERGY_SEPARATE_DECODERS", "0") == "1"
        if self.separate:
            n_dec = int(os.environ.get("ENERGY_NUM_CLASSES", str(num_classes)))
            self.heads = torch.nn.ModuleList(
                [_ClassEnergyDecoder(hit_features, num_planes) for _ in range(n_dec)])

    def init_per_class_from_shared(self) -> None:
        """Copy the shared per-plane head into every class head (call after loading a checkpoint)."""
        with torch.no_grad():
            for i, net in enumerate(self.net):
                self.W[i].copy_(net.weight.reshape(1, -1).expand(self.W.shape[1], -1))
                self.b[i].fill_(float(net.bias.reshape(-1)[0]))

    def init_separate_from_shared(self) -> None:
        """Copy the shared decoder (nets and temperature) into every class decoder (call after loading a checkpoint)."""
        with torch.no_grad():
            for head in self.heads:
                for i, net in enumerate(self.net):
                    head.net[i].weight.copy_(net.weight)
                    head.net[i].bias.copy_(net.bias)
                head.temp.copy_(self.temp)

    def forward(self, data: NuGraphData, stage: str = None) -> dict[str, Any]: # pylint: disable=arguments-differ
        """
        NuGraph3 energy decoder forward pass

        Args:
            data: Graph data object
            stage: Stage name (train/val/test)
        """

        # add predicted energy to output graph
        h = data["hit"]
        device = h.x.device
        h.x_energy = torch.empty((h.num_nodes, 1), device=device, dtype=torch.float)
        if self.per_class:
            # training: route each hit to the head of its TRUE class; eval: PREDICTED class
            if self.training or os.environ.get("ENERGY_ROUTE_TRUE", "0") == "1":
                cls = h.y_semantic.clamp(min=0)
            else:
                cls = h.x_semantic.argmax(dim=-1)
            cls = cls.clamp(max=self.W.shape[1] - 1)
            xin = h.x.detach() if os.environ.get("ENERGY_DETACH_EMBEDDING", "0") == "1" else h.x
        if self.separate:
            if self.training:
                cls = h.y_semantic.clamp(min=0)
            else:
                cls = h.x_semantic.argmax(dim=-1)
            cls = cls.clamp(max=len(self.heads) - 1)
            xin = h.x.detach() if os.environ.get("ENERGY_DETACH_EMBEDDING", "0") == "1" else h.x
            for c, head in enumerate(self.heads):
                for i, net in enumerate(head.net):
                    m = (h.plane == i) & (cls == c)
                    if m.any():
                        h.x_energy[m] = net(xin[m])
        for i, net in enumerate([] if self.separate else self.net):
            mask = h.plane == i
            if self.per_class:
                z = xin[mask] @ self.W[i].T + self.b[i]
                h.x_energy[mask] = z.gather(1, cls[mask].unsqueeze(1))
            else:
                h.x_energy[mask] = net(h.x[mask])

        if isinstance(data, Batch):
            # pylint: disable=protected-access
            data._slice_dict["hit"]["x_energy"] = h.ptr
            inc = torch.zeros(data.num_graphs, device=device)
            data._inc_dict["hit"]["x_energy"] = inc

        # broadcast true particle momentum onto the hits of that particle
        e_h, e_p = data[E_H_IT].edge_index
        y = torch.zeros(h.num_nodes, device=device, dtype=torch.float)
        mask = torch.zeros(h.num_nodes, device=device, dtype=torch.bool)
        y[e_h] = data["particle-truth"].momentum[e_p]
        mask[e_h] = True

        # only train on hits with a true particle association
        mask = mask & (h.y_semantic != -1)

        # Michel handling (env-toggled; defaults reproduce the old behaviour)
        michel_lambda = float(os.environ.get("ENERGY_MICHEL_LAMBDA", "0"))
        michel_drop = float(os.environ.get("ENERGY_MICHEL_DROP_ABOVE", "1e9"))  # GeV
        is_michel = mask & (h.y_semantic == 5)
        # Michel-labelled hits whose parent momentum is above the cutoff are
        # excluded from the energy loss (kept in the data, so nothing is lost)
        mask = mask & ~(is_michel & (y > michel_drop))
        is_michel = is_michel & mask

        # calculate loss
        x = h.x_energy[mask]
        x_michel = h.x_energy[is_michel]
        y_michel = y[is_michel].unsqueeze(-1)
        y = y[mask].unsqueeze(-1)
        _t_min = float(os.environ.get("ENERGY_TEMP_MIN", "-1e9"))
        temp_clamped = torch.clamp(self.temp, min=_t_min, max=5.0)
        cls_losses = {}
        if self.separate:
            cm = cls[mask]
            loss = x.new_zeros(())
            n_tot = max(int(cm.numel()), 1)
            for c, head in enumerate(self.heads):
                mc = cm == c
                if mc.any():
                    t_c = torch.clamp(head.temp, min=_t_min, max=5.0)
                    l_c = (-1 * t_c).exp() * self.loss(x[mc], y[mc]) + t_c
                    cls_losses[c] = l_c.detach()
                    loss = loss + (mc.sum() / n_tot) * l_c
        else:
            loss = (-1 * temp_clamped).exp() * self.loss(x, y) + temp_clamped
        if michel_lambda > 0 and x_michel.numel() > 0:
            # extra regression term on truth-Michel hits, outside the learned weight
            loss = loss + michel_lambda * self.loss(x_michel, y_michel)
        hinge_lambda = float(os.environ.get("ENERGY_MICHEL_HINGE_LAMBDA", "0"))
        michel_cap = float(os.environ.get("ENERGY_MICHEL_CAP", "0.1"))  # GeV
        if hinge_lambda > 0 and x_michel.numel() > 0:
            # one-sided linear penalty on truth-Michel hits predicted above the cap
            loss = loss + hinge_lambda * torch.relu(x_michel - michel_cap).mean()

        neg_lambda = float(os.environ.get("ENERGY_NEG_LAMBDA", "0"))
        neg_scope = os.environ.get("ENERGY_NEG_SCOPE", "michel")  # michel | all
        if neg_lambda > 0:
            # one-sided penalty on negative predicted momentum (physically impossible)
            x_neg = x if neg_scope == "all" else x_michel
            if x_neg.numel() > 0:
                loss = loss + neg_lambda * torch.relu(-x_neg).mean()

        # cluster-level penalties: weighted mean over each Michel particle's hits
        p_hinge = float(os.environ.get("ENERGY_PARTICLE_HINGE_LAMBDA", "0")) * float(os.environ.get("ENERGY_PENALTY_ACTIVE", "1"))
        p_neg = float(os.environ.get("ENERGY_PARTICLE_NEG_LAMBDA", "0")) * float(os.environ.get("ENERGY_PENALTY_ACTIVE", "1"))
        eff_nhit = None
        if (p_hinge > 0 or p_neg > 0) and is_michel.any():
            p_cap = float(os.environ.get("ENERGY_MICHEL_CAP", "0.1"))
            pred_all = h.x_energy.reshape(-1).float()
            if os.environ.get("ENERGY_PARTICLE_WEIGHT", "beta") == "beta":
                if not hasattr(h, "of"):
                    raise RuntimeError("h.of (beta) not available when energy decoder runs")
                beta = h.of.detach().reshape(-1).float().clamp(-0.99999, 0.99999)
                w_all = beta.atanh().square()
            else:
                w_all = torch.ones_like(pred_all)
            pid = torch.full((h.num_nodes,), -1, dtype=torch.long, device=pred_all.device)
            pid[e_h] = e_p
            sel = is_michel & (pid >= 0)
            n_p = int(e_p.max()) + 1
            num = torch.zeros(n_p, device=pred_all.device).index_add_(0, pid[sel], pred_all[sel] * w_all[sel])
            den = torch.zeros(n_p, device=pred_all.device).index_add_(0, pid[sel], w_all[sel])
            den2 = torch.zeros(n_p, device=pred_all.device).index_add_(0, pid[sel], w_all[sel].square())
            has = den > 1e-8
            if has.any():
                cluster = num[has] / den[has]
                eff_nhit = (den[has].square() / den2[has].clamp(min=1e-12)).mean().detach()
                if p_hinge > 0:
                    loss = loss + p_hinge * torch.relu(cluster - p_cap).mean()
                if p_neg > 0:
                    loss = loss + p_neg * torch.relu(-cluster).mean()

        # within-cluster spread penalty: std of hit predictions inside each particle,
        # relative to its mean, kept within ENERGY_STD_FRAC (default 10%)
        std_lambda = float(os.environ.get("ENERGY_STD_LAMBDA", "0"))
        std_stats = None
        if std_lambda > 0:
            std_frac = float(os.environ.get("ENERGY_STD_FRAC", "0.1"))
            std_floor = float(os.environ.get("ENERGY_STD_FLOOR", "0.02"))  # GeV
            std_scope = os.environ.get("ENERGY_STD_SCOPE", "michel")  # michel | all
            pred_s = h.x_energy.reshape(-1).float()
            pid_s = torch.full((h.num_nodes,), -1, dtype=torch.long, device=pred_s.device)
            pid_s[e_h] = e_p
            sel_s = mask & (pid_s >= 0)
            if sel_s.any():
                n_ps = int(e_p.max()) + 1
                ps, ph = pid_s[sel_s], pred_s[sel_s]
                cnt = torch.zeros(n_ps, device=ph.device).index_add_(0, ps, torch.ones_like(ph))
                s1 = torch.zeros(n_ps, device=ph.device).index_add_(0, ps, ph)
                s2 = torch.zeros(n_ps, device=ph.device).index_add_(0, ps, ph.square())
                nm = torch.zeros(n_ps, device=ph.device).index_add_(0, ps, is_michel[sel_s].float())
                has_s = cnt >= 2
                if has_s.any():
                    c = cnt[has_s]
                    mean_s = s1[has_s] / c
                    var_s = (s2[has_s] / c - mean_s.square()).clamp(min=0)
                    std_s = (var_s + 1e-10).sqrt()
                    rel = std_s / mean_s.detach().clamp(min=std_floor)
                    mich_s = nm[has_s] > 0.5 * c
                    use = mich_s if std_scope == "michel" else torch.ones_like(mich_s)
                    if use.any():
                        loss = loss + std_lambda * torch.relu(rel[use] - std_frac).mean()
                    r = rel.detach()
                    zero = r.new_zeros(())
                    std_stats = (r[mich_s].mean() if mich_s.any() else zero,
                                 r.mean(),
                                 (r[mich_s] > std_frac).float().mean() if mich_s.any() else zero)

        # calculate metrics
        metrics = {}
        if stage:
            metrics[f"energy/loss-{stage}"] = loss
            _names = ["pion", "muon", "kaon", "hadron", "shower", "michel", "diffuse"]
            for c, v in cls_losses.items():
                metrics[f"energy/loss-{_names[c] if c < len(_names) else c}-{stage}"] = v
            diff = (x - y).abs()
            metrics[f"energy/resolution-{stage}"] = diff.mean()
            frac = diff / y.clamp(min=1e-3)
            metrics[f"energy/fractional-resolution-{stage}"] = frac.mean()
            metrics[f"energy/fractional-resolution-median-{stage}"] = frac.median()
            metrics[f"energy/frac-negative-{stage}"] = (x < 0).float().mean()
            if eff_nhit is not None:
                metrics[f"energy/michel-eff-nhit-{stage}"] = eff_nhit
            if std_stats is not None:
                metrics[f"energy/std-rel-michel-{stage}"] = std_stats[0]
                metrics[f"energy/std-rel-all-{stage}"] = std_stats[1]
                metrics[f"energy/std-above-frac-michel-{stage}"] = std_stats[2]
            if x_michel.numel() > 0:
                metrics[f"energy/michel-resolution-{stage}"] = (x_michel - y_michel).abs().mean()
                metrics[f"energy/michel-above-cap-{stage}"] = (x_michel > float(os.environ.get("ENERGY_MICHEL_CAP", "0.1"))).float().mean()
        if stage == "train":
            metrics["temperature/energy"] = self.temp
            if self.separate:
                _tn = ["pion", "muon", "kaon", "hadron", "shower", "michel", "diffuse"]
                for c, head in enumerate(self.heads):
                    metrics[f"temperature/energy-{_tn[c] if c < len(_tn) else c}"] = head.temp

        return loss, metrics

    def on_epoch_end(self, logger: WandbLogger, stage: str,
                     epoch: int) -> None: # pylint: disable=unused-argument
        """
        NuGraph3 decoder end-of-epoch callback function

        Args:
            logger: Wandb logger object
            stage: Training stage
            epoch: Training epoch index
        """
