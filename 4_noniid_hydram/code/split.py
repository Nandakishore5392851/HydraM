"""SplitFed trainer (single process; one forward/backward over the cut equals the explicit smashed-data exchange).
Clients run in lock-step; the client part W^C is aggregated at round end. Server-update modes:

  round   W^S frozen all round, gradients ACCUMULATED over every step, divided by K, ONE step per round.
  step    one shared W^S, one optimizer step per lock-step on the pooled batch (mean gradient).      (SFLV1-like server)
  seq     SFLV2: clients visited one after another inside each lock-step, W^S stepped after every client.
  cycle   CycleSL-style (re-implemented from the CycleSL paper): per lock-step the server pools the detached smashed
          data of all active clients, trains for ~Kt steps on SHUFFLED mini-batches of that pool, is then frozen, and the
          client gradients are recomputed through the UPDATED server.

client_loss_scale:  concat (each client gets 1/K of its own gradient) | per_client (rescaled by K_t).
client_agg:         FedAvg | FedAvgM | FedAdam applied to the aggregated W^C delta only (server-side, zero client cost).
hydra_groups > 0:   Hydra-style multi-head server (seq only). The server tail (last `hydra_head_units` units) exists once per
                    client group; the shared trunk is stepped after every client (as in seq), each group's head is updated
                    only on its clients' batches, and the heads are FedAvg'd into the single global head at round end.
                    Simplification vs the paper: head optimizers are re-created every round (momentum not carried over).
SFLV1 with per-client server copies averaged each round equals FedAvg on the composed model: use --mode sflv1.
"""
import copy

import torch
import torch.nn as nn

from data import epoch_batches
from fl import CE, flat, lr_factor, gen_for, set_flat


class SplitFL:
    def __init__(self, client_fn, server_fn, data, a, device):
        self.a, self.data, self.device = a, data, device
        self.N = data.num_clients
        self.wc = client_fn().to(device)
        self.ws = server_fn().to(device)
        self.rng = torch.Generator().manual_seed(a.seed)
        self.hydra = getattr(a, "hydra_groups", 0) > 0
        if self.hydra:
            assert a.server_update == "seq", "Hydra heads are implemented for server_update=seq only"
            ch = list(self.ws.children()); h = a.hydra_head_units
            assert 1 <= h < len(ch), (h, len(ch))
            self.trunk, self.head = nn.Sequential(*ch[:-h]), nn.Sequential(*ch[-h:])   # share parameters with self.ws
            from parts import label_groups
            self.group_of = label_groups(data.cy, a.hydra_groups)
            s_params = list(self.trunk.parameters())
        else:
            s_params = list(self.ws.parameters())
        self.s_params = s_params
        self.s_opt = torch.optim.SGD(s_params, lr=a.server_lr_split, momentum=a.server_momentum_split, weight_decay=a.wd)
        self.stats = {"server_clip_fired": 0, "server_steps": 0, "client_clip_fired": 0, "client_steps": 0,
                      "client_drift_mean": 0.0, "rounds_counted": 0}
        d = flat(self.wc).numel()
        self.cv = torch.zeros(d, device=device); self.cm = torch.zeros(d, device=device)
        self.cvv = torch.zeros(d, device=device); self.ct = 0

    def sample(self):
        k = max(int(self.a.fraction * self.N), 1)
        return sorted(torch.randperm(self.N, generator=self.rng)[:k].tolist())

    def model(self):
        return nn.Sequential(self.wc, self.ws)

    def _clip(self, params, max_norm, key):
        if max_norm and max_norm > 0:
            n = torch.nn.utils.clip_grad_norm_(params, max_norm)
            self.stats[key + "_steps"] += 1
            if n > max_norm:
                self.stats[key + "_clip_fired"] += 1

    def _client_aggregate(self, wcs, clients):
        """FedAvg of W^C (size-weighted), optionally followed by a server-side FedAvgM / FedAdam rule."""
        a = self.a
        x0 = flat(self.wc)
        sizes = torch.tensor([self.data.sizes[k] for k in clients], dtype=torch.float, device=self.device)
        w = sizes / sizes.sum()
        ys = [flat(wcs[k]) for k in clients]
        agg = sum(wi * y for wi, y in zip(w, ys))
        rel = sum(float((y - x0).norm() / (x0.norm() + 1e-12)) for y in ys) / len(ys)
        n = self.stats["rounds_counted"]
        self.stats["client_drift_mean"] = (self.stats["client_drift_mean"] * n + rel) / (n + 1)
        self.stats["rounds_counted"] = n + 1
        rule = getattr(a, "client_agg", "FedAvg")
        d = x0 - agg
        if rule == "FedAvg":
            new = agg
        elif rule == "FedAvgM":
            self.cv = a.server_momentum * self.cv + d
            new = x0 - a.server_lr * self.cv
        elif rule == "FedAdam":
            self.ct += 1
            self.cm = a.beta1 * self.cm + (1 - a.beta1) * d
            self.cvv = a.beta2 * self.cvv + (1 - a.beta2) * d * d
            new = x0 - a.server_lr * self.cm / (self.cvv.sqrt() + a.adam_eps)
        else:
            raise ValueError(rule)
        set_flat(self.wc, new)

    def step(self, r):
        a = self.a
        f = lr_factor(a.schedule, r, a.rounds)
        lr_c, lr_s = a.lr * f, a.server_lr_split * f
        for g in self.s_opt.param_groups:
            g["lr"] = lr_s
        clients = self.sample()
        K = len(clients)
        wcs = {k: copy.deepcopy(self.wc) for k in clients}
        copts = {k: torch.optim.SGD(wcs[k].parameters(), lr=lr_c, momentum=a.momentum, weight_decay=a.wd) for k in clients}
        for m in wcs.values():
            m.train()
        self.ws.train()
        heads, hopts = {}, {}
        if self.hydra:
            for g in sorted({self.group_of[k] for k in clients}):
                heads[g] = copy.deepcopy(self.head).train()
                hopts[g] = torch.optim.SGD(heads[g].parameters(), lr=lr_s, momentum=a.server_momentum_split,
                                           weight_decay=a.wd)
        plans = {}
        for k in clients:
            gen = gen_for(a.seed, r, k)
            plans[k] = [b for _ in range(a.local_epochs) for b in epoch_batches(len(self.data.cy[k]), a.batch_size, gen)]
        T = max(len(p) for p in plans.values())
        if a.server_update == "round":
            self.s_opt.zero_grad()
        for t in range(T):
            act = [k for k in clients if t < len(plans[k])]
            Kt = len(act)
            batches = {k: self.data.batch(k, plans[k][t].to(self.device), aug=not a.no_aug) for k in act}
            if a.server_update == "seq":
                order = torch.randperm(Kt, generator=gen_for(a.seed, r, 10_000 + t)).tolist()
                for j in order:
                    k = act[j]
                    x, y = batches[k]
                    copts[k].zero_grad(); self.s_opt.zero_grad()
                    if self.hydra:
                        g = self.group_of[k]
                        hopts[g].zero_grad()
                        CE(heads[g](self.trunk(wcs[k](x))), y).backward()
                    else:
                        CE(self.ws(wcs[k](x)), y).backward()
                    self._clip(self.s_params, a.server_clip, "server")
                    self._clip(wcs[k].parameters(), a.client_clip, "client")
                    self.s_opt.step(); copts[k].step()
                    if self.hydra:
                        hopts[g].step()
                continue
            for k in act:
                copts[k].zero_grad()
            if a.server_update == "cycle":
                sm = [wcs[k](batches[k][0]) for k in act]
                ys = torch.cat([batches[k][1] for k in act])
                pool = torch.cat([s.detach() for s in sm])
                n = len(ys); bs = min(a.batch_size, n)
                perm = torch.randperm(n, generator=gen_for(a.seed, r, 20_000 + t)).to(self.device)
                for i in range(max(n // bs, 1)):
                    idx = perm[i * bs:(i + 1) * bs]
                    self.s_opt.zero_grad()
                    CE(self.ws(pool[idx]), ys[idx]).backward()
                    self._clip(self.s_params, a.server_clip, "server")
                    self.s_opt.step()
                cparams = [p for k in act for p in wcs[k].parameters()]
                loss = CE(self.ws(torch.cat(sm)), ys)          # UPDATED server, only client gradients requested
                grads = torch.autograd.grad(loss, cparams)
                i = 0
                for k in act:
                    for p in wcs[k].parameters():
                        p.grad = grads[i] * (Kt if a.client_loss_scale == "per_client" else 1.0); i += 1
                for k in act:
                    self._clip(wcs[k].parameters(), a.client_clip, "client")
                    copts[k].step()
                continue
            if a.server_update == "step":
                self.s_opt.zero_grad()
            sm = [wcs[k](batches[k][0]) for k in act]
            logits = self.ws(torch.cat(sm))
            loss = CE(logits, torch.cat([batches[k][1] for k in act]))
            loss.backward()
            if a.client_loss_scale == "per_client":
                for k in act:
                    for p in wcs[k].parameters():
                        if p.grad is not None:
                            p.grad.mul_(Kt)
            for k in act:
                self._clip(wcs[k].parameters(), a.client_clip, "client")
                copts[k].step()
            if a.server_update == "step":
                self._clip(self.s_params, a.server_clip, "server")
                self.s_opt.step()
        if a.server_update == "round":
            for p in self.ws.parameters():
                if p.grad is not None:
                    p.grad /= K
            self._clip(self.s_params, a.server_clip, "server")
            self.s_opt.step()
        with torch.no_grad():
            if self.hydra:      # FedAvg of the group heads into the single global head (size-weighted by sampled clients)
                gs = {g: sum(self.data.sizes[k] for k in clients if self.group_of[k] == g) for g in heads}
                tot = float(sum(gs.values()))
                gp = dict(self.head.named_parameters())
                for name, p in gp.items():
                    p.copy_(sum((gs[g] / tot) * dict(heads[g].named_parameters())[name] for g in heads))
            self._client_aggregate(wcs, clients)
        return clients

    def eval_models(self):
        return self.model()
