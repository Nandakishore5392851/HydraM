"""SplitFed trainer (single process; one forward/backward over the cut equals the explicit smashed-data
exchange). Clients run in lock-step; W^C is FedAvg'd at round end. Server-update modes:

  round   W^S frozen all round, gradients ACCUMULATED over every step,
          divided by K, optional clip, ONE optimizer step per round.
  step    one shared W^S, one optimizer step per lock-step on the pooled batch (mean gradient).
  seq     SFLV2: clients visited one after another inside each lock-step, W^S stepped after every client.

client_loss_scale:
  concat      loss = mean over the concatenated batch  -> each client's gradient is 1/K of its own
  per_client  each client's W^C gradient is rescaled by K_t so it equals the gradient of ITS OWN mean loss
(SFLV1 with per-client server copies averaged each round is mathematically FedAvg on the composed model
 Sequential(W^C, W^S); run it with --mode sflv1 which reuses PlainFL.)
"""
import copy

import torch
import torch.nn as nn

from data import epoch_batches
from fl import CE, lr_factor, gen_for


class SplitFL:
    def __init__(self, client_cls, server_cls, data, a, device):
        self.a, self.data, self.device = a, data, device
        self.N = data.num_clients
        self.wc = client_cls().to(device)
        self.ws = server_cls(num_classes=10).to(device)
        self.rng = torch.Generator().manual_seed(a.seed)
        self.s_opt = torch.optim.SGD(self.ws.parameters(), lr=a.server_lr_split, momentum=a.server_momentum_split,
                                     weight_decay=a.wd)
        self.stats = {"server_clip_fired": 0, "server_steps": 0, "client_clip_fired": 0, "client_steps": 0}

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
                    CE(self.ws(wcs[k](x)), y).backward()
                    self._clip(self.ws.parameters(), a.server_clip, "server")
                    self._clip(wcs[k].parameters(), a.client_clip, "client")
                    self.s_opt.step(); copts[k].step()
                continue
            for k in act:
                copts[k].zero_grad()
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
                self._clip(self.ws.parameters(), a.server_clip, "server")
                self.s_opt.step()
        if a.server_update == "round":
            for p in self.ws.parameters():
                if p.grad is not None:
                    p.grad /= K
            self._clip(self.ws.parameters(), a.server_clip, "server")
            self.s_opt.step()
        with torch.no_grad():
            sizes = torch.tensor([self.data.sizes[k] for k in clients], dtype=torch.float, device=self.device)
            w = sizes / sizes.sum()
            for name, p in self.wc.named_parameters():
                p.copy_(sum(wi * dict(wcs[k].named_parameters())[name] for wi, k in zip(w, clients)))
        return clients

    def eval_models(self):
        return self.model()
