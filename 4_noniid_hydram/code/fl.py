"""Plain FL trainer: the same local training setup for all five algorithms.

Algorithms (server side, delta d = x_t - mean(y_i)):
  FedAvg    x <- mean(y)
  FedAvgM   v <- b*v + d ;  x <- x - server_lr * v                    (Hsu et al. 2019)
  FedAdam   Adam on d (no bias correction by default, eps = tau)       (Reddi et al. 2021)
  MimeLite  clients: y <- y - lr*((1-b)*g + b*s) with s FIXED during the round;
            server: x <- mean(y);  s <- (1-b)*mean_i fullgrad_i(x_t) + b*s   (Karimireddy et al., Alg. 1)
  SCAFFOLD  clients: g <- g - c_i + c ; option-II c_i update with K = ACTUAL local steps; c += sum(dc)/N
"""
import math
import time

import torch
import torch.nn as nn

from data import epoch_batches

CE = nn.CrossEntropyLoss()


def lr_factor(schedule, r, R):
    if schedule == "const":
        return 1.0
    if schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * r / R))
    if schedule == "step":
        return 1.0 if r < 0.5 * R else (0.1 if r < 0.75 * R else 0.01)
    raise ValueError(schedule)


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat(model, vec):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel(); p.copy_(vec[i:i + n].view_as(p)); i += n


def unflat(model, vec):
    out, i = [], 0
    for p in model.parameters():
        n = p.numel(); out.append(vec[i:i + n].view_as(p)); i += n
    return out


def gen_for(seed, r, k):
    return torch.Generator().manual_seed(seed * 1_000_003 + r * 1_009 + k)


@torch.no_grad()
def evaluate_pc(model, x, y, bs=1000, num_classes=10):
    """loss, accuracy %, per-class accuracy % (list of num_classes floats)."""
    model.eval()
    tot_loss, correct = 0.0, 0
    cc = torch.zeros(num_classes); cn = torch.zeros(num_classes)
    for i in range(0, len(y), bs):
        out = model(x[i:i + bs]); yb = y[i:i + bs]
        tot_loss += nn.functional.cross_entropy(out, yb, reduction="sum").item()
        hit = (out.argmax(1) == yb)
        correct += hit.sum().item()
        cc += torch.bincount(yb[hit].cpu(), minlength=num_classes).float()
        cn += torch.bincount(yb.cpu(), minlength=num_classes).float()
    pc = (100.0 * cc / cn.clamp(min=1)).tolist()
    return tot_loss / len(y), 100.0 * correct / len(y), pc


def evaluate(model, x, y, bs=1000):
    l, a, _ = evaluate_pc(model, x, y, bs)
    return l, a


def full_grad(model, data, k, wd, bs=500):
    """Full local-data gradient at the current model (no augmentation), plus weight decay term."""
    model.train()
    params = list(model.parameters())
    acc = [torch.zeros_like(p) for p in params]
    n = len(data.cy[k])
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n), device=data.device)
        xb, yb = data.batch(k, idx, aug=False)
        g = torch.autograd.grad(CE(model(xb), yb), params)
        torch._foreach_add_(acc, [gi * (len(idx) / n) for gi in g])
    torch._foreach_add_(acc, [p.detach() * wd for p in params])
    return torch.cat([a.reshape(-1) for a in acc])


def local_train(model, data, k, a, lr, gen, corr=None, mime_s=None):
    """Local training shared by all algorithms. corr: list added to every gradient (SCAFFOLD c - c_i).
    mime_s: list, fixed optimizer state for MimeLite. Returns number of local steps K."""
    model.train()
    params = list(model.parameters())
    adam = torch.optim.Adam(params, lr=lr) if a.local_opt == "adam" else None
    buf = [torch.zeros_like(p) for p in params] if (a.momentum > 0 and mime_s is None and adam is None) else None
    steps = 0
    for _ in range(a.local_epochs):
        for idx in epoch_batches(len(data.cy[k]), a.batch_size, gen):
            idx = idx.to(data.device)
            xb, yb = data.batch(k, idx, aug=not a.no_aug)
            loss = CE(model(xb), yb)
            grads = list(torch.autograd.grad(loss, params))
            with torch.no_grad():
                if a.wd:
                    torch._foreach_add_(grads, params, alpha=a.wd)
                if corr is not None:
                    torch._foreach_add_(grads, corr)
                if adam is not None:
                    for p, g in zip(params, grads):
                        p.grad = g
                    adam.step()
                else:
                    if mime_s is not None:
                        d = torch._foreach_mul(grads, 1 - a.mime_beta)
                        torch._foreach_add_(d, mime_s, alpha=a.mime_beta)
                    elif buf is not None:
                        torch._foreach_mul_(buf, a.momentum)
                        torch._foreach_add_(buf, grads)
                        d = buf
                    else:
                        d = grads
                    torch._foreach_add_(params, d, alpha=-lr)
            steps += 1
    return steps


class PlainFL:
    def __init__(self, model_fn, data, a, device):
        self.a, self.data, self.device = a, data, device
        self.N = data.num_clients
        self.model = model_fn().to(device)       # global model
        self.work = model_fn().to(device)        # scratch model reused for every client
        self.x = flat(self.model)
        self.rng = torch.Generator().manual_seed(a.seed)
        self.stats = {"client_drift_mean": 0.0, "rounds_counted": 0}
        d = self.x.numel()
        z = lambda: torch.zeros(d, device=device)
        if a.algo == "FedAvgM":
            self.v = z()
        elif a.algo == "FedAdam":
            self.m, self.v, self.t = z(), z(), 0
        elif a.algo == "SCAFFOLD":
            self.c = z(); self.ci = [z() for _ in range(self.N)]
        elif a.algo == "MimeLite":
            self.s = z()

    def sample(self):
        k = max(int(self.a.fraction * self.N), 1)
        return sorted(torch.randperm(self.N, generator=self.rng)[:k].tolist())

    def lr_at(self, r):
        return self.a.lr * lr_factor(self.a.schedule, r, self.a.rounds)

    def step(self, r):
        a, x0 = self.a, self.x
        lr = self.lr_at(r)
        clients = self.sample()
        w = torch.tensor([self.data.sizes[k] for k in clients], dtype=torch.float, device=self.device)
        w = w / w.sum()
        agg = torch.zeros_like(x0)
        mime_g = torch.zeros_like(x0)
        dc_sum = torch.zeros_like(x0)
        rel_sum = 0.0
        for wk, k in zip(w, clients):
            set_flat(self.work, x0)
            corr = mime_s = None
            if a.algo == "SCAFFOLD":
                corr = unflat(self.work, self.c - self.ci[k])
            elif a.algo == "MimeLite":
                mime_g += wk * full_grad(self.work, self.data, k, a.wd)
                mime_s = unflat(self.work, self.s)
            K = local_train(self.work, self.data, k, a, lr, gen_for(a.seed, r, k), corr, mime_s)
            yk = flat(self.work)
            rel_sum += float((yk - x0).norm() / (x0.norm() + 1e-12))
            agg += wk * yk
            if a.algo == "SCAFFOLD":
                c_new = self.ci[k] - self.c + (x0 - yk) / (K * lr)   # option II, K = actual steps
                dc_sum += c_new - self.ci[k]
                self.ci[k] = c_new
        n = self.stats["rounds_counted"]
        self.stats["client_drift_mean"] = (self.stats["client_drift_mean"] * n + rel_sum / len(clients)) / (n + 1)
        self.stats["rounds_counted"] = n + 1
        d = x0 - agg
        if a.algo == "FedAvg":
            self.x = agg
        elif a.algo == "FedAvgM":
            self.v = a.server_momentum * self.v + d
            self.x = x0 - a.server_lr * self.v
        elif a.algo == "FedAdam":
            self.t += 1
            self.m = a.beta1 * self.m + (1 - a.beta1) * d
            self.v = a.beta2 * self.v + (1 - a.beta2) * d * d
            mh = self.m / (1 - a.beta1 ** self.t) if a.adam_bias_correction else self.m
            vh = self.v / (1 - a.beta2 ** self.t) if a.adam_bias_correction else self.v
            self.x = x0 - a.server_lr * mh / (vh.sqrt() + a.adam_eps)
        elif a.algo == "MimeLite":
            self.x = agg
            self.s = (1 - a.mime_beta) * mime_g + a.mime_beta * self.s
        elif a.algo == "SCAFFOLD":
            self.x = x0 + a.server_lr * (agg - x0)
            self.c = self.c + dc_sum / self.N
        else:
            raise ValueError(a.algo)
        set_flat(self.model, self.x)
        return clients

    def eval_models(self):
        return self.model
