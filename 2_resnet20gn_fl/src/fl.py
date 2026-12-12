"""Single-process FL trainer for ResNet20-GN with FedAvg, FedAvgM, FedAdam, MimeLite and SCAFFOLD.
The server updates follow the same formulas as the small-CNN code in 1_small_cnn; clients iterate
over all their mini-batches in every local epoch.
"""
import copy
import logging
import time
from math import ceil

import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import sync_bn_buffers, evaluate_fn


class PlainFLTrainer:
    def __init__(self, model_cls, num_classes, device, client_loaders, test_loader,
                 algorithm, local_epochs, local_lr, global_lr, sample_fraction, seed=42,
                 momentum=0.9, beta1=0.9, beta2=0.999, epsilon=1e-6):
        self.device = device
        self.client_loaders = client_loaders
        self.test_loader = test_loader
        self.num_clients = len(client_loaders)
        self.algorithm = algorithm
        self.local_epochs = local_epochs
        self.local_lr = local_lr
        self.global_lr = global_lr
        self.sample_fraction = sample_fraction
        self.criterion = nn.CrossEntropyLoss()
        self.rng = torch.Generator().manual_seed(seed)

        self.x = model_cls(num_classes=num_classes).to(device) if _accepts_num_classes(model_cls) else model_cls().to(device)

        if algorithm == "FedAvgM":
            self.velocity = [torch.zeros_like(p) for p in self.x.parameters()]
            self.momentum = momentum
        elif algorithm == "FedAdam":
            self.m = [torch.zeros_like(p) for p in self.x.parameters()]
            self.v = [torch.zeros_like(p) for p in self.x.parameters()]
            self.beta1, self.beta2, self.epsilon, self.timestep = beta1, beta2, epsilon, 1
        elif algorithm == "SCAFFOLD":
            self.server_c = [torch.zeros_like(p) for p in self.x.parameters()]
            self.client_c = {i: [torch.zeros_like(p) for p in self.x.parameters()] for i in range(self.num_clients)}

        self.results = {"loss": [], "accuracy": []}

    def sample_clients(self):
        k = max(int(self.sample_fraction * self.num_clients), 1)
        return sorted(torch.randperm(self.num_clients, generator=self.rng)[:k].tolist())

    def _client_update_fedavg_style(self, y, loader, optimizer):
        y.train()
        for _ in range(self.local_epochs):
            for x, yb in loader:
                x, yb = x.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = self.criterion(y(x), yb)
                loss.backward()
                optimizer.step()

    def _client_update_manual_sgd(self, y, loader, lr, extra_grad_fn=None):
        y.train()
        for _ in range(self.local_epochs):
            for x, yb in loader:
                x, yb = x.to(self.device), yb.to(self.device)
                loss = self.criterion(y(x), yb)
                grads = torch.autograd.grad(loss, y.parameters())
                with torch.no_grad():
                    for i, (p, g) in enumerate(zip(y.parameters(), grads)):
                        if extra_grad_fn is not None:
                            g = extra_grad_fn(i, g)
                        p.data -= lr * g

    def step(self):
        client_ids = self.sample_clients()

        clients_y = {}
        for cid in client_ids:
            y = copy.deepcopy(self.x)
            loader = self.client_loaders[cid]

            if self.algorithm in ("FedAvg", "MimeLite"):
                opt = torch.optim.Adam(y.parameters(), lr=self.local_lr) if self.algorithm == "FedAvg" \
                    else torch.optim.SGD(y.parameters(), lr=self.local_lr)
                self._client_update_fedavg_style(y, loader, opt)
            elif self.algorithm == "FedAvgM" or self.algorithm == "FedAdam":
                self._client_update_manual_sgd(y, loader, self.local_lr)
            elif self.algorithm == "SCAFFOLD":
                c_i = self.client_c[cid]
                self._client_update_manual_sgd(
                    y, loader, self.local_lr,
                    extra_grad_fn=lambda i, g, c_i=c_i: g + (self.server_c[i] - c_i[i])
                )
            clients_y[cid] = y

        self._server_update(client_ids, clients_y)
        return client_ids

    def _server_update(self, client_ids, clients_y):
        n = len(client_ids)
        avg_params = [torch.zeros_like(p) for p in self.x.parameters()]
        for cid in client_ids:
            for a, p in zip(avg_params, clients_y[cid].parameters()):
                a += p.detach() / n

        if self.algorithm == "FedAvg":
            for p, a in zip(self.x.parameters(), avg_params):
                p.data.copy_(a)
        elif self.algorithm == "FedAvgM":
            with torch.no_grad():
                for p, a, v in zip(self.x.parameters(), avg_params, self.velocity):
                    delta = a - p.data
                    v.data = self.momentum * v.data + delta
                    p.data += self.global_lr * v.data
        elif self.algorithm == "FedAdam":
            grads = [ (p.data - a) for p, a in zip(self.x.parameters(), avg_params) ]  # avg pseudo-gradient
            with torch.no_grad():
                for i, (p, g) in enumerate(zip(self.x.parameters(), grads)):
                    self.m[i].mul_(self.beta1).add_(g, alpha=1 - self.beta1)
                    self.v[i].mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
                    m_hat = self.m[i] / (1 - self.beta1 ** self.timestep)
                    v_hat = self.v[i] / (1 - self.beta2 ** self.timestep)
                    p.data.add_(m_hat / (torch.sqrt(v_hat) + self.epsilon), alpha=-self.global_lr)
            self.timestep += 1
        elif self.algorithm == "MimeLite":
            avg_grads = [torch.zeros_like(p) for p in self.x.parameters()]
            for cid in client_ids:
                loader = self.client_loaders[cid]
                x0 = copy.deepcopy(self.x)
                x0.train()
                x0.zero_grad()
                accum = [torch.zeros_like(p) for p in x0.parameters()]
                total = 0
                for xb, yb in loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    loss = self.criterion(x0(xb), yb)
                    grads = torch.autograd.grad(loss, x0.parameters())
                    for a, g in zip(accum, grads):
                        a += g.detach() * xb.size(0)
                    total += xb.size(0)
                for a in accum:
                    a /= max(total, 1)
                for ag, a in zip(avg_grads, accum):
                    ag += a / len(client_ids)
            with torch.no_grad():
                for p, a, g in zip(self.x.parameters(), avg_params, avg_grads):
                    delta_avg = a - p.data
                    update = self.global_lr * delta_avg - self.global_lr * g
                    # grad_avg is a raw gradient, so together with global_lr it can give an
                    # oversized update; clip each parameter tensor.
                    update_norm = torch.norm(update)
                    if torch.isfinite(update_norm) and update_norm > 5.0:
                        update = update * (5.0 / (update_norm + 1e-6))
                    elif not torch.isfinite(update_norm):
                        update = torch.zeros_like(update)
                    p.data += update
        elif self.algorithm == "SCAFFOLD":
            with torch.no_grad():
                for p, a in zip(self.x.parameters(), avg_params):
                    p.data += self.global_lr * (a - p.data)
                # server control variate: c_g += avg(delta_c)/N
                avg_delta_c = [torch.zeros_like(c) for c in self.server_c]
                for cid in client_ids:
                    y = clients_y[cid]
                    K = ceil(len(self.client_loaders[cid].dataset) / self.client_loaders[cid].batch_size) * self.local_epochs
                    for i, (p_y, p_x, c_l, c_g) in enumerate(zip(y.parameters(), self.x.parameters(), self.client_c[cid], self.server_c)):
                        diff = p_y.data - p_x.data
                        new_c_i = c_l - c_g - diff / (K * self.local_lr)
                        avg_delta_c[i] += (new_c_i - c_l) / self.num_clients
                        self.client_c[cid][i] = new_c_i
                for c_g, d in zip(self.server_c, avg_delta_c):
                    c_g.add_(d)

        sync_bn_buffers(self.x, clients_y[client_ids[0]])

    def evaluate(self):
        return evaluate_fn(self.test_loader, self.x, self.criterion, self.device)

    def train(self, num_rounds, log_every=1):
        for r in range(num_rounds):
            t0 = time.time()
            self.step()
            if self.device == "cuda" and (r + 1) % 10 == 0:
                torch.cuda.empty_cache()
            loss, acc = self.evaluate()
            self.results["loss"].append(loss)
            self.results["accuracy"].append(acc)
            if (r + 1) % log_every == 0:
                logging.info(f"Round {r+1}/{num_rounds}  Loss: {loss:.4f}  Accuracy: {acc:.2f}%  ({time.time()-t0:.1f}s)")
        return self.results


def _accepts_num_classes(cls):
    import inspect
    try:
        return "num_classes" in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False
