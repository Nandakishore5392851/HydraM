"""SplitFedV1 (Thapa et al., Algorithms 1 and 2) for the small CNN.

Frozen-W^S-per-round design: W^S is held fixed for the whole round while gradients from
every sampled client's every local mini-batch step are accumulated into it (this is literal
to Algorithm 1's pseudocode -- the server-side update line sits OUTSIDE the per-client loop,
i.e. once per round), then a single averaged SGD step is applied at round end. W^C updates
every mini-batch step per-client (Algorithm 2), then gets FedAvg'd across clients at round
end. BatchNorm running statistics are not averaged; they are copied from one participating
client (see src/util_functions.sync_bn_buffers), as in the FL code.
"""
import copy
import logging
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from util_functions import sync_bn_buffers, evaluate_fn


def iid_split(dataset, num_clients, seed=42):
    g = torch.Generator().manual_seed(seed)
    n = len(dataset)
    perm = torch.randperm(n, generator=g).tolist()
    chunk = n // num_clients
    return [Subset(dataset, perm[i * chunk:(i + 1) * chunk]) for i in range(num_clients)]


class SplitFedV1Trainer:
    def __init__(self, client_cls, server_cls, num_classes,
                 device, lr_client, lr_server, sample_fraction=1.0, seed=42,
                 server_optim="sgd", server_momentum=0.9, server_beta1=0.9, server_beta2=0.999,
                 client_momentum=0.0, train_subsets=None, test_dataset=None, batch_size=None,
                 client_loaders=None, test_loader=None):
        self.device = device
        if client_loaders is not None:
            # Pre-built DataLoaders from load_data_for_clients, so the client split matches the FL runs.
            self.client_loaders = client_loaders
            self.test_loader = test_loader
            self.num_clients = len(client_loaders)
        else:
            self.num_clients = len(train_subsets)
            self.client_loaders = [
                DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
                for ds in train_subsets
            ]
            self.test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

        self.global_wc = client_cls().to(device)
        self.ws = server_cls(num_classes=num_classes).to(device)
        self.lr_client = lr_client
        self.lr_server = lr_server
        self.client_momentum = client_momentum
        self.sample_fraction = sample_fraction
        self.client_cls = client_cls
        self.criterion = nn.CrossEntropyLoss()
        self.rng = torch.Generator().manual_seed(seed)

        self.server_optim_name = server_optim
        if server_optim == "sgd":
            self.server_optimizer = torch.optim.SGD(self.ws.parameters(), lr=lr_server)
        elif server_optim == "sgdm":
            self.server_optimizer = torch.optim.SGD(self.ws.parameters(), lr=lr_server, momentum=server_momentum)
        elif server_optim == "adam":
            self.server_optimizer = torch.optim.Adam(self.ws.parameters(), lr=lr_server, betas=(server_beta1, server_beta2))
        elif server_optim in ("mimelite", "scaffold"):
            # No torch optimizer: these use custom update rules on the single server model W^S,
            # applied in round_step().
            self.server_optimizer = None
            self._mime_grad_buffer = [torch.zeros_like(p) for p in self.ws.parameters()]
            self._scaffold_c = [torch.zeros_like(p) for p in self.ws.parameters()]
        else:
            raise ValueError(server_optim)

        self.results = {"loss": [], "accuracy": []}

    def sample_clients(self):
        k = max(int(self.sample_fraction * self.num_clients), 1)
        idx = torch.randperm(self.num_clients, generator=self.rng)[:k].tolist()
        return sorted(idx)

    def round_step(self, local_epochs):
        client_ids = self.sample_clients()

        wc_local = {cid: copy.deepcopy(self.global_wc) for cid in client_ids}
        client_opts = {cid: torch.optim.SGD(wc_local[cid].parameters(), lr=self.lr_client, momentum=self.client_momentum) for cid in client_ids}
        for m in wc_local.values():
            m.train()
        self.ws.train()

        if self.server_optimizer is not None:
            self.server_optimizer.zero_grad()
        else:
            for p in self.ws.parameters():
                p.grad = None
        num_steps = 0

        for _ in range(local_epochs):
            iters = [iter(self.client_loaders[cid]) for cid in client_ids]
            while True:
                batch = []
                stop = False
                for it in iters:
                    try:
                        batch.append(next(it))
                    except StopIteration:
                        stop = True
                        break
                if stop:
                    break

                smashed, labels, split_sizes = [], [], []
                for cid, (x, y) in zip(client_ids, batch):
                    x, y = x.to(self.device), y.to(self.device)
                    a = wc_local[cid](x)
                    smashed.append(a)
                    labels.append(y)
                    split_sizes.append(a.shape[0])

                combined_a = torch.cat(smashed, dim=0)
                combined_y = torch.cat(labels, dim=0)
                logits = self.ws(combined_a)
                loss = self.criterion(logits, combined_y)

                for cid in client_ids:
                    client_opts[cid].zero_grad()
                loss.backward()  # single autograd graph: updates ws.grad (accumulated) AND wc_local[*].grad

                # Some clients hold very few samples, and their gradients can spike;
                # clip each client's gradient before its step.
                for cid in client_ids:
                    torch.nn.utils.clip_grad_norm_(wc_local[cid].parameters(), max_norm=5.0)
                    client_opts[cid].step()

                num_steps += 1

        # Algorithm 1's server update is W^S_{t+1} <- W^S_t - eta*(n_k/n)*sum_{i=1}^{K} grad_i:
        # the sum indexes over the K CLIENTS, not over mini-batch steps -- each client's own
        # local-epoch gradient contribution is already implicitly summed across its own
        # mini-batches (never zeroed within a client's local training here). So normalize by
        # the number of participating clients this round, not the total step count, before
        # taking the single per-round server step.
        if client_ids:
            for p in self.ws.parameters():
                if p.grad is not None:
                    p.grad /= len(client_ids)
            # Clip the accumulated server-side gradient as well.
            torch.nn.utils.clip_grad_norm_(self.ws.parameters(), max_norm=5.0)

            if self.server_optim_name == "mimelite":
                # MimeLite-style rule (x += lr*delta - lr*grad) on the single server model:
                # an EMA of past round gradients plays the role of delta_avg and this round's
                # gradient the role of grad_avg.
                with torch.no_grad():
                    for p, buf in zip(self.ws.parameters(), self._mime_grad_buffer):
                        if p.grad is None:
                            continue
                        p.data += self.lr_server * buf - self.lr_server * p.grad
                        buf.mul_(0.9).add_(p.grad, alpha=0.1)
                        # cap the norm of the EMA buffer; without it accuracy collapsed mid-run
                        buf_norm = torch.norm(buf)
                        if buf_norm > 5.0:
                            buf.mul_(5.0 / (buf_norm + 1e-6))
            elif self.server_optim_name == "scaffold":
                # SCAFFOLD-style rule on the server model: a control variate tracks the average
                # gradient direction and is subtracted from each round's gradient.
                with torch.no_grad():
                    for p, c in zip(self.ws.parameters(), self._scaffold_c):
                        if p.grad is None:
                            continue
                        corrected = p.grad - c
                        # clip the corrected update per tensor
                        corrected_norm = torch.norm(corrected)
                        if corrected_norm > 2.0:
                            corrected = corrected * (2.0 / (corrected_norm + 1e-6))
                        p.data -= self.lr_server * corrected
                        c.add_(p.grad / len(client_ids))
                        c_norm = torch.norm(c)
                        if c_norm > 2.0:
                            c.mul_(2.0 / (c_norm + 1e-6))
            else:
                self.server_optimizer.step()

        # Fed server: FedAvg of the sampled clients' W^C (parameters only; BN buffers are
        # copied from one client instead of averaged).
        with torch.no_grad():
            global_params = list(self.global_wc.parameters())
            avg = [torch.zeros_like(p) for p in global_params]
            for cid in client_ids:
                for a, p in zip(avg, wc_local[cid].parameters()):
                    a += p.detach() / len(client_ids)
            for gp, a in zip(global_params, avg):
                gp.data.copy_(a)
            sync_bn_buffers(self.global_wc, wc_local[client_ids[0]])

        del wc_local, client_opts
        return client_ids

    def evaluate(self):
        self.global_wc.eval()
        self.ws.eval()
        combined = nn.Sequential(self.global_wc, self.ws)
        return evaluate_fn(self.test_loader, combined, self.criterion, self.device)

    def train(self, num_rounds, local_epochs, log_every=1, on_round_end=None):
        for r in range(num_rounds):
            t0 = time.time()
            self.round_step(local_epochs)
            # Client chunk sizes vary a lot (as few as 5 samples, as many as 46), so the
            # sampled combined-batch shape varies round to round; without this, PyTorch's
            # caching allocator accumulates reserved blocks for many distinct shapes and
            # VRAM usage grows steadily over 100 rounds (observed ~11GB -> ~22GB on a run
            # that never crashed, but got dangerously close to the 24GB card).
            if self.device == "cuda" and (r + 1) % 10 == 0:
                torch.cuda.empty_cache()
            loss, acc = self.evaluate()
            self.results["loss"].append(loss)
            self.results["accuracy"].append(acc)
            if (r + 1) % log_every == 0:
                logging.info(f"Round {r+1}/{num_rounds}  Loss: {loss:.4f}  Accuracy: {acc:.2f}%  ({time.time()-t0:.1f}s)")
            if on_round_end:
                on_round_end(r, loss, acc)
        return self.results
