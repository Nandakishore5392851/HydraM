import os
import random

import numpy as np
import torch


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sync_bn_buffers(global_model, source_model):
    """Copy normalization buffers (if any) from one trained client model into the global model
    instead of averaging them. ResNet20-GN has no such buffers, so this is a no-op here."""
    global_buffers = dict(global_model.named_buffers())
    for name, buf in source_model.named_buffers():
        if name in global_buffers:
            global_buffers[name].data.copy_(buf.data.to(global_buffers[name].device))


def evaluate_fn(dataloader, model, loss_fn, device):
    model.eval()
    running_loss, total, correct = 0, 0, 0
    with torch.no_grad():
        for batch, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            loss = loss_fn(output, labels)
            running_loss += loss.item()
            total += labels.size(0)
            correct += (output.argmax(dim=1) == labels).sum().item()
    avg_loss = running_loss/(batch+1)
    acc = 100 * (correct/total)
    return avg_loss, acc
