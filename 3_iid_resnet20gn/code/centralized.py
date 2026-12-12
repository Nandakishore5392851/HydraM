"""Centralized (non-federated) training of ResNet20-GN on CIFAR-10, used as the reference in Table VII.
Run from code/:  python centralized.py --epochs 150 --log_file ../logs/centralized.log"""
import argparse
import logging
import os
import random
import time

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import ResNet20_GN

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_fn(dataloader, model, loss_fn, device):
    model.eval()
    running_loss, total, correct = 0, 0, 0
    with torch.no_grad():
        for batch, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            running_loss += loss_fn(output, labels).item()
            total += labels.size(0)
            correct += (output.argmax(dim=1) == labels).sum().item()
    return running_loss / (batch + 1), 100 * correct / total

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_file", type=str, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s: %(message)s",
                         handlers=([logging.FileHandler(args.log_file)] if args.log_file else []) + [logging.StreamHandler()])

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mean, std = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
    train_T = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_T = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_data = datasets.CIFAR10(root=DATA, train=True, download=True, transform=train_T)
    test_data = datasets.CIFAR10(root=DATA, train=False, download=True, transform=test_T)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    test_loader = DataLoader(test_data, batch_size=512, shuffle=False, num_workers=2)

    model = ResNet20_GN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(args.epochs * 0.5), int(args.epochs * 0.75)], gamma=0.1)

    logging.info(f"Centralized ResNet20-GN: {args.epochs} epochs, batch={args.batch_size}, "
                 f"lr={args.lr}, momentum={args.momentum}, wd={args.weight_decay}, device={device}")

    best_acc = 0.0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        test_loss, test_acc = evaluate_fn(test_loader, model, criterion, device)
        best_acc = max(best_acc, test_acc)
        logging.info(f"Epoch {epoch+1}/{args.epochs}  train_loss={running_loss/len(train_loader):.4f}  "
                     f"test_loss={test_loss:.4f}  test_acc={test_acc:.2f}%  best={best_acc:.2f}%  "
                     f"lr={scheduler.get_last_lr()[0]:.4f}  ({time.time()-t0:.1f}s)")

    logging.info(f"DONE. Final test_acc={test_acc:.2f}%  Best={best_acc:.2f}%")
