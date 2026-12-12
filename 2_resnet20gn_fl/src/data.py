"""CIFAR-10 client data for the ResNet20-GN FL runs. Augmentation (random crop and horizontal
flip) is applied per sample in __getitem__."""
import math
import random
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)


class AugmentedClientDataset(Dataset):
    def __init__(self, images_uint8, labels, train=True):
        self.images = images_uint8  # (N, 32, 32, 3) uint8
        self.labels = labels
        if train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.transform(self.images[idx]), int(self.labels[idx])


def iid_split_cifar_clients(num_clients, batch_size, seed=42, data_path="../data"):
    """Equal IID split of the training set across num_clients."""
    train_data = datasets.CIFAR10(root=data_path, train=True, download=True)
    test_data = datasets.CIFAR10(root=data_path, train=False, download=True)

    X = np.array(train_data.data)
    Y = np.array(train_data.targets)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X))
    chunks = np.array_split(perm, num_clients)

    client_loaders = []
    for idx in chunks:
        ds = AugmentedClientDataset(X[idx], Y[idx], train=True)
        client_loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0))

    test_ds = AugmentedClientDataset(np.array(test_data.data), np.array(test_data.targets), train=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
    return client_loaders, test_loader
