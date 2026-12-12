import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_Cifar(nn.Module):
    """Small CNN for CIFAR-10: two 5x5 conv blocks (64 and 128 channels) with BatchNorm,
    max pooling, global average pooling and a linear classifier."""
    def __init__(self, num_classes=10):
        super(CNN_Cifar, self).__init__()
        
        # Conv Block 1: 3x32x32 -> 64x16x16
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Conv Block 2: 64x16x16 -> 128x8x8
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm2d(128)

        self.gap = nn.AdaptiveAvgPool2d((1,1))
        
        self.fc1 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Conv block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)   # -> 64x16x16

        # Conv block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)   # -> 128x8x8

        # Global Average Pooling
        x = self.gap(x)          # -> 128x1x1
        x = x.view(-1, 128)

        # Classifier
        x = self.fc1(x)
        return x
