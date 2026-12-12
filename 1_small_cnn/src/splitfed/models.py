import torch.nn as nn


# Small-CNN split after the first conv block: the client keeps conv1 + bn1 + pool,
# the server keeps conv2 + bn2 + pool + global average pooling + classifier.


class CNNCifarClient(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(64)

    def forward(self, x):
        x = nn.functional.relu(self.bn1(self.conv1(x)))
        return nn.functional.max_pool2d(x, 2)


class CNNCifarServer(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm2d(128)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, num_classes)

    def forward(self, a):
        x = nn.functional.relu(self.bn2(self.conv2(a)))
        x = nn.functional.max_pool2d(x, 2)
        x = self.gap(x)
        x = x.view(-1, 128)
        return self.fc1(x)
