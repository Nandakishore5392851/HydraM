import torch
import torch.nn as nn
import torch.nn.functional as F


# ResNet20 for CIFAR (He et al., depth 6n+2 with n=3), following
# https://github.com/akamaster/pytorch_resnet_cifar10, with every BatchNorm replaced by
# GroupNorm(8, C). GroupNorm uses per-sample statistics, so there are no running buffers to
# average across clients. Shortcuts use option A (zero-padded identity).
def _gn(channels, num_groups=8):
    return nn.GroupNorm(num_groups, channels)


class _BasicBlockGN(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _gn(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _gn(planes)

        self.shortcut = None
        if stride != 1 or in_planes != planes:
            # Option A (He et al.): parameter-free identity shortcut, spatially subsampled by
            # stride and zero-padded across the channel dimension to match `planes`.
            self.pad_channels = planes - in_planes
            self.stride = stride

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        if self.shortcut is None and hasattr(self, "pad_channels"):
            shortcut = x[:, :, ::self.stride, ::self.stride]
            shortcut = F.pad(shortcut, (0, 0, 0, 0, 0, self.pad_channels))
        else:
            shortcut = x
        return F.relu(out + shortcut)


class ResNet20_GN(nn.Module):
    """CIFAR ResNet20 with GroupNorm instead of BatchNorm. ~0.27M params."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = _gn(16)
        self.layer1 = self._make_layer(16, 3, stride=1)
        self.layer2 = self._make_layer(32, 3, stride=2)
        self.layer3 = self._make_layer(64, 3, stride=2)
        self.fc = nn.Linear(64, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlockGN(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return self.fc(out)
