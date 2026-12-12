import torch.nn as nn
import torch.nn.functional as F

from models import _BasicBlockGN, _gn


# ResNet20-GN split after Layer1: the client keeps conv1 + gn1 + layer1, the server keeps
# layer2 + layer3 + pooling + classifier. Used for the IID SplitFed runs and as the reference
# for the Layer1 cut in parts.py.


class ResNet20GNClient(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = _gn(16)
        self.layer1 = nn.Sequential(*[_BasicBlockGN(16, 16, 1) for _ in range(3)])

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        return self.layer1(out)


class ResNet20GNServer(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        blocks2 = [_BasicBlockGN(16, 32, 2)] + [_BasicBlockGN(32, 32, 1) for _ in range(2)]
        blocks3 = [_BasicBlockGN(32, 64, 2)] + [_BasicBlockGN(64, 64, 1) for _ in range(2)]
        self.layer2 = nn.Sequential(*blocks2)
        self.layer3 = nn.Sequential(*blocks3)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, a):
        out = self.layer2(a)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return self.fc(out)
