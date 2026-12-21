"""ResNet18-64: ResNet-18 adapted to 64x64 inputs, trained from random initialisation.

Differences from the ImageNet ResNet-18: 3x3 stride-1 stem, NO initial max-pool (a 64x64 image
would otherwise be 16x16 before the first block), and **base width 32** (channels 32/64/128/256
instead of 64/128/256/512) so all three advanced families are capacity-matched (~2.8M params).

  input [B,3,64,64] -> norm -> conv3x3(3,32,s1)+BN+ReLU -> [32,64,64]
  layer1: 2 BasicBlocks  32 ch, stride 1 -> [32,64,64]
  layer2: 2 BasicBlocks  64 ch, stride 2 -> [64,32,32]
  layer3: 2 BasicBlocks 128 ch, stride 2 -> [128,16,16]
  layer4: 2 BasicBlocks 256 ch, stride 2 -> [256,8,8]
  global average pool -> Linear(256, 10)
"""
import torch
import torch.nn as nn

from src.models.common import Classifier64


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + (x if self.shortcut is None else self.shortcut(x)))


class ResNet18_64(Classifier64):
    def __init__(self, width: int = 32, num_classes: int = 10, mean=(0, 0, 0), std=(1, 1, 1)):
        super().__init__(mean, std)
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        widths, strides = [width, 2 * width, 4 * width, 8 * width], [1, 2, 2, 2]
        blocks, cin = [], width
        for w, s in zip(widths, strides):
            blocks += [BasicBlock(cin, w, s), BasicBlock(w, w, 1)]
            cin = w
        self.layers = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)  # each residual branch starts as the identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers(self.stem(self.input_norm(x)))
        return self.fc(torch.flatten(self.pool(x), 1))


def build(width: int = 32, num_classes: int = 10, mean=(0, 0, 0), std=(1, 1, 1), load_init: bool = True) -> ResNet18_64:
    return ResNet18_64(width, num_classes, mean, std)  # always random init; nothing to load
