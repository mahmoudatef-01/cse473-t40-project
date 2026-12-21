"""MobileNetV2-64: MobileNetV2 (inverted residuals, depthwise convolutions) adapted to 64x64 inputs.

The stem uses stride 1 (the ImageNet version uses 2) so the network ends at 4x4 instead of 2x2;
stage strides are otherwise the standard 1,2,2,2,1,2,1. Width multiplier 1.0, ReLU6, dropout 0.2,
random initialisation, ~2.2M parameters with a 10-class head.

  [B,3,64,64] -> norm -> conv3x3(3,32,s1) -> 17 inverted-residual blocks
  (t,c,n,s): (1,16,1,1) (6,24,2,2) (6,32,3,2) (6,64,4,2) (6,96,3,1) (6,160,3,2) (6,320,1,1)
  -> conv1x1(320,1280) -> global average pool -> Dropout -> Linear(1280, 10)
"""
import torch
import torch.nn as nn

from src.models.common import Classifier64

SETTINGS = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]


def make_divisible(v: float, divisor: int = 8) -> int:
    new = max(divisor, int(v + divisor / 2) // divisor * divisor)
    return new + divisor if new < 0.9 * v else new


def conv_bn(cin, cout, k, stride, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, expand: int):
        super().__init__()
        hidden = cin * expand
        layers = []
        if expand != 1:
            layers.append(conv_bn(cin, hidden, 1, 1))
        layers += [conv_bn(hidden, hidden, 3, stride, groups=hidden), conv_bn(hidden, cout, 1, 1, act=False)]
        self.block = nn.Sequential(*layers)
        self.use_res = stride == 1 and cin == cout

    def forward(self, x):
        return x + self.block(x) if self.use_res else self.block(x)


class MobileNetV2_64(Classifier64):
    def __init__(self, width_mult: float = 1.0, dropout: float = 0.2, num_classes: int = 10, mean=(0, 0, 0), std=(1, 1, 1)):
        super().__init__(mean, std)
        cin = make_divisible(32 * width_mult)
        features = [conv_bn(3, cin, 3, 1)]
        for t, c, n, s in SETTINGS:
            cout = make_divisible(c * width_mult)
            for i in range(n):
                features.append(InvertedResidual(cin, cout, s if i == 0 else 1, t))
                cin = cout
        last = make_divisible(1280 * max(1.0, width_mult))
        features.append(conv_bn(cin, last, 1, 1))
        self.features = nn.Sequential(*features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(last, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(self.input_norm(x)))
        return self.fc(self.drop(torch.flatten(x, 1)))


def build(width_mult: float = 1.0, dropout: float = 0.2, num_classes: int = 10, mean=(0, 0, 0), std=(1, 1, 1),
          load_init: bool = True) -> MobileNetV2_64:
    return MobileNetV2_64(width_mult, dropout, num_classes, mean, std)
