"""Pretrained reference: torchvision ResNet-18 with ImageNet-1k weights, fine-tuned on TRAIN.

An UPPER REFERENCE, not a competitor: it saw all ILSVRC-2012 training images (including our TRAIN and
VAL images), so its VAL scores are optimistic and it is compared with other models on TEST only.
Pretrained weights are allowed here and nowhere else (besides the Inception net inside FID/KID).

Input pipeline: the shared 64x64 augmentation runs first (in the batcher), then this module
upsamples the batch bilinearly to 224x224 and applies ImageNet mean/std.
Learning rates: backbone = 0.1 x base lr, new classifier layer = base lr.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedResNet18(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = 10, input_size: int = 224):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.input_size = input_size
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(512, num_classes)
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return self.net((x - self.im_mean) / self.im_std)

    def param_groups(self):
        head = list(self.net.fc.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in self.net.parameters() if id(p) not in head_ids]
        return [{"params": backbone, "lr_scale": 0.1}, {"params": head, "lr_scale": 1.0}]


def build(num_classes: int = 10, input_size: int = 224, pretrained: bool = True, load_init: bool = True) -> PretrainedResNet18:
    # load_init=False (evaluation/profiling) builds the bare architecture: no weight download.
    return PretrainedResNet18(pretrained=pretrained and load_init, num_classes=num_classes, input_size=input_size)
