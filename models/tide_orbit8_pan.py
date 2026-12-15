"""TideOrbit8 with an orientation-specific residual on the two PAN stem inputs."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide_orbit import C4FeatureConv
from .tide_orbit8 import TideOrbit8
from .tide_orbit8_mix import training_loss as training_loss


class _PANStem(nn.Module):
    def __init__(self, stem: C4FeatureConv):
        super().__init__()
        self.weight = stem.weight
        self.bias = stem.bias
        self.pan_residual = nn.Parameter(self.weight.new_zeros((stem.out_channels, 2, 3, 3)))

    def forward(self, features: Tensor) -> Tensor:
        kernels = [self.weight]
        kernels.extend(torch.rot90(self.weight, turns, (-2, -1)) for turns in range(1, 4))
        weight = torch.cat(kernels, dim=0)
        # TideOrbit8 puts PAN detail and centered PAN before the twelve MS channels.
        weight = torch.cat((weight[:, :2] + self.pan_residual, weight[:, 2:]), dim=1)
        return F.conv2d(features, weight, self.bias.repeat(4), padding=1)


def build() -> TideOrbit8:
    model = TideOrbit8()
    model.stem = _PANStem(model.stem)
    return model
