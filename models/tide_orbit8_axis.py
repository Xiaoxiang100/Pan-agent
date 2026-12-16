"""Allow orientation-specific zero-DC filters near the Orbit8 output."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide_orbit import C4FeatureConv, C4ScalarHead
from .tide_orbit8 import TideOrbit8
from .tide_orbit8_bound import build as build_bound
from .tide_orbit8_bound import training_loss as training_loss


class _AxisConv(nn.Module):
    """Expand C4 kernels once, then add spatial differences before convolution."""

    def __init__(self, layer: C4FeatureConv | C4ScalarHead):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.scalar = isinstance(layer, C4ScalarHead)
        self.sets = 1 if self.scalar else layer.output_sets
        channels = 4 if self.scalar else layer.out_channels
        self.delta = nn.Parameter(self.weight.new_zeros(channels, 32, 3, 3))

    def forward(self, x: Tensor) -> Tensor:
        parts = [self.weight]
        for turns in range(1, 4):
            w = torch.rot90(self.weight, turns, (-2, -1))
            parts.append(w if self.scalar else w.roll(turns * 8, dims=1))
        if self.scalar:
            weight = torch.cat(parts, dim=1)
            bias = self.bias
        else:
            stacked = torch.stack(parts).reshape(4, self.sets, -1, 32, 3, 3)
            weight = stacked.transpose(0, 1).reshape_as(self.delta)
            bias = self.bias.reshape(self.sets, 1, -1).expand(-1, 4, -1).reshape(-1)
        detail = self.delta - self.delta.mean((-2, -1), keepdim=True)
        return F.conv2d(x, weight + detail, bias, padding=1)


def build() -> TideOrbit8:
    model = build_bound()
    for correction in model.corrections[4:]:
        correction.preview = _AxisConv(correction.preview)
    model.final_block.split = _AxisConv(model.final_block.split)
    model.final_block.project = _AxisConv(model.final_block.project)
    model.head = _AxisConv(model.head)
    return model
