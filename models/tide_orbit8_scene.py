"""Use image-level feature statistics to condition Orbit8's existing gates."""

import torch
from torch import Tensor, nn

from .tide_orbit import C4FeatureConv
from .tide_orbit8 import TideOrbit8
from .tide_orbit8_bound import build as build_bound
from .tide_orbit8_bound import training_loss as training_loss


class _SceneSplit(nn.Module):
    def __init__(self, split: C4FeatureConv):
        super().__init__()
        self.local = split
        self.context = nn.Parameter(split.weight.new_zeros(32, 64))

    def forward(self, x: Tensor) -> Tensor:
        content, gate = self.local(x).chunk(2, dim=1)
        # Relative mean and log RMS summarize feature polarity and magnitude.
        mean = x.mean((-2, -1))
        power = x.square().mean((-2, -1)) + 1e-4
        stats = torch.cat((mean * power.rsqrt(), 0.5 * power.log()), dim=1)
        offset = torch.nn.functional.linear(stats, self.context).tanh()
        return torch.cat((content, gate + offset[:, :, None, None]), dim=1)


def build() -> TideOrbit8:
    model = build_bound()
    for stage in model.stages:
        stage[1].split = _SceneSplit(stage[1].split)
    return model
