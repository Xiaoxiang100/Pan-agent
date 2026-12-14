"""Tide with convolution weights shared across quarter turns."""
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide import box_detail


class C4FeatureConv(nn.Module):
    """Produce a feature group for each of the four rotation orientations."""

    def __init__(self, in_channels: int, out_channels: int, *,
                 oriented_input: bool = True, output_sets: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.oriented_input = oriented_input
        self.output_sets = output_sets
        self.weight = nn.Parameter(torch.empty(out_channels // 4, in_channels, 3, 3))
        self.bias = nn.Parameter(torch.empty(out_channels // 4))
        bound = 1 / sqrt(in_channels * 9)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: Tensor) -> Tensor:
        kernels = [self.weight]
        for turns in range(1, 4):
            kernel = torch.rot90(self.weight, turns, (-2, -1))
            if self.oriented_input:
                kernel = kernel.roll(turns * (self.in_channels // 4), dims=1)
            kernels.append(kernel)

        # Keep all four orientations of each output set together before splitting.
        weight = torch.stack(kernels).reshape(
            4, self.output_sets, -1, self.in_channels, 3, 3,
        )
        weight = weight.transpose(0, 1).reshape(self.out_channels, self.in_channels, 3, 3)
        bias = self.bias.reshape(self.output_sets, 1, -1).expand(-1, 4, -1).reshape(-1)
        return F.conv2d(features, weight, bias, padding=1)


class C4ScalarHead(nn.Module):
    """Map oriented features to four scalar spectral bands."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(4, 8, 3, 3))
        self.bias = nn.Parameter(torch.empty(4))
        bound = 1 / sqrt(32 * 9)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: Tensor) -> Tensor:
        kernels = [self.weight]
        kernels.extend(torch.rot90(self.weight, turns, (-2, -1)) for turns in range(1, 4))
        return F.conv2d(features, torch.cat(kernels, dim=1), self.bias, padding=1)


class C4GatedResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.split = C4FeatureConv(32, 64, output_sets=2)
        self.project = C4FeatureConv(32, 32)

    def forward(self, features: Tensor) -> Tensor:
        content, gate = self.split(features).chunk(2, dim=1)
        update = F.silu(content) * (2 * gate.sigmoid())
        return features + 0.5 * self.project(update)


class TideOrbit(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = C4FeatureConv(14, 32, oriented_input=False)
        self.context = nn.Sequential(*(C4GatedResidualBlock() for _ in range(9)))
        self.head = C4ScalarHead()
        coordinates = torch.arange(-3, 4, 2, dtype=torch.get_default_dtype()) / 4
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        centered_square = coordinates.square().mean()
        template = torch.stack((
            x, y, (x.square() - centered_square) * 4, (y.square() - centered_square) * 4,
        ))
        self.register_buffer("phase_template", template.unsqueeze(0), persistent=False)
        self.phase_projection = nn.Conv2d(4, 8, 1, bias=False)
        with torch.no_grad():
            self.phase_projection.weight.mul_(0.25)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = torch.cat((
            detail * 20, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, box_detail(bms) * 20,
        ), dim=1)
        canonical_phase = self.phase_projection(self.phase_template)
        oriented_phase = [canonical_phase]
        oriented_phase.extend(torch.rot90(canonical_phase, turns, (-2, -1)) for turns in range(1, 4))
        phase = torch.cat(oriented_phase, dim=1).repeat(1, 1, lms.shape[-2], lms.shape[-1])
        features = self.context(self.stem(full_input) + phase)
        return bms + self.head(features) / 32


def build() -> TideOrbit:
    return TideOrbit()
