"""Add local contrast features to the additive TidePhase model."""
import torch
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_phase import TidePhase


class TideContrast(TidePhase):
    def __init__(self):
        super().__init__(multiplicative_output=False)
        self.contrast_projection = nn.Conv2d(5, 32, 3, padding=1, bias=False)
        with torch.no_grad():
            self.contrast_projection.weight.mul_(0.25)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        spectral_detail = box_detail(bms)
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = cat((
            detail * 20, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, spectral_detail * 20,
        ), dim=1)
        phase = self.phase_projection(self.phase_template)
        phase = phase.repeat(1, 1, lms.shape[-2], lms.shape[-1])

        highpass = cat((detail, spectral_detail), dim=1)
        local_energy = F.avg_pool2d(
            highpass.square(), 9, stride=1, padding=4, count_include_pad=False,
        )
        contrast = highpass * (local_energy + (2 / 255) ** 2).rsqrt()
        features = self.stem(full_input) + phase + self.contrast_projection(contrast)
        first, second = self.head(self.context(features)).chunk(2, dim=1)
        return bms + first / 32 + second / 32


def build() -> TideContrast:
    return TideContrast()
