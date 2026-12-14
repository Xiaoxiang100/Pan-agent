"""Refine a preliminary Tide prediction using low-resolution observations."""
import torch
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_phase import TidePhase


class TideCheck(TidePhase):
    def __init__(self):
        super().__init__(multiplicative_output=False)
        self.preview = nn.Conv2d(32, 4, 3, padding=1)
        self.feedback = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        with torch.no_grad():
            self.preview.weight.mul_(0.25)
            self.preview.bias.mul_(0.25)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = cat((
            detail * 20, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, box_detail(bms) * 20,
        ), dim=1)
        phase = self.phase_projection(self.phase_template)
        phase = phase.repeat(1, 1, lms.shape[-2], lms.shape[-1])
        features = self.context[:4](self.stem(full_input) + phase)

        preview = bms + self.preview(features) / 32
        observed_preview = F.interpolate(
            preview, size=lms.shape[-2:], mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (lms - observed_preview) * 64
        feedback = self.feedback(F.interpolate(discrepancy, scale_factor=4, mode="nearest"))
        features = self.context[4:](features + feedback)
        first, second = self.head(features).chunk(2, dim=1)
        return preview + first / 32 + second / 32


def build() -> TideCheck:
    return TideCheck()
