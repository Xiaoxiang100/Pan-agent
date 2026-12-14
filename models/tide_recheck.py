"""Apply low-resolution observation feedback at two depths of TideCheck."""
import torch
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_check import TideCheck


class TideRecheck(TideCheck):
    def __init__(self):
        super().__init__()
        self.preview2 = nn.Conv2d(32, 4, 3, padding=1)
        self.feedback2 = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        with torch.no_grad():
            self.preview2.weight.mul_(0.25)
            self.preview2.bias.mul_(0.25)

    @staticmethod
    def refine(features: Tensor, base: Tensor, lms: Tensor,
               preview_project: nn.Conv2d, feedback_project: nn.Conv2d) -> tuple[Tensor, Tensor]:
        preview = base + preview_project(features) / 32
        observed = F.interpolate(
            preview, size=lms.shape[-2:], mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (lms - observed) * 64
        expanded = F.interpolate(discrepancy, scale_factor=4, mode="nearest")
        return features + feedback_project(expanded), preview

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

        features, preview = self.refine(features, bms, lms, self.preview, self.feedback)
        features = self.context[4:7](features)
        features, preview = self.refine(features, preview, lms, self.preview2, self.feedback2)
        features = self.context[7:](features)
        first, second = self.head(features).chunk(2, dim=1)
        return preview + first / 32 + second / 32


def build() -> TideRecheck:
    return TideRecheck()
