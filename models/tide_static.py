"""TideCheck control that measures the discrepancy from the supplied BMS."""
from torch import Tensor, cat
from torch.nn import functional as F

from .tide import box_detail
from .tide_check import TideCheck


class TideStatic(TideCheck):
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
        observed_bms = F.interpolate(
            bms, size=lms.shape[-2:], mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (lms - observed_bms) * 64
        feedback = self.feedback(F.interpolate(discrepancy, scale_factor=4, mode="nearest"))
        features = self.context[4:](features + feedback)
        first, second = self.head(features).chunk(2, dim=1)
        return preview + first / 32 + second / 32


def build() -> TideStatic:
    return TideStatic()
