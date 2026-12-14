"""TideOrbit8 control with all eight discrepancies measured from the supplied BMS."""
import torch
from torch import Tensor
from torch.nn import functional as F

from .tide import box_detail
from .tide_orbit8 import TideOrbit8, training_loss as training_loss


class TideStatic8(TideOrbit8):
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
        features = self.stem(full_input) + phase

        preview = bms
        for stage, correction in zip(self.stages, self.corrections):
            features = stage(features)
            preview = preview + correction.preview(features) / 32
            observed = F.interpolate(
                bms, size=lms.shape[-2:], mode="bicubic", antialias=True, align_corners=False,
            )
            discrepancy = (lms - observed) * 64
            expanded = F.interpolate(discrepancy, scale_factor=4, mode="nearest")
            features = features + correction.feedback(expanded)
        return preview + self.head(self.final_block(features)) / 32


def build() -> TideStatic8:
    return TideStatic8()
