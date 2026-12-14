"""Four observation corrections with convolution weights tied across quarter turns."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_cascade import training_loss as training_loss
from .tide_orbit import C4FeatureConv, C4ScalarHead, TideOrbit


class C4ObservationCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.preview = C4ScalarHead()
        self.feedback = C4FeatureConv(4, 32, oriented_input=False)
        with torch.no_grad():
            self.preview.weight.mul_(0.25)
            self.preview.bias.mul_(0.25)

    def forward(self, features: Tensor, base: Tensor, lms: Tensor) -> tuple[Tensor, Tensor]:
        preview = base + self.preview(features) / 32
        observed = F.interpolate(
            preview, size=lms.shape[-2:], mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (lms - observed) * 64
        expanded = F.interpolate(discrepancy, scale_factor=4, mode="nearest")
        return features + self.feedback(expanded), preview


class TideOrbit4(TideOrbit):
    def __init__(self):
        super().__init__()
        self.corrections = nn.ModuleList(C4ObservationCorrection() for _ in range(4))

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
        for index, block in enumerate(self.context, start=1):
            features = block(features)
            if index in (2, 4, 6, 8):
                features, preview = self.corrections[index // 2 - 1](features, preview, lms)
        return preview + self.head(features) / 32


def build() -> TideOrbit4:
    return TideOrbit4()
