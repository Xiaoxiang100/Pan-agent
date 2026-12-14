"""Extend TideOrbit4 with two more independent observation corrections."""
from itertools import chain, islice

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_orbit import C4GatedResidualBlock
from .tide_orbit4 import C4ObservationCorrection, TideOrbit4, training_loss as training_loss


class TideOrbit6(TideOrbit4):
    def __init__(self):
        super().__init__()
        self.extra_blocks = nn.ModuleList(C4GatedResidualBlock() for _ in range(4))
        self.corrections.extend(C4ObservationCorrection() for _ in range(2))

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

        # Insert the new stages ahead of the original final block.
        original_blocks = iter(self.context)
        blocks = chain(islice(original_blocks, 8), self.extra_blocks, original_blocks)
        preview = bms
        for index, block in enumerate(blocks, start=1):
            features = block(features)
            if index % 2 == 0:
                features, preview = self.corrections[index // 2 - 1](features, preview, lms)
        return preview + self.head(features) / 32


def build() -> TideOrbit6:
    return TideOrbit6()
