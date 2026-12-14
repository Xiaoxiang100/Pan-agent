"""Eight observation corrections on a rotation-tied full-resolution trunk."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_cascade import training_loss as training_loss
from .tide_orbit import C4FeatureConv, C4GatedResidualBlock, C4ScalarHead
from .tide_orbit4 import C4ObservationCorrection


class TideOrbit8(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = C4FeatureConv(14, 32, oriented_input=False)
        blocks = [C4GatedResidualBlock() for _ in range(8)]
        self.final_block = C4GatedResidualBlock()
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

        # Build the preceding model's modules in order before adding the last two stages.
        corrections = [C4ObservationCorrection() for _ in range(4)]
        for _ in range(2):
            blocks.extend(C4GatedResidualBlock() for _ in range(4))
            corrections.extend(C4ObservationCorrection() for _ in range(2))
        self.stages = nn.ModuleList(
            nn.Sequential(*blocks[index:index + 2]) for index in range(0, len(blocks), 2)
        )
        self.corrections = nn.ModuleList(corrections)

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
            features, preview = correction(stage(features), preview, lms)
        return preview + self.head(self.final_block(features)) / 32


def build() -> TideOrbit8:
    return TideOrbit8()
