"""TideFlat with an explicit encoding of position within each 4×4 LMS cell."""
import torch
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import box_detail
from .tide_flat import TideFlat


class TidePhase(TideFlat):
    def __init__(self, *, multiplicative_output: bool = True, depth: int = 9):
        super().__init__(multiplicative_output=multiplicative_output, depth=depth)
        coordinates = torch.arange(-3, 4, 2, dtype=torch.get_default_dtype()) / 4
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        centered_square = coordinates.square().mean()
        template = torch.stack((
            x, y, (x.square() - centered_square) * 4, (y.square() - centered_square) * 4,
        ))
        self.register_buffer("phase_template", template.unsqueeze(0), persistent=False)
        self.phase_projection = nn.Conv2d(4, 32, 1, bias=False)
        with torch.no_grad():
            self.phase_projection.weight.mul_(0.25)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        scaled_detail = detail * 20
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = cat((
            scaled_detail, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, box_detail(bms) * 20,
        ), dim=1)
        phase = self.phase_projection(self.phase_template)
        phase = phase.repeat(1, 1, lms.shape[-2], lms.shape[-1])
        decoded_full = self.context(self.stem(full_input) + phase)
        gain, additive = self.head(decoded_full).chunk(2, dim=1)
        scale = detail if self.multiplicative_output else 1 / 32
        return bms + gain * scale + additive / 32


def build() -> TidePhase:
    return TidePhase()
