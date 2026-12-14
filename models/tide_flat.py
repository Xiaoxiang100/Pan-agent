"""Single-resolution Tide control with the same input and detail-transfer head."""
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import box_detail, residual_blocks


class TideFlat(nn.Module):
    def __init__(self, *, multiplicative_output: bool = True, depth: int = 9):
        super().__init__()
        self.multiplicative_output = multiplicative_output
        self.stem = nn.Conv2d(14, 32, 3, padding=1)
        self.context = residual_blocks(32, depth)
        self.head = nn.Conv2d(32, 8, 3, padding=1)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        scaled_detail = detail * 20
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = cat((
            scaled_detail, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, box_detail(bms) * 20,
        ), dim=1)
        decoded_full = self.context(self.stem(full_input))
        gain, additive = self.head(decoded_full).chunk(2, dim=1)
        scale = detail if self.multiplicative_output else 1 / 32
        return bms + gain * scale + additive / 32


def build() -> TideFlat:
    return TideFlat()
