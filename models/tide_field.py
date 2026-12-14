"""TidePhase conditioned by a quarter-resolution context branch."""
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import box_detail, residual_blocks
from .tide_phase import TidePhase


class TideField(TidePhase):
    def __init__(self, *, multiplicative_output: bool = True):
        super().__init__(multiplicative_output=multiplicative_output)
        self.field_context = nn.Sequential(
            nn.Conv2d(14, 32, 3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(4, stride=4),
            residual_blocks(32, 3),
            nn.Conv2d(32, 64, 1),
        )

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
        features = self.stem(full_input) + phase

        field = self.field_context(full_input)
        field = F.interpolate(field, scale_factor=4, mode="bilinear", align_corners=False)
        shift, field_gain = field.chunk(2, dim=1)
        for index, block in enumerate(self.context):
            features = block(features)
            if index == 3:
                features = features + 0.2 * (features * field_gain.tanh() + shift)

        gain, additive = self.head(features).chunk(2, dim=1)
        scale = detail if self.multiplicative_output else 1 / 32
        return bms + gain * scale + additive / 32


def build() -> TideField:
    return TideField()
