"""TideOrbit8 PAN stem with fourth-band product observations."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tide_orbit4 import C4ObservationCorrection
from .tide_orbit8 import TideOrbit8
from .tide_orbit8_pan import build as build_pan
from .tide_orbit8_pan import training_loss as training_loss


def _joint_observation(image: Tensor) -> Tensor:
    return torch.cat((image, image[:, :3] * image[:, 3:4]), dim=1)


class _JointObservationCorrection(nn.Module):
    def __init__(self, correction: C4ObservationCorrection):
        super().__init__()
        self.preview = correction.preview
        self.feedback = correction.feedback
        self.feedback.weight = nn.Parameter(F.pad(self.feedback.weight.detach(), (0, 0, 0, 0, 0, 3)))
        self.feedback.in_channels += 3

    def forward(self, features: Tensor, base: Tensor, lms: Tensor) -> tuple[Tensor, Tensor]:
        preview = base + self.preview(features) / 32
        observed = F.interpolate(
            _joint_observation(preview), size=lms.shape[-2:],
            mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (_joint_observation(lms) - observed) * 64
        expanded = F.interpolate(discrepancy, scale_factor=4, mode="nearest")
        return features + self.feedback(expanded), preview


def build() -> TideOrbit8:
    model = build_pan()
    model.corrections = nn.ModuleList(
        _JointObservationCorrection(correction) for correction in model.corrections
    )
    return model
