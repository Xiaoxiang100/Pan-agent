"""Bound the observation path while keeping additive previews unconstrained."""

from torch import Tensor, nn
from torch.nn import functional as F

from .tide_orbit8 import TideOrbit8
from .tide_orbit8_joint import _JointObservationCorrection, _joint_observation
from .tide_orbit8_pan import build as build_pan
from .tide_orbit8_pan import training_loss as training_loss


class _BoundedCorrection(_JointObservationCorrection):
    def forward(self, features: Tensor, base: Tensor, lms: Tensor) -> tuple[Tensor, Tensor]:
        preview = base + self.preview(features) / 32
        # Only the sensor observation operates on bounded band intensities.
        observed = F.interpolate(
            _joint_observation(preview.clamp(0, 1)), size=lms.shape[-2:],
            mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (_joint_observation(lms) - observed) * 64
        expanded = F.interpolate(discrepancy, scale_factor=4, mode="nearest")
        return features + self.feedback(expanded), preview


def build() -> TideOrbit8:
    model = build_pan()
    model.corrections = nn.ModuleList(_BoundedCorrection(c) for c in model.corrections)
    return model
