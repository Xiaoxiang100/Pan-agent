"""Extend TideOrbit8 with one more independent two-block correction stage."""
from torch import nn

from .tide_orbit import C4GatedResidualBlock
from .tide_orbit4 import C4ObservationCorrection
from .tide_orbit8 import TideOrbit8
from .tide_orbit8_mix import training_loss as training_loss


class TideOrbit9(TideOrbit8):
    def __init__(self):
        super().__init__()
        self.stages.append(nn.Sequential(C4GatedResidualBlock(), C4GatedResidualBlock()))
        self.corrections.append(C4ObservationCorrection())


def build() -> TideOrbit9:
    return TideOrbit9()
