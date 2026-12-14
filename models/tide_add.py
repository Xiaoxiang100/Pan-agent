"""TidePhase with the two output branches applied additively."""
from .tide_phase import TidePhase


def build() -> TidePhase:
    return TidePhase(multiplicative_output=False)
