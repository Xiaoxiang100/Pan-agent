"""TideCascade with three full-resolution blocks between corrections."""
from .tide_cascade import TideCascade, training_loss as training_loss


def build() -> TideCascade:
    return TideCascade(stage_depths=(3, 3, 3, 3, 1))
