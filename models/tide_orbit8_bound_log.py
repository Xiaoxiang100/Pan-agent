"""Isolate quantized per-image log MSE on bounded Orbit8 observations."""

from .tide_orbit8_bound import build as build
from .tide_orbit8_qlog import training_loss as training_loss
