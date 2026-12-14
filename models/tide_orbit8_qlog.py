"""Train TideOrbit8 against per-image log MSE at exported pixel values."""
import torch
from torch import Tensor

from .tide_orbit8 import build as build


def training_loss(prediction: Tensor, target: Tensor) -> Tensor:
    detached = prediction.detach()
    quantized = torch.trunc(detached.clamp(0, 1) * 255) / 255
    prediction_for_loss = quantized + (prediction - detached)
    mse = (prediction_for_loss - target).square().mean(dim=(1, 2, 3))
    return torch.log(mse + 1e-8).mean() / 255
