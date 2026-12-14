"""Train TideOrbit8 with equal weights on quantized L1 and per-image log MSE."""
import torch
from torch import Tensor
from torch.nn import functional as F

from .tide_orbit8 import build as build


def training_loss(prediction: Tensor, target: Tensor) -> Tensor:
    detached = prediction.detach()
    quantized = torch.trunc(detached.clamp(0, 1) * 255) / 255
    prediction_for_loss = quantized + (prediction - detached)
    l1 = F.l1_loss(prediction_for_loss, target)
    mse = (prediction_for_loss - target).square().mean(dim=(1, 2, 3))
    log_mse = torch.log(mse + 1e-8).mean() / 255
    return 0.5 * (l1 + log_mse)
