"""Progressive pansharpening with repeated feedback from the observed LMS."""
import torch
from torch import Tensor, cat, nn
from torch.nn import functional as F

from .tide import GatedResidualBlock, box_detail


class ObservationCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.preview = nn.Conv2d(32, 4, 3, padding=1)
        self.feedback = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        with torch.no_grad():
            self.preview.weight.mul_(0.25)
            self.preview.bias.mul_(0.25)

    def forward(self, features: Tensor, base: Tensor, lms: Tensor) -> tuple[Tensor, Tensor]:
        preview = base + self.preview(features) / 32
        observed = F.interpolate(
            preview, size=lms.shape[-2:], mode="bicubic", antialias=True, align_corners=False,
        )
        discrepancy = (lms - observed) * 64
        expanded = F.interpolate(discrepancy, scale_factor=4, mode="nearest")
        return features + self.feedback(expanded), preview


class TideCascade(nn.Module):
    def __init__(self, *, stage_depths: tuple[int, ...] = (2, 2, 2, 2, 1)):
        super().__init__()
        if not stage_depths or min(stage_depths) < 1:
            raise ValueError("stage_depths must contain positive block counts")

        self.stem = nn.Conv2d(14, 32, 3, padding=1)
        self.stages = nn.ModuleList(
            nn.Sequential(*(GatedResidualBlock(32) for _ in range(depth)))
            for depth in stage_depths[:-1]
        )
        self.final_stage = nn.Sequential(*(GatedResidualBlock(32) for _ in range(stage_depths[-1])))
        self.head = nn.Conv2d(32, 8, 3, padding=1)

        coordinates = torch.arange(-3, 4, 2, dtype=torch.get_default_dtype()) / 4
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        centered_square = coordinates.square().mean()
        template = torch.stack((
            x, y, (x.square() - centered_square) * 4, (y.square() - centered_square) * 4,
        ))
        self.register_buffer("phase_template", template.unsqueeze(0), persistent=False)
        self.phase_projection = nn.Conv2d(4, 32, 1, bias=False)
        with torch.no_grad():
            self.phase_projection.weight.mul_(0.25)

        self.corrections = nn.ModuleList(ObservationCorrection() for _ in self.stages)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = cat((
            detail * 20, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, box_detail(bms) * 20,
        ), dim=1)
        phase = self.phase_projection(self.phase_template)
        phase = phase.repeat(1, 1, lms.shape[-2], lms.shape[-1])
        features = self.stem(full_input) + phase

        preview = bms
        for stage, correction in zip(self.stages, self.corrections):
            features, preview = correction(stage(features), preview, lms)
        first, second = self.head(self.final_stage(features)).chunk(2, dim=1)
        return preview + first / 32 + second / 32


def build() -> TideCascade:
    return TideCascade()


def training_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Compute L1 at exported values with an identity gradient for quantization."""
    detached = prediction.detach()
    quantized = torch.trunc(detached.clamp(0, 1) * 255) / 255
    prediction_for_loss = quantized + (prediction - detached)
    return F.l1_loss(prediction_for_loss, target)
