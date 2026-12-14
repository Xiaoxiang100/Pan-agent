"""Multiscale pansharpening with phase-aligned, band-specific detail transfer."""
from torch import Tensor, cat, nn
from torch.nn import functional as F


def box_detail(image: Tensor) -> Tensor:
    return image - F.avg_pool2d(image, 9, stride=1, padding=4, count_include_pad=False)


class GatedResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.split = nn.Conv2d(channels, 2 * channels, 3, padding=1)
        self.project = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features: Tensor) -> Tensor:
        content, gate = self.split(features).chunk(2, dim=1)
        update = F.silu(content) * (2 * gate.sigmoid())
        return features + 0.5 * self.project(update)


def residual_blocks(channels: int, count: int) -> nn.Sequential:
    return nn.Sequential(*(GatedResidualBlock(channels) for _ in range(count)))


class Tide(nn.Module):
    def __init__(self, *, multiplicative_output: bool = True):
        super().__init__()
        self.multiplicative_output = multiplicative_output
        self.stem = nn.Conv2d(14, 32, 3, padding=1)
        self.encode_full = residual_blocks(32, 2)
        self.down_half = nn.Conv2d(32, 48, 2, stride=2)
        self.encode_half = residual_blocks(48, 2)
        self.down_quarter = nn.Conv2d(48, 72, 2, stride=2)
        self.phase_input = nn.Conv2d(20, 72, 3, padding=1)
        self.context = residual_blocks(72, 5)
        self.up_half = nn.Sequential(nn.Conv2d(72, 4 * 48, 3, padding=1), nn.PixelShuffle(2))
        self.decode_half = residual_blocks(48, 2)
        self.up_full = nn.Sequential(nn.Conv2d(48, 4 * 32, 3, padding=1), nn.PixelShuffle(2))
        self.decode_full = residual_blocks(32, 2)
        self.head = nn.Conv2d(32, 8, 3, padding=1)

    def forward(self, lms: Tensor, bms: Tensor, pan: Tensor) -> Tensor:
        detail = box_detail(pan)
        scaled_detail = detail * 20
        nearest = F.interpolate(lms, scale_factor=4, mode="nearest")
        full_input = cat((
            scaled_detail, (pan - 0.5) * 2, (bms - 0.5) * 2,
            (bms - nearest) * 32, box_detail(bms) * 20,
        ), dim=1)
        full = self.encode_full(self.stem(full_input))
        half = self.encode_half(self.down_half(full))

        # Each low-resolution pixel shares a cell with 16 distinct PAN phases.
        phase_input = cat(((lms - 0.5) * 2, F.pixel_unshuffle(scaled_detail, 4)), dim=1)
        quarter = self.context(self.down_quarter(half) + self.phase_input(phase_input))
        decoded_half = self.decode_half(half + self.up_half(quarter))
        decoded_full = self.decode_full(full + self.up_full(decoded_half))
        gain, additive = self.head(decoded_full).chunk(2, dim=1)
        scale = detail if self.multiplicative_output else 1 / 32
        return bms + gain * scale + additive / 32


def build() -> Tide:
    return Tide()
