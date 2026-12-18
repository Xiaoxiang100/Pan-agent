"""Shared convolutional backbone and five-scale wavelet-conditioned U."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .conv_baseline import Net as ConvNet
from .u_blocks import Downsample, ResnetBlocWithAttn, Upsample


WIDTHS = (32, 24, 24, 24, 32)
REPEATS = 1
ORIGINAL_WIDTHS = (32, 64, 64, 64, 128)
ORIGINAL_REPEATS = 4


def haar2(x):
    """db1 symmetric one-level LL, H, V, D, matching PyWavelets axis order."""
    height, width = x.shape[-2:]
    if height % 2 or width % 2:
        x = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
    coeff = math.sqrt(0.5)
    low_y = x[..., ::2, :] * coeff + x[..., 1::2, :] * coeff
    high_y = x[..., ::2, :] * coeff - x[..., 1::2, :] * coeff

    def split_width(band):
        even = band[..., ::2] * coeff
        odd = band[..., 1::2] * coeff
        return even + odd, even - odd

    ll, v = split_width(low_y)
    h, d = split_width(high_y)
    return ll, h, v, d


def conditions(ms_nearest, pan, shifted):
    ms_ll, *_ = haar2(ms_nearest)
    _, h, v, d = haar2(pan)
    spatial = torch.cat((ms_nearest, pan), dim=1)
    wave = torch.cat((ms_ll, h, d, v), dim=1)
    # Keep the original db1 -> full-resolution bilinear -> per-block bilinear order.
    wave = F.interpolate(wave, size=ms_nearest.shape[-2:], mode="bilinear")
    # Both full-resolution groups retain exactly the same values under the P permutation.
    return half_roll(spatial, shifted), half_roll(wave, shifted)


def native_wave_conditions(ms_high, pan, lms):
    """Form native-scale decoder conditions using a recursive orthonormal Haar DWT."""
    # Group the sources so their decompositions share the same phase and arithmetic.
    source = torch.cat((ms_high, pan), dim=1)
    for level in range(4):
        source, h, v, d = haar2(source)
        ms_ll = source[:, :4]
        pan_h, pan_v, pan_d = (detail[:, 4:] for detail in (h, v, d))
        native = torch.cat((ms_ll, pan_h, pan_d, pan_v), dim=1)
        if level == 0:
            # The PAN detail maps use the three respective inverse-Haar basis
            # vectors. Each coarse coefficient is recoverable from its 2x2 tile.
            even_even = native * 0.5
            h, d, v = even_even[:, 4:].split(1, dim=1)
            low = even_even[:, :4]
            even_odd = torch.cat((low, h, -d, -v), dim=1)
            odd_even = torch.cat((low, -h, -d, v), dim=1)
            odd_odd = torch.cat((low, -h, d, -v), dim=1)
            phases = torch.stack((even_even, even_odd, odd_even, odd_odd), dim=2)
            full = F.pixel_shuffle(phases.flatten(1, 2), 2)
            pyramid = {full.shape[-2:]: full}
        if level == 1:
            if native.shape[-2:] != lms.shape[-2:]:
                raise ValueError("Native LMS must be on the second Haar grid")
            native = torch.cat((native, lms), dim=1)
        pyramid[native.shape[-2:]] = native
    return pyramid


def half_roll(grid, shifted):
    height, width = grid.shape[-2:]
    scale = int(shifted)
    return torch.roll(grid, (scale * (height // 2), scale * (width // 2)), dims=(-2, -1))


class WaveletU(nn.Module):
    def __init__(self, widths=WIDTHS, repeats=REPEATS, *, no_dropout=False,
                 native_wave=False, ablation=None):
        super().__init__()
        drop = 0.0 if no_dropout else 0.2
        options = {"norm_groups": 1, "dropout": drop, "drop_path_prob": drop}
        self.native_wave = native_wave
        self.ablation = ablation
        channels = 32
        skips = [channels]
        downs = [nn.Conv2d(channels, channels, 3, padding=1)]
        bottom = len(widths) - 1
        for level, width in enumerate(widths):
            for _ in range(repeats):
                downs.append(ResnetBlocWithAttn(
                    channels, width, cond_dim=5, with_attn=level == bottom,
                    encoder=True, **options))
                channels = width
                skips.append(channels)
            if level != bottom:
                downs.append(Downsample(channels))
                skips.append(channels)
        self.downs = nn.ModuleList(downs)
        self.mid = nn.ModuleList([
            ResnetBlocWithAttn(channels, channels, with_attn=with_attn, **options)
            for with_attn in (True, False)
        ])
        ups = []
        for level in range(bottom, -1, -1):
            width = widths[level]
            cond_dim = 11 if native_wave and level == 2 else 7
            for _ in range(repeats + 1):
                ups.append(ResnetBlocWithAttn(
                    channels + skips.pop(), width, cond_dim=cond_dim, with_attn=level == bottom,
                    encoder=False, native_condition=native_wave, **options))
                channels = width
            if level:
                ups.append(Upsample(channels))
        assert not skips
        self.ups = nn.ModuleList(ups)

    def forward(self, feature, spatial, wave):
        skips = []
        for layer in self.downs:
            feature = layer(feature, spatial) if isinstance(layer, ResnetBlocWithAttn) else layer(feature)
            skips.append(feature)
        for layer in self.mid:
            feature = layer(feature)
        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                condition = wave[feature.shape[-2:]] if self.native_wave else wave
                if self.ablation == "only_down_spatial":
                    condition = torch.zeros_like(condition)
                feature = layer(torch.cat((feature, skips.pop()), dim=1), condition)
            else:
                feature = layer(feature)
        return feature


class Net(ConvNet):
    def __init__(self, num_channels=None, base_filter=None, args=None):
        super().__init__(num_channels, base_filter, args)
        args = args or {}
        self.route = args.get("full_u_route", "A")
        if self.route not in ("S", "A", "P"):
            raise ValueError(f"Unknown full-U route {self.route}")
        self.refinements = frozenset(args.get("full_u_refinements", ()))
        self.ablation = args.get("full_u_ablation")
        if self.refinements - {"R1", "R2", "R3"}:
            raise ValueError(f"Unknown full-U refinements {self.refinements}")
        if self.ablation not in (None, "only_up_wave", "only_down_spatial"):
            raise ValueError(f"Unknown full-U ablation {self.ablation}")
        if self.route != "A" and (self.refinements or self.ablation):
            raise ValueError("Refinements and side ablations require route A")
        # Construct the whole common model first. Same seed yields identical S/A/P backbone.
        if self.route != "S":
            self.wavelet_u = WaveletU(no_dropout="R2" in self.refinements,
                                     native_wave="R3" in self.refinements,
                                     ablation=self.ablation)

    def forward(self, ms, bms, pan):
        if self.route == "S":
            return super().forward(ms, bms, pan)
        if "R1" in self.refinements:
            ms_high = F.interpolate(ms, scale_factor=4, mode="bicubic", align_corners=False)
        else:
            ms_high = F.interpolate(ms, scale_factor=4)
        ms_feature = self.ms_encoder(ms_high)
        pan_feature = self.pan_encoder(pan)
        ms_feature = self.ms_feature_extraction(ms_feature)
        pan_feature = self.pan_feature_extraction(pan_feature)
        if "R3" in self.refinements:
            spatial = torch.cat((ms_high, pan), dim=1)
            wave = native_wave_conditions(ms_high, pan, ms)
        else:
            spatial, wave = conditions(ms_high, pan, self.route == "P")
        if self.ablation == "only_up_wave":
            spatial = torch.zeros_like(spatial)
        ms_feature = self.wavelet_u(ms_feature, spatial, wave)
        ms_feature = self.deep_fusion1(ms_feature, pan_feature)
        ms_feature = self.deep_fusion2(ms_feature, pan_feature)
        ms_feature = self.deep_fusion3(ms_feature, pan_feature)
        ms_feature = self.deep_fusion4(ms_feature, pan_feature)
        ms_feature = self.deep_fusion5(ms_feature, pan_feature)
        return self.output(ms_feature) + ms_high


def build():
    return Net()
