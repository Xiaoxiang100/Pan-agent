"""Five-scale U-shaped network with ordinary convolutional residual blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from .conv_baseline import Net as ConvNet
from .plain_u_blocks import Downsample, ResnetBlock, Upsample


WIDTHS = (32, 24, 24, 24, 32)


class PlainU(nn.Module):
    def __init__(self):
        super().__init__()
        channels = WIDTHS[0]
        bottom = len(WIDTHS) - 1
        down = [nn.Conv2d(channels, channels, 3, padding=1)]
        skips = [channels]
        for level, width in enumerate(WIDTHS):
            down.append(ResnetBlock(channels, width, norm_groups=1, dropout=0.2))
            channels = width
            skips.append(channels)
            if level != bottom:
                down.append(Downsample(channels))
                skips.append(channels)
        self.down = nn.ModuleList(down)
        self.middle = nn.Sequential(
            ResnetBlock(channels, channels, norm_groups=1, dropout=0.2),
            ResnetBlock(channels, channels, norm_groups=1, dropout=0.2),
        )
        up = []
        for level in range(bottom, -1, -1):
            width = WIDTHS[level]
            for _ in range(2):
                up.append(ResnetBlock(channels + skips.pop(), width, norm_groups=1, dropout=0.2))
                channels = width
            if level:
                up.append(Upsample(channels))
        assert not skips
        self.up = nn.ModuleList(up)

    def forward(self, feature):
        skips = []
        for layer in self.down:
            feature = layer(feature)
            skips.append(feature)
        feature = self.middle(feature)
        for layer in self.up:
            if isinstance(layer, ResnetBlock):
                feature = torch.cat((feature, skips.pop()), dim=1)
            feature = layer(feature)
        return feature


class Net(ConvNet):
    def __init__(self, num_channels=None, base_filter=None, args=None):
        super().__init__(num_channels, base_filter, args)
        self.plain_u = PlainU()

    def forward(self, ms, bms, pan):
        ms_nearest = F.interpolate(ms, scale_factor=4)
        ms_feature = self.ms_feature_extraction(self.ms_encoder(ms_nearest))
        pan_feature = self.pan_feature_extraction(self.pan_encoder(pan))
        ms_feature = self.plain_u(ms_feature)
        ms_feature = self.deep_fusion1(ms_feature, pan_feature)
        ms_feature = self.deep_fusion2(ms_feature, pan_feature)
        ms_feature = self.deep_fusion3(ms_feature, pan_feature)
        ms_feature = self.deep_fusion4(ms_feature, pan_feature)
        ms_feature = self.deep_fusion5(ms_feature, pan_feature)
        return self.output(ms_feature) + ms_nearest


def build():
    return Net()
