import math

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .refine import Refine
from .waveu_baseline import DropPath, haar2


def exists(x):
    return x is not None


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            # nn.BatchNorm2d(dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(
            self,
            dim,
            dim_out,
            dropout=0,
            use_affine_level=False,
            norm_groups=32,
    ):
        super().__init__()

        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x):
        b, c, h, w = x.shape
        h = self.block1(x)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        # self.norm = torch.nn.functional.normalize
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)  # bhdyx

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class CondInjection(nn.Module):
    def __init__(self, fea_dim, cond_dim, hidden_dim, groups=32) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cond_dim, hidden_dim * 4, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_dim * 4),
            nn.SiLU(),
            nn.Conv2d(hidden_dim * 4, hidden_dim * 2, 1, bias=True),
        )
        self.x_conv = nn.Conv2d(fea_dim, hidden_dim, 1, bias=True)
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, cond):
        cond = self.body(cond)
        scale, shift = cond.chunk(2, dim=1)

        x = self.x_conv(x)

        x = x * (1 + scale) + shift
        return x


class FastAttnCondInjection(nn.Module):
    def __init__(
            self,
            fea_dim,
            cond_dim,
            qkv_dim,
            dim_out,
            groups=32,
            nheads=8,
            drop_path_prob=0.2,
    ) -> None:
        super().__init__()
        assert fea_dim % nheads == 0, "@dim must be divisible by @nheads"

        self.prenorm_x = nn.GroupNorm(groups, fea_dim)
        # self.prenorm_cond = nn.GroupNorm(groups // 4, cond_dim)

        self.q = nn.Sequential(
            nn.Conv2d(fea_dim, fea_dim, 3, 1, 1, bias=False, groups=fea_dim),
            nn.Conv2d(fea_dim, qkv_dim, 1, bias=True),
        )
        self.kv = nn.Sequential(
            nn.Conv2d(cond_dim, cond_dim, 3, 1, 1, bias=False, groups=cond_dim),
            nn.Conv2d(cond_dim, qkv_dim * 2, 1, bias=True),
        )
        self.nheads = nheads
        self.scale = 1 / math.sqrt(qkv_dim // nheads)

        self.attn_out = nn.Conv2d(qkv_dim, dim_out, 1, bias=True)
        self.attn_res = (
            nn.Conv2d(fea_dim, dim_out, 1, bias=True)
            if fea_dim != dim_out
            else nn.Identity()
        )

        self.ffn = nn.Sequential(
            nn.Conv2d(dim_out, dim_out * 2, 3, 1, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(dim_out * 2, dim_out, 3, 1, 1, bias=False),
            nn.Conv2d(dim_out, dim_out, 1, bias=True),
        )
        self.ffn_drop_path = DropPath(drop_prob=drop_path_prob)

    def forward(self, x, cond):
        x = self.prenorm_x(x)
        # cond = self.prenorm_cond(cond)

        q = self.q(x)
        k, v = self.kv(cond).chunk(2, dim=1)

        # q, k, v = map(lambda in_qkv: F.normalize(in_qkv, dim=1), (q, k, v))

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        # convert to freq space
        # q = torch.fft.rfft2(q, dim=(-2, -1), norm="ortho")  # b, c, h, w/2+1
        # k = torch.fft.rfft2(k, dim=(-2, -1), norm="ortho")  # b, c, h, w/2+1
        # v = torch.fft.rfft2(v, dim=(-2, -1), norm="ortho")  # b, c, h, w/2+1
        b, c, xf, yf = q.shape

        q, k, v = map(
            lambda in_x: rearrange(
                in_x, "b (h c) xf yf -> b h c (xf yf)", h=self.nheads
            ),
            (q, k, v),
        )
        q = q * self.scale
        # c x c attn map
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        # h w fused feature map
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(
            out, "n h c (xf yf) -> n (h c) xf yf", xf=xf, yf=yf, h=self.nheads
        )

        # convert to rgb space
        # out = torch.fft.irfft2(out, dim=(-2, -1), norm="ortho")

        attn_out = self.attn_out(out) + self.attn_res(x)

        # ffn
        ffn_out = self.ffn_drop_path(self.ffn(attn_out)) + attn_out
        return ffn_out


class ResnetBlocWithAttn(nn.Module):
    def __init__(
            self,
            dim,
            dim_out,
            *,
            cond_dim=None,
            norm_groups=32,
            dropout=0,
            with_attn=False,
            encoder=True,
            # with_freq=None,
    ):
        super().__init__()
        self.with_attn = with_attn
        self.encoder = encoder

        self.with_cond = exists(cond_dim)
        self.res_block = ResnetBlock(
            dim_out if exists(cond_dim) else dim,
            dim_out,
            norm_groups=norm_groups,
            dropout=dropout,
        )
        if with_attn:
            self.attn = SelfAttention(dim_out, norm_groups=norm_groups, n_head=8)
        if self.with_cond:
            if encoder:
                self.cond_inj = CondInjection(
                    dim, cond_dim, hidden_dim=dim_out, groups=norm_groups
                )
            else:
                self.cond_inj = FastAttnCondInjection(
                    dim,
                    cond_dim,
                    dim,
                    dim_out,
                    groups=norm_groups,
                    nheads=8,
                    drop_path_prob=0.2,
                )


    def forward(self, x, cond=None):
        # condition injection
        if self.with_cond:
            x = self.cond_inj(
                x, F.interpolate(cond, size=x.shape[-2:], mode="bilinear")
            )

        # if self.with_freq:
        #     x = self.cond_inj_freq(
        #         x, F.interpolate(cond, size=x.shape[-2:], mode="bilinear")
        #     )

        x = self.res_block(x)
        if self.with_attn:
            x = self.attn(x)
        return x


class HinResBlock(nn.Module):
    def __init__(self, in_size, out_size, relu_slope=0.2, use_HIN=True):
        super(HinResBlock, self).__init__()
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, 0)

        self.conv_1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)
        if use_HIN:
            self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)
        self.use_HIN = use_HIN

    def forward(self, x):
        resi = self.relu_1(self.conv_1(x))
        out_1, out_2 = torch.chunk(resi, 2, dim=1)
        resi = torch.cat([self.norm(out_1), out_2], dim=1)
        resi = self.relu_2(self.conv_2(resi))
        # input = torch.cat([x,resi],dim=1)
        # out = self.conv_3(input)
        return x + resi


class ConvFuse(nn.Module):
    def __init__(self, in_size, out_size):
        super(ConvFuse, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.out = HinResBlock(out_size, out_size)

    def forward(self, ms, pan):
        out = self.conv1(torch.concat([ms, pan], dim=1))
        return out + self.out(out)


class Net(nn.Module):
    def __init__(self, num_channels=None, base_filter=None, args=None):
        super(Net, self).__init__()
        base_filter = 32
        self.base_filter = base_filter
        self.pan_encoder = nn.Sequential(nn.Conv2d(1, base_filter, 3, 1, 1), HinResBlock(base_filter, base_filter),
                                         HinResBlock(base_filter, base_filter), HinResBlock(base_filter, base_filter))
        self.ms_encoder = nn.Sequential(nn.Conv2d(4, base_filter, 3, 1, 1), HinResBlock(base_filter, base_filter),
                                        HinResBlock(base_filter, base_filter), HinResBlock(base_filter, base_filter))

        self.deep_fusion1 = ConvFuse(base_filter * 2, base_filter)
        self.deep_fusion2 = ConvFuse(base_filter * 2, base_filter)
        self.deep_fusion3 = ConvFuse(base_filter * 2, base_filter)
        self.deep_fusion4 = ConvFuse(base_filter * 2, base_filter)
        self.deep_fusion5 = ConvFuse(base_filter * 2, base_filter)

        self.pan_feature_extraction = nn.Sequential(*[HinResBlock(base_filter, base_filter) for i in range(8)])
        self.ms_feature_extraction = nn.Sequential(*[HinResBlock(base_filter, base_filter) for i in range(8)])

        self.lms_channel = 4
        self.pan_channel = 1
        # Unet
        channel_mults = (1, 2, 2, 2, 4)  # (64, 32, 16, 8)
        attn_res = (8,)  # 2/4 # 8 # 16
        num_mults = len(channel_mults)
        pre_channel = base_filter  # 32
        feat_channels = [pre_channel]
        now_res = 128  # 64, 32, 16, 8, 4, 2, 2
        norm_groups = 1
        dropout = 0.2
        res_blocks = 4
        downs = [nn.Conv2d(base_filter, base_filter, kernel_size=3, padding=1)]
        for ind in range(num_mults):
            is_last = ind == num_mults - 1
            use_attn = now_res in attn_res
            channel_mult = base_filter * channel_mults[ind]  # 32, 64, 64, 64, 64, 128
            for _ in range(0, res_blocks):
                downs.append(
                    ResnetBlocWithAttn(
                        pre_channel,
                        channel_mult,
                        cond_dim=self.lms_channel + self.pan_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                        encoder=True
                    )
                )

                feat_channels.append(channel_mult)
                pre_channel = channel_mult

            if not is_last:
                downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                now_res = now_res // 2
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList(
            [
                ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=True
                ),
                ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=False
                ),
            ]
        )

        ups = []
        for ind in reversed(range(num_mults)):
            is_last = ind < 1
            use_attn = now_res in attn_res
            channel_mult = base_filter * channel_mults[ind]
            for _ in range(0, res_blocks + 1):
                ups.append(
                    ResnetBlocWithAttn(
                        pre_channel + feat_channels.pop(),
                        channel_mult,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                        encoder=False,
                        cond_dim=self.lms_channel + self.pan_channel * 3,
                    )
                )
                pre_channel = channel_mult

            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res * 2
        self.ups = nn.ModuleList(ups)

        # self.encoder_level1 = nn.Sequential(*[RWKV_Block(n_embd=base_filter, n_layer=2, layer_id=i) for i in range(2)])

        self.output = Refine(base_filter, 4)

    def forward(self, ms, _, pan):
        ms_bic = F.interpolate(ms, scale_factor=4)  # ms_bic 4, 4, 128, 128
        # ms_bic 4, 4, 128, 128
        # pan 4, 4, 128, 128
        lms_main, *_ = haar2(ms_bic.detach())
        _, pan_h, pan_v, pan_d = haar2(pan.detach())
        wavelets_dcp = torch.cat([lms_main, pan_h, pan_d, pan_v], dim=1)
        wavelets_dcp_bic = F.interpolate(wavelets_dcp, size=ms_bic.shape[-1], mode="bilinear")  # (4, 7, 128, 128)
        # 4 + 1 + 7 = 12
        cond, _ = einops.pack(
            [
                ms_bic,
                pan,
                wavelets_dcp_bic,
            ],
            "b * h w",
        )

        ms_f = self.ms_encoder(ms_bic)
        # ms_f: 4, 32, 128, 128
        # pan_f: 4, 32, 128, 128
        b, c, h, w = ms_f.shape  # 4, 32, 128, 128
        pan_f = self.pan_encoder(pan)
        ms_f = self.ms_feature_extraction(ms_f)
        pan_f = self.pan_feature_extraction(pan_f)

        feats = []
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                ms_f = layer(  # cond: cat[lms, pan]
                    ms_f, cond[:, : self.lms_channel + self.pan_channel]
                )
            else:
                ms_f = layer(ms_f)
            feats.append(ms_f)
        for layer in self.mid:
            if isinstance(layer, ResnetBlocWithAttn):
                ms_f = layer(ms_f)
            else:
                ms_f = layer(ms_f)
        # print(ms_f.shape) # 4, 128, 4, 4
        # print(*[t.shape for t in feats])

        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                ms_f = layer(
                    torch.cat((ms_f, feats.pop()), dim=1),
                    cond[:, -self.lms_channel - self.pan_channel * 3:],
                )  # cond: cat[lms_main, pan_h, pan_v]
            else:
                ms_f = layer(ms_f)

        ms_f = self.deep_fusion1(ms_f, pan_f)
        ms_f = self.deep_fusion2(ms_f, pan_f)
        ms_f = self.deep_fusion3(ms_f, pan_f)
        ms_f = self.deep_fusion4(ms_f, pan_f)
        ms_f = self.deep_fusion5(ms_f, pan_f)

        hrms = self.output(ms_f) + ms_bic
        return hrms


def build():
    return Net()
