"""U block implementations copied from the supplied wavelet baseline."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


def exists(value):
    return value is not None


class DropPath(nn.Module):
    """Per-example stochastic depth with keep-probability scaling."""

    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask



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
            drop_path_prob=0.2,
            native_condition=False,
            # with_freq=None,
    ):
        super().__init__()
        self.with_attn = with_attn
        self.encoder = encoder
        self.native_condition = native_condition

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
                    drop_path_prob=drop_path_prob,
                )


    def forward(self, x, cond=None):
        # condition injection
        if self.with_cond:
            if not self.native_condition:
                cond = F.interpolate(cond, size=x.shape[-2:], mode="bilinear")
            x = self.cond_inj(x, cond)

        # if self.with_freq:
        #     x = self.cond_inj_freq(
        #         x, F.interpolate(cond, size=x.shape[-2:], mode="bilinear")
        #     )

        x = self.res_block(x)
        if self.with_attn:
            x = self.attn(x)
        return x
