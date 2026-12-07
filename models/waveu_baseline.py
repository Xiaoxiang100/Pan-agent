"""Lightweight dual-tower pansharpening baseline with a wavelet-conditioned U injector.

The convolutional trunk follows ``conv_baseline``: a PAN tower and an MS tower,
five residual fusions, and a ``Refine`` head with a global upsampled-MS residual.
Between the MS tower and the fusions sits a 4-scale U-Net. Its encoder sees the
upsampled MS and PAN once per scale. Its decoder sees orthogonal Haar bands at
the matching scale, so conditions are never bilinear-upsampled and then
bilinear-downsampled again.

Call signature matches the sealed NewPan loader::

    Net(num_channels=4, base_filter=32, args=cfg)
    output = net(ms, bms, pan)   # ms is (B, 4, H/4, W/4), pan is (B, 1, H, W)

``bms`` is accepted and unused. The network builds its own upsample so the
residual and the trunk share one interpolation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .refine import Refine


# Four extractor blocks per tower keep the full Net inside 0.90M-1.00M once the
# U injector is attached. Six is still available through args / the constructor.
DEFAULT_BASE_FILTER = 32
DEFAULT_EXTRACT_BLOCKS = 4
DEFAULT_WIDTHS = (16, 24, 24, 32)
PAD_MULTIPLE = 16
NHEADS = 4


def _cfg_get(args, key, default):
    """Read a model option from a dict, a ``waveu`` sub-dict, or an object."""
    if args is None:
        return default
    if isinstance(args, dict):
        block = args.get("waveu")
        if isinstance(block, dict) and key in block and block[key] is not None:
            return block[key]
        if key in args and args[key] is not None:
            return args[key]
        return default
    value = getattr(args, key, None)
    return default if value is None else value


def _valid_groups(channels, groups):
    """Pick GroupNorm groups. Falls back toward 1 until the channels divide."""
    groups = min(int(groups), int(channels))
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(groups, 1)


def haar2_multiplies(batch, channels, height, width):
    """Scalar multiplies performed by :func:`haar2` on this shape.

    Each low/high output along height, and again along width, is one multiply
    by ``sqrt(1/2)``. Odd edges are replicate-padded first.
    """
    height += height % 2
    width += width % 2
    return 2 * batch * channels * height * width


def haar2(x):
    """One-level orthonormal Haar (db1) on the last two axes.

    Returns ``LL, H, V, D``. ``H`` is high-pass along rows, ``V`` is high-pass
    along columns, and ``D`` is high-pass along both. For even height and width
    the transform preserves energy::

        ||LL||^2 + ||H||^2 + ||V||^2 + ||D||^2 == ||x||^2

    An odd edge is replicate-padded by one pixel. Energy then matches the
    padded tensor, which is the tensor that was actually transformed.
    """
    height, width = x.shape[-2:]
    if height % 2 or width % 2:
        x = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
    coeff = math.sqrt(0.5)
    even_y = x[..., 0::2, :]
    odd_y = x[..., 1::2, :]
    low_y = (even_y + odd_y) * coeff
    high_y = (even_y - odd_y) * coeff

    def split_width(band):
        even = band[..., 0::2]
        odd = band[..., 1::2]
        return (even + odd) * coeff, (even - odd) * coeff

    ll, vertical = split_width(low_y)
    horizontal, diagonal = split_width(high_y)
    return ll, horizontal, vertical, diagonal


def _unit_lowpass(lowpass):
    """Undo one orthonormal Haar level's 2x gain on a constant field."""
    return lowpass * 0.5


def expand_level1(packed, ms_channels, pan_channels):
    """Sharpen a half-resolution Haar descriptor back to full resolution.

    ``packed`` is ``[MS_LL, PAN_H, PAN_V, PAN_D]``. MS low-pass channels are
    already on the original intensity scale, so they are copied into every
    2x2 phase with no extra factor. Detail channels take the inverse-Haar
    signs and the matching ``1/2`` scale. This is piecewise-constant, not a
    bilinear upsample.
    """
    low = packed[:, :ms_channels]
    horizontal, vertical, diagonal = (packed[:, ms_channels:] * 0.5).split(pan_channels, dim=1)
    even_even = torch.cat((low, horizontal, vertical, diagonal), dim=1)
    even_odd = torch.cat((low, horizontal, -vertical, -diagonal), dim=1)
    odd_even = torch.cat((low, -horizontal, vertical, -diagonal), dim=1)
    odd_odd = torch.cat((low, -horizontal, -vertical, diagonal), dim=1)
    rows = torch.stack(
        (
            torch.stack((even_even, even_odd), dim=-1),
            torch.stack((odd_even, odd_odd), dim=-1),
        ),
        dim=-3,
    )
    batch, channels, height, _, width, _ = rows.shape
    return rows.reshape(batch, channels, height * 2, width * 2)


def _half_roll(grid):
    height, width = grid.shape[-2:]
    return torch.roll(grid, shifts=(height // 2, width // 2), dims=(-2, -1))


def build_encoder_conditions(ms_up, pan, sizes, cond_shift=False):
    """Spatial condition ``[ms_up, pan]`` resized once from full resolution.

    Each scale is a single bilinear sample of the full-resolution pair. Scales
    are not produced by downsampling an already downsampled map.
    """
    full = torch.cat((ms_up, pan), dim=1)
    full_size = tuple(full.shape[-2:])
    conditions = {}
    for size in sizes:
        size = (int(size[0]), int(size[1]))
        if size == full_size:
            cond = full
        else:
            cond = F.interpolate(full, size=size, mode="bilinear", align_corners=False)
        if cond_shift:
            cond = _half_roll(cond)
        conditions[size] = cond
    return conditions


def build_decoder_conditions(ms_up, pan, ms_native, cond_shift=False):
    """Scale-matched decoder bands ``[MS_LL, PAN_H, PAN_V, PAN_D]``.

    PAN keeps a strictly orthonormal Haar pyramid, so a constant field of 1
    lands in LL with gain 2, 4, then 8 and the detail bands stay 0. MS
    low-pass maps are stored on the original intensity scale instead: level 1
    is the upsampled-MS Haar LL times ``1/2``, level 2 is the native MS
    (replicate-padded when the grid was rounded up to a multiple of 16), and
    level 3 is the Haar of that native map, times ``1/2``. A constant 1
    therefore stays 1 at every scale, with no cliff against the native MS.
    """
    if ms_up.shape[-2:] != pan.shape[-2:]:
        raise ValueError("upsampled MS and PAN must share a spatial size")
    height, width = ms_up.shape[-2:]
    if height % 8 or width % 8:
        raise ValueError("wavelet conditions expect H and W divisible by 8")
    ms_channels = ms_up.shape[1]
    if ms_native.shape[1] != ms_channels:
        raise ValueError("native MS and upsampled MS channel counts differ")

    pan_ll1, horizontal1, vertical1, diagonal1 = haar2(pan)
    pan_ll2, horizontal2, vertical2, diagonal2 = haar2(pan_ll1)
    _, horizontal3, vertical3, diagonal3 = haar2(pan_ll2)
    ms_ll1 = _unit_lowpass(haar2(ms_up)[0])
    ms_ll2 = _pad_to_match(ms_native, (height // 4, width // 4))
    ms_ll3 = _unit_lowpass(haar2(ms_ll2)[0])
    level1 = torch.cat((ms_ll1, horizontal1, vertical1, diagonal1), dim=1)
    level2 = torch.cat((ms_ll2, horizontal2, vertical2, diagonal2), dim=1)
    level3 = torch.cat((ms_ll3, horizontal3, vertical3, diagonal3), dim=1)
    full = expand_level1(level1, ms_channels, pan.shape[1])
    conditions = {
        tuple(full.shape[-2:]): full,
        tuple(level1.shape[-2:]): level1,
        tuple(level2.shape[-2:]): level2,
        tuple(level3.shape[-2:]): level3,
    }
    if cond_shift:
        conditions = {key: _half_roll(value) for key, value in conditions.items()}
    return conditions


def _pyramid_sizes(size, scales=4):
    height, width = int(size[0]), int(size[1])
    sizes = []
    for _ in range(scales):
        sizes.append((height, width))
        height //= 2
        width //= 2
    return sizes


def _pad_to_multiple(x, multiple):
    height, width = x.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, height, width


def _pad_to_match(x, size):
    height, width = x.shape[-2:]
    target_h, target_w = size
    if height == target_h and width == target_w:
        return x
    if height > target_h or width > target_w:
        raise ValueError("cannot pad a tensor down to a smaller size")
    return F.pad(x, (0, target_w - width, 0, target_h - height), mode="replicate")


class DropPath(nn.Module):
    """Stochastic depth. Probability 0, the default, is an exact no-op."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=1, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(_valid_groups(dim, groups), dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, dropout=0.0, norm_groups=1):
        super().__init__()
        self.block1 = Block(dim, dim_out, groups=norm_groups, dropout=0.0)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x):
        return self.block2(self.block1(x)) + self.res_conv(x)


class SelfAttention(nn.Module):
    """Spatial self-attention used only at the U-Net bottleneck."""

    def __init__(self, channels, n_head=4, norm_groups=1):
        super().__init__()
        if channels % n_head != 0:
            raise ValueError(f"{channels} channels are not divisible by {n_head} heads")
        self.n_head = n_head
        self.norm = nn.GroupNorm(_valid_groups(channels, norm_groups), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        head_dim = channels // self.n_head
        qkv = self.qkv(self.norm(x)).reshape(batch, self.n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)
        attn = torch.einsum("bnchw, bncyx -> bnhwyx", query, key) / math.sqrt(channels)
        attn = torch.softmax(attn.reshape(batch, self.n_head, height, width, -1), dim=-1)
        attn = attn.reshape(batch, self.n_head, height, width, height, width)
        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value)
        out = self.out(out.reshape(batch, channels, height, width))
        return out + x


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class CondInjection(nn.Module):
    """Encoder FiLM. The last 1x1 starts at zero, so the condition is a no-op."""

    def __init__(self, fea_dim, cond_dim, hidden_dim, groups=1):
        super().__init__()
        expanded = hidden_dim * 4
        self.body = nn.Sequential(
            nn.Conv2d(cond_dim, expanded, 3, padding=1, bias=False),
            nn.GroupNorm(_valid_groups(expanded, groups), expanded),
            nn.SiLU(),
            nn.Conv2d(expanded, hidden_dim * 2, 1, bias=True),
        )
        self.x_conv = nn.Conv2d(fea_dim, hidden_dim, 1, bias=True)
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, cond):
        scale, shift = self.body(cond).chunk(2, dim=1)
        return self.x_conv(x) * (1 + scale) + shift


class FastAttnCondInjection(nn.Module):
    """Decoder cross-attention. Channel context is linear in the pixel count.

    Query comes from the feature and key/value come from the wavelet condition.
    ``nheads`` must divide the feature width. Drop-path defaults to 0.
    """

    def __init__(self, fea_dim, cond_dim, qkv_dim, dim_out, groups=1, nheads=4, drop_path_prob=0.0):
        super().__init__()
        if fea_dim % nheads != 0 or qkv_dim % nheads != 0:
            raise ValueError("feature and qkv widths must be divisible by nheads")
        self.nheads = nheads
        self.qkv_dim = qkv_dim
        self.fea_dim = fea_dim
        self.scale = 1.0 / math.sqrt(qkv_dim // nheads)
        self.prenorm_x = nn.GroupNorm(_valid_groups(fea_dim, groups), fea_dim)
        self.q = nn.Sequential(
            nn.Conv2d(fea_dim, fea_dim, 3, padding=1, bias=False, groups=fea_dim),
            nn.Conv2d(fea_dim, qkv_dim, 1, bias=True),
        )
        self.kv = nn.Sequential(
            nn.Conv2d(cond_dim, cond_dim, 3, padding=1, bias=False, groups=cond_dim),
            nn.Conv2d(cond_dim, qkv_dim * 2, 1, bias=True),
        )
        self.attn_out = nn.Conv2d(qkv_dim, dim_out, 1, bias=True)
        self.attn_res = nn.Conv2d(fea_dim, dim_out, 1, bias=True) if fea_dim != dim_out else nn.Identity()
        self.ffn = nn.Sequential(
            nn.Conv2d(dim_out, dim_out * 2, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(dim_out * 2, dim_out, 3, padding=1, bias=False),
            nn.Conv2d(dim_out, dim_out, 1, bias=True),
        )
        self.ffn_drop_path = DropPath(drop_path_prob)

    def forward(self, x, cond):
        x = self.prenorm_x(x)
        query = self.q(x)
        key, value = self.kv(cond).chunk(2, dim=1)
        query = query.softmax(dim=-2)
        key = key.softmax(dim=-1)
        batch, channels, height, width = query.shape

        def heads(tensor):
            head_dim = channels // self.nheads
            return tensor.reshape(batch, self.nheads, head_dim, height * width)

        query, key, value = heads(query), heads(key), heads(value)
        query = query * self.scale
        context = torch.einsum("b h d n, b h e n -> b h d e", key, value)
        out = torch.einsum("b h d e, b h d n -> b h e n", context, query)
        out = out.reshape(batch, channels, height, width)
        attn_out = self.attn_out(out) + self.attn_res(x)
        return self.ffn_drop_path(self.ffn(attn_out)) + attn_out


class ResnetBlocWithAttn(nn.Module):
    """Conditioned residual block.

    Encoder blocks inject with :class:`CondInjection`. Decoder blocks inject
    with :class:`FastAttnCondInjection`. A condition that is already the right
    spatial size is not interpolated.
    """

    def __init__(
        self,
        dim,
        dim_out,
        *,
        cond_dim=None,
        norm_groups=1,
        dropout=0.0,
        with_attn=False,
        encoder=True,
        nheads=4,
        drop_path_prob=0.0,
    ):
        super().__init__()
        self.with_attn = with_attn
        self.with_cond = cond_dim is not None
        self.res_block = ResnetBlock(
            dim_out if cond_dim is not None else dim,
            dim_out,
            dropout=dropout,
            norm_groups=norm_groups,
        )
        if with_attn:
            self.attn = SelfAttention(dim_out, n_head=nheads, norm_groups=norm_groups)
        if self.with_cond:
            if encoder:
                self.cond_inj = CondInjection(dim, cond_dim, hidden_dim=dim_out, groups=norm_groups)
            else:
                self.cond_inj = FastAttnCondInjection(
                    dim,
                    cond_dim,
                    dim,
                    dim_out,
                    groups=norm_groups,
                    nheads=nheads,
                    drop_path_prob=drop_path_prob,
                )

    def forward(self, x, cond=None):
        if self.with_cond:
            if cond is None:
                raise ValueError("conditioned block received no condition")
            if cond.shape[-2:] != x.shape[-2:]:
                cond = F.interpolate(cond, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.cond_inj(x, cond)
        x = self.res_block(x)
        if self.with_attn:
            x = self.attn(x)
        return x


class WaveletCondUNet(nn.Module):
    """4-scale U injector: full, half, quarter, and eighth resolution.

    Inputs whose height or width is not a multiple of 16 are replicate-padded
    on the bottom and right, then cropped back after the last projection.
    """

    def __init__(
        self,
        in_channels,
        widths=DEFAULT_WIDTHS,
        ms_channels=4,
        pan_channels=1,
        nheads=NHEADS,
        dropout=0.0,
        drop_path_prob=0.0,
        norm_groups=1,
    ):
        super().__init__()
        widths = tuple(int(width) for width in widths)
        if len(widths) != 4:
            raise ValueError("WaveletCondUNet uses exactly 4 scales")
        for width in widths:
            if not 16 <= width <= 32:
                raise ValueError(f"width {width} is outside 16..32")
            if width % nheads != 0:
                raise ValueError(f"width {width} is not divisible by {nheads} heads")
        self.widths = widths
        self.ms_channels = int(ms_channels)
        self.pan_channels = int(pan_channels)
        options = {
            "norm_groups": norm_groups,
            "dropout": dropout,
            "drop_path_prob": drop_path_prob,
            "nheads": nheads,
        }
        encoder_cond = self.ms_channels + self.pan_channels
        decoder_cond = self.ms_channels + 3 * self.pan_channels
        channels = in_channels
        skips = [channels]
        downs = [nn.Conv2d(channels, channels, 3, padding=1)]
        bottom = len(widths) - 1
        for level, width in enumerate(widths):
            downs.append(
                ResnetBlocWithAttn(
                    channels,
                    width,
                    cond_dim=encoder_cond,
                    with_attn=False,
                    encoder=True,
                    **options,
                )
            )
            channels = width
            skips.append(channels)
            if level != bottom:
                downs.append(Downsample(channels))
                skips.append(channels)
        self.downs = nn.ModuleList(downs)
        self.mid = nn.ModuleList(
            [
                ResnetBlocWithAttn(channels, channels, cond_dim=None, with_attn=True, encoder=True, **options),
                ResnetBlocWithAttn(channels, channels, cond_dim=None, with_attn=False, encoder=True, **options),
            ]
        )
        ups = []
        for level in range(bottom, -1, -1):
            width = widths[level]
            for _ in range(2):
                ups.append(
                    ResnetBlocWithAttn(
                        channels + skips.pop(),
                        width,
                        cond_dim=decoder_cond,
                        with_attn=False,
                        encoder=False,
                        **options,
                    )
                )
                channels = width
            if level:
                ups.append(Upsample(channels))
        if skips:
            raise RuntimeError("U-Net skip stack was not consumed")
        self.ups = nn.ModuleList(ups)
        self.out_proj = (
            nn.Conv2d(channels, in_channels, 3, padding=1) if channels != in_channels else nn.Identity()
        )

    def forward(self, feature, ms_up, pan, ms_native, cond_shift=False):
        feature, orig_h, orig_w = _pad_to_multiple(feature, PAD_MULTIPLE)
        target = feature.shape[-2:]
        ms_up = _pad_to_match(ms_up, target)
        pan = _pad_to_match(pan, target)
        sizes = _pyramid_sizes(target, scales=len(self.widths))
        spatial = build_encoder_conditions(ms_up, pan, sizes, cond_shift=cond_shift)
        wave = build_decoder_conditions(ms_up, pan, ms_native, cond_shift=cond_shift)
        skips = []
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                feature = layer(feature, _lookup(spatial, feature.shape[-2:]))
            else:
                feature = layer(feature)
            skips.append(feature)
        for layer in self.mid:
            feature = layer(feature)
        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                feature = torch.cat((feature, skips.pop()), dim=1)
                feature = layer(feature, _lookup(wave, feature.shape[-2:]))
            else:
                feature = layer(feature)
        if skips:
            raise RuntimeError("decoder left unused skips")
        feature = self.out_proj(feature)
        return feature[..., :orig_h, :orig_w]


def _lookup(table, size):
    key = (int(size[0]), int(size[1]))
    try:
        return table[key]
    except KeyError as exc:
        raise KeyError(f"no condition for spatial size {key}; have {sorted(table)}") from exc


class HinResBlock(nn.Module):
    """Half-instance-norm residual block.

    The old 1x1 ``identity`` convolution was created even when the input and
    output widths matched, and the forward path never used it. That dead
    parameter is gone. A 1x1 projection exists only when the widths differ.
    """

    def __init__(self, in_size, out_size, relu_slope=0.2, use_HIN=True):
        super().__init__()
        if use_HIN and out_size % 2 != 0:
            raise ValueError("half instance norm needs an even channel count")
        self.conv_1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)
        self.use_HIN = use_HIN
        if use_HIN:
            self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)
        self.skip = None if in_size == out_size else nn.Conv2d(in_size, out_size, kernel_size=1, bias=False)

    def forward(self, x):
        residual = self.relu_1(self.conv_1(x))
        if self.use_HIN:
            left, right = torch.chunk(residual, 2, dim=1)
            residual = torch.cat((self.norm(left), right), dim=1)
        residual = self.relu_2(self.conv_2(residual))
        if self.skip is not None:
            x = self.skip(x)
        return x + residual


class ConvFuse(nn.Module):
    """Concatenate MS and PAN features, mix them, then add a residual block.

    The add sits outside the block, matching the convolutional baseline:
    ``conv(x) + HinResBlock(conv(x))``.
    """

    def __init__(self, in_size, out_size):
        super().__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.out = HinResBlock(out_size, out_size)

    def forward(self, ms, pan):
        mixed = self.conv1(torch.cat((ms, pan), dim=1))
        return mixed + self.out(mixed)


class Net(nn.Module):
    """Dual-tower pansharpening network plus an optional wavelet U injector.

    Args:
        num_channels: MS band count. NewPan passes 4.
        base_filter: trunk width. NewPan passes 32. A ``waveu`` config can override it.
        args: training config or a small dict. Read keys are ``base_filter``,
            ``num_extract_blocks``, ``widths``, ``use_wavelet_u``, ``cond_shift``,
            ``upsample_mode``, ``dropout``, and ``drop_path_prob``.
    """

    def __init__(self, num_channels=None, base_filter=None, args=None):
        super().__init__()
        cfg_base = _cfg_get(args, "base_filter", None)
        if cfg_base is not None:
            base_filter = int(cfg_base)
        elif base_filter is None:
            base_filter = DEFAULT_BASE_FILTER
        else:
            base_filter = int(base_filter)
        if base_filter % 4 != 0:
            raise ValueError("base_filter must be divisible by 4")
        ms_channels = 4 if num_channels is None else int(num_channels)
        widths = _cfg_get(args, "widths", DEFAULT_WIDTHS)
        widths = tuple(int(width) for width in widths)
        num_extract_blocks = int(_cfg_get(args, "num_extract_blocks", DEFAULT_EXTRACT_BLOCKS))
        dropout = float(_cfg_get(args, "dropout", 0.0))
        drop_path_prob = float(_cfg_get(args, "drop_path_prob", 0.0))
        upsample_mode = str(_cfg_get(args, "upsample_mode", "bicubic")).lower()
        if upsample_mode not in ("bicubic", "nearest"):
            raise ValueError("upsample_mode must be 'bicubic' or 'nearest'")
        if num_extract_blocks < 0:
            raise ValueError("num_extract_blocks must be non-negative")

        self.base_filter = base_filter
        self.ms_channels = ms_channels
        self.widths = widths
        self.num_extract_blocks = num_extract_blocks
        self.use_wavelet_u = bool(_cfg_get(args, "use_wavelet_u", True))
        self.cond_shift = bool(_cfg_get(args, "cond_shift", False))
        self.upsample_mode = upsample_mode
        self.dropout = dropout
        self.drop_path_prob = drop_path_prob

        self.ms_encoder = nn.Sequential(
            nn.Conv2d(ms_channels, base_filter, 3, 1, 1),
            HinResBlock(base_filter, base_filter),
            HinResBlock(base_filter, base_filter),
            HinResBlock(base_filter, base_filter),
        )
        self.pan_encoder = nn.Sequential(
            nn.Conv2d(1, base_filter, 3, 1, 1),
            HinResBlock(base_filter, base_filter),
            HinResBlock(base_filter, base_filter),
            HinResBlock(base_filter, base_filter),
        )
        self.ms_extractor = nn.Sequential(
            *[HinResBlock(base_filter, base_filter) for _ in range(num_extract_blocks)]
        )
        self.pan_extractor = nn.Sequential(
            *[HinResBlock(base_filter, base_filter) for _ in range(num_extract_blocks)]
        )
        # Ablations omit the injector entirely so its weights are not allocated
        # and cannot sit unused in the optimizer.
        if self.use_wavelet_u:
            self.wavelet_u = WaveletCondUNet(
                base_filter,
                widths=widths,
                ms_channels=ms_channels,
                pan_channels=1,
                nheads=NHEADS,
                dropout=dropout,
                drop_path_prob=drop_path_prob,
                norm_groups=1,
            )
        else:
            self.wavelet_u = None
        self.deep_fusions = nn.ModuleList(
            [ConvFuse(base_filter * 2, base_filter) for _ in range(5)]
        )
        self.output = Refine(base_filter, ms_channels)

    def _upsample(self, ms):
        if self.upsample_mode == "bicubic":
            return F.interpolate(ms, scale_factor=4, mode="bicubic", align_corners=False)
        return F.interpolate(ms, scale_factor=4, mode="nearest")

    def forward(self, ms, bms, pan):
        del bms  # Present so the sealed caller can pass (lms, bms, pan).
        if ms.shape[1] != self.ms_channels:
            raise ValueError(f"expected {self.ms_channels} MS channels, got {ms.shape[1]}")
        if pan.shape[1] != 1:
            raise ValueError(f"expected 1 PAN channel, got {pan.shape[1]}")
        ms_up = self._upsample(ms)
        if ms_up.shape[-2:] != pan.shape[-2:]:
            raise ValueError(
                f"PAN size {tuple(pan.shape[-2:])} does not match 4x MS {tuple(ms_up.shape[-2:])}"
            )
        ms_feat = self.ms_extractor(self.ms_encoder(ms_up))
        pan_feat = self.pan_extractor(self.pan_encoder(pan))
        if self.use_wavelet_u:
            if self.wavelet_u is None:
                raise RuntimeError("use_wavelet_u is set but the injector was not built")
            ms_feat = self.wavelet_u(ms_feat, ms_up, pan, ms, cond_shift=self.cond_shift)
        for fuse in self.deep_fusions:
            ms_feat = fuse(ms_feat, pan_feat)
        return self.output(ms_feat) + ms_up


def build():
    return Net(args={"waveu": {
        "base_filter": 32, "num_extract_blocks": 4, "widths": [16, 24, 24, 32],
        "use_wavelet_u": True, "cond_shift": False, "upsample_mode": "bicubic",
        "dropout": 0.0, "drop_path_prob": 0.0,
    }})
