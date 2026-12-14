"""DualMSSpecNet: Dual-Stream Multi-Scale Spectral-Spatial Network with Explicit
Spectral Consistency Refinement for general-purpose 4-band pan-sharpening.

Design inspirations (all re-engineered for arbitrary-resolution 4-band MS+PAN):
- Cross-channel transposed self-attention (MDTA) & gated depthwise FFN (GDFN):
  Restormer (CVPR 2022, swz30/Restormer, MIT).
- Dual-stream multi-scale spatial/spectral interaction:
  U2Net (ACM MM 2023) & PAN-guided SFT modulation.
- Explicit spectral residual consistency against native-resolution LMS:
  MDCUN (CVPR 2022) physical observation consistency.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm operating directly on (B, C, H, W)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class MDTA(nn.Module):
    """Multi-DConv Head Transposed Self-Attention: O(C^2 * HW), resolution-agnostic."""

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=bias
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, self.head_dim, h * w)
        k = k.view(b, self.num_heads, self.head_dim, h * w)
        v = v.view(b, self.num_heads, self.head_dim, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).view(b, c, h, w)
        return self.project_out(out)


class MultiScaleGDFN(nn.Module):
    """Multi-Scale Gated Depthwise FFN mixing 3x3 local and 3x3 dilated-2 context."""

    def __init__(self, dim: int, expand: float = 2.0, bias: bool = False):
        super().__init__()
        hidden = int(dim * expand)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dw_local = nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=bias
        )
        self.dw_wide = nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=2, dilation=2, groups=hidden, bias=bias
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.project_in(x).chunk(2, dim=1)
        x1 = self.dw_local(x1)
        x2 = self.dw_wide(x2)
        return self.project_out(F.gelu(x1) * x2)


class SpecSpatialBlock(nn.Module):
    """Spectral-Spatial Transformer Block with MDTA + MultiScaleGDFN + LayerScale."""

    def __init__(self, dim: int, num_heads: int, expand: float = 2.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads=num_heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = MultiScaleGDFN(dim, expand=expand)
        self.beta = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x)) * self.beta
        x = x + self.ffn(self.norm2(x)) * self.gamma
        return x


class PanSpatialBlock(nn.Module):
    """Lightweight NAF-style gated conv block for PAN spatial structure pyramid."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, kernel_size=1),
        )
        self.pw2 = nn.Conv2d(dim, dim, kernel_size=1)
        self.scale = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(self.pw1(self.norm(x)))
        h1, h2 = h.chunk(2, dim=1)
        h = h1 * h2
        h = h * self.sca(h)
        return x + self.pw2(h) * self.scale


class BiModalModulate(nn.Module):
    """Bidirectional PAN <-> MS spatially-varying affine & detail-gate interaction."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm_ms = LayerNorm2d(dim)
        self.norm_pan = LayerNorm2d(dim)
        self.ms_from_pan = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, kernel_size=1),
            nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 3, kernel_size=1),
        )
        self.pan_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.pan_from_ms = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, dim * 2, kernel_size=1),
        )

    def forward(self, ms: torch.Tensor, pan: torch.Tensor):
        ms_n = self.norm_ms(ms)
        pan_n = self.norm_pan(pan)
        joint = torch.cat([ms_n, pan_n], dim=1)

        gamma, beta, gate = self.ms_from_pan(joint).chunk(3, dim=1)
        ms_out = ms + (ms_n * torch.tanh(gamma) + beta + torch.sigmoid(gate) * self.pan_proj(pan_n))

        p_gamma, p_beta = self.pan_from_ms(joint).chunk(2, dim=1)
        pan_out = pan + (pan_n * torch.tanh(p_gamma) + p_beta)
        return ms_out, pan_out


class PanToMSInject(nn.Module):
    """Decoder-side PAN-guided spatial detail injection into MS features."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm_ms = LayerNorm2d(dim)
        self.norm_pan = LayerNorm2d(dim)
        self.mod = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, kernel_size=1),
            nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 3, kernel_size=1),
        )
        self.pan_detail = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, ms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        ms_n = self.norm_ms(ms)
        pan_n = self.norm_pan(pan)
        gamma, beta, gate = self.mod(torch.cat([ms_n, pan_n], dim=1)).chunk(3, dim=1)
        return ms + ms_n * torch.tanh(gamma) + beta + torch.sigmoid(gate) * self.pan_detail(pan_n)


class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        assert out_ch % 4 == 0
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class DualMSSpecNet(nn.Module):
    """Dual-Stream Multi-Scale Spectral-Spatial Network with Explicit LMS Consistency."""

    def __init__(self, c1: int = 32, c2: int = 64, c3: int = 112):
        super().__init__()
        # Stems
        self.ms_stem = nn.Conv2d(6, c1, kernel_size=3, padding=1)
        self.pan_stem = nn.Conv2d(3, c1, kernel_size=3, padding=1)
        self.lms_stem = nn.Sequential(
            nn.Conv2d(4, c3 // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c3 // 2, c3, kernel_size=3, padding=1),
        )

        # Level 1 (1x): 4h x 4w
        self.pan_enc1 = nn.Sequential(PanSpatialBlock(c1), PanSpatialBlock(c1))
        self.ms_enc1 = nn.Sequential(
            SpecSpatialBlock(c1, num_heads=2, expand=2.0),
            SpecSpatialBlock(c1, num_heads=2, expand=2.0),
        )
        self.bi_fuse1 = BiModalModulate(c1)

        # Down 1 -> 2
        self.ms_down1 = Downsample(c1, c2)
        self.pan_down1 = Downsample(c1, c2)

        # Level 2 (1/2x): 2h x 2w
        self.pan_enc2 = nn.Sequential(PanSpatialBlock(c2), PanSpatialBlock(c2))
        self.ms_enc2 = nn.Sequential(
            SpecSpatialBlock(c2, num_heads=4, expand=2.0),
            SpecSpatialBlock(c2, num_heads=4, expand=2.0),
            SpecSpatialBlock(c2, num_heads=4, expand=2.0),
        )
        self.bi_fuse2 = BiModalModulate(c2)

        # Down 2 -> 3
        self.ms_down2 = Downsample(c2, c3)
        self.pan_down2 = Downsample(c2, c3)

        # Level 3 (1/4x): h x w (exact native LMS resolution)
        self.pan_enc3 = nn.Sequential(PanSpatialBlock(c3), PanSpatialBlock(c3))
        self.lms_fuse = nn.Conv2d(c3 * 2, c3, kernel_size=1)
        self.bottleneck = nn.Sequential(
            SpecSpatialBlock(c3, num_heads=4, expand=2.0),
            SpecSpatialBlock(c3, num_heads=4, expand=2.0),
            SpecSpatialBlock(c3, num_heads=4, expand=2.0),
            SpecSpatialBlock(c3, num_heads=4, expand=2.0),
        )
        self.bot_inject = PanToMSInject(c3)

        # Up 3 -> 2
        self.up2 = Upsample(c3, c2)
        self.dec2_merge = nn.Conv2d(c2 * 2, c2, kernel_size=1)
        self.dec2_inject = PanToMSInject(c2)
        self.dec2 = nn.Sequential(
            SpecSpatialBlock(c2, num_heads=4, expand=2.0),
            SpecSpatialBlock(c2, num_heads=4, expand=2.0),
            SpecSpatialBlock(c2, num_heads=4, expand=2.0),
        )

        # Up 2 -> 1
        self.up1 = Upsample(c2, c1)
        self.dec1_merge = nn.Conv2d(c1 * 2, c1, kernel_size=1)
        self.dec1_inject = PanToMSInject(c1)
        self.dec1 = nn.Sequential(
            SpecSpatialBlock(c1, num_heads=2, expand=2.0),
            SpecSpatialBlock(c1, num_heads=2, expand=2.0),
        )

        # Stage-1 residual output + explicit LMS spectral consistency refinement
        self.mid_head = nn.Conv2d(c1, 4, kernel_size=3, padding=1)
        self.spec_dc_fuse = nn.Sequential(
            nn.Conv2d(c1 + 4 + 2, c1, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            SpecSpatialBlock(c1, num_heads=2, expand=2.0),
            SpecSpatialBlock(c1, num_heads=2, expand=2.0),
        )
        self.final_head = nn.Conv2d(c1, 4, kernel_size=3, padding=1)
        # Zero-init final_head residual for smooth start
        nn.init.zeros_(self.final_head.weight)
        nn.init.zeros_(self.final_head.bias)

    def forward(self, lms: torch.Tensor, bms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        _, _, h_lr, w_lr = lms.shape
        _, _, H, W = pan.shape

        # Multi-scale high-frequency PAN priors (resolution-agnostic)
        pan_lp2 = F.interpolate(
            F.interpolate(pan, size=(H // 2, W // 2), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        pan_hp2 = pan - pan_lp2
        pan_lp4 = F.interpolate(
            F.interpolate(pan, size=(h_lr, w_lr), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        pan_hp4 = pan - pan_lp4

        # Dual stems
        m1 = self.ms_stem(torch.cat([bms, pan, pan_hp4], dim=1))
        p1 = self.pan_stem(torch.cat([pan, pan_hp2, pan_hp4], dim=1))

        # Encoder Level 1 (1x)
        p1 = self.pan_enc1(p1)
        m1 = self.ms_enc1(m1)
        m1, p1 = self.bi_fuse1(m1, p1)

        # Encoder Level 2 (1/2x)
        m2 = self.ms_down1(m1)
        p2 = self.pan_down1(p1)
        p2 = self.pan_enc2(p2)
        m2 = self.ms_enc2(m2)
        m2, p2 = self.bi_fuse2(m2, p2)

        # Encoder Level 3 (1/4x, exact LMS resolution)
        m3 = self.ms_down2(m2)
        p3 = self.pan_down2(p2)
        p3 = self.pan_enc3(p3)
        lms_feat = self.lms_stem(lms)
        m3 = self.lms_fuse(torch.cat([m3, lms_feat], dim=1))
        m3 = self.bot_inject(m3, p3)
        m3 = self.bottleneck(m3)

        # Decoder Level 2 (1/2x)
        d2 = self.dec2_merge(torch.cat([self.up2(m3), m2], dim=1))
        d2 = self.dec2_inject(d2, p2)
        d2 = self.dec2(d2)

        # Decoder Level 1 (1x)
        d1 = self.dec1_merge(torch.cat([self.up1(d2), m1], dim=1))
        d1 = self.dec1_inject(d1, p1)
        d1 = self.dec1(d1)

        # Intermediate prediction + Explicit Spectral Data Consistency Refinement
        x_mid = bms + self.mid_head(d1)
        x_mid_lr = F.interpolate(
            x_mid, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True
        )
        spec_err_hr = F.interpolate(
            lms - x_mid_lr, size=(H, W), mode="bicubic", align_corners=False
        )
        ref = self.spec_dc_fuse(torch.cat([d1, spec_err_hr, pan, pan_hp2], dim=1))
        ref = self.refine(ref)
        out = x_mid + self.final_head(ref)
        return out


def build():
    return DualMSSpecNet(c1=40, c2=60, c3=88)
