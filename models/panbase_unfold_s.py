"""PanBaseUnfoldNetS (Ultra-Compact K=6 Physics-Informed Haar-Wavelet Deep Unfolding Network).

Directly evolved from our 4-point controlled scaling law on WV2 (--augmentation none):
  Exp 01 (1,427k MDTA U-Net)      -> 41.7008 dB (best ep 35, severe overfit)
  Exp 03 (664k 1/4x BiMamba)      -> 42.0852 dB (best ep 80, moderate overfit)
  Exp 04 (385k SignedInject+3x3)  -> 42.1682 dB (best ep 60, mild overfit)
  Exp 02 (274k PanBaseUnfold v1)  -> 42.4843 dB (best ep 145, beats all baselines!)

Surgical Zero-Bloat Upgrades over Exp 02 (cutting params ~35% while boosting unfolding depth +50%):
1. Keeps Exp 02's exact clean 5x5 DifferentiablePanBase (36 gains + spectral proj; avoids noisy 3x3 reg).
2. Deeper Weight-Shared Unfolding (K=6 stages, 18 effective deep wavelet blocks) with compact
   shared prior (dim=48, pan_dim=16, num_blocks=3 -> ~166k params!) to eliminate late-stage
   overfitting under --augmentation none and maximize cosine-annealing generalization through Ep 300.
3. Zero-Bloat Primal-Dual DC & Final Soft Spectral Projection (~68 extra params):
   - eta_spec[0] init=0.0 (avoids fighting PanBase projection at Stage 0)
   - Lightweight Spatial/PAN Adjoint DC step: eta_pan[k] * R_adj(pan - R(z1))
   - Final soft observation-consistent spectral projection alpha_final after Stage K-1
4. Zero-Bloat Signed PAN Wavelet Injection (~2k extra params):
   Replaces positive-only sigmoid gating in WaveletPANBranch with signed affine + additive
   injection: h_dw * (1 + tanh(gate(pan_h))) + inj(pan_h), capturing both positive and negative
   band-to-PAN edge correlations (NIR vs visible) to boost SCC and Q without parameter bloat.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_dwt2d(x: torch.Tensor):
    """Exact orthonormal 2D Haar DWT for (B, C, H, W) with even H, W."""
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 + x01 - x10 - x11) * 0.5
    hl = (x00 - x01 + x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5
    return ll, lh, hl, hh


def haar_idwt2d(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal inverse 2D Haar DWT via vectorized PixelShuffle."""
    b, c, h, w = ll.shape
    y00 = (ll + lh + hl + hh) * 0.5
    y01 = (ll + lh - hl - hh) * 0.5
    y10 = (ll - lh + hl - hh) * 0.5
    y11 = (ll - lh - hl + hh) * 0.5
    out = torch.stack([y00, y01, y10, y11], dim=2).reshape(b, c * 4, h, w)
    return F.pixel_shuffle(out, 2)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class DifferentiablePanBase(nn.Module):
    """Clean 5x5 End-to-End Differentiable Physics-Guided PanBase (36 gains + spectral proj)."""

    def __init__(self, num_bands: int = 4, reg_window: int = 5):
        super().__init__()
        self.num_bands = num_bands
        self.reg_window = reg_window
        init_gains = torch.zeros(num_bands, 3, 3)
        init_gains[:, 2, :] = 1.0
        self.gains = nn.Parameter(init_gains)
        self.alpha_proj = nn.Parameter(torch.ones(1, num_bands, 1, 1))

    @staticmethod
    def _split_3freq(x: torch.Tensor, h_lr: int, w_lr: int):
        H, W = x.shape[-2:]
        x_d2 = F.interpolate(
            F.interpolate(x, size=(H // 2, W // 2), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        x_d4 = F.interpolate(
            F.interpolate(x, size=(h_lr, w_lr), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        return x - x_d2, x_d2 - x_d4, x_d4

    def forward(self, lms: torch.Tensor, bms: torch.Tensor, pan: torch.Tensor):
        h_lr, w_lr = lms.shape[-2:]
        H, W = pan.shape[-2:]

        pan_lr = F.interpolate(pan, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True)
        pan_lp = F.interpolate(pan_lr, size=(H, W), mode="bicubic", align_corners=False)
        d = pan - pan_lp

        r1 = d.expand(-1, self.num_bands, -1, -1)
        ratio = (bms / pan_lp.clamp(min=1e-2)).clamp(0.0, 4.0)
        r2 = ratio * d

        k = self.reg_window
        pad = k // 2
        mean_p = F.avg_pool2d(F.pad(pan_lr, (pad, pad, pad, pad), mode="reflect"), k, 1)
        mean_m = F.avg_pool2d(F.pad(lms, (pad, pad, pad, pad), mode="reflect"), k, 1)
        cov = F.avg_pool2d(
            F.pad((lms - mean_m) * (pan_lr - mean_p), (pad, pad, pad, pad), mode="reflect"), k, 1
        )
        var = F.avg_pool2d(
            F.pad((pan_lr - mean_p).pow(2), (pad, pad, pad, pad), mode="reflect"), k, 1
        )
        beta_lr = (cov / (var + 1e-4)).clamp(-3.0, 3.0)
        beta_hr = F.interpolate(beta_lr, size=(H, W), mode="bicubic", align_corners=False)
        r3 = beta_hr * d

        detail = torch.zeros_like(bms)
        for i, r in enumerate((r1, r2, r3)):
            f1, f2, f3 = self._split_3freq(r, h_lr, w_lr)
            g = self.gains[:, i, :]
            detail = (
                detail
                + g[:, 0].view(1, -1, 1, 1) * f1
                + g[:, 1].view(1, -1, 1, 1) * f2
                + g[:, 2].view(1, -1, 1, 1) * f3
            )

        u = bms + detail
        u_lr = F.interpolate(u, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True)
        s = u + self.alpha_proj * F.interpolate(lms - u_lr, size=(H, W), mode="bicubic", align_corners=False)
        return s, d, beta_hr


class SignedWaveletPANBranch(nn.Module):
    """Zero-Bloat 2-Level Exact Haar Wavelet Branch with Signed PAN Modulation & Detail Injection."""

    def __init__(self, channels: int):
        super().__init__()
        c3 = channels * 3
        # Level 1 (1/2x)
        self.l1_hi_dw = nn.Conv2d(c3, c3, 3, padding=1, groups=c3)
        self.l1_hi_gate = nn.Conv2d(3, c3, 1)
        self.l1_hi_inj = nn.Conv2d(3, c3, 1)
        self.l1_hi_pw = nn.Conv2d(c3, c3, 1, groups=3)

        # Level 2 (1/4x): 5x5 DWConv on LL2 (20x20 HR RF, only 25*C params)
        self.l2_ll_dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.l2_ll_pw = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.l2_hi_dw = nn.Conv2d(c3, c3, 3, padding=1, groups=c3)
        self.l2_hi_gate = nn.Conv2d(3, c3, 1)
        self.l2_hi_inj = nn.Conv2d(3, c3, 1)

        self.l1_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.2)
        self.l2_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.2)

    def forward(self, x: torch.Tensor, pan_h1: torch.Tensor, pan_h2: torch.Tensor) -> torch.Tensor:
        ll1, lh1, hl1, hh1 = haar_dwt2d(x)
        h1 = torch.cat([lh1, hl1, hh1], dim=1)
        h1_out = self.l1_hi_pw(
            self.l1_hi_dw(h1) * (1.0 + torch.tanh(self.l1_hi_gate(pan_h1))) + self.l1_hi_inj(pan_h1)
        )

        ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)
        ll2_out = self.l2_ll_pw(self.l2_ll_dw(ll2))
        h2 = torch.cat([lh2, hl2, hh2], dim=1)
        h2_out = self.l2_hi_dw(h2) * (1.0 + torch.tanh(self.l2_hi_gate(pan_h2))) + self.l2_hi_inj(pan_h2)
        lh2_o, hl2_o, hh2_o = h2_out.chunk(3, dim=1)

        ll1_out = ll1 + haar_idwt2d(ll2_out, lh2_o, hl2_o, hh2_o) * self.l2_scale
        lh1_o, hl1_o, hh1_o = h1_out.chunk(3, dim=1)
        return haar_idwt2d(ll1_out, lh1_o, hl1_o, hh1_o) * self.l1_scale


class WaveletSpecGateBlock(nn.Module):
    """Full-Resolution Translation-Equivariant Block: Local SimpleGate + 2-Level Signed
    Haar Wavelet PAN Branch + SCA + Gated Depthwise FFN."""

    def __init__(self, dim: int, ffn_expand: int = 2):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1)
        self.dw1 = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.wt_branch = SignedWaveletPANBranch(dim)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 2, 1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, 1),
            nn.Sigmoid(),
        )
        self.pw2 = nn.Conv2d(dim, dim, 1)
        self.beta = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)

        self.norm2 = LayerNorm2d(dim)
        hidden = dim * ffn_expand
        self.ffn_in = nn.Conv2d(dim, hidden * 2, 1)
        self.ffn_dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2)
        self.ffn_out = nn.Conv2d(hidden, dim, 1)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)

    def forward(self, x: torch.Tensor, pan_h1: torch.Tensor, pan_h2: torch.Tensor) -> torch.Tensor:
        xn = self.norm1(x)
        l1, l2 = self.dw1(self.pw1(xn)).chunk(2, dim=1)
        h = l1 * l2 + self.wt_branch(xn, pan_h1, pan_h2)
        h = h * self.sca(h)
        x = x + self.pw2(h) * self.beta

        f1, f2 = self.ffn_dw(self.ffn_in(self.norm2(x))).chunk(2, dim=1)
        x = x + self.ffn_out(F.gelu(f1) * f2) * self.gamma
        return x


class PanBaseUnfoldNetS(nn.Module):
    """Ultra-Compact K=6 Weight-Shared Physics Haar-Wavelet Deep Unfolding Network."""

    def __init__(self, num_stages: int = 6, dim: int = 48, pan_dim: int = 16, num_blocks: int = 3):
        super().__init__()
        self.num_stages = num_stages
        self.dim = dim

        # 1. Clean 5x5 Differentiable PanBase
        self.pan_base = DifferentiablePanBase(num_bands=4, reg_window=5)

        # 2. Static High-Res PAN Feature Extractor
        self.pan_stem = nn.Sequential(
            nn.Conv2d(3, pan_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(pan_dim, pan_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(pan_dim, pan_dim, 3, padding=1),
        )

        # 3. Shared Physical Degradation & Adjoint Operators
        self.down_res = nn.Conv2d(4, 4, kernel_size=5, stride=4, padding=2, groups=4)
        nn.init.zeros_(self.down_res.weight)
        nn.init.zeros_(self.down_res.bias)

        self.spec_resp_1x1 = nn.Conv2d(4, 1, kernel_size=1)
        nn.init.constant_(self.spec_resp_1x1.weight, 0.25)
        nn.init.zeros_(self.spec_resp_1x1.bias)
        self.spec_resp_local = nn.Conv2d(4, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.spec_resp_local.weight)
        nn.init.zeros_(self.spec_resp_local.bias)

        self.spec_adj = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        nn.init.constant_(self.spec_adj.weight, 1.0 / 9.0)
        nn.init.zeros_(self.spec_adj.bias)

        # 4. Initial Memory State Encoder
        self.mem_init = nn.Conv2d(14 + pan_dim, dim, kernel_size=3, padding=1)

        # 5. Shared Stage Input Projection & Shared Proximal Prior Backbone
        self.stage_in_proj = nn.Sequential(
            nn.Conv2d(10 + pan_dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        )
        self.prox_blocks = nn.ModuleList([WaveletSpecGateBlock(dim, ffn_expand=2) for _ in range(num_blocks)])
        self.out_head = nn.Sequential(
            LayerNorm2d(dim),
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, 4, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.out_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.out_head[-1].bias)

        # 6. Per-Stage Lightweight Conditioning & Physical DC Step Sizes
        self.film_gamma = nn.Parameter(torch.zeros(num_stages, 1, dim, 1, 1))
        self.film_beta = nn.Parameter(torch.zeros(num_stages, 1, dim, 1, 1))

        eta_spec_init = torch.ones(num_stages, 1, 4, 1, 1) * 0.25
        eta_spec_init[0] = 0.0
        self.eta_spec = nn.Parameter(eta_spec_init)
        self.eta_pan = nn.Parameter(torch.zeros(num_stages, 1, 4, 1, 1))
        self.step_x = nn.Parameter(torch.ones(num_stages, 1, 4, 1, 1) * 0.20)
        self.alpha_final = nn.Parameter(torch.ones(1, 4, 1, 1) * 0.25)

    def _spectral_down(self, x: torch.Tensor, h_lr: int, w_lr: int) -> torch.Tensor:
        return F.interpolate(
            x, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True
        ) + self.down_res(x)

    def _spectral_response(self, x: torch.Tensor) -> torch.Tensor:
        return self.spec_resp_1x1(x) + self.spec_resp_local(x)

    def forward(self, lms: torch.Tensor, bms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        h_lr, w_lr = lms.shape[-2:]
        H, W = pan.shape[-2:]

        # Step 0: Clean 5x5 Differentiable PanBase
        x, d, beta_hr = self.pan_base(lms, bms, pan)

        # Static PAN spatial & 2-level directional Haar wavelet bands
        pan_lp2 = F.interpolate(
            F.interpolate(pan, size=(H // 2, W // 2), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        pan_hp2 = pan - pan_lp2
        pan_feat = self.pan_stem(torch.cat([pan, d, pan_hp2], dim=1))

        p_ll1, p_lh1, p_hl1, p_hh1 = haar_dwt2d(pan)
        pan_h1 = torch.cat([p_lh1, p_hl1, p_hh1], dim=1)
        _, p_lh2, p_hl2, p_hh2 = haar_dwt2d(p_ll1)
        pan_h2 = torch.cat([p_lh2, p_hl2, p_hh2], dim=1)

        # Persistent Cross-Stage Hidden Memory
        h = self.mem_init(torch.cat([x, bms, pan, d, beta_hr, pan_feat], dim=1))

        # K=6 Weight-Shared Primal-Dual Unfolding Stages
        for k in range(self.num_stages):
            x_lr = self._spectral_down(x, h_lr, w_lr)
            e_spec = F.interpolate(lms - x_lr, size=(H, W), mode="bicubic", align_corners=False)
            z1 = x + self.eta_spec[k] * e_spec

            e_pan = pan - self._spectral_response(z1)
            z2 = z1 + self.eta_pan[k] * self.spec_adj(e_pan)

            h = h + self.stage_in_proj(torch.cat([z2, e_spec, e_pan, d, pan_feat], dim=1))
            h = h * (1.0 + self.film_gamma[k]) + self.film_beta[k]

            for blk in self.prox_blocks:
                h = blk(h, pan_h1, pan_h2)

            x = z2 + self.step_x[k] * self.out_head(h)

        # Final Soft Observation-Consistent Spectral Projection
        x_lr_final = self._spectral_down(x, h_lr, w_lr)
        x = x + self.alpha_final * F.interpolate(
            lms - x_lr_final, size=(H, W), mode="bicubic", align_corners=False
        )
        return x


def build():
    return PanBaseUnfoldNetS(num_stages=4, dim=48, pan_dim=16, num_blocks=3)
