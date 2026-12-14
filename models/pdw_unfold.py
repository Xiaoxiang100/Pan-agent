"""PDWUnfoldNet: Primal-Dual Physics Wavelet Deep Unfolding Network for
General-Purpose Arbitrary-Resolution 4-Band Pan-Sharpening.

Synthesized from controlled diagnostics of Exp 01–03:
- Exp 01 (1.43M MDTA U-Net -> 41.70 dB) & Exp 03 (664k 1/4x BiMamba -> 42.09 dB)
  proved that whole-scene 1/4x global sequence/attention operators memorize small
  unaugmented datasets (760 patches), while Exp 02 (274k translation-equivariant
  PanBase + Weight-Shared Haar Wavelet Unfolding -> 42.48 dB) generalized far better.
- Exp 04 (PDWUnfoldNet) keeps strict translation equivariance and compact weight-shared
  capacity (~340k params) while resolving all 4 diagnosed bottlenecks of Exp 02:
  1. Multi-Window Differentiable PanBase++ (3x3 + 7x7 local reg + Brovey + Additive x 3 freq).
  2. True Primal-Dual Physical DC across K=5 unfolding stages:
     - Spectral DC gradient step (with k=0 init=0.0 to avoid fighting PanBase projection)
     - Explicit Spatial/PAN DC back-projection: eta_lin * R^T(e_pan) + eta_reg * (beta * e_pan)
     - Final Soft Spectral Consistency Projection after Stage K-1 so final neural blocks
       can maximize sharp high-frequency spatial detail (SCC & Q) without spectral drift.
  3. Ultra-Lean Rank-Compact MS-PAN Joint Signed Wavelet Detail Injection (tanh signed
     modulation & injection at 1/2x and 1/4x, modeling negative NIR/PAN correlations).
  4. Native LMS anchoring + Large-Kernel 5x5 DWConv on 1/4x LL2 (20x20 effective RF,
     strictly translation-equivariant, zero scene memorization) + Multi-Scale (3x3 / d=2) GDFN.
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


class MultiWindowPanBase(nn.Module):
    """Differentiable Multi-Window (3x3 + 7x7) Multi-Frequency Physics PanBase++."""

    def __init__(self, num_bands: int = 4):
        super().__init__()
        self.num_bands = num_bands
        init_gains = torch.zeros(num_bands, 4, 3)
        init_gains[:, 2, :] = 0.5
        init_gains[:, 3, :] = 0.5
        self.gains = nn.Parameter(init_gains)  # 48 params
        self.alpha_proj = nn.Parameter(torch.ones(1, num_bands, 1, 1))

    @staticmethod
    def _local_reg(lms: torch.Tensor, pan_lr: torch.Tensor, k: int, H: int, W: int) -> torch.Tensor:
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
        return F.interpolate(beta_lr, size=(H, W), mode="bicubic", align_corners=False)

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
        r2 = (bms / pan_lp.clamp(min=1e-2)).clamp(0.0, 4.0) * d
        beta3 = self._local_reg(lms, pan_lr, 3, H, W)
        beta7 = self._local_reg(lms, pan_lr, 7, H, W)
        r3 = beta3 * d
        r4 = beta7 * d
        beta_avg = 0.5 * (beta3 + beta7)

        detail = torch.zeros_like(bms)
        for i, r in enumerate((r1, r2, r3, r4)):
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
        return s, d, beta_avg


class LeanSignedWaveletInject(nn.Module):
    """Rank-compact MS-PAN Joint Signed Content-Adaptive Wavelet Detail Injection."""

    def __init__(self, channels: int, pan_w_ch: int, rank: int = 20):
        super().__init__()
        c3 = channels * 3
        self.hi_dw = nn.Conv2d(c3, c3, 3, padding=1, groups=c3)
        self.pan_to_hi = nn.Conv2d(pan_w_ch, c3, 1, groups=1)
        # Compact rank bottleneck keeps params tiny (~10k) while preserving full spatial adaptivity
        self.cond = nn.Sequential(
            nn.Conv2d(channels + pan_w_ch, rank, 1),
            nn.GELU(),
            nn.Conv2d(rank, rank, 3, padding=1, groups=rank),
            nn.Conv2d(rank, c3 * 2, 1),
        )
        self.hi_pw = nn.Conv2d(c3, c3, 1, groups=3)

    def forward(self, ll: torch.Tensor, hi: torch.Tensor, pan_w: torch.Tensor) -> torch.Tensor:
        h_dw = self.hi_dw(hi)
        gamma, alpha = self.cond(torch.cat([ll, pan_w], dim=1)).chunk(2, dim=1)
        pan_inj = self.pan_to_hi(pan_w)
        h_mod = h_dw * (1.0 + torch.tanh(gamma)) + torch.tanh(alpha) * pan_inj
        return self.hi_pw(h_mod)


class LeanWaveletPANBranch(nn.Module):
    """Strictly Translation-Equivariant 2-Level Exact Haar Wavelet Branch with
    Signed PAN Directional Injection, Native LMS Anchoring, and 5x5 Large-Kernel LL2."""

    def __init__(self, channels: int, pan_w_ch: int = 12):
        super().__init__()
        self.l1_inject = LeanSignedWaveletInject(channels, pan_w_ch, rank=20)
        self.l2_inject = LeanSignedWaveletInject(channels, pan_w_ch, rank=16)

        # Level 2 (1/4x, native LMS resolution): 5x5 DWConv (20x20 HR RF) + LMS residual fusion
        self.l2_ll_dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.l2_ll_pw = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.lms_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1)

        self.l1_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.25)
        self.l2_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.25)

    def forward(
        self,
        x: torch.Tensor,
        pan_w1: torch.Tensor,
        pan_w2: torch.Tensor,
        lms_feat: torch.Tensor,
    ) -> torch.Tensor:
        # Level 1 Haar DWT (1/2x)
        ll1, lh1, hl1, hh1 = haar_dwt2d(x)
        h1 = torch.cat([lh1, hl1, hh1], dim=1)
        h1_out = self.l1_inject(ll1, h1, pan_w1)

        # Level 2 Haar DWT (1/4x)
        ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)
        ll2_in = ll2 + self.lms_scale * lms_feat
        ll2_out = self.l2_ll_pw(self.l2_ll_dw(ll2_in))

        h2 = torch.cat([lh2, hl2, hh2], dim=1)
        h2_out = self.l2_inject(ll2_out, h2, pan_w2)
        lh2_o, hl2_o, hh2_o = h2_out.chunk(3, dim=1)

        ll1_out = ll1 + haar_idwt2d(ll2_out, lh2_o, hl2_o, hh2_o) * self.l2_scale
        lh1_o, hl1_o, hh1_o = h1_out.chunk(3, dim=1)
        return haar_idwt2d(ll1_out, lh1_o, hl1_o, hh1_o) * self.l1_scale


class PDWaveletSpecBlock(nn.Module):
    """Translation-Equivariant Full-Res Block: Local SimpleGate + 2-Level Signed
    Haar Wavelet Branch + SCA + Multi-Scale (3x3 / d=2) Gated Depthwise FFN."""

    def __init__(self, dim: int, pan_w_ch: int = 12, ffn_expand: int = 2):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1)
        self.dw1 = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)

        self.wt_branch = LeanWaveletPANBranch(dim, pan_w_ch=pan_w_ch)

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 2, 1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, 1),
            nn.Sigmoid(),
        )
        self.pw2 = nn.Conv2d(dim, dim, 1)
        self.beta = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)

        # Multi-scale GDFN (3x3 local + 3x3 dilated-2 wider local context)
        self.norm2 = LayerNorm2d(dim)
        hidden = dim * ffn_expand
        self.ffn_in = nn.Conv2d(dim, hidden * 2, 1)
        self.ffn_dw_a = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.ffn_dw_b = nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden)
        self.ffn_out = nn.Conv2d(hidden, dim, 1)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.5)

    def forward(
        self,
        x: torch.Tensor,
        pan_w1: torch.Tensor,
        pan_w2: torch.Tensor,
        lms_feat: torch.Tensor,
    ) -> torch.Tensor:
        xn = self.norm1(x)
        l1, l2 = self.dw1(self.pw1(xn)).chunk(2, dim=1)
        h = l1 * l2 + self.wt_branch(xn, pan_w1, pan_w2, lms_feat)
        h = h * self.sca(h)
        x = x + self.pw2(h) * self.beta

        f1, f2 = self.ffn_in(self.norm2(x)).chunk(2, dim=1)
        x = x + self.ffn_out(F.gelu(self.ffn_dw_a(f1)) * self.ffn_dw_b(f2)) * self.gamma
        return x


class PDWUnfoldNet(nn.Module):
    """Primal-Dual Physics Wavelet Deep Unfolding Network (K=5 weight-shared stages)."""

    def __init__(
        self,
        num_stages: int = 5,
        dim: int = 64,
        pan_dim: int = 24,
        pan_w_ch: int = 12,
        num_blocks: int = 3,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.dim = dim

        # 1. Multi-Window Differentiable PanBase++
        self.pan_base = MultiWindowPanBase(num_bands=4)

        # 2. Static High-Res PAN, Directional Wavelet PAN Pyramid, & Native LMS Encoders
        self.pan_stem = nn.Sequential(
            nn.Conv2d(3, pan_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(pan_dim, pan_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(pan_dim, pan_dim, 3, padding=1),
        )
        self.pan_w1_enc = nn.Sequential(
            nn.Conv2d(3, pan_w_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(pan_w_ch, pan_w_ch, 3, padding=1),
        )
        self.pan_w2_enc = nn.Sequential(
            nn.Conv2d(3, pan_w_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(pan_w_ch, pan_w_ch, 3, padding=1),
        )
        self.lms_enc = nn.Sequential(
            nn.Conv2d(4, dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, 1),
        )

        # 3. Primal-Dual Physical Degradation Operators (shared)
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

        # 5. Shared Stage Input Projection & Shared Translation-Equivariant Wavelet Prior
        self.stage_in_proj = nn.Sequential(
            nn.Conv2d(14 + pan_dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        )
        self.prox_blocks = nn.ModuleList([
            PDWaveletSpecBlock(dim, pan_w_ch=pan_w_ch, ffn_expand=2) for _ in range(num_blocks)
        ])
        self.out_head = nn.Sequential(
            LayerNorm2d(dim),
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, 4, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.out_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.out_head[-1].bias)

        # 6. Per-Stage Conditioning & Physical DC Step Sizes
        self.film_gamma = nn.Parameter(torch.zeros(num_stages, 1, dim, 1, 1))
        self.film_beta = nn.Parameter(torch.zeros(num_stages, 1, dim, 1, 1))

        # Init eta_spec[0]=0.0 (PanBase already projected!), eta_spec[1:]=0.25
        eta_spec_init = torch.ones(num_stages, 1, 4, 1, 1) * 0.25
        eta_spec_init[0] = 0.0
        self.eta_spec = nn.Parameter(eta_spec_init)
        self.eta_pan_lin = nn.Parameter(torch.zeros(num_stages, 1, 4, 1, 1))
        self.eta_pan_reg = nn.Parameter(torch.ones(num_stages, 1, 4, 1, 1) * 0.1)
        self.step_x = nn.Parameter(torch.ones(num_stages, 1, 4, 1, 1) * 0.25)

        # Final soft observation-consistent spectral projection after Stage K-1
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

        # Step 0: Multi-Window Differentiable PanBase++
        x, d, beta_hr = self.pan_base(lms, bms, pan)

        # Static PAN spatial + 2-level directional Haar wavelet pyramid + native LMS features
        pan_lp2 = F.interpolate(
            F.interpolate(pan, size=(H // 2, W // 2), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        pan_hp2 = pan - pan_lp2
        pan_feat = self.pan_stem(torch.cat([pan, d, pan_hp2], dim=1))

        p_ll1, p_lh1, p_hl1, p_hh1 = haar_dwt2d(pan)
        pan_w1 = self.pan_w1_enc(torch.cat([p_lh1, p_hl1, p_hh1], dim=1))
        _, p_lh2, p_hl2, p_hh2 = haar_dwt2d(p_ll1)
        pan_w2 = self.pan_w2_enc(torch.cat([p_lh2, p_hl2, p_hh2], dim=1))
        lms_feat = self.lms_enc(lms)

        # Initial persistent cross-stage hidden memory state
        h = self.mem_init(torch.cat([x, bms, pan, d, beta_hr, pan_feat], dim=1))

        # K=5 Primal-Dual Physics-Informed Unfolding Stages
        for k in range(self.num_stages):
            # (a1) Spectral DC
            x_lr = self._spectral_down(x, h_lr, w_lr)
            e_spec = F.interpolate(lms - x_lr, size=(H, W), mode="bicubic", align_corners=False)
            z1 = x + self.eta_spec[k] * e_spec

            # (a2) Spatial/PAN Back-Projection DC
            e_pan = pan - self._spectral_response(z1)
            e_pan_reg = beta_hr * e_pan
            z2 = z1 + self.eta_pan_lin[k] * self.spec_adj(e_pan) + self.eta_pan_reg[k] * e_pan_reg

            # (b) Cross-Stage Memory Update + Stage FiLM
            h = h + self.stage_in_proj(torch.cat([z2, e_spec, e_pan, e_pan_reg, d, pan_feat], dim=1))
            h = h * (1.0 + self.film_gamma[k]) + self.film_beta[k]

            # (c) Shared Translation-Equivariant Wavelet Proximal Prior
            for blk in self.prox_blocks:
                h = blk(h, pan_w1, pan_w2, lms_feat)

            # (d) Residual Estimate Update
            x = z2 + self.step_x[k] * self.out_head(h)

        # Final Soft Observation-Consistent Spectral Projection
        x_lr_final = self._spectral_down(x, h_lr, w_lr)
        x = x + self.alpha_final * F.interpolate(
            lms - x_lr_final, size=(H, W), mode="bicubic", align_corners=False
        )
        return x


def build():
    return PDWUnfoldNet(num_stages=4, dim=64, pan_dim=24, pan_w_ch=12, num_blocks=3)
