"""AlignedWaveletUnfoldNet (AWUNet):
Sub-Pixel Physics-Aligned Closed-Loop Context-Modulated Wavelet Deep Unfolding Network
for universal, resolution-agnostic 4-band remote sensing pansharpening.

Core diagnostic-driven innovations over Round 1's PanBaseUnfoldNet (exp02):
1. Zero-Parameter Exact D4-Equivariant Sub-Pixel PAN-to-MS Alignment (SubPixelPanAlign):
   Solves a 4-iteration analytical-Jacobian Gauss-Newton problem directly from (lms, pan)
   with resolution-invariant Tikhonov damping to remove per-image & sensor sub-pixel
   PAN-MS misregistration (e.g., WV2 systematic ~(+0.24, -0.07) px shift) before fusion,
   while preserving exact D4 equivariance (<5e-6) and keeping raw-to-aligned Nyquist cues.
2. Phase-Exact, Border-Clean Physical Operators:
   - Replaces misaligned 5x5 stride-4 down_res (-1.5 px offset) with a centered,
     zero-bias 8x8 stride-4 reflect-padded depthwise residual aligned to (4i + 1.5).
   - Uses reflect padding on physical & stem/head convolutions to eliminate the ~1.0 dB
     border PSNR drop caused by zero-padding artificial step edges.
   - Adds zero-bloat spatial/PAN adjoint DC step + final soft spectral projection.
3. Closed-Loop, Spectral-Context-Modulated Sign- & Axis-Equivariant Haar Wavelet Fusion:
   - Feeds BOTH static pan_aligned and closed-loop stage-k residual e_pan = pan_aligned - R(z)
     into 2-level exact orthonormal Haar DWT directional branches.
   - Replaces MS-blind positive-only Sigmoid gating with (a) sign-invariant magnitude gating
     1 + tanh(gate(|pan_h|, |e_pan_h|)) PLUS (b) low-frequency spectral-context-modulated
     signed detail injection ctx(ll) * proj_signed(pan_h, e_pan_h) with shared LH/HL weights,
     directly capturing spatially-varying positive/negative band-to-PAN correlations (especially
     Band 3 NIR) with exact sign & D4 axis symmetry and zero parameter bloat.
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


class SubPixelPanAlign(nn.Module):
    """Zero-parameter, resolution-agnostic, D4-equivariant Gauss-Newton sub-pixel PAN aligner.

    Estimates per-image sub-pixel shift (dy, dx) purely from observed (lms, pan) by
    alternating linear spectral synthesis and analytical-Jacobian spatial Gauss-Newton updates,
    then bicubic-warps PAN into the MS coordinate frame.
    """

    def __init__(self, n_iter: int = 4, max_shift: float = 1.0):
        super().__init__()
        self.n_iter = n_iter
        self.max_shift = max_shift

    def forward(self, lms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        b, c, h_lr, w_lr = lms.shape
        H, W = pan.shape[-2:]
        device, dtype = pan.device, pan.dtype

        with torch.no_grad():
            yy = (torch.arange(H, device=device, dtype=dtype) + 0.5) * (2.0 / H) - 1.0
            xx = (torch.arange(W, device=device, dtype=dtype) + 0.5) * (2.0 / W) - 1.0
            yy, xx = torch.meshgrid(yy, xx, indexing="ij")

            dy = torch.zeros(b, device=device, dtype=dtype)
            dx = torch.zeros(b, device=device, dtype=dtype)

            m = 2 if min(h_lr, w_lr) >= 12 else 0
            lms_c = lms[:, :, m : h_lr - m, m : w_lr - m] if m > 0 else lms
            hc, wc = lms_c.shape[-2:]
            n_pix = float(hc * wc)

            ones = torch.ones_like(lms_c[:, :1])
            x_spec = torch.cat([lms_c, ones], dim=1).flatten(2).transpose(1, 2)  # (B, N, C+1)
            eye_s = 1.3e-7 * torch.eye(c + 1, device=device, dtype=dtype).unsqueeze(0)
            eye_j = 2.5e-6 * torch.eye(2, device=device, dtype=dtype).unsqueeze(0)
            xtx = torch.bmm(x_spec.transpose(1, 2), x_spec) / n_pix + eye_s

            for _ in range(self.n_iter):
                grid = torch.stack(
                    [
                        xx.unsqueeze(0) + dx.view(b, 1, 1) * (2.0 / W),
                        yy.unsqueeze(0) + dy.view(b, 1, 1) * (2.0 / H),
                    ],
                    dim=-1,
                )
                p_warp = F.grid_sample(pan, grid, mode="bicubic", padding_mode="border", align_corners=False)
                p_pad = F.pad(p_warp, (1, 1, 1, 1), mode="replicate")
                gy_hr = 0.5 * (p_pad[:, :, 2:, 1:-1] - p_pad[:, :, :-2, 1:-1])
                gx_hr = 0.5 * (p_pad[:, :, 1:-1, 2:] - p_pad[:, :, 1:-1, :-2])

                p_stack = torch.cat([p_warp, gy_hr, gx_hr], dim=1)
                p_lr_all = F.interpolate(
                    p_stack, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True
                )
                if m > 0:
                    p_lr_all = p_lr_all[:, :, m : h_lr - m, m : w_lr - m]
                p_c = p_lr_all[:, 0:1]
                gy_c = p_lr_all[:, 1:2]
                gx_c = p_lr_all[:, 2:3]

                xty = torch.bmm(x_spec.transpose(1, 2), p_c.flatten(2).transpose(1, 2)) / n_pix
                w_spec = torch.linalg.solve(xtx, xty)
                m_syn = torch.bmm(x_spec, w_spec).transpose(1, 2).reshape(b, 1, hc, wc)

                res = (m_syn - p_c).flatten(2).transpose(1, 2)  # (B, N, 1)
                jac = torch.stack([gy_c.flatten(1), gx_c.flatten(1)], dim=-1)  # (B, N, 2)
                jtj = torch.bmm(jac.transpose(1, 2), jac) / n_pix + eye_j
                jtr = torch.bmm(jac.transpose(1, 2), res) / n_pix
                delta = torch.linalg.solve(jtj, jtr).squeeze(-1)

                dy = (dy + delta[:, 0]).clamp(-self.max_shift, self.max_shift)
                dx = (dx + delta[:, 1]).clamp(-self.max_shift, self.max_shift)

            final_grid = torch.stack(
                [
                    xx.unsqueeze(0) + dx.view(b, 1, 1) * (2.0 / W),
                    yy.unsqueeze(0) + dy.view(b, 1, 1) * (2.0 / H),
                ],
                dim=-1,
            )

        return F.grid_sample(pan, final_grid, mode="bicubic", padding_mode="border", align_corners=False)


class DifferentiablePanBase(nn.Module):
    """End-to-end differentiable, resolution-agnostic 5x5 physics-guided PanBase."""

    def __init__(self, num_bands: int = 4, reg_window: int = 5):
        super().__init__()
        self.num_bands = num_bands
        self.reg_window = reg_window
        init_gains = torch.zeros(num_bands, 3, 3)
        init_gains[:, 2, :] = 1.0
        self.gains = nn.Parameter(init_gains)  # (4, 3, 3)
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

    def forward(self, lms: torch.Tensor, bms: torch.Tensor, pan_aligned: torch.Tensor):
        h_lr, w_lr = lms.shape[-2:]
        H, W = pan_aligned.shape[-2:]

        pan_lr = F.interpolate(
            pan_aligned, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True
        )
        pan_lp = F.interpolate(pan_lr, size=(H, W), mode="bicubic", align_corners=False)
        d = pan_aligned - pan_lp  # (B, 1, H, W)

        # 1. Additive detail
        r1 = d.expand(-1, self.num_bands, -1, -1)
        # 2. Multiplicative (Brovey intensity ratio)
        ratio = (bms / pan_lp.clamp(min=1e-2)).clamp(0.0, 4.0)
        r2 = ratio * d
        # 3. Local regression (GLP-CBD cov/var on native LMS grid)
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


class WaveletSubbandFusion(nn.Module):
    """Sign- & D4-axis-equivariant directional high-frequency fusion at one Haar scale.

    - Shared weights across LH and HL subbands (exact symmetry under 90-degree rotation).
    - Magnitude gate (1 + tanh(gate(|pan_h|, |e_pan_h|))): even function, flip-invariant.
    - Isotropic spectral-context-modulated signed injection: ctx(ll) * proj_signed(pan_h, e_pan_h)
      with zero-bias linear proj_signed -> odd function, exact sign equivariance, and
      enables spatially-varying positive/negative band-to-PAN edge correlations (e.g. NIR).
    """

    def __init__(self, channels: int):
        super().__init__()
        # Isotropic spectral-material context map from LL (same material sign across orientations)
        self.ctx_net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.Tanh(),
        )
        # Depthwise spatial filter (shared for LH/HL, separate for HH)
        self.ax_dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dg_dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)

        # Even magnitude gate on [|pan_sub|, |epan_sub|] -> channels
        self.ax_mag = nn.Conv2d(2, channels, 1)
        self.dg_mag = nn.Conv2d(2, channels, 1)
        nn.init.zeros_(self.ax_mag.weight)
        nn.init.zeros_(self.ax_mag.bias)
        nn.init.zeros_(self.dg_mag.weight)
        nn.init.zeros_(self.dg_mag.bias)

        # Odd signed detail projection on [pan_sub, epan_sub] -> channels (bias=False!)
        self.ax_sig = nn.Conv2d(2, channels, 1, bias=False)
        self.dg_sig = nn.Conv2d(2, channels, 1, bias=False)

        # Shared channel mixing across all 3 high-frequency subbands (1 fused batch-stacked call!)
        self.hi_pw = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        pan_h: tuple,
        epan_h: tuple,
    ):
        p_lh, p_hl, p_hh = pan_h
        ep_lh, ep_hl, ep_hh = epan_h

        ctx = self.ctx_net(ll)

        s_ax = torch.cat([torch.cat([p_lh, ep_lh], dim=1), torch.cat([p_hl, ep_hl], dim=1)], dim=0)
        x_ax = torch.cat([lh, hl], dim=0)
        ctx2 = torch.cat([ctx, ctx], dim=0)
        ax_m = self.ax_dw(x_ax) * (1.0 + torch.tanh(self.ax_mag(s_ax.abs()))) + ctx2 * self.ax_sig(s_ax)

        s_hh = torch.cat([p_hh, ep_hh], dim=1)
        hh_m = self.dg_dw(hh) * (1.0 + torch.tanh(self.dg_mag(s_hh.abs()))) + ctx * self.dg_sig(s_hh)

        # Single fused 1x1 channel mixing across LH, HL, HH
        all_o = self.hi_pw(torch.cat([ax_m, hh_m], dim=0))
        lh_o, hl_o, hh_o = all_o.chunk(3, dim=0)
        return lh_o, hl_o, hh_o


class WaveletContextPANBranch(nn.Module):
    """2-Level Exact Haar Wavelet branch with closed-loop context-modulated signed fusion."""

    def __init__(self, channels: int):
        super().__init__()
        self.l1_hi = WaveletSubbandFusion(channels)
        self.l2_hi = WaveletSubbandFusion(channels)
        # 5x5 depthwise at 1/4x -> 20x20 translation- & D4-equivariant receptive field
        self.l2_ll_dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.l2_ll_pw = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.l1_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.2)
        self.l2_scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.2)

    def forward(
        self,
        x: torch.Tensor,
        pan_h1: tuple,
        pan_h2: tuple,
        epan_h1: tuple,
        epan_h2: tuple,
    ) -> torch.Tensor:
        ll1, lh1, hl1, hh1 = haar_dwt2d(x)
        lh1_o, hl1_o, hh1_o = self.l1_hi(ll1, lh1, hl1, hh1, pan_h1, epan_h1)

        ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)
        ll2_o = self.l2_ll_pw(self.l2_ll_dw(ll2))
        lh2_o, hl2_o, hh2_o = self.l2_hi(ll2, lh2, hl2, hh2, pan_h2, epan_h2)

        ll1_o = ll1 + haar_idwt2d(ll2_o, lh2_o, hl2_o, hh2_o) * self.l2_scale
        return haar_idwt2d(ll1_o, lh1_o, hl1_o, hh1_o) * self.l1_scale


class WaveletContextGateBlock(nn.Module):
    """Full-resolution Spectral-Spatial Block combining Local SimpleGate,
    Closed-Loop Context-Modulated 2-Level Haar Wavelet Branch, SCA, and Gated FFN."""

    def __init__(self, dim: int, ffn_expand: int = 2):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1)
        self.dw1 = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.wt_branch = WaveletContextPANBranch(dim)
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

    def forward(
        self,
        x: torch.Tensor,
        pan_h1: tuple,
        pan_h2: tuple,
        epan_h1: tuple,
        epan_h2: tuple,
    ) -> torch.Tensor:
        xn = self.norm1(x)
        l1, l2 = self.dw1(self.pw1(xn)).chunk(2, dim=1)
        h = l1 * l2 + self.wt_branch(xn, pan_h1, pan_h2, epan_h1, epan_h2)
        h = h * self.sca(h)
        x = x + self.pw2(h) * self.beta

        f1, f2 = self.ffn_dw(self.ffn_in(self.norm2(x))).chunk(2, dim=1)
        x = x + self.ffn_out(F.gelu(f1) * f2) * self.gamma
        return x


class AlignedWaveletUnfoldNet(nn.Module):
    """Sub-Pixel Aligned Closed-Loop Context-Modulated Wavelet Deep Unfolding Network."""

    def __init__(self, num_stages: int = 4, dim: int = 64, pan_dim: int = 24, num_blocks: int = 3):
        super().__init__()
        self.num_stages = num_stages
        self.dim = dim

        # 1. Zero-parameter D4-equivariant sub-pixel PAN-to-MS aligner
        self.pan_align = SubPixelPanAlign(n_iter=4, max_shift=1.0)

        # 2. Differentiable Physics-Guided PanBase on aligned PAN
        self.pan_base = DifferentiablePanBase(num_bands=4, reg_window=5)

        # 3. Static High-Res PAN Feature Extractor (sees aligned PAN, raw-to-aligned diff, d, pan_hp2)
        self.pan_stem = nn.Sequential(
            nn.Conv2d(4, pan_dim, 3, padding=1, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(pan_dim, pan_dim, 3, padding=1, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(pan_dim, pan_dim, 3, padding=1, padding_mode="reflect"),
        )

        # 4. Phase-Exact, Border-Clean Physical Operators
        # Centered 8x8 stride-4 reflect conv aligned exactly to (4i + 1.5), zero-init, zero-bias
        self.down_res = nn.Conv2d(
            4, 4, kernel_size=8, stride=4, padding=2, padding_mode="reflect", groups=4, bias=False
        )
        nn.init.zeros_(self.down_res.weight)

        self.spec_resp_1x1 = nn.Conv2d(4, 1, kernel_size=1)
        nn.init.constant_(self.spec_resp_1x1.weight, 0.25)
        nn.init.zeros_(self.spec_resp_1x1.bias)
        self.spec_resp_local = nn.Conv2d(4, 1, kernel_size=3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.spec_resp_local.weight)
        nn.init.zeros_(self.spec_resp_local.bias)

        # Lightweight spatial/PAN adjoint operator R^T(e_pan)
        self.spec_adj = nn.Conv2d(1, 4, kernel_size=1, bias=False)
        nn.init.constant_(self.spec_adj.weight, 0.25)

        # 5. Initial Memory State Encoder
        # Inputs: s(4), bms(4), pan_aligned(1), d(1), beta_hr(4), pan_feat(pan_dim)
        self.mem_init = nn.Conv2d(14 + pan_dim, dim, kernel_size=3, padding=1, padding_mode="reflect")

        # 6. Shared Stage Input Projection & Shared Proximal Prior Backbone
        # Per-stage input: z(4), e_spec(4), e_pan(1), d(1), pan_feat(pan_dim) -> dim
        self.stage_in_proj = nn.Sequential(
            nn.Conv2d(10 + pan_dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        )
        self.prox_blocks = nn.ModuleList(
            [WaveletContextGateBlock(dim, ffn_expand=2) for _ in range(num_blocks)]
        )
        self.out_head = nn.Sequential(
            LayerNorm2d(dim),
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.GELU(),
            nn.Conv2d(dim // 2, 4, kernel_size=3, padding=1, padding_mode="reflect"),
        )
        nn.init.normal_(self.out_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.out_head[-1].bias)

        # 7. Per-Stage Lightweight Conditioning & Dual-DC Step Sizes
        self.film_gamma = nn.Parameter(torch.zeros(num_stages, 1, dim, 1, 1))
        self.film_beta = nn.Parameter(torch.zeros(num_stages, 1, dim, 1, 1))
        eta_spec_init = torch.ones(num_stages, 1, 4, 1, 1) * 0.25
        eta_spec_init[0] = 0.0  # Do not fight PanBase's Step-0 spectral projection
        self.eta_spec = nn.Parameter(eta_spec_init)
        self.eta_pan = nn.Parameter(torch.zeros(num_stages, 1, 4, 1, 1))
        self.step_x = nn.Parameter(torch.ones(num_stages, 1, 4, 1, 1) * 0.25)
        self.alpha_final = nn.Parameter(torch.ones(1, 4, 1, 1) * 0.5)

    def _spectral_down(self, x: torch.Tensor, h_lr: int, w_lr: int) -> torch.Tensor:
        return F.interpolate(
            x, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True
        ) + self.down_res(x)

    def _spectral_response(self, x: torch.Tensor) -> torch.Tensor:
        return self.spec_resp_1x1(x) + self.spec_resp_local(x)

    @staticmethod
    def _dwt_2level_high(img: torch.Tensor):
        ll1, lh1, hl1, hh1 = haar_dwt2d(img)
        _, lh2, hl2, hh2 = haar_dwt2d(ll1)
        return (lh1, hl1, hh1), (lh2, hl2, hh2)

    def forward(self, lms: torch.Tensor, bms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        h_lr, w_lr = lms.shape[-2:]
        H, W = pan.shape[-2:]

        # Step 0a: Zero-parameter D4-equivariant sub-pixel PAN-to-MS alignment
        pan_a = self.pan_align(lms, pan)

        # Step 0b: Physics-guided Differentiable PanBase on aligned PAN
        x, d, beta_hr = self.pan_base(lms, bms, pan_a)

        # Static aligned PAN spatial & directional Haar wavelet features
        pan_lp2 = F.interpolate(
            F.interpolate(pan_a, size=(H // 2, W // 2), mode="area"),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
        pan_hp2 = pan_a - pan_lp2
        pan_feat = self.pan_stem(torch.cat([pan_a, pan_a - pan, d, pan_hp2], dim=1))
        pan_h1, pan_h2 = self._dwt_2level_high(pan_a)

        # Persistent cross-stage hidden memory state H^(0)
        h = self.mem_init(torch.cat([x, bms, pan_a, d, beta_hr, pan_feat], dim=1))

        # K-Stage Closed-Loop Dual-DC Deep Unfolding
        for k in range(self.num_stages):
            # (a) Spectral DC step
            x_lr = self._spectral_down(x, h_lr, w_lr)
            e_spec = F.interpolate(lms - x_lr, size=(H, W), mode="bicubic", align_corners=False)
            z1 = x + self.eta_spec[k] * e_spec

            # (b) Spatial/PAN residual & lightweight adjoint DC step
            e_pan = pan_a - self._spectral_response(z1)
            z = z1 + self.eta_pan[k] * self.spec_adj(e_pan)

            # Closed-loop directional Haar wavelet residual of e_pan
            epan_h1, epan_h2 = self._dwt_2level_high(e_pan)

            # (c) Cross-stage memory update + stage FiLM
            h = h + self.stage_in_proj(torch.cat([z, e_spec, e_pan, d, pan_feat], dim=1))
            h = h * (1.0 + self.film_gamma[k]) + self.film_beta[k]

            # (d) Weight-shared closed-loop context-modulated wavelet proximal prior
            for blk in self.prox_blocks:
                h = blk(h, pan_h1, pan_h2, epan_h1, epan_h2)

            # (e) Residual estimate update
            x = z + self.step_x[k] * self.out_head(h)

        # Final soft observation-consistent spectral projection
        x_lr_f = self._spectral_down(x, h_lr, w_lr)
        x = x + self.alpha_final * F.interpolate(lms - x_lr_f, size=(H, W), mode="bicubic", align_corners=False)
        return x


def build():
    return AlignedWaveletUnfoldNet(num_stages=4, dim=64, pan_dim=24, num_blocks=3)
