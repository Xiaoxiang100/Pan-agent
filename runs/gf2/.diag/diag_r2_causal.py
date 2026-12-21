import time
t0 = time.time()
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from models.awunet_v2 import build, training_loss as v2_loss
from pan_pipeline import Patches, load_checkpoint

print(f"Imports done in {time.time()-t0:.1f}s", flush=True)
device = torch.device("cuda:0")

# A. Check WV2 r2_exp03_awunet_v2_d4 learned params & stage-by-stage & border
print("\n=== A. WV2 r2_exp03_awunet_v2_d4 AUTOPSY ===", flush=True)
m_wv2 = build().to(device).eval()
ckpt = load_checkpoint(m_wv2, Path("runs/r2_exp03_awunet_v2_d4/checkpoints/bestPSNR.pth"))
print(f"Loaded WV2 bestPSNR epoch={ckpt['epoch']}", flush=True)
print("WV2 eta_spec:\n", m_wv2.eta_spec.detach().cpu().view(4, 4).round(decimals=3).numpy())
print("WV2 eta_pan:\n", m_wv2.eta_pan.detach().cpu().view(4, 4).round(decimals=3).numpy())
print("WV2 step_x:\n", m_wv2.step_x.detach().cpu().view(4, 4).round(decimals=3).numpy())
print("WV2 alpha_final:", m_wv2.alpha_final.detach().cpu().view(4).round(decimals=3).numpy())
print("WV2 pan_base.alpha_proj:", m_wv2.pan_base.alpha_proj.detach().cpu().view(4).round(decimals=3).numpy())
print("WV2 spec_adj:", m_wv2.spec_adj.weight.detach().cpu().view(4).round(decimals=3).numpy())
print("WV2 down_res sum:", m_wv2.down_res.weight.detach().cpu().sum(dim=(1,2,3)).numpy().round(4))

wv2_ds = Patches(Path("wv2/train128"), 760)
idxs = np.linspace(0, len(wv2_ds)-1, 80, dtype=int)
st_p = {k: [] for k in ["bms", "panbase", "st0", "st1", "st2", "st3", "final"]}
yy, xx = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
dist = torch.minimum(torch.minimum(yy, 127 - yy), torch.minimum(xx, 127 - xx))
r0_mse, in_mse = [], []

with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, _ = wv2_ds[int(i)]
        ms, lms, pan, bms = [t.unsqueeze(0).to(device) for t in (ms, lms, pan, bms)]
        h_lr, w_lr = lms.shape[-2:]
        H, W = pan.shape[-2:]
        p_fn = lambda pr: -10.0 * np.log10(max((pr - ms).pow(2).mean().item(), 1e-12))
        st_p["bms"].append(p_fn(bms))
        pan_a = m_wv2.pan_align(lms, pan)
        x, d, beta_hr = m_wv2.pan_base(lms, bms, pan_a)
        st_p["panbase"].append(p_fn(x))
        pan_lp2 = F.interpolate(F.interpolate(pan_a, size=(H//2, W//2), mode="area"), size=(H, W), mode="bilinear", align_corners=False)
        pan_feat = m_wv2.pan_stem(torch.cat([pan_a, pan_a - pan, d, pan_a - pan_lp2], dim=1))
        pan_h1, pan_h2 = m_wv2._dwt_2level_high(pan_a)
        h = m_wv2.mem_init(torch.cat([x, bms, pan_a, d, beta_hr, pan_feat], dim=1))
        for k in range(4):
            x_lr = m_wv2._spectral_down(x, h_lr, w_lr)
            e_spec = F.interpolate(lms - x_lr, size=(H, W), mode="bicubic", align_corners=False)
            z1 = x + m_wv2.eta_spec[k] * e_spec
            e_pan = pan_a - m_wv2._spectral_response(z1)
            z = z1 + m_wv2.eta_pan[k] * m_wv2.spec_adj(e_pan)
            epan_h1, epan_h2 = m_wv2._dwt_2level_high(e_pan)
            s_1x = torch.cat([d, e_pan], dim=1)
            h = h + m_wv2.stage_in_proj(torch.cat([z, e_spec, e_pan, d, pan_feat], dim=1))
            h = h * (1.0 + m_wv2.film_gamma[k]) + m_wv2.film_beta[k]
            for blk in m_wv2.prox_blocks:
                h = blk(h, s_1x, pan_h1, pan_h2, epan_h1, epan_h2)
            x = z + m_wv2.step_x[k] * m_wv2.out_head(h)
            st_p[f"st{k}"].append(p_fn(x))
        x = x + m_wv2.alpha_final * F.interpolate(lms - m_wv2._spectral_down(x, h_lr, w_lr), size=(H, W), mode="bicubic", align_corners=False)
        st_p["final"].append(p_fn(x))
        diff = x - ms
        r0_mse.append(diff[:, :, dist == 0].pow(2).mean().item())
        in_mse.append(diff[:, :, dist >= 8].pow(2).mean().item())

for k in ["bms", "panbase", "st0", "st1", "st2", "st3", "final"]:
    print(f"  WV2 {k:10s}: {np.mean(st_p[k]):.4f} dB", flush=True)
print(f"  WV2 r0_1: {-10*np.log10(np.mean(r0_mse)):.3f} dB vs inner: {-10*np.log10(np.mean(in_mse)):.3f} dB", flush=True)

# B. Benchmark reflect-padded depthwise conv speed on CUDA
print("\n=== B. REFLECT PADDING SPEED BENCHMARK ===", flush=True)
def set_reflect(mod):
    for m in mod.modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size != (1, 1):
            m.padding_mode = "reflect"

lms_b = torch.randn(4, 4, 32, 32, device=device)
bms_b = torch.randn(4, 4, 128, 128, device=device)
pan_b = torch.randn(4, 1, 128, 128, device=device)
gt_b = torch.randn(4, 4, 128, 128, device=device)

for label, use_reflect, n_it in [("orig_zeros_n4", False, 4), ("reflect_n6", True, 6)]:
    m = build().to(device).train()
    m.pan_align.n_iter = n_it
    if use_reflect:
        set_reflect(m)
    for _ in range(3):
        out = m(lms_b, bms_b, pan_b)
        F.l1_loss(out, gt_b).backward()
        m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ts = time.time()
    for _ in range(20):
        out = m(lms_b, bms_b, pan_b)
        F.l1_loss(out, gt_b).backward()
        m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"  {label:16s}: {(time.time()-ts)/20*1000:.2f} ms/iter (peak={torch.cuda.max_memory_allocated()/2**20:.0f} MiB)", flush=True)

# C. Check GF2 gf2_exp01 last.pth vs bestPSNR.pth on train128 (N=100) + inspect GF2 train128 PanBase with reflect grid_sample
print("\n=== C. GF2 PANBASE ALIGNMENT PADDING COMPARISON (N=150 train128) ===", flush=True)
gf2_ds = Patches(Path("gf2/train128"), 2712)
g_idxs = np.linspace(0, len(gf2_ds)-1, 150, dtype=int)
from models.awunet_v2 import SubPixelPanAlign, DifferentiablePanBase
pb = DifferentiablePanBase().to(device).eval()

for pad_mode in ["border", "reflection"]:
    for max_s, n_it in [(1.0, 4), (2.5, 6)]:
        psnrs, r0s = [], []
        aligner = SubPixelPanAlign(n_iter=n_it, max_shift=max_s).to(device).eval()
        with torch.no_grad():
            for i in g_idxs:
                ms, lms, pan, bms, _ = gf2_ds[int(i)]
                ms, lms, pan, bms = [t.unsqueeze(0).to(device) for t in (ms, lms, pan, bms)]
                # compute shift
                b, c, h_lr, w_lr = lms.shape
                H, W = pan.shape[-2:]
                yy_g = (torch.arange(H, device=device) + 0.5) * (2.0 / H) - 1.0
                xx_g = (torch.arange(W, device=device) + 0.5) * (2.0 / W) - 1.0
                yy_g, xx_g = torch.meshgrid(yy_g, xx_g, indexing="ij")
                dy = torch.zeros(b, device=device); dx = torch.zeros(b, device=device)
                lms_c = lms[:, :, 1:-1, 1:-1]
                hc, wc = lms_c.shape[-2:]; n_pix = float(hc * wc)
                x_spec = torch.cat([lms_c, torch.ones_like(lms_c[:, :1])], dim=1).flatten(2).transpose(1, 2)
                xtx = torch.bmm(x_spec.transpose(1, 2), x_spec) / n_pix + 1e-6 * torch.eye(c+1, device=device).unsqueeze(0)
                eye_j = 5e-6 * torch.eye(2, device=device).unsqueeze(0)
                for _ in range(n_it):
                    grid = torch.stack([xx_g.unsqueeze(0)+dx.view(b,1,1)*(2.0/W), yy_g.unsqueeze(0)+dy.view(b,1,1)*(2.0/H)], dim=-1)
                    pw = F.grid_sample(pan, grid, mode="bicubic", padding_mode=pad_mode, align_corners=False)
                    pp = F.pad(pw, (1,1,1,1), mode="replicate")
                    gy = 0.5*(pp[:,:,2:,1:-1]-pp[:,:,:-2,1:-1]); gx = 0.5*(pp[:,:,1:-1,2:]-pp[:,:,1:-1,:-2])
                    plr = F.interpolate(torch.cat([pw,gy,gx], dim=1), size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True)[:,:,1:-1,1:-1]
                    pc, gyc, gxc = plr[:,0:1], plr[:,1:2], plr[:,2:3]
                    ws = torch.linalg.solve(xtx, torch.bmm(x_spec.transpose(1,2), pc.flatten(2).transpose(1,2))/n_pix)
                    msyn = torch.bmm(x_spec, ws).transpose(1,2).reshape(b,1,hc,wc)
                    res = (msyn - pc).flatten(2).transpose(1,2)
                    jac = torch.stack([gyc.flatten(1), gxc.flatten(1)], dim=-1)
                    delta = torch.linalg.solve(torch.bmm(jac.transpose(1,2), jac)/n_pix + eye_j, torch.bmm(jac.transpose(1,2), res)/n_pix).squeeze(-1)
                    dy = (dy + delta[:,0]).clamp(-max_s, max_s)
                    dx = (dx + delta[:,1]).clamp(-max_s, max_s)
                fgrid = torch.stack([xx_g.unsqueeze(0)+dx.view(b,1,1)*(2.0/W), yy_g.unsqueeze(0)+dy.view(b,1,1)*(2.0/H)], dim=-1)
                pa = F.grid_sample(pan, fgrid, mode="bicubic", padding_mode=pad_mode, align_corners=False)
                x_pb, _, _ = pb(lms, bms, pa)
                diff = x_pb - ms
                psnrs.append(-10.0 * np.log10(max(diff.pow(2).mean().item(), 1e-12)))
                r0s.append(diff[:, :, dist <= 1].pow(2).mean().item())
        print(f"  pad={pad_mode:10s} max_s={max_s} n={n_it}: PanBase PSNR={np.mean(psnrs):.4f} dB, border2px={-10*np.log10(np.mean(r0s)):.3f} dB", flush=True)

print("ALL DONE", flush=True)
