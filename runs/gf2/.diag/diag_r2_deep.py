import time
t0 = time.time()
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from models.awunet_v2 import build, haar_dwt2d, SubPixelPanAlign, DifferentiablePanBase
from pan_pipeline import Patches, load_checkpoint

print(f"Imports done in {time.time()-t0:.1f}s", flush=True)
device = torch.device("cuda:0")
model = build().to(device).eval()
ckpt = load_checkpoint(model, Path("runs/gf2/gf2_exp01_awunet_v2_d4_300/checkpoints/bestPSNR.pth"))
print(f"Loaded bestPSNR epoch={ckpt['epoch']}", flush=True)

# 1. Inspect ALL learned physical parameters
print("\n=== 1. LEARNED PHYSICAL PARAMETERS ===", flush=True)
print("pan_base.alpha_proj:", model.pan_base.alpha_proj.detach().cpu().view(-1).numpy().round(4))
print("pan_base.gains (bands x [r1,r2,r3] x [f1,f2,f3]):")
g = model.pan_base.gains.detach().cpu().numpy().round(3)
for b in range(4):
    print(f"  band {b}: r1={g[b,0]} r2={g[b,1]} r3={g[b,2]}")
print("spec_adj.weight:", model.spec_adj.weight.detach().cpu().view(-1).numpy().round(4))
print("down_res L2 norm per band:", model.down_res.weight.detach().cpu().flatten(1).norm(dim=1).numpy().round(4))
print("down_res sum per band:", model.down_res.weight.detach().cpu().sum(dim=(1,2,3)).numpy().round(4))
for k in range(4):
    print(f"stage {k}: film_gamma std={model.film_gamma[k].std().item():.4f} mean={model.film_gamma[k].mean().item():.4f} | film_beta std={model.film_beta[k].std().item():.4f}")

# 2. Check GF2 train128 inter-band shift (MS band i vs band j) and band-to-PAN shift
train_ds = Patches(Path("gf2/train128"), 2712)
idxs = np.linspace(0, len(train_ds) - 1, 200, dtype=int)

def est_shift_2img(src, ref, n_iter=10, max_shift=3.5, m=4):
    """Estimate (dy, dx) warping src to match ref (both 1-ch HR)."""
    b, _, H, W = ref.shape
    ref_c = ref[:, :, m:H-m, m:W-m]
    hc, wc = ref_c.shape[-2:]
    n_pix = float(hc * wc)
    ones = torch.ones_like(ref_c)
    x_spec = torch.cat([ref_c, ones], dim=1).flatten(2).transpose(1, 2)
    ys = (torch.arange(H, device=ref.device) + 0.5) * (2.0 / H) - 1.0
    xs = (torch.arange(W, device=ref.device) + 0.5) * (2.0 / W) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dy = torch.zeros(b, device=ref.device)
    dx = torch.zeros(b, device=ref.device)
    eye_s = 1e-6 * torch.eye(2, device=ref.device).unsqueeze(0)
    eye_j = 5e-6 * torch.eye(2, device=ref.device).unsqueeze(0)
    xtx = torch.bmm(x_spec.transpose(1, 2), x_spec) / n_pix + eye_s
    for _ in range(n_iter):
        grid = torch.stack([xx.unsqueeze(0) + dx.view(b,1,1)*(2.0/W), yy.unsqueeze(0) + dy.view(b,1,1)*(2.0/H)], dim=-1)
        s_w = F.grid_sample(src, grid, mode="bicubic", padding_mode="border", align_corners=False)
        s_pad = F.pad(s_w, (1, 1, 1, 1), mode="replicate")
        gy = 0.5 * (s_pad[:, :, 2:, 1:-1] - s_pad[:, :, :-2, 1:-1])
        gx = 0.5 * (s_pad[:, :, 1:-1, 2:] - s_pad[:, :, 1:-1, :-2])
        s_c = s_w[:, :, m:H-m, m:W-m]
        gy_c = gy[:, :, m:H-m, m:W-m]
        gx_c = gx[:, :, m:H-m, m:W-m]
        xty = torch.bmm(x_spec.transpose(1, 2), s_c.flatten(2).transpose(1, 2)) / n_pix
        w = torch.linalg.solve(xtx, xty)
        r_syn = torch.bmm(x_spec, w).transpose(1, 2).reshape(b, 1, hc, wc)
        res = (r_syn - s_c).flatten(2).transpose(1, 2)
        jac = torch.stack([gy_c.flatten(1), gx_c.flatten(1)], dim=-1)
        jtj = torch.bmm(jac.transpose(1, 2), jac) / n_pix + eye_j
        jtr = torch.bmm(jac.transpose(1, 2), res) / n_pix
        delta = torch.linalg.solve(jtj, jtr).squeeze(-1)
        dy = (dy + delta[:, 0]).clamp(-max_shift, max_shift)
        dx = (dx + delta[:, 1]).clamp(-max_shift, max_shift)
    # Also compute final correlation
    grid = torch.stack([xx.unsqueeze(0) + dx.view(b,1,1)*(2.0/W), yy.unsqueeze(0) + dy.view(b,1,1)*(2.0/H)], dim=-1)
    s_w = F.grid_sample(src, grid, mode="bicubic", padding_mode="border", align_corners=False)
    s_c = s_w[:, :, m:H-m, m:W-m].flatten()
    r_c = ref_c.flatten()
    corr = torch.corrcoef(torch.stack([s_c, r_c]))[0, 1].item()
    return dy.item(), dx.item(), corr

print("\n=== 2. INTER-BAND SHIFT ON GF2 TRAIN128 (N=50) ===", flush=True)
with torch.no_grad():
    for pair in [(0,1), (1,2), (0,2), (0,3), (1,3), (2,3)]:
        dys, dxs, corrs = [], [], []
        for i in idxs[:50]:
            ms, lms, pan, bms, _ = train_ds[int(i)]
            ms = ms.unsqueeze(0).to(device)
            dy, dx, c = est_shift_2img(ms[:, pair[0]:pair[0]+1], ms[:, pair[1]:pair[1]+1])
            dys.append(dy); dxs.append(dx); corrs.append(c)
        print(f"  Band {pair[0]} -> Band {pair[1]}: dy={np.mean(dys):+.4f}±{np.std(dys):.4f}, dx={np.mean(dxs):+.4f}±{np.std(dxs):.4f}, corr={np.mean(corrs):.4f}", flush=True)

    # Check high-pass band-to-PAN correlation & shift
    for b_i in range(4):
        dys, dxs, corrs = [], [], []
        for i in idxs[:50]:
            ms, lms, pan, bms, _ = train_ds[int(i)]
            ms = ms.unsqueeze(0).to(device); pan = pan.unsqueeze(0).to(device)
            # High-pass both so low-freq doesn't confuse shift
            ms_hp = ms[:, b_i:b_i+1] - F.avg_pool2d(F.pad(ms[:, b_i:b_i+1], (2,2,2,2), mode="reflect"), 5, 1)
            pan_hp = pan - F.avg_pool2d(F.pad(pan, (2,2,2,2), mode="reflect"), 5, 1)
            dy, dx, c = est_shift_2img(pan_hp, ms_hp)
            dys.append(dy); dxs.append(dx); corrs.append(c)
        print(f"  PAN_hp -> Band {b_i}_hp: dy={np.mean(dys):+.4f}±{np.std(dys):.4f}, dx={np.mean(dxs):+.4f}±{np.std(dxs):.4f}, corr={np.mean(corrs):.4f}", flush=True)

# 3. Stage-by-stage progression + spatial border profile + error tail + per-image distribution
print("\n=== 3. STAGE-BY-STAGE, BORDER PROFILE, ERROR TAIL (N=200 train128) ===", flush=True)
stage_psnrs = {k: [] for k in ["bms", "panbase", "st0", "st1", "st2", "st3", "final", "u8_trunc", "u8_round"]}
ring_mse = {"r0_1": [], "r1_2": [], "r2_4": [], "r4_8": [], "inner": []}
rmse_over_mae = []
per_img = []

# Precompute ring masks
yy, xx = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
dist = torch.minimum(torch.minimum(yy, 127 - yy), torch.minimum(xx, 127 - xx))
masks = {
    "r0_1": dist == 0,
    "r1_2": dist == 1,
    "r2_4": (dist >= 2) & (dist < 4),
    "r4_8": (dist >= 4) & (dist < 8),
    "inner": dist >= 8,
}

align25 = SubPixelPanAlign(n_iter=6, max_shift=2.5).to(device)

with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, name = train_ds[int(i)]
        ms, lms, pan, bms = [t.unsqueeze(0).to(device) for t in (ms, lms, pan, bms)]
        h_lr, w_lr = lms.shape[-2:]
        H, W = pan.shape[-2:]

        def p_fn(pred):
            return -10.0 * np.log10(max((pred - ms).pow(2).mean().item(), 1e-12))

        stage_psnrs["bms"].append(p_fn(bms))
        pan_a = model.pan_align(lms, pan)
        x, d, beta_hr = model.pan_base(lms, bms, pan_a)
        stage_psnrs["panbase"].append(p_fn(x))

        pan_lp2 = F.interpolate(F.interpolate(pan_a, size=(H//2, W//2), mode="area"), size=(H, W), mode="bilinear", align_corners=False)
        pan_hp2 = pan_a - pan_lp2
        pan_feat = model.pan_stem(torch.cat([pan_a, pan_a - pan, d, pan_hp2], dim=1))
        pan_h1, pan_h2 = model._dwt_2level_high(pan_a)
        h = model.mem_init(torch.cat([x, bms, pan_a, d, beta_hr, pan_feat], dim=1))
        for k in range(model.num_stages):
            x_lr = model._spectral_down(x, h_lr, w_lr)
            e_spec = F.interpolate(lms - x_lr, size=(H, W), mode="bicubic", align_corners=False)
            z1 = x + model.eta_spec[k] * e_spec
            e_pan = pan_a - model._spectral_response(z1)
            z = z1 + model.eta_pan[k] * model.spec_adj(e_pan)
            epan_h1, epan_h2 = model._dwt_2level_high(e_pan)
            s_1x = torch.cat([d, e_pan], dim=1)
            h = h + model.stage_in_proj(torch.cat([z, e_spec, e_pan, d, pan_feat], dim=1))
            h = h * (1.0 + model.film_gamma[k]) + model.film_beta[k]
            for blk in model.prox_blocks:
                h = blk(h, s_1x, pan_h1, pan_h2, epan_h1, epan_h2)
            x = z + model.step_x[k] * model.out_head(h)
            stage_psnrs[f"st{k}"].append(p_fn(x))
        x_lr_f = model._spectral_down(x, h_lr, w_lr)
        x = x + model.alpha_final * F.interpolate(lms - x_lr_f, size=(H, W), mode="bicubic", align_corners=False)
        pf = p_fn(x)
        stage_psnrs["final"].append(pf)

        ms_u8 = np.uint8(ms.clamp(0, 1).cpu().numpy() * 255).astype(np.float64)
        pred_f255 = x.clamp(0, 1).cpu().numpy() * 255.0
        p_tr = 20.0 * np.log10(255.0 / np.sqrt(max(np.mean((np.uint8(pred_f255).astype(np.float64) - ms_u8)**2), 1e-12)))
        p_rd = 20.0 * np.log10(255.0 / np.sqrt(max(np.mean((np.round(pred_f255) - ms_u8)**2), 1e-12)))
        stage_psnrs["u8_trunc"].append(p_tr)
        stage_psnrs["u8_round"].append(p_rd)

        diff = x - ms
        for rk, rmask in masks.items():
            ring_mse[rk].append(diff[:, :, rmask].pow(2).mean().item())
        rmse = diff.pow(2).mean().sqrt().item()
        mae = diff.abs().mean().item()
        rmse_over_mae.append(rmse / max(mae, 1e-12))
        per_img.append((pf, p_tr, p_tr - pf, name, diff.pow(2).mean(dim=(0,2,3)).cpu().numpy()))

for k in ["bms", "panbase", "st0", "st1", "st2", "st3", "final", "u8_trunc", "u8_round"]:
    print(f"  {k:10s}: {np.mean(stage_psnrs[k]):.4f} dB", flush=True)

print("\nRing PSNR profile:", flush=True)
for rk in ["r0_1", "r1_2", "r2_4", "r4_8", "inner"]:
    print(f"  {rk:6s}: {-10*np.log10(np.mean(ring_mse[rk])):.3f} dB (mse={np.mean(ring_mse[rk]):.3e})", flush=True)

print(f"\nMean RMSE/MAE ratio: {np.mean(rmse_over_mae):.4f} (Gaussian=1.253, Laplace=1.414)", flush=True)

arr_f = np.array(stage_psnrs["final"])
arr_u = np.array(stage_psnrs["u8_trunc"])
print("Float PSNR percentiles [5,10,25,50,75,90,95]:", np.percentile(arr_f, [5,10,25,50,75,90,95]).round(2))
print("U8    PSNR percentiles [5,10,25,50,75,90,95]:", np.percentile(arr_u, [5,10,25,50,75,90,95]).round(2))
print("Gap (u8-f) percentiles [5,10,25,50,75,90,95]:", np.percentile(arr_u - arr_f, [5,10,25,50,75,90,95]).round(2))

# 4. Component timing breakdown (bs=4)
print("\n=== 4. COMPONENT TIMING (bs=4, fwd+bwd) ===", flush=True)
model.train()
lms_b = torch.randn(4, 4, 32, 32, device=device)
bms_b = torch.randn(4, 4, 128, 128, device=device)
pan_b = torch.randn(4, 1, 128, 128, device=device)
gt_b = torch.randn(4, 4, 128, 128, device=device)

for _ in range(3):
    out = model(lms_b, bms_b, pan_b)
    F.l1_loss(out, gt_b).backward()
    model.zero_grad(set_to_none=True)
torch.cuda.synchronize()

t_start = time.time()
for _ in range(20):
    out = model(lms_b, bms_b, pan_b)
    F.l1_loss(out, gt_b).backward()
    model.zero_grad(set_to_none=True)
torch.cuda.synchronize()
print(f"  Full awunet_v2 fwd+bwd: {(time.time()-t_start)/20*1000:.2f} ms/iter", flush=True)

torch.cuda.synchronize()
t_start = time.time()
for _ in range(20):
    pa = model.pan_align(lms_b, pan_b)
torch.cuda.synchronize()
print(f"  SubPixelPanAlign (n=4): {(time.time()-t_start)/20*1000:.2f} ms/iter", flush=True)

torch.cuda.synchronize()
t_start = time.time()
for _ in range(20):
    x, d, bh = model.pan_base(lms_b, bms_b, pa)
torch.cuda.synchronize()
print(f"  DifferentiablePanBase:  {(time.time()-t_start)/20*1000:.2f} ms/iter", flush=True)

# Also time mmmamba for comparison
from models.mmmamba import build as build_mmm
mmm = build_mmm().to(device).train()
for _ in range(3):
    out = mmm(lms_b, bms_b, pan_b)
    F.l1_loss(out, gt_b).backward()
    mmm.zero_grad(set_to_none=True)
torch.cuda.synchronize()
t_start = time.time()
for _ in range(20):
    out = mmm(lms_b, bms_b, pan_b)
    F.l1_loss(out, gt_b).backward()
    mmm.zero_grad(set_to_none=True)
torch.cuda.synchronize()
print(f"  mmmamba fwd+bwd:        {(time.time()-t_start)/20*1000:.2f} ms/iter", flush=True)
print("ALL DONE", flush=True)
