import time
t0 = time.time()
import torch, torch.nn.functional as F, numpy as np
from pathlib import Path
from models.awunet_v2_s2 import build, haar_dwt2d
from pan_pipeline import Patches, load_checkpoint

print(f"Imports in {time.time()-t0:.1f}s", flush=True)
device = torch.device("cuda:0")
model = build().to(device).eval()
ckpt = load_checkpoint(model, Path("runs/gf2/r2_exp02_l2_v2s2_60/checkpoints/bestPSNR.pth"))
print(f"Loaded bestPSNR epoch={ckpt['epoch']}", flush=True)

print("eta_spec:\n", model.eta_spec.detach().cpu().view(4, 4).round(decimals=3).numpy())
print("eta_pan:\n", model.eta_pan.detach().cpu().view(4, 4).round(decimals=3).numpy())
print("step_x:\n", model.step_x.detach().cpu().view(4, 4).round(decimals=3).numpy())
print("alpha_final:", model.alpha_final.detach().cpu().view(4).round(decimals=3).numpy())
print("pan_base.alpha_proj:", model.pan_base.alpha_proj.detach().cpu().view(4).round(decimals=3).numpy())
print("spec_adj:", model.spec_adj.weight.detach().cpu().view(4).round(decimals=3).numpy())
print("spec_resp_1x1 w:", model.spec_resp_1x1.weight.detach().cpu().view(4).round(decimals=4).numpy(),
      "b:", model.spec_resp_1x1.bias.detach().cpu().numpy().round(4))

train_ds = Patches(Path("gf2/train128"), 2712)
idxs = np.linspace(0, len(train_ds) - 1, 200, dtype=int)

yy, xx = torch.meshgrid(torch.arange(128, device=device), torch.arange(128, device=device), indexing="ij")
dist = torch.minimum(torch.minimum(yy, 127 - yy), torch.minimum(xx, 127 - xx))
masks = {"r0_1": dist == 0, "r1_2": dist == 1, "r2_4": (dist >= 2) & (dist < 4), "inner": dist >= 8}

st_p = {k: [] for k in ["bms", "panbase", "st0", "st1", "st2", "st3", "final", "u8_trunc"]}
ring_mse = {k: [] for k in masks}
band_mse = np.zeros(4)
freq_mse = np.zeros(3)
rmse_mae, biases = [], []
bkt_f = {"<=0.8": [], "0.8-1.0": [], "1.0-1.3": [], ">1.3": []}
bkt_u = {"<=0.8": [], "0.8-1.0": [], "1.0-1.3": [], ">1.3": []}

def est_shift(lms, pan):
    b, c, h_lr, w_lr = lms.shape
    H, W = pan.shape[-2:]
    ys = (torch.arange(H, device=device) + 0.5) * (2.0 / H) - 1.0
    xs = (torch.arange(W, device=device) + 0.5) * (2.0 / W) - 1.0
    yy_g, xx_g = torch.meshgrid(ys, xs, indexing="ij")
    dy = torch.zeros(b, device=device); dx = torch.zeros(b, device=device)
    lms_c = lms[:, :, 1:-1, 1:-1]
    hc, wc = lms_c.shape[-2:]; n_pix = float(hc * wc)
    x_spec = torch.cat([lms_c, torch.ones_like(lms_c[:, :1])], dim=1).flatten(2).transpose(1, 2)
    xtx = torch.bmm(x_spec.transpose(1, 2), x_spec) / n_pix + 1e-6 * torch.eye(c+1, device=device).unsqueeze(0)
    eye_j = 5e-6 * torch.eye(2, device=device).unsqueeze(0)
    for _ in range(6):
        grid = torch.stack([xx_g.unsqueeze(0)+dx.view(b,1,1)*(2.0/W), yy_g.unsqueeze(0)+dy.view(b,1,1)*(2.0/H)], dim=-1)
        pw = F.grid_sample(pan, grid, mode="bicubic", padding_mode="border", align_corners=False)
        pp = F.pad(pw, (1,1,1,1), mode="replicate")
        gy = 0.5*(pp[:,:,2:,1:-1]-pp[:,:,:-2,1:-1]); gx = 0.5*(pp[:,:,1:-1,2:]-pp[:,:,1:-1,:-2])
        plr = F.interpolate(torch.cat([pw,gy,gx], dim=1), size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True)[:,:,1:-1,1:-1]
        pc, gyc, gxc = plr[:,0:1], plr[:,1:2], plr[:,2:3]
        ws = torch.linalg.solve(xtx, torch.bmm(x_spec.transpose(1,2), pc.flatten(2).transpose(1,2))/n_pix)
        msyn = torch.bmm(x_spec, ws).transpose(1,2).reshape(b,1,hc,wc)
        res = (msyn - pc).flatten(2).transpose(1,2)
        jac = torch.stack([gyc.flatten(1), gxc.flatten(1)], dim=-1)
        delta = torch.linalg.solve(torch.bmm(jac.transpose(1,2), jac)/n_pix + eye_j, torch.bmm(jac.transpose(1,2), res)/n_pix).squeeze(-1)
        dy = (dy + delta[:,0]).clamp(-2.5, 2.5); dx = (dx + delta[:,1]).clamp(-2.5, 2.5)
    return dy.item(), dx.item()

with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, _ = train_ds[int(i)]
        ms, lms, pan, bms = [t.unsqueeze(0).to(device) for t in (ms, lms, pan, bms)]
        h_lr, w_lr = lms.shape[-2:]; H, W = pan.shape[-2:]
        p_fn = lambda pr: -10.0 * np.log10(max((pr - ms).pow(2).mean().item(), 1e-12))
        dy, dx = est_shift(lms, pan)
        s = max(abs(dy), abs(dx))
        bkt = "<=0.8" if s <= 0.8 else ("0.8-1.0" if s <= 1.0 else ("1.0-1.3" if s <= 1.3 else ">1.3"))

        st_p["bms"].append(p_fn(bms))
        pan_a = model.pan_align(lms, pan)
        x_phys, d_phys, beta_hr = model.pan_base(lms, bms, pan_a)
        st_p["panbase"].append(p_fn(x_phys))

        mu_ms = lms.mean(dim=(-2, -1), keepdim=True)
        mu_pan = pan_a.mean(dim=(-2, -1), keepdim=True)
        var_ms = (lms - mu_ms).pow(2).mean(dim=(1, 2, 3), keepdim=True)
        var_pan = (pan_a - mu_pan).pow(2).mean(dim=(1, 2, 3), keepdim=True)
        scale = torch.sqrt(0.5 * (var_ms + var_pan) + 1e-5)

        lms_n = (lms - mu_ms) / scale
        bms_n = (bms - mu_ms) / scale
        x = (x_phys - mu_ms) / scale
        pan_n = (pan_a - mu_pan) / scale
        pan_raw_n = (pan - mu_pan) / scale
        d = d_phys / scale

        pan_lp2 = F.interpolate(F.interpolate(pan_n, size=(H//2, W//2), mode="area"), size=(H, W), mode="bilinear", align_corners=False)
        pan_feat = model.pan_stem(torch.cat([pan_n, pan_n - pan_raw_n, d, pan_n - pan_lp2], dim=1))
        pan_h1, pan_h2 = model._dwt_2level_high(pan_n)
        h = model.mem_init(torch.cat([x, bms_n, pan_n, d, beta_hr, pan_feat], dim=1))
        for k in range(4):
            x_lr = model._spectral_down(x, h_lr, w_lr)
            e_spec = F.interpolate(lms_n - x_lr, size=(H, W), mode="bicubic", align_corners=False)
            z1 = x + model.eta_spec[k] * e_spec
            e_pan = pan_n - model._spectral_response(z1)
            z = z1 + model.eta_pan[k] * model.spec_adj(e_pan)
            epan_h1, epan_h2 = model._dwt_2level_high(e_pan)
            e_pan_lp = F.interpolate(F.interpolate(e_pan, size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True), size=(H, W), mode="bicubic", align_corners=False)
            s_1x = torch.cat([d, e_pan - e_pan_lp], dim=1)
            h = h + model.stage_in_proj(torch.cat([z, e_spec, e_pan, d, pan_feat], dim=1))
            h = h * (1.0 + model.film_gamma[k]) + model.film_beta[k]
            for blk in model.prox_blocks:
                h = blk(h, s_1x, pan_h1, pan_h2, epan_h1, epan_h2)
            x = z + model.step_x[k] * model.out_head(h)
            st_p[f"st{k}"].append(p_fn(mu_ms + scale * x))
        x = x + model.alpha_final * F.interpolate(lms_n - model._spectral_down(x, h_lr, w_lr), size=(H, W), mode="bicubic", align_corners=False)
        out = mu_ms + scale * x
        pf = p_fn(out)
        st_p["final"].append(pf)

        ms_u8 = np.uint8(ms.clamp(0, 1).cpu().numpy() * 255).astype(np.float64)
        pred_u8 = np.uint8(out.clamp(0, 1).cpu().numpy() * 255).astype(np.float64)
        pu = 20.0 * np.log10(255.0 / np.sqrt(max(np.mean((pred_u8 - ms_u8)**2), 1e-12)))
        st_p["u8_trunc"].append(pu)
        bkt_f[bkt].append(pf); bkt_u[bkt].append(pu)

        diff = out - ms
        biases.append(diff.mean().item())
        band_mse += diff.pow(2).mean(dim=(0, 2, 3)).cpu().numpy()
        for rk, rmask in masks.items():
            ring_mse[rk].append(diff[:, :, rmask].pow(2).mean().item())
        rmse_mae.append(diff.pow(2).mean().sqrt().item() / max(diff.abs().mean().item(), 1e-12))
        ll1, lh1, hl1, hh1 = haar_dwt2d(diff)
        ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)
        freq_mse += np.array([ll2.pow(2).mean().item()/16.0,
                              (lh2.pow(2).mean()+hl2.pow(2).mean()+hh2.pow(2).mean()).item()/16.0,
                              (lh1.pow(2).mean()+hl1.pow(2).mean()+hh1.pow(2).mean()).item()/4.0])

print("\n=== STAGE-BY-STAGE (N=200 train128) ===", flush=True)
for k in ["bms", "panbase", "st0", "st1", "st2", "st3", "final", "u8_trunc"]:
    print(f"  {k:10s}: {np.mean(st_p[k]):.4f} dB", flush=True)
print(f"Mean bias: {np.mean(biases):+.6f} (DN: {np.mean(biases)*255:+.4f}) | RMSE/MAE: {np.mean(rmse_mae):.4f}", flush=True)
print(f"Per-band PSNR: {[round(-10*np.log10(m/200), 3) for m in band_mse]} | share %: {(band_mse/band_mse.sum()*100).round(1)}", flush=True)
print(f"Freq MSE share (LL2, H2, H1) %: {(freq_mse/freq_mse.sum()*100).round(1)}", flush=True)
print("Ring PSNR:", {rk: round(-10*np.log10(np.mean(ring_mse[rk])), 3) for rk in masks}, flush=True)
print("By shift bucket:", flush=True)
for bkt in ["<=0.8", "0.8-1.0", "1.0-1.3", ">1.3"]:
    print(f"  {bkt:8s} (n={len(bkt_f[bkt]):2d}): float={np.mean(bkt_f[bkt]):.4f} dB, u8={np.mean(bkt_u[bkt]):.4f} dB", flush=True)
print("DONE", flush=True)
