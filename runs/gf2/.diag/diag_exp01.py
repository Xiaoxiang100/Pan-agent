import time
t0 = time.time()
import torch, torch.nn.functional as F, numpy as np
from pathlib import Path
from models.awunet_v2 import build, haar_dwt2d
from pan_pipeline import Patches, load_checkpoint
print(f"Imported in {time.time()-t0:.1f}s", flush=True)

model = build().cuda().eval()
ckpt = Path("runs/gf2/gf2_exp01_awunet_v2_d4_300/checkpoints/bestPSNR.pth")
pkt = load_checkpoint(model, ckpt)
print(f"Loaded bestPSNR epoch={pkt['epoch']}", flush=True)

# 1. Inspect learned physics parameters
print("Learned eta_spec:", model.eta_spec.detach().cpu().view(4, 4).round(decimals=3).numpy(), flush=True)
print("Learned eta_pan: ", model.eta_pan.detach().cpu().view(4, 4).round(decimals=3).numpy(), flush=True)
print("Learned step_x:  ", model.step_x.detach().cpu().view(4, 4).round(decimals=3).numpy(), flush=True)
print("Learned alpha_final:", model.alpha_final.detach().cpu().view(4).round(decimals=3).numpy(), flush=True)
print("Learned spec_resp_1x1 w:", model.spec_resp_1x1.weight.detach().cpu().view(4).round(decimals=4).numpy(),
      "b:", model.spec_resp_1x1.bias.detach().cpu().numpy().round(4), flush=True)
print("Learned spec_resp_local mean over bands (3x3):\n",
      model.spec_resp_local.weight.detach().cpu().mean(dim=(0,1)).numpy().round(4), flush=True)

# 2. Helper to estimate true shift (unclamped up to 2.5)
def est_shift(lms, pan, n_iter=6, max_shift=2.5):
    b, c, h_lr, w_lr = lms.shape
    H, W = pan.shape[-2:]
    device, dtype = pan.device, pan.dtype
    m = 1 if min(h_lr, w_lr) >= 16 else 0
    lms_c = lms[:, :, m:h_lr-m, m:w_lr-m] if m > 0 else lms
    hc, wc = lms_c.shape[-2:]
    n_pix = hc * wc
    ones = torch.ones((b, 1, hc, wc), device=device, dtype=dtype)
    x_spec = torch.cat([lms_c, ones], dim=1).flatten(2).transpose(1, 2)
    ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) * (2.0 / H) - 1.0
    xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) * (2.0 / W) - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dy = torch.zeros(b, device=device, dtype=dtype)
    dx = torch.zeros(b, device=device, dtype=dtype)
    eye_s = 1.0e-6 * torch.eye(c + 1, device=device, dtype=dtype).unsqueeze(0)
    eye_j = 5.0e-6 * torch.eye(2, device=device, dtype=dtype).unsqueeze(0)
    xtx = torch.bmm(x_spec.transpose(1, 2), x_spec) / n_pix + eye_s
    for _ in range(n_iter):
        grid = torch.stack([xx.unsqueeze(0) + dx.view(b,1,1)*(2.0/W), yy.unsqueeze(0) + dy.view(b,1,1)*(2.0/H)], dim=-1)
        p_warp = F.grid_sample(pan, grid, mode="bicubic", padding_mode="border", align_corners=False)
        p_pad = F.pad(p_warp, (1, 1, 1, 1), mode="replicate")
        gy_hr = 0.5 * (p_pad[:, :, 2:, 1:-1] - p_pad[:, :, :-2, 1:-1])
        gx_hr = 0.5 * (p_pad[:, :, 1:-1, 2:] - p_pad[:, :, 1:-1, :-2])
        p_lr_all = F.interpolate(torch.cat([p_warp, gy_hr, gx_hr], dim=1), size=(h_lr, w_lr), mode="bicubic", align_corners=False, antialias=True)
        if m > 0:
            p_lr_all = p_lr_all[:, :, m:h_lr-m, m:w_lr-m]
        p_c, gy_c, gx_c = p_lr_all[:, 0:1], p_lr_all[:, 1:2], p_lr_all[:, 2:3]
        xty = torch.bmm(x_spec.transpose(1, 2), p_c.flatten(2).transpose(1, 2)) / n_pix
        w_spec = torch.linalg.solve(xtx, xty)
        m_syn = torch.bmm(x_spec, w_spec).transpose(1, 2).reshape(b, 1, hc, wc)
        res = (m_syn - p_c).flatten(2).transpose(1, 2)
        jac = torch.stack([gy_c.flatten(1), gx_c.flatten(1)], dim=-1)
        jtj = torch.bmm(jac.transpose(1, 2), jac) / n_pix + eye_j
        jtr = torch.bmm(jac.transpose(1, 2), res) / n_pix
        delta = torch.linalg.solve(jtj, jtr).squeeze(-1)
        dy = (dy + delta[:, 0]).clamp(-max_shift, max_shift)
        dx = (dx + delta[:, 1]).clamp(-max_shift, max_shift)
    return dy.item(), dx.item()

# 3. Diagnose on 200 evenly-spaced train128 samples (NOT test128!)
train_ds = Patches(Path("gf2/train128"), 2712)
idxs = np.linspace(0, len(train_ds)-1, 200, dtype=int)

psnr_all, psnr_u8_all, psnr_rot180 = [], [], []
psnr_by_bucket = {"<=0.8": [], "0.8-1.0": [], "1.0-1.3": [], ">1.3": []}
psnr_u8_by_bucket = {"<=0.8": [], "0.8-1.0": [], "1.0-1.3": [], ">1.3": []}
psnr_swap_maxs25 = []
psnr_swap_by_bucket = {"<=0.8": [], "0.8-1.0": [], "1.0-1.3": [], ">1.3": []}
band_mse = np.zeros(4)
freq_mse = np.zeros(3) # LL2, H2, H1
border_mse, inner_mse = [], []
bias_list = []

with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, _ = train_ds[int(i)]
        ms, lms, pan, bms = [t.unsqueeze(0).cuda() for t in (ms, lms, pan, bms)]
        dy, dx = est_shift(lms, pan, n_iter=6, max_shift=2.5)
        s = max(abs(dy), abs(dx))
        bkt = "<=0.8" if s <= 0.8 else ("0.8-1.0" if s <= 1.0 else ("1.0-1.3" if s <= 1.3 else ">1.3"))

        # Original model (max_shift=1.0, n_iter=4)
        model.pan_align.max_shift = 1.0
        model.pan_align.n_iter = 4
        pred = model(lms, bms, pan)
        diff = pred - ms
        mse = diff.pow(2).mean().item()
        p_f = -10 * np.log10(max(mse, 1e-12))
        pred_u8 = np.uint8(pred.clamp(0, 1).cpu().numpy() * 255) / 255.0
        ms_u8 = np.uint8(ms.clamp(0, 1).cpu().numpy() * 255) / 255.0
        p_u8 = -10 * np.log10(max(np.mean((pred_u8 - ms_u8)**2), 1e-12))

        psnr_all.append(p_f)
        psnr_u8_all.append(p_u8)
        psnr_by_bucket[bkt].append(p_f)
        psnr_u8_by_bucket[bkt].append(p_u8)
        bias_list.append(diff.mean().item())
        band_mse += diff.pow(2).mean(dim=(0,2,3)).cpu().numpy()

        # Border vs inner (4px)
        border_mask = torch.ones((128, 128), dtype=torch.bool, device="cuda")
        border_mask[4:-4, 4:-4] = False
        border_mse.append(diff[:, :, border_mask].pow(2).mean().item())
        inner_mse.append(diff[:, :, ~border_mask].pow(2).mean().item())

        # Frequency MSE (Haar energy conservation: total = LL2 + H2 + H1)
        ll1, lh1, hl1, hh1 = haar_dwt2d(diff)
        ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)
        e_h1 = (lh1.pow(2).mean() + hl1.pow(2).mean() + hh1.pow(2).mean()).item() / 4.0
        e_h2 = (lh2.pow(2).mean() + hl2.pow(2).mean() + hh2.pow(2).mean()).item() / 16.0
        e_ll2 = ll2.pow(2).mean().item() / 16.0
        freq_mse += np.array([e_ll2, e_h2, e_h1])

        # Test rot180 equivariance on first 40 samples
        if len(psnr_rot180) < 40:
            pred_r = torch.rot90(model(torch.rot90(lms, 2, (-2,-1)), torch.rot90(bms, 2, (-2,-1)), torch.rot90(pan, 2, (-2,-1))), -2, (-2,-1))
            p_r = -10 * np.log10(max((pred_r - ms).pow(2).mean().item(), 1e-12))
            psnr_rot180.append(p_r - p_f)

        # Zero-shot counterfactual: what if we lift max_shift=2.5, n_iter=6 at inference WITHOUT retraining?
        model.pan_align.max_shift = 2.5
        model.pan_align.n_iter = 6
        pred25 = model(lms, bms, pan)
        p25 = -10 * np.log10(max((pred25 - ms).pow(2).mean().item(), 1e-12))
        psnr_swap_maxs25.append(p25)
        psnr_swap_by_bucket[bkt].append(p25)

print(f"\n=== TRAIN128 (N=200) DIAGNOSTICS ===", flush=True)
print(f"Float PSNR: {np.mean(psnr_all):.4f} dB | uint8-trunc PSNR: {np.mean(psnr_u8_all):.4f} dB (gap={np.mean(psnr_u8_all)-np.mean(psnr_all):+.4f} dB)", flush=True)
print(f"Mean pred-gt bias: {np.mean(bias_list):+.6f} (in 1/255 DN: {np.mean(bias_list)*255:+.4f})", flush=True)
print(f"rot180 - id PSNR (n=40): {np.mean(psnr_rot180):+.4f} dB", flush=True)
print(f"Per-band PSNR: {[-10*np.log10(m/200) for m in band_mse]} | MSE share %: {(band_mse/band_mse.sum()*100).round(1)}", flush=True)
print(f"Freq MSE share (LL2, H2, H1) %: {(freq_mse/freq_mse.sum()*100).round(1)}", flush=True)
print(f"Border 4px PSNR: {-10*np.log10(np.mean(border_mse)):.3f} dB vs Inner: {-10*np.log10(np.mean(inner_mse)):.3f} dB (diff={-10*np.log10(np.mean(border_mse))+10*np.log10(np.mean(inner_mse)):+.3f} dB)", flush=True)
print(f"\nBy shift bucket max(|dy|,|dx|):", flush=True)
for bkt in ["<=0.8", "0.8-1.0", "1.0-1.3", ">1.3"]:
    arr = psnr_by_bucket[bkt]
    arr25 = psnr_swap_by_bucket[bkt]
    u8 = psnr_u8_by_bucket[bkt]
    if arr:
        print(f"  {bkt:8s} (n={len(arr):3d}, {len(arr)/2:.1f}%): orig_float={np.mean(arr):.4f}, orig_u8={np.mean(u8):.4f}, zero_shot_maxs25={np.mean(arr25):.4f} (delta={np.mean(arr25)-np.mean(arr):+.4f})", flush=True)
print(f"Overall zero-shot max_shift=2.5 float PSNR: {np.mean(psnr_swap_maxs25):.4f} (delta={np.mean(psnr_swap_maxs25)-np.mean(psnr_all):+.4f} dB)", flush=True)
print("DONE", flush=True)
