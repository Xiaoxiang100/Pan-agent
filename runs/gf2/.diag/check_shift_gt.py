import time
t0 = time.time()
import torch, torch.nn.functional as F, numpy as np
from pathlib import Path
from models.awunet_v2 import SubPixelPanAlign, DifferentiablePanBase
from pan_pipeline import Patches
print(f"Imported in {time.time()-t0:.1f}s", flush=True)

train_ds = Patches(Path("gf2/train128"), 2712)
pb = DifferentiablePanBase(4, 5).cuda().eval()
al_1 = SubPixelPanAlign(n_iter=4, max_shift=1.0).cuda().eval()
al_25 = SubPixelPanAlign(n_iter=6, max_shift=2.5).cuda().eval()

# Also measure GT-oracle shift (against HR ms) vs unsupervised SubPixelPanAlign shift on 100 train samples
def run_align_with_shift(al, lms, pan):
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
    for _ in range(al.n_iter):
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
        dy = (dy + delta[:, 0]).clamp(-al.max_shift, al.max_shift)
        dx = (dx + delta[:, 1]).clamp(-al.max_shift, al.max_shift)
    final_grid = torch.stack([xx.unsqueeze(0) + dx.view(b,1,1)*(2.0/W), yy.unsqueeze(0) + dy.view(b,1,1)*(2.0/H)], dim=-1)
    return F.grid_sample(pan, final_grid, mode="bicubic", padding_mode="border", align_corners=False), dy.item(), dx.item()

idxs = np.linspace(0, len(train_ds)-1, 150, dtype=int)
psnr_raw, psnr_1, psnr_25 = [], [], []
dy_25, dx_25 = [], []
gt_gt1_diffs = []
with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, _ = train_ds[int(i)]
        ms, lms, pan, bms = [t.unsqueeze(0).cuda() for t in (ms, lms, pan, bms)]
        xr, _, _ = pb(lms, bms, pan)
        p1, d1y, d1x = run_align_with_shift(al_1, lms, pan)
        p25, d25y, d25x = run_align_with_shift(al_25, lms, pan)
        x1, _, _ = pb(lms, bms, p1)
        x25, _, _ = pb(lms, bms, p25)
        pr = -10*np.log10(max((xr-ms).pow(2).mean().item(), 1e-12))
        p1v = -10*np.log10(max((x1-ms).pow(2).mean().item(), 1e-12))
        p25v = -10*np.log10(max((x25-ms).pow(2).mean().item(), 1e-12))
        psnr_raw.append(pr); psnr_1.append(p1v); psnr_25.append(p25v)
        dy_25.append(d25y); dx_25.append(d25x)
        if abs(d25y) > 1.0 or abs(d25x) > 1.0:
            gt_gt1_diffs.append((d25y, d25x, p1v, p25v, p25v - p1v))

dy_25 = np.array(dy_25); dx_25 = np.array(dx_25)
print(f"N=150 GF2 train128 samples:")
print(f"  frac(|dy|>1.0)={np.mean(np.abs(dy_25)>1.0)*100:.1f}%, frac(|dx|>1.0)={np.mean(np.abs(dx_25)>1.0)*100:.1f}%, frac(either>1.0)={len(gt_gt1_diffs)/150*100:.1f}%")
print(f"  PanBase raw:        {np.mean(psnr_raw):.4f} dB")
print(f"  PanBase max_s=1.0:  {np.mean(psnr_1):.4f} dB (vs raw: {np.mean(psnr_1)-np.mean(psnr_raw):+.4f})")
print(f"  PanBase max_s=2.5:  {np.mean(psnr_25):.4f} dB (vs 1.0: {np.mean(psnr_25)-np.mean(psnr_1):+.4f})")
if gt_gt1_diffs:
    diffs = [x[4] for x in gt_gt1_diffs]
    print(f"  On |shift|>1.0 subset (n={len(diffs)}): mean delta(2.5 vs 1.0)={np.mean(diffs):+.4f} dB, median={np.median(diffs):+.4f}, frac improved={np.mean(np.array(diffs)>0)*100:.1f}%")
    print(f"  Sample |shift|>1.0 cases (dy, dx, psnr_1.0, psnr_2.5, delta):")
    for row in gt_gt1_diffs[:8]:
        print(f"    dy={row[0]:+.3f}, dx={row[1]:+.3f}, p1={row[2]:.3f}, p25={row[3]:.3f}, diff={row[4]:+.3f}")
print("DONE", flush=True)
