import time
t0 = time.time()
import torch, torch.nn.functional as F, numpy as np
from pathlib import Path
from models.awunet_v2 import SubPixelPanAlign, DifferentiablePanBase
from pan_pipeline import Patches
print(f"Imported in {time.time()-t0:.1f}s", flush=True)

train_ds = Patches(Path("gf2/train128"), 2712)

def est_shift_lr(lms, pan, n_iter=6, max_shift=3.0):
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

def est_shift_hr_oracle(ms_hr, pan, n_iter=10, max_shift=3.5):
    """Oracle shift using HR ms (joint 4-band or single-band)."""
    b, c, H, W = ms_hr.shape
    device, dtype = pan.device, pan.dtype
    m = 4
    ms_c = ms_hr[:, :, m:H-m, m:W-m]
    hc, wc = ms_c.shape[-2:]
    n_pix = hc * wc
    ones = torch.ones((b, 1, hc, wc), device=device, dtype=dtype)
    x_spec = torch.cat([ms_c, ones], dim=1).flatten(2).transpose(1, 2)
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
        p_c = p_warp[:, :, m:H-m, m:W-m]
        gy_c = gy_hr[:, :, m:H-m, m:W-m]
        gx_c = gx_hr[:, :, m:H-m, m:W-m]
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

idxs = np.linspace(0, len(train_ds)-1, 100, dtype=int)
gt_joint = []
gt_bands = [[] for _ in range(4)]
lr_4_10, lr_4_25, lr_6_25, lr_8_25 = [], [], [], []
bms_by_bkt = {"<=0.8": [], "0.8-1.0": [], "1.0-1.3": [], ">1.3": []}

with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, _ = train_ds[int(i)]
        ms, lms, pan, bms = [t.unsqueeze(0).cuda() for t in (ms, lms, pan, bms)]
        gy, gx = est_shift_hr_oracle(ms, pan)
        gt_joint.append((gy, gx))
        for b_i in range(4):
            by, bx = est_shift_hr_oracle(ms[:, b_i:b_i+1], pan)
            gt_bands[b_i].append((by, bx))
        lr_4_10.append(est_shift_lr(lms, pan, n_iter=4, max_shift=1.0))
        lr_4_25.append(est_shift_lr(lms, pan, n_iter=4, max_shift=2.5))
        lr_6_25.append(est_shift_lr(lms, pan, n_iter=6, max_shift=2.5))
        lr_8_25.append(est_shift_lr(lms, pan, n_iter=8, max_shift=2.5))
        s = max(abs(gy), abs(gx))
        bkt = "<=0.8" if s <= 0.8 else ("0.8-1.0" if s <= 1.0 else ("1.0-1.3" if s <= 1.3 else ">1.3"))
        bms_by_bkt[bkt].append(-10*np.log10(max((bms-ms).pow(2).mean().item(), 1e-12)))

gt_joint = np.array(gt_joint)
print("Oracle HR joint shift (N=100):", flush=True)
print(f"  GT dy: mean={gt_joint[:,0].mean():+.4f}, std={gt_joint[:,0].std():.4f}, min/max=[{gt_joint[:,0].min():+.3f}, {gt_joint[:,0].max():+.3f}], frac(|dy|>1)={(np.abs(gt_joint[:,0])>1).mean()*100:.1f}%", flush=True)
print(f"  GT dx: mean={gt_joint[:,1].mean():+.4f}, std={gt_joint[:,1].std():.4f}, min/max=[{gt_joint[:,1].min():+.3f}, {gt_joint[:,1].max():+.3f}]", flush=True)

print("Per-band HR oracle shift (mean dy, mean dx | std of diff from joint):", flush=True)
for b_i in range(4):
    arr = np.array(gt_bands[b_i])
    diff = arr - gt_joint
    print(f"  Band {b_i}: dy={arr[:,0].mean():+.4f} (diff={diff[:,0].mean():+.4f}±{diff[:,0].std():.4f}), dx={arr[:,1].mean():+.4f} (diff={diff[:,1].mean():+.4f}±{diff[:,1].std():.4f})", flush=True)

print("\nLR SubPixelPanAlign accuracy vs GT HR joint shift:", flush=True)
for name, arr in [("n4_max1.0 (orig)", lr_4_10), ("n4_max2.5", lr_4_25), ("n6_max2.5", lr_6_25), ("n8_max2.5", lr_8_25)]:
    arr = np.array(arr)
    err_y = np.abs(arr[:,0] - gt_joint[:,0])
    err_x = np.abs(arr[:,1] - gt_joint[:,1])
    ry = np.corrcoef(arr[:,0], gt_joint[:,0])[0,1]
    rx = np.corrcoef(arr[:,1], gt_joint[:,1])[0,1]
    print(f"  {name:18s}: MAE_y={err_y.mean():.4f} (p95={np.percentile(err_y,95):.4f}, r_y={ry:.4f}) | MAE_x={err_x.mean():.4f} (r_x={rx:.4f})", flush=True)

print("\nbms PSNR by GT shift bucket (check scene difficulty confound):", flush=True)
for bkt in ["<=0.8", "0.8-1.0", "1.0-1.3", ">1.3"]:
    v = bms_by_bkt[bkt]
    if v:
        print(f"  {bkt:8s} (n={len(v):2d}): mean bms PSNR = {np.mean(v):.3f} dB", flush=True)
print("DONE", flush=True)
