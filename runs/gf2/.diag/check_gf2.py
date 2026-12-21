import time
t0 = time.time()
print("Starting...", flush=True)
import torch, torch.nn.functional as F, numpy as np
from PIL import Image
from pathlib import Path
from models.awunet_v2 import build
from pan_pipeline import Patches
print(f"Imports done in {time.time()-t0:.2f}s", flush=True)

# 1. Full-resolution compatibility check (Section 3.1)
model = build().cuda().eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"awunet_v2 params: {n_params:,}", flush=True)
with torch.no_grad():
    for h_lr, w_lr in [(32, 32), (128, 128), (64, 96)]:
        H, W = h_lr * 4, w_lr * 4
        lms = torch.rand(1, 4, h_lr, w_lr, device="cuda")
        bms = torch.rand(1, 4, H, W, device="cuda")
        pan = torch.rand(1, 1, H, W, device="cuda")
        t1 = time.time()
        out = model(lms, bms, pan)
        torch.cuda.synchronize()
        dt = (time.time() - t1) * 1000
        assert out.shape == bms.shape, f"Shape mismatch: {out.shape} vs {bms.shape}"
        assert torch.isfinite(out).all(), "Non-finite output!"
        print(f"Full-res check ({h_lr}x{w_lr} -> {H}x{W}): OK, shape={tuple(out.shape)}, {dt:.1f} ms", flush=True)

# 2. Check GF2 image modes and pixel/alignment statistics on 60 train128 samples
gf2_train = Path("gf2/train128")
train_ds = Patches(gf2_train, 2712)
modes_ms, modes_pan = set(), set()
for name in train_ds.names[:20]:
    with Image.open(gf2_train / "ms" / name) as im:
        modes_ms.add((im.mode, im.size))
    with Image.open(gf2_train / "pan" / name) as im:
        modes_pan.add((im.mode, im.size))
print(f"GF2 sample modes: MS={modes_ms}, PAN={modes_pan}", flush=True)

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

dys, dxs = [], []
psnr_bms, psnr_raw, psnr_al = [], [], []
ms_means, ms_stds, pan_means, pan_stds = [], [], [], []
idxs = np.linspace(0, len(train_ds)-1, 60, dtype=int)
with torch.no_grad():
    for i in idxs:
        ms, lms, pan, bms, _ = train_ds[int(i)]
        ms_means.append(ms.mean(dim=(1,2)).numpy())
        ms_stds.append(ms.std(dim=(1,2)).numpy())
        pan_means.append(pan.mean().item())
        pan_stds.append(pan.std().item())
        ms, lms, pan, bms = [t.unsqueeze(0).cuda() for t in (ms, lms, pan, bms)]
        dy, dx = est_shift(lms, pan, n_iter=6, max_shift=2.5)
        dys.append(dy); dxs.append(dx)
        pan_a = model.pan_align(lms, pan)
        x_raw, _, _ = model.pan_base(lms, bms, pan)
        x_al, _, _ = model.pan_base(lms, bms, pan_a)
        psnr_bms.append(-10*np.log10(max((bms-ms).pow(2).mean().item(), 1e-12)))
        psnr_raw.append(-10*np.log10(max((x_raw-ms).pow(2).mean().item(), 1e-12)))
        psnr_al.append(-10*np.log10(max((x_al-ms).pow(2).mean().item(), 1e-12)))

print(f"GF2 train128 (60 samples):", flush=True)
print(f"  MS mean per band: {np.mean(ms_means, axis=0).round(4)}, std: {np.mean(ms_stds, axis=0).round(4)}", flush=True)
print(f"  PAN mean: {np.mean(pan_means):.4f}, std: {np.mean(pan_stds):.4f}", flush=True)
print(f"  Estimated shift dy: mean={np.mean(dys):+.4f}, std={np.std(dys):.4f}, p5/p95=[{np.percentile(dys,5):+.3f}, {np.percentile(dys,95):+.3f}], max|dy|={np.max(np.abs(dys)):.3f}", flush=True)
print(f"  Estimated shift dx: mean={np.mean(dxs):+.4f}, std={np.std(dxs):.4f}, p5/p95=[{np.percentile(dxs,5):+.3f}, {np.percentile(dxs,95):+.3f}], max|dx|={np.max(np.abs(dxs)):.3f}", flush=True)
print(f"  bms PSNR:         {np.mean(psnr_bms):.4f} dB", flush=True)
print(f"  PanBase raw PSNR: {np.mean(psnr_raw):.4f} dB", flush=True)
print(f"  PanBase alig PSNR:{np.mean(psnr_al):.4f} dB (delta={np.mean(psnr_al)-np.mean(psnr_raw):+.4f} dB)", flush=True)

# 3. Benchmark training step time (batch=4)
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-6)
lms = torch.rand(4, 4, 32, 32, device="cuda")
bms = torch.rand(4, 4, 128, 128, device="cuda")
pan = torch.rand(4, 1, 128, 128, device="cuda")
ms = torch.rand(4, 4, 128, 128, device="cuda")
for _ in range(5):
    opt.zero_grad(); out = model(lms, bms, pan); loss = (out - ms).abs().mean(); loss.backward(); opt.step()
torch.cuda.synchronize()
t1 = time.time()
N = 20
for _ in range(N):
    opt.zero_grad(); out = model(lms, bms, pan); loss = (out - ms).abs().mean(); loss.backward(); opt.step()
torch.cuda.synchronize()
dt_iter = (time.time() - t1) / N
ep_sec = dt_iter * (2712 / 4)
print(f"Train step (bs=4): {dt_iter*1000:.1f} ms/iter -> ~{ep_sec:.1f} s/epoch -> 300 ep ~{ep_sec*300/3600:.2f} h, 500 ep ~{ep_sec*500/3600:.2f} h, 600 ep ~{ep_sec*600/3600:.2f} h", flush=True)
print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/1024**2:.1f} MiB alloc / {torch.cuda.max_memory_reserved()/1024**2:.1f} MiB resv", flush=True)
print("DONE", flush=True)
