import time
t0 = time.time()
import torch, numpy as np
from pathlib import Path
from models.awunet_v2_s2 import build, training_loss, DifferentiablePanBase as PBNew, SubPixelPanAlign as AlignNew
from models.awunet_v2 import DifferentiablePanBase as PBOld
from pan_pipeline import Patches

print(f"Imports in {time.time()-t0:.1f}s", flush=True)
device = torch.device("cuda:0")
m = build().to(device).eval()
params = sum(p.numel() for p in m.parameters())
print(f"Params: {params:,} (< 1,500,000: {params < 1500000})", flush=True)

# 1. Multi-resolution & full-res check
with torch.no_grad():
    for h_lr, w_lr in [(32, 32), (128, 128), (64, 96)]:
        H, W = h_lr * 4, w_lr * 4
        lms = torch.rand(1, 4, h_lr, w_lr, device=device)
        bms = torch.rand(1, 4, H, W, device=device)
        pan = torch.rand(1, 1, H, W, device=device)
        torch.cuda.synchronize()
        ts = time.time()
        out = m(lms, bms, pan)
        torch.cuda.synchronize()
        assert out.shape == (1, 4, H, W) and torch.isfinite(out).all()
        print(f"Res ({h_lr}x{w_lr} -> {H}x{W}): OK, {(time.time()-ts)*1000:.1f} ms", flush=True)

# 2. Exact D4 equivariance check (all 8 transforms)
lms = torch.rand(1, 4, 32, 32, device=device) * 0.1 + 0.3
bms = torch.rand(1, 4, 128, 128, device=device) * 0.1 + 0.3
pan = torch.rand(1, 1, 128, 128, device=device) * 0.1 + 0.2
def d4(x, op):
    if op < 4:
        return torch.rot90(x, op, (-2, -1)) if op else x
    if op == 4: return x.flip(-1)
    if op == 5: return x.flip(-2)
    t = x.transpose(-2, -1)
    return t.flip((-2, -1)) if op == 6 else t
def inv_d4(x, op):
    if op < 4:
        return torch.rot90(x, -op, (-2, -1)) if op else x
    return d4(x, op)

with torch.no_grad():
    y0 = m(lms, bms, pan)
    max_err = 0.0
    for op in range(8):
        yop = inv_d4(m(d4(lms, op), d4(bms, op), d4(pan, op)), op)
        max_err = max(max_err, (yop - y0).abs().max().item())
print(f"D4 max equivariance error across all 8 ops: {max_err:.2e}", flush=True)

# 3. Check Scale-Invariant PanBase vs Original PanBase on GF2 train128 (N=100) AND WV2 train128 (N=80)
align = AlignNew(n_iter=6, max_shift=2.5).to(device).eval()
pb_old = PBOld().to(device).eval()
pb_new = PBNew().to(device).eval()
for ds_name, ds_path, n_tot, n_sub in [("GF2", "gf2/train128", 2712, 100), ("WV2", "wv2/train128", 760, 80)]:
    ds = Patches(Path(ds_path), n_tot)
    idxs = np.linspace(0, n_tot - 1, n_sub, dtype=int)
    p_old, p_new = [], []
    with torch.no_grad():
        for i in idxs:
            ms, lms_i, pan_i, bms_i, _ = ds[int(i)]
            ms, lms_i, pan_i, bms_i = [t.unsqueeze(0).to(device) for t in (ms, lms_i, pan_i, bms_i)]
            pa = align(lms_i, pan_i)
            x1, _, _ = pb_old(lms_i, bms_i, pa)
            x2, _, _ = pb_new(lms_i, bms_i, pa)
            p_old.append(-10*np.log10(max((x1-ms).pow(2).mean().item(), 1e-12)))
            p_new.append(-10*np.log10(max((x2-ms).pow(2).mean().item(), 1e-12)))
    print(f"PanBase {ds_name} (N={n_sub}): old_reg(1e-4)={np.mean(p_old):.4f} dB vs scale_inv_reg(0.02*var)={np.mean(p_new):.4f} dB (delta={np.mean(p_new)-np.mean(p_old):+.4f})", flush=True)

# 4. Forward+Backward speed, grad finiteness, and VRAM check (bs=4)
m.train()
opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=1e-6)
lms_b = torch.rand(4, 4, 32, 32, device=device) * 0.05 + 0.3
bms_b = torch.rand(4, 4, 128, 128, device=device) * 0.05 + 0.3
pan_b = torch.rand(4, 1, 128, 128, device=device) * 0.05 + 0.2
gt_b = bms_b + torch.randn_like(bms_b) * 0.005
torch.cuda.reset_peak_memory_stats(device)
for _ in range(3):
    opt.zero_grad(set_to_none=True)
    out = m(lms_b, bms_b, pan_b)
    loss = training_loss(out, gt_b)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
torch.cuda.synchronize()
ts = time.time()
for _ in range(10):
    opt.zero_grad(set_to_none=True)
    out = m(lms_b, bms_b, pan_b)
    loss = training_loss(out, gt_b)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
torch.cuda.synchronize()
print(f"Train step (bs=4): {(time.time()-ts)/10*1000:.1f} ms/iter | grad_norm={grad_norm:.4f} | peak VRAM={torch.cuda.max_memory_allocated(device)/2**20:.1f} MiB", flush=True)
print("VERIFY OK", flush=True)
