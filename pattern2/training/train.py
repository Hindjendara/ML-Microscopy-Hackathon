"""Train the Pattern 2 denoising network on made-up images only (needs PyTorch).

    python synthetic.py                        # writes pool.npy (the clean made-up images)
    python train.py pool.npy ../weights.npz 1  # about 10 minutes on an RTX 5060 laptop GPU

Each clean image gets the portal's own recipe: scan noise -> 8-bit rounding -> 1%-99% stretch -> clipping.
The noise numbers were measured on the close-up practice view, not on the scored frames.
Last argument: 1 = the network sees the frame average; 3 = also the share of frames clipped to black
and to white. On real close-up frames the two scored the same, so run.py uses 1.
The first network (versions/weights_v1.npz) used a rougher noise guess and came out too flat.
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
POOL, OUT, CH = sys.argv[1], sys.argv[2], int(sys.argv[3])
STEPS, BATCH, RATE, WIDTHS = 12000, 32, 2e-3, (48, 80, 128)
DEVICE = "cuda"
SKEW = 0.30
def var(L): return np.maximum(0.006 + 0.088 * L, 0.004)
rho = np.zeros(64); rho[:8] = [1, 0.77, 0.39, 0.16, 0.07, 0.03, 0.015, 0.01]
psd = np.maximum(np.fft.rfft(np.r_[rho[:32], 0, rho[31:0:-1]]).real, 1e-3); ker = np.fft.irfft(np.sqrt(psd))
KER = np.r_[ker[-10:], ker[:11]]; KER /= np.sqrt((KER**2).sum())
_L = np.linspace(-0.4, 1.6, 401); _z = np.random.default_rng(0).standard_normal(40000)
_E = np.array([np.clip(l + np.sqrt(var(l)) * (np.exp(SKEW * _z) - 1) / SKEW, 0, 1).mean() for l in _L]); _E = np.maximum.accumulate(_E) + np.arange(401) * 1e-9

class Net(nn.Module):
    def __init__(self, ch):
        super().__init__(); a, b, c = WIDTHS; conv = lambda i, o: nn.Conv2d(i, o, 3, padding=1)
        self.e1 = nn.ModuleList([conv(4 * ch + 1, a), conv(a, a)]); self.e2 = nn.ModuleList([conv(a, b), conv(b, b)])
        self.e3 = nn.ModuleList([conv(b, c), conv(c, c), conv(c, c)]); self.d2 = nn.ModuleList([conv(c + b, b), conv(b, b)])
        self.d1 = nn.ModuleList([conv(b + a, a), conv(a, a)]); self.o = conv(a, 4)
    def forward(self, x, n):
        level = (n**-0.5).view(-1, 1, 1, 1).expand(-1, 1, x.shape[2] // 2, x.shape[3] // 2)
        shift = torch.zeros(1, x.shape[1], 1, 1, device=x.device); shift[0, 0] = 0.45
        x = torch.cat([F.pixel_unshuffle(x - shift, 2), level], 1)
        def block(layers, z):
            for layer in layers: z = F.relu(layer(z))
            return z
        a = block(self.e1, x); b = block(self.e2, F.avg_pool2d(a, 2)); c = block(self.e3, F.avg_pool2d(b, 2))
        b = block(self.d2, torch.cat([F.interpolate(c, scale_factor=2), b], 1)); a = block(self.d1, torch.cat([F.interpolate(b, scale_factor=2), a], 1))
        return F.pixel_shuffle(self.o(a), 2) + 0.45

def ssim(a, b, data_range=1.0):
    k = torch.exp(-torch.arange(-5, 6, device=a.device) ** 2 / 4.5); k = k / k.sum()
    blur = lambda z: F.conv2d(F.conv2d(z, k.view(1, 1, 11, 1)), k.view(1, 1, 1, 11))
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2; ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean()

def make(pool_batch, n, gen=None):
    """pool image -> (inputs [mean, p_black, p_white], target) following the portal recipe."""
    B, _, H, W = pool_batch.shape
    u = lambda lo, hi: torch.rand(B, 1, 1, 1, device=DEVICE, generator=gen) * (hi - lo) + lo
    flat = pool_batch.reshape(B, -1); p1 = torch.quantile(flat, 0.01, dim=1).view(B, 1, 1, 1); p99 = torch.quantile(flat, 0.99, dim=1).view(B, 1, 1, 1)
    unit = (pool_batch - p1) / (p99 - p1).clamp(min=0.05)                              # 0 and 1 at the image's 1st and 99th percentile
    lo = u(0.12, 0.22); hi = lo + u(0.42, 0.58)                                        # where the portal's stretch sits on the raw 8-bit scale
    raw_mean = (lo + (unit + u(-0.06, 0.06)) * u(0.9, 1.1) * (hi - lo)).clamp(0.02, 0.97)   # expected raw frame; jitter = stretch set on a larger crop
    latent = LATENT[((raw_mean) * 1000).round().long().clamp(0, 1000)]
    spread = (0.006 + 0.088 * latent).clamp(min=0.004).sqrt()
    z = F.conv2d(torch.randn(B * 8, 1, H, W + KER.size - 1, device=DEVICE, generator=gen), KERNEL).view(B, 8, H, W)
    gain = 1 + 0.03 * torch.randn(B, 8, 1, 1, device=DEVICE, generator=gen)
    raw = (latent * gain + spread * (torch.exp(SKEW * z) - 1) / SKEW).clamp(0, 1)
    raw = (raw * 255).round() / 255
    frames = ((raw - lo) / (hi - lo)).clamp(0, 1)
    used = (torch.arange(8, device=DEVICE)[None] < n[:, None]).float()[:, :, None, None]; nn_ = n.view(-1, 1, 1, 1)
    mean = (frames * used).sum(1, keepdim=True) / nn_
    black = ((frames <= 0).float() * used).sum(1, keepdim=True) / nn_; white = ((frames >= 1).float() * used).sum(1, keepdim=True) / nn_
    target = ((raw_mean - lo) / (hi - lo)).clamp(0, 1)
    return torch.cat([mean, black, white], 1)[:, :CH], target

if __name__ == "__main__":
    torch.manual_seed(0); rng = np.random.default_rng(0)
    pool = torch.tensor(np.load(POOL)).to(DEVICE); hold, pool = pool[:400], pool[400:]
    KERNEL = torch.tensor(KER.copy(), dtype=torch.float32).view(1, 1, 1, -1).to(DEVICE)
    LATENT = torch.tensor(np.interp(np.linspace(0, 1, 1001), _E, _L), dtype=torch.float32).to(DEVICE)
    net = Net(CH).to(DEVICE); opt = torch.optim.AdamW(net.parameters(), RATE, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=STEPS, pct_start=0.05)
    avg = {k: v.clone() for k, v in net.state_dict().items()}
    for step in range(1, STEPS + 1):
        clean = pool[rng.integers(0, len(pool), BATCH)][:, None]
        if rng.random() < 0.5: clean = clean.flip(3)
        if rng.random() < 0.5: clean = clean.flip(2)
        n = torch.tensor(rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 8], BATCH), dtype=torch.float32, device=DEVICE)
        x, t = make(clean, n); guess = net(x, n)
        loss = 60 * ((guess - t) ** 2).mean() + 0.3 * (1 - ssim(guess, t))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for k, v in net.state_dict().items(): avg[k].mul_(0.998).add_(v, alpha=0.002)
        if step % 2000 == 0: print(step, f"loss {loss.item():.4f}", flush=True)
    net.load_state_dict(avg); net.eval(); g = torch.Generator(device=DEVICE); g.manual_seed(123)
    with torch.no_grad():
        for k in (1, 2, 4, 8):
            n = torch.full((400,), float(k), device=DEVICE); x, t = make(hold[:, None], n, g); y = torch.cat([net(x[i:i+50], n[i:i+50]) for i in range(0, 400, 50)]).clamp(0, 1)
            print(f"held-out made-up images, {k} frames: error {((y - t) ** 2).mean().sqrt().item():.4f}  SSIM {ssim(y, t).item():.4f}", flush=True)
    np.savez_compressed(OUT, **{k: v.cpu().numpy().astype(np.float16) for k, v in avg.items()})
