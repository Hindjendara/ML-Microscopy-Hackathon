"""Made-up SEM fields for training the Pattern 2 network.

clean(seed)  one noise-free image: line arrays with rounded ends, broken lines, dashes,
             dark and bright spots, shading and texture.
frames(...)  noisy frames of it. Before clipping to 0-1 the noise variance is 0.08 + 0.19 x
             brightness, slightly skewed, and correlated along rows only. All of this was
             measured on the public Pattern 2 frames.

Run this file to write pool.npy, the 14,000 images used for training.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

SKEW = 0.25


def sig(M):
    return np.sqrt(np.maximum(0.08 + 0.19 * M, 0.02))


# row correlation -> symmetric filter
rho = np.zeros(64)
rho[:9] = [1, 0.77, 0.39, 0.17, 0.08, 0.04, 0.025, 0.015, 0.01]
psd = np.maximum(np.fft.rfft(np.r_[rho[:32], 0, rho[31:0:-1]]).real, 1e-3)
ker = np.fft.irfft(np.sqrt(psd))
KER = np.r_[ker[-10:], ker[:11]]
KER /= np.sqrt((KER**2).sum())
# clipped mean <-> latent level
_M = np.linspace(-0.6, 2.2, 281)
_z = np.random.default_rng(0).standard_normal(40000)
_C = np.array([np.clip(m + sig(m) * (np.exp(SKEW * _z) - 1) / SKEW, 0, 1).mean() for m in _M])
_C = np.maximum.accumulate(_C) + np.arange(281) * 1e-9


def latent(c):
    return np.interp(c, _C, _M)


def frames(c, n, rng):
    M = latent(c)
    z = rng.standard_normal((n,) + c.shape[:-1] + (c.shape[-1] + 20,))
    z = np.apply_along_axis(lambda v: np.convolve(v, KER, "valid"), -1, z)
    return np.clip(M + sig(M) * (np.exp(SKEW * z) - 1) / SKEW, 0, 1)


def smooth_field(r, H, W, s):
    f = gaussian_filter(r.standard_normal((H, W)), s, mode="reflect")
    return f / (f.std() + 1e-9)


def clean(seed, H=128, W=192, info=False):
    r = np.random.default_rng([seed, 77])
    ss = 1
    Y, X = np.mgrid[:H, :W].astype(float)
    lo, hi = sorted(r.uniform(0.12, 0.62, 2))
    hi = max(hi, lo + r.uniform(0.08, 0.3))
    img = np.full((H, W), r.uniform(lo, hi))
    pts = []
    th = r.choice([0, 0, 0, 0, 0, 0, np.pi / 2, r.uniform(0, np.pi)])
    cx, cy = r.uniform(0, W), r.uniform(0, H)
    c, s = np.cos(th), np.sin(th)
    U = (X - cx) * c + (Y - cy) * s
    V = -(X - cx) * s + (Y - cy) * c
    kind = r.random()
    rim = lambda d, w, a: a * np.exp(-((d / w) ** 2))
    if kind < 0.85:  # line array, often ending in rounded caps with a bright rim
        per = r.uniform(16, 60)
        half = per * r.uniform(0.2, 0.42)
        end = r.uniform(-W * 0.5, W * 0.9) if r.random() < 0.65 else 1e4
        e = r.uniform(0.6, 2.5)
        wav = gaussian_filter1d(r.standard_normal(4000), r.uniform(5, 25)) * r.uniform(0, 4)
        Vw = V + np.interp(U, np.arange(4000) - 2000, wav)
        k = np.round(Vw / per)
        dv = np.abs(Vw - k * per)
        alt = r.random() < 0.5
        d = np.where(U < end - half, dv, np.hypot(U - (end - half), dv)) - half  # <0 inside a line
        a, b = (hi, lo) if r.random() < 0.7 else (lo, hi)
        bg = r.uniform(lo, hi) if r.random() < 0.5 else b
        sgn = 1 / (1 + np.exp(np.clip(d / e * 2, -40, 40)))
        base = np.where(U < end, b, bg) if end < 1e3 else b
        base = gaussian_filter(np.broadcast_to(base, (H, W)).astype(float), r.uniform(1, 12))
        img = base + (a - base) * sgn
        ra = r.uniform(0, 0.3) * (r.random() < 0.8)
        capw = 1 / (1 + np.exp(np.clip(-(U - end + half) / 3, -40, 40)))
        img = img + rim(d + r.uniform(-1, 2), r.uniform(1, 4), ra) * (r.uniform(0, 0.6) + capw * r.uniform(0.3, 1))
        if r.random() < 0.4:
            img = img - rim(dv, r.uniform(1, max(1.5, half * 0.5)), r.uniform(0, 0.15)) * (U < end)  # darker core
        for _ in range(
            int(r.integers(1, 4)) if r.random() < 0.4 else 0
        ):  # broken line: gap filled in, dark spot beside it, sometimes a bright flank
            j = r.integers(-4, 5)
            u0 = r.uniform(-W * 0.6, min(end, W) * 0.9)
            v0 = (j + 0.5) * per
            gw = r.uniform(4, 12)
            fill = np.exp(-(((U - u0) / gw) ** 4)) * np.exp(-(((Vw - v0) / (per * 0.5 - half + 2)) ** 4))
            img = img + (r.uniform(lo, hi) - img) * fill * r.uniform(0.4, 1)
            b = r.uniform(3, 8)
            v1 = v0 + r.choice([-1, 1]) * r.uniform(0.2, 0.6) * per
            img = img - r.uniform(0.15, 0.5) * np.exp(
                -0.5 * (((U - u0) / b) ** 2 + ((Vw - v1) / (b * r.uniform(0.6, 1.2))) ** 2) ** r.uniform(1, 1.8)
            )
            if r.random() < 0.6:
                img = img + r.uniform(0.05, 0.25) * np.exp(
                    -0.5 * (((U - u0 + r.choice([-1, 1]) * b * 2) / 3) ** 2 + ((Vw - v1) / (half * 0.8)) ** 2)
                )
        if r.random() < 0.35 and end < W:  # dashes beyond the line ends
            u0 = end + r.uniform(15, 60)
            L = r.uniform(8, 30)
            w = r.uniform(1.5, 5)
            dd = np.hypot(np.maximum(np.abs(U - u0) - L, 0), Vw - k * per - r.uniform(-0.5, 0.5) * per) - w
            img = img + rim(dd - 2, 2.5, r.uniform(0, 0.2))
            img = img - (img - lo * 0.7) * 1 / (1 + np.exp(np.clip(dd * 1.5, -40, 40)))
    else:  # random overlapping shapes
        for _ in range(int(r.integers(4, 25))):
            x0, y0 = r.uniform(0, W), r.uniform(0, H)
            a, b = r.uniform(3, 50, 2)
            t = r.uniform(0, np.pi)
            u = (X - x0) * np.cos(t) + (Y - y0) * np.sin(t)
            v = -(X - x0) * np.sin(t) + (Y - y0) * np.cos(t)
            d = (
                np.maximum(np.abs(u) - a, np.abs(v) - b)
                if r.random() < 0.5
                else (np.hypot(u / a, v / b) - 1) * min(a, b)
            )
            e = r.uniform(0.7, 3)
            m = 1 / (1 + np.exp(np.clip(d / e * 2, -40, 40)))
            img = (
                img
                + (r.uniform(lo, hi) - img) * m
                + rim(d, r.uniform(1, 3), r.uniform(0, 0.2) * (r.random() < 0.4))
            )
    for _ in range(int(r.integers(0, 6))):  # compact defects, mostly dark, some with a bright flank
        x0, y0 = r.uniform(4, W - 4), r.uniform(4, H - 4)
        a, b = r.uniform(1.8, 8, 2)
        t = r.uniform(0, np.pi)
        u = (X - x0) * np.cos(t) + (Y - y0) * np.sin(t)
        v = -(X - x0) * np.sin(t) + (Y - y0) * np.cos(t)
        g = np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2) ** r.uniform(1, 2))
        amp = r.uniform(0.1, 0.5) * (-1 if r.random() < 0.8 else 1)
        img = img + amp * g
        pts.append((x0, y0, amp))
        if r.random() < 0.4:
            q = r.uniform(0, 2 * np.pi)
            img = img + r.uniform(0.05, 0.25) * np.exp(
                -0.5 * (((X - x0 - np.cos(q) * a * 1.8) / a) ** 2 + ((Y - y0 - np.sin(q) * b * 1.8) / b) ** 2)
            )
    img = img + r.uniform(0, 0.06) * smooth_field(r, H, W, (r.uniform(15, 50),) * 2)
    if r.random() < 0.5:
        x0 = r.uniform(0, W)
        y0 = r.uniform(0, H)
        w = r.uniform(2, 10)
        img = img + r.uniform(-0.15, 0.15) / (1 + np.exp(-(X - x0) / w)) * (
            1 / (1 + np.exp(-(Y - y0) / w)) if r.random() < 0.6 else 1
        )
    if r.random() < 0.5:
        img = img + r.uniform(0, 0.025) * smooth_field(r, H, W, (r.uniform(0.8, 2), r.uniform(1, 6)))
    img = gaussian_filter(img, r.uniform(0.5, 1.3))
    img = np.clip(img, 0.05, 0.9)
    return (img, pts) if info else img


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor() as pool:
        images = list(pool.map(clean, range(10000, 24000), chunksize=50))
    np.save("pool.npy", np.stack(images).astype(np.float32))
    print("wrote pool.npy", len(images))
