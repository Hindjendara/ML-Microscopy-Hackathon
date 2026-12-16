"""Compare reconstruction methods on made-up fields whose true answer is known.

The portal never shows the hidden answers, so this is how we choose between methods.
Noise level, 0-1 clipping and field size are matched to the public Pattern 1 frames.
The defect types are our own guesses: the numbers rank methods, they do not predict the score.

Example (from the repo root):
    python pattern1/benchmark.py pattern1/versions/run_v2.py pattern1/run.py --fields 30 --voltage 500v
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one core per worker process

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
from pathlib import Path
import time

import numpy as np

NOISE = {"500v": 0.088, "1kv": 0.041}   # measured on the public frames
SIZE = 64
Y, X = np.mgrid[:SIZE, :SIZE].astype(float)
TYPES = ["round", "oval", "disk", "long", "pair", "multi", "dark", "none", "rich", "weak"]


# ---------------------------------------------------------------- fake fields
def spot(amp, cx, cy, sx, sy, theta=0.0):
    c, s = np.cos(theta), np.sin(theta)
    u, v = (X - cx) * c + (Y - cy) * s, -(X - cx) * s + (Y - cy) * c
    return amp * np.exp(-(u ** 2 / (2 * sx ** 2) + v ** 2 / (2 * sy ** 2)))


def disk(amp, cx, cy, radius):
    return amp * np.clip(radius + 0.5 - np.hypot(X - cx, Y - cy), 0, 1)


def bar(amp, cx, cy, half_length, width, theta):
    c, s = np.cos(theta), np.sin(theta)
    u, v = (X - cx) * c + (Y - cy) * s, -(X - cx) * s + (Y - cy) * c
    distance = np.hypot(np.maximum(np.abs(u) - half_length, 0), v)
    return amp * np.exp(-distance ** 2 / (2 * width ** 2))


def stripes(rng, kind):
    period = rng.uniform(5, 14) if kind == "free" else rng.choice([6, 7, 8, 8, 8, 9, 10, 12.0])
    tilt = 0 if rng.random() < 0.5 else rng.uniform(-0.08, 0.08)
    phase, amp = rng.uniform(0, 2 * np.pi), 0.0
    wave = np.sin(2 * np.pi * (X - tilt * (Y - 31.5)) / period + phase)
    amp = rng.uniform(0.12, 0.18)
    if kind != "rich":
        return 0.35 + amp * wave
    # Flat-topped stripes plus a brightness slope: not the pure sine wave of the public field.
    slope = rng.uniform(-0.06, 0.06) * (Y - 31.5) / 64 + rng.uniform(-0.06, 0.06) * (X - 31.5) / 64
    return 0.35 + amp * np.tanh(2 * wave) / np.tanh(2.0) + slope


def make_field(seed, kind):
    """Return (true image, defect-only image, [(x, y), ...])."""
    rng = np.random.default_rng([seed, TYPES.index(kind)])
    base = stripes(rng, "rich" if kind == "rich" else ("free" if seed % 2 else "whole"))
    defect = np.zeros((SIZE, SIZE))
    place = lambda: (rng.uniform(8, 55), rng.uniform(8, 55))
    amp = lambda: rng.uniform(0.2, 0.42)
    points = [place()]
    if kind in ("round", "rich"):
        s = rng.uniform(1.8, 3.5)
        defect += spot(amp(), *points[0], s, s)
    elif kind == "weak":
        s = rng.uniform(2, 3.2)
        defect += spot(rng.uniform(0.1, 0.18), *points[0], s, s)
    elif kind == "dark":
        s = rng.uniform(1.8, 3.5)
        defect -= spot(rng.uniform(0.15, 0.3), *points[0], s, s)
    elif kind == "oval":
        s = rng.uniform(1.6, 2.6)
        defect += spot(amp(), *points[0], s * rng.uniform(1.4, 2), s, rng.uniform(0, np.pi))
    elif kind == "disk":
        defect += disk(amp(), *points[0], rng.uniform(2.5, 5))
    elif kind == "long":
        defect += bar(amp(), *points[0], rng.uniform(4, 8), rng.uniform(1.5, 2.2), rng.uniform(0, np.pi))
    elif kind == "none":
        points = []
    else:   # pair: two defects 10-18 px apart; multi: 2-4 defects at least 18 px apart
        while True:
            if kind == "pair":
                a, gap, turn = place(), rng.uniform(10, 18), rng.uniform(0, 2 * np.pi)
                points = [a, (a[0] + gap * np.cos(turn), a[1] + gap * np.sin(turn))]
                good = 6 < points[1][0] < 57 and 6 < points[1][1] < 57
            else:
                points = [place() for _ in range(int(rng.integers(2, 5)))]
                good = all(np.hypot(a[0] - b[0], a[1] - b[1]) >= 18 for i, a in enumerate(points) for b in points[:i])
            if good:
                break
        for point in points:
            s = rng.uniform(1.8, 3.2)
            defect += spot(amp(), *point, s, s)
    truth = np.clip(base + defect, 0, 1)
    if seed % 3 == 0:   # a third of the fields have stripes running the other way
        truth, defect, points = truth.T, defect.T, [(y, x) for x, y in points]
    return truth, defect, points


def make_frames(truth, seed, kind, voltage, count):
    rng = np.random.default_rng([seed, TYPES.index(kind), 7, int(voltage == "1kv")])
    frames = np.clip(truth + NOISE[voltage] * rng.standard_normal((count, SIZE, SIZE)), 0, 1)
    return (np.round(frames * 4095) / 4095).astype(np.float32)


# ---------------------------------------------------------------- measures
def ssim(a, b, data_range):
    """Gaussian-window SSIM (sigma 1.5), NumPy only."""
    k = np.exp(-np.arange(-5, 6) ** 2 / 4.5)
    k /= k.sum()
    line = lambda v: np.convolve(np.pad(v, 5, mode="symmetric"), k, "valid")
    blur = lambda z: np.apply_along_axis(line, 1, np.apply_along_axis(line, 0, z))
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean())


def count_matches(found, true):
    """Hits, false alarms, misses, with the portal's 4 px rule."""
    left, hits = list(true), 0
    for x, y in found:
        gaps = [np.hypot(x - a, y - b) for a, b in left]
        if gaps and min(gaps) <= 4:
            left.pop(int(np.argmin(gaps)))
            hits += 1
    return hits, len(found) - hits, len(left)


def load_method(path):
    spec = importlib.util.spec_from_file_location("method_" + Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_field(job):
    path, kind, seed, voltage, count = job
    truth, defect, points = make_field(seed, kind)
    frames = make_frames(truth, seed, kind, voltage, count)
    start = time.time()
    image, found = load_method(path).reconstruct(frames)
    seconds = time.time() - start
    image = image.astype(float)
    hits, false_alarms, misses = count_matches(found, points)
    row = {"kind": kind, "ssim": ssim(image, truth, truth.max() - truth.min()),
           "hits": hits, "fp": false_alarms, "fn": misses, "seconds": seconds}
    if points:
        peak = np.abs(defect).max()
        area = np.abs(defect) > 0.1 * peak
        sign = np.sign(defect.flat[np.abs(defect).argmax()])
        ours, true = sign * (image - truth + defect) > peak / 2, sign * defect > peak / 2
        row["error"] = 100 * np.sqrt(((image - truth)[area] ** 2).sum() / (defect[area] ** 2).sum())
        row["iou"] = (ours & true).sum() / max(1, (ours | true).sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("methods", nargs="+", help="run.py files to compare")
    parser.add_argument("--fields", type=int, default=30, help="fields per defect type")
    parser.add_argument("--voltage", choices=list(NOISE), default="500v")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="first seed; change it to get fresh fields")
    options = parser.parse_args()

    results = {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for path in options.methods:
            jobs = [(path, kind, seed, options.voltage, options.frames)
                    for kind in TYPES for seed in range(options.seed, options.seed + options.fields)]
            results[path] = list(pool.map(score_field, jobs, chunksize=4))

    print(f"{options.fields} fields per type, {options.frames} x {options.voltage}, seeds from {options.seed}")
    print("shape err = defect-area error as % of the defect itself (lower is better)")
    print("IoU       = overlap of our defect outline with the true one (higher is better)")
    for path, rows in results.items():
        print(f"\n{path}\n  {'type':6s} {'SSIM':>7s} {'shape err':>10s} {'IoU':>6s} {'false':>6s} {'missed':>7s}")
        for kind in TYPES + ["ALL"]:
            some = [r for r in rows if kind in ("ALL", r["kind"])]
            mean = lambda key: np.mean([r[key] for r in some if key in r]) if any(key in r for r in some) else np.nan
            total = lambda key: sum(r[key] for r in some)
            print(f"  {kind:6s} {mean('ssim'):7.4f} {mean('error'):9.2f}% {mean('iou'):6.3f} {total('fp'):6d} {total('fn'):7d}")
        hits, fp, fn = (sum(r[k] for r in rows) for k in ("hits", "fp", "fn"))
        print(f"  pooled defect F1 {2 * hits / (2 * hits + fp + fn):.3f}, slowest field {max(r['seconds'] for r in rows):.1f} s")


if __name__ == "__main__":
    main()
