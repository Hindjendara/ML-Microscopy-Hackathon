"""SPARE Pattern 1: v2 + no-dip merge + auto-chosen defect shape (2% margin).

Rebuilt from docs/pattern1-teammate-proposal.pdf so the methods can be compared.
This is NOT the teammate's original file; only the PDF was available.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

K = 4.5             # coarse defect threshold, in robust noise units
SIGMA = 1.2         # smoothing of the leftover image, in pixels
MIN_AREA = 6        # smallest blob kept by the coarse pass, in pixels
TILT = 0.2          # largest stripe tilt searched, in pixels sideways per row
SCALES = (1.2, 2.0, 3.0, 4.5)   # defect sizes tried by the matched filter, in pixels
Z_FIND = 5.5        # matched-filter score needed to call a defect
MAX_PARTS = 8       # most Gaussian parts fitted per field
MERGE = 6.0         # parts closer than this many pixels count as one defect


def kernel(sigma):
    radius = max(1, int(3 * sigma + 0.5))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def slide(values, weights, axis, mode):
    """Convolve along one axis with a symmetric kernel; output keeps the input size."""
    radius = weights.size // 2
    widths = [(radius, radius) if a == axis else (0, 0) for a in range(values.ndim)]
    padded = np.pad(values, widths, mode=mode)
    length = values.shape[axis]
    out = np.zeros(values.shape, dtype=np.float64)
    for tap, weight in enumerate(weights):
        out += weight * np.take(padded, np.arange(tap, tap + length), axis=axis)
    return out


def smooth(image, sigma):
    k = kernel(sigma)
    return slide(slide(image, k, 0, "reflect"), k, 1, "reflect")


def match_score(image, scale, noise):
    """Matched-filter score for a Gaussian of this size, exact up to the image edge."""
    k = kernel(scale)
    top = slide(slide(image, k, 0, "constant"), k, 1, "constant")
    energy = slide(slide(np.ones_like(image), k ** 2, 0, "constant"), k ** 2, 1, "constant")
    return top / (noise * np.sqrt(energy))


def blobs(mask):
    """Yield (rows, cols) for each 4-connected group of True pixels."""
    seen = np.zeros_like(mask)
    height, width = mask.shape
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        todo, rows, cols = [(r0, c0)], [], []
        while todo:
            r, c = todo.pop()
            rows.append(r)
            cols.append(c)
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= rr < height and 0 <= cc < width and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    todo.append((rr, cc))
        yield np.array(rows), np.array(cols)


def grow(mask, steps):
    for _ in range(steps):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def robust_std(values):
    return 1.4826 * np.median(np.abs(values - np.median(values))) + 1e-12


def tilt_line(mean, tilt):
    """Median brightness along stripes tilted by `tilt` pixels per row."""
    height, width = mean.shape
    pad = int(np.ceil(TILT * height / 2)) + 1
    grid = np.arange(-pad, width + pad, dtype=np.float64)
    columns = np.arange(width, dtype=np.float64)
    offsets = np.arange(height) - (height - 1) / 2
    rows = np.stack([
        np.interp(grid, columns - tilt * dy, row, left=np.nan, right=np.nan)
        for dy, row in zip(offsets, mean)
    ])
    enough = np.isfinite(rows).sum(axis=0) >= max(3, height // 8)
    line = np.full(grid.size, np.nan)
    line[enough] = np.nanmedian(rows[:, enough], axis=0)
    return line, grid, pad


def median_template(mean):
    """Defect-free image for near-vertical stripes, one free value per column."""
    height, width = mean.shape
    columns = np.arange(width, dtype=np.float64)
    offsets = np.arange(height) - (height - 1) / 2
    best_tilt = 0.0
    best_line, grid, pad = tilt_line(mean, 0.0)
    best_score = np.nanvar(best_line[pad:-pad])
    for tilt in np.linspace(-TILT, TILT, 41):
        line, _, _ = tilt_line(mean, tilt)
        score = np.nanvar(line[pad:-pad])
        if score > 1.02 * best_score:
            best_tilt, best_line, best_score = tilt, line, score
    known = np.isfinite(best_line)
    best_line = np.interp(grid, grid[known], best_line[known])
    template = np.stack([np.interp(columns - best_tilt * dy, grid, best_line) for dy in offsets])
    # Slow brightness change along the stripes: one offset per row.
    drift = np.median(mean - template, axis=1)
    return template + smooth(drift[:, None], 4.0), best_tilt, best_line[pad:-pad]


def coarse_defects(leftover_raw):
    """Threshold the smoothed leftover; return the kept mask and its blobs."""
    leftover = smooth(leftover_raw, SIGMA)
    mask = np.abs(leftover) > K * robust_std(leftover)
    keep = np.zeros_like(mask)
    found = []
    for rows, cols in blobs(mask):
        if rows.size >= MIN_AREA:
            keep[rows, cols] = True
            found.append((rows, cols))
    return leftover, keep, found


def stripe_design(shape, period, tilt, harmonics):
    height, width = shape
    y, x = np.mgrid[:height, :width].astype(np.float64)
    dy = y - (height - 1) / 2
    u = x - tilt * dy
    columns = [np.ones(shape), dy / height, (x - (width - 1) / 2) / width]
    for h in range(1, harmonics + 1):
        columns += [np.cos(2 * np.pi * h * u / period), np.sin(2 * np.pi * h * u / period)]
    return np.stack([c.ravel() for c in columns], axis=1)


def fit_stripes(image, use, period, tilt):
    """Least-squares stripes: offset, slopes and a few harmonics of one period."""
    target = image.ravel()
    pick = use.ravel()

    def solve(p, t):
        harmonics = int(max(1, min(3, np.ceil(p / 2) - 1)))
        design = stripe_design(image.shape, p, t, harmonics)
        coef, *_ = np.linalg.lstsq(design[pick], target[pick], rcond=None)
        model = (design @ coef).reshape(image.shape)
        return float(((model.ravel() - target)[pick] ** 2).sum()), model

    def refine(value, step, cost_at):
        for _ in range(7):
            trio = [cost_at(value - step), cost_at(value), cost_at(value + step)]
            curve = trio[0] - 2 * trio[1] + trio[2]
            if curve > 0:
                value += float(np.clip(0.5 * step * (trio[0] - trio[2]) / curve, -step, step))
            else:
                value += step * (-1 if trio[0] < trio[2] else 1)
            step /= 3
        return value

    for _ in range(2):
        period = refine(period, 0.25 * period ** 2 / image.shape[1], lambda p: solve(p, tilt)[0])
        tilt = refine(tilt, 0.006, lambda t: solve(period, t)[0])
    return solve(period, tilt)[1], tilt


def blob_model(params, y, x):
    amp, cx, cy, log_sx, log_sy, theta = params
    c, s = np.cos(theta), np.sin(theta)
    u = (x - cx) * c + (y - cy) * s
    v = -(x - cx) * s + (y - cy) * c
    return amp * np.exp(-(u ** 2 / (2 * np.exp(2 * log_sx)) + v ** 2 / (2 * np.exp(2 * log_sy))))


def fit_blob(leftover, row, col, scale, rotate):
    """Fit one Gaussian near (row, col) by damped least squares; tilted only if `rotate`."""
    height, width = leftover.shape
    reach = int(3 * scale + 6)
    r0, r1 = max(0, row - reach), min(height, row + reach + 1)
    c0, c1 = max(0, col - reach), min(width, col + reach + 1)
    y, x = np.mgrid[r0:r1, c0:c1].astype(np.float64)
    data = leftover[r0:r1, c0:c1]
    low = np.array([-2.0, c0 - 1.0, r0 - 1.0, np.log(0.6), np.log(0.6), -np.pi])
    high = np.array([2.0, c1, r1, np.log(max(height, width) / 2), np.log(max(height, width) / 2), np.pi])
    params = np.array([leftover[row, col] * 1.5, col, row, np.log(scale), np.log(scale), 0.0])
    if not rotate:
        low[5] = high[5] = 0.0
    params = np.clip(params, low, high)
    steps = np.array([1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3])
    error = data - blob_model(params, y, x)
    cost, damping = float((error ** 2).sum()), 1e-2
    for _ in range(60):
        jac = np.stack([
            ((blob_model(params + np.eye(6)[i] * steps[i], y, x) - blob_model(params, y, x)) / steps[i]).ravel()
            for i in range(6)
        ], axis=1)
        normal = jac.T @ jac
        move = np.linalg.solve(normal + damping * np.diag(np.diag(normal)) + 1e-9 * np.eye(6), jac.T @ error.ravel())
        trial = np.clip(params + move, low, high)
        trial_error = data - blob_model(trial, y, x)
        trial_cost = float((trial_error ** 2).sum())
        if trial_cost < cost:
            done = cost - trial_cost < 1e-9 * cost
            params, error, cost, damping = trial, trial_error, trial_cost, damping / 3
            if done:
                break
        else:
            damping *= 4
            if damping > 1e8:
                break
    return params, cost


def find_parts(leftover, noise):
    """Peel off Gaussian parts, strongest first, until nothing stands out."""
    height, width = leftover.shape
    y, x = np.mgrid[:height, :width].astype(np.float64)
    rest = leftover.copy()
    parts = []
    for _ in range(MAX_PARTS):
        best = (0.0, 0, 0, SCALES[0])
        for scale in SCALES:
            score = match_score(rest, scale, noise)
            row, col = np.unravel_index(np.argmax(np.abs(score)), score.shape)
            if abs(score[row, col]) > best[0]:
                best = (abs(score[row, col]), row, col, scale)
        if best[0] < Z_FIND:
            break
        params, cost = fit_blob(rest, best[1], best[2], best[3], rotate=False)
        # Allow a tilted defect only when it fits clearly better than an upright one.
        tilted, tilted_cost = fit_blob(rest, best[1], best[2], best[3], rotate=True)
        if cost - tilted_cost > 12 * noise ** 2:
            params = tilted
        amp, cx, cy, log_sx, log_sy, _ = params
        strength = abs(amp) * np.sqrt(np.pi * np.exp(log_sx + log_sy)) / noise
        if strength < Z_FIND - 1 or not (-1 <= cx <= width and -1 <= cy <= height):
            break
        rest = rest - blob_model(params, y, x)
        parts.append(params)
    return parts


def merge_points(parts, shape):
    """PDF change 1: no-dip merge rule."""
    n = len(parts); lab = list(range(n))
    val = lambda p, q, x, y: float(blob_model(p, y, x) + blob_model(q, y, x))
    for i in range(n):
        for j in range(i):
            a, b = parts[i], parts[j]
            join = np.hypot(a[1] - b[1], a[2] - b[2]) <= MERGE
            if not join and a[0] * b[0] > 0:
                s = np.sign(a[0])
                ends = min(s * val(a, b, a[1], a[2]), s * val(a, b, b[1], b[2]))
                join = s * val(a, b, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2) >= 0.9 * ends
            if join:
                old_l, new_l = lab[i], lab[j]
                lab = [new_l if l == old_l else l for l in lab]
    points = []
    for g in dict.fromkeys(lab):
        ps = [p for p, l in zip(parts, lab) if l == g]; w = np.array([abs(p[0]) * np.exp(p[3] + p[4]) for p in ps])
        x = sum(p[1] * k for p, k in zip(ps, w)) / w.sum(); y = sum(p[2] * k for p, k in zip(ps, w)) / w.sum()
        points.append([int(np.clip(round(x), 0, shape[1] - 1)), int(np.clip(round(y), 0, shape[0] - 1))])
    return points


def patch_defects(template, raw, leftover, found):
    """Fallback: add each smoothed blob back, rescaled to fit the unsmoothed data."""
    image = template.copy()
    points = []
    for rows, cols in found:
        weight = np.abs(leftover[rows, cols])
        points.append([int(round(float((cols * weight).sum() / weight.sum()))),
                       int(round(float((rows * weight).sum() / weight.sum())))])
        blob = np.zeros(template.shape, dtype=bool)
        blob[rows, cols] = True
        patch = smooth(grow(blob, 2).astype(np.float64), 1.0) * leftover
        gain = (raw * patch).sum() / ((patch * patch).sum() + 1e-12)
        image += patch * np.clip(gain, 1.0, 1.6)
    return image, points


def sharp_model(p, y, x):
    amp, cx, cy, lsx, lsy, th, e = p
    c, s = np.cos(th), np.sin(th); u = (x - cx) * c + (y - cy) * s; v = -(x - cx) * s + (y - cy) * c
    return amp * np.exp(-(u ** 2 / (2 * np.exp(2 * lsx)) + v ** 2 / (2 * np.exp(2 * lsy))) ** e)

def lm(f, p, y, x, data, lo, hi):
    p = np.clip(p, lo, hi); n = p.size; st = np.full(n, 1e-3); st[0] = 1e-4
    err = data - f(p, y, x); cost = (err ** 2).sum(); damp = 1e-2
    for _ in range(60):
        b = f(p, y, x); sgn = np.where(p + st > hi, -1, 1)
        J = np.stack([(f(p + np.eye(n)[i] * st[i] * sgn[i], y, x) - b) / (st[i] * sgn[i]) for i in range(n)], 1)
        N = J.T @ J; t = np.clip(p + np.linalg.solve(N + damp * np.diag(np.diag(N)) + 1e-9 * np.eye(n), J.T @ err), lo, hi)
        te = data - f(t, y, x); tc = (te ** 2).sum()
        if tc < cost:
            done = cost - tc < 1e-9 * cost; p, err, cost, damp = t, te, tc, damp / 3
            if done: break
        else:
            damp *= 4
            if damp > 1e8: break
    return p, cost

def auto_shapes(mean, stripes, parts, margin=0.02):
    """PDF change 2: checkerboard 2-fold CV between Gaussian and sharp-edged spot."""
    H, W = mean.shape; Y, X = np.mgrid[:H, :W].astype(float); imgs = [blob_model(p, Y, X) for p in parts]; out = []
    for i, p in enumerate(parts):
        r = int(3 * np.exp(max(p[3], p[4])) + 6); cx, cy = int(round(p[1])), int(round(p[2]))
        sl = np.s_[max(0, cy - r):min(H, cy + r + 1), max(0, cx - r):min(W, cx + r + 1)]
        d = (mean - stripes - sum((im for j, im in enumerate(imgs) if j != i), np.zeros_like(mean)))[sl].ravel()
        y, x = Y[sl].ravel(), X[sl].ravel(); blk = (y + x) % 2 == 0
        lo = np.array([-2, -1, -1, np.log(.6), np.log(.6), -np.pi, 1.]); hi = np.array([2, W, H, np.log(H / 2), np.log(H / 2), np.pi, 4.])
        e = [0, 0]
        for tr in (blk, ~blk):
            for k, (f, q, n) in enumerate(((blob_model, p, 6), (sharp_model, np.r_[p, 1.3], 7))):
                g, _ = lm(f, q, y[tr], x[tr], d[tr], lo[:n], hi[:n]); e[k] += ((d[~tr] - f(g, y[~tr], x[~tr])) ** 2).sum()
        if e[1] < (1 - margin) * e[0]:
            g, _ = lm(sharp_model, np.r_[p, 1.3], y, x, d, lo, hi); out.append(sharp_model(g, Y, X))
        else: out.append(imgs[i])
    return sum(out, np.zeros_like(mean))


def exact_model(mean, raw, keep, tilt, line):
    """Stripes as a few harmonics of one period plus Gaussian defects, or None if that does not fit."""
    height, width = mean.shape
    spectrum = np.abs(np.fft.rfft((line - line.mean()) * np.hanning(line.size), 16 * line.size))
    freqs = np.fft.rfftfreq(16 * line.size)
    band = (freqs > 2.0 / width) & (freqs < 1 / 3)
    if not band.any() or spectrum[band].max() <= 0:
        return None
    period = 1 / freqs[band][np.argmax(spectrum[band])]
    use = ~grow(keep, 3)
    noise = robust_std(raw[use])
    stripes, tilt = fit_stripes(mean, use, period, tilt)
    parts = find_parts(mean - stripes, noise)
    y, x = np.mgrid[:height, :width].astype(np.float64)
    for _ in range(2):
        defects = sum((blob_model(p, y, x) for p in parts), np.zeros_like(mean))
        stripes, tilt = fit_stripes(mean - defects, np.ones_like(use), period, tilt)
        parts = find_parts(mean - stripes, noise)
    defects = sum((blob_model(p, y, x) for p in parts), np.zeros_like(mean))
    rest = mean - stripes - defects
    # Accept only if what is left looks like plain noise, along and across the stripes.
    fold, _, pad = tilt_line(rest, tilt)
    fold = fold[pad:-pad]
    fold = fold[np.isfinite(fold)]
    flat_enough = fold.std() < 1.5 * 1.2533 * noise / np.sqrt(height)
    smooth_enough = max(np.abs(match_score(rest, s, noise)).max() for s in SCALES) < Z_FIND + 1
    if flat_enough and smooth_enough and robust_std(rest) < 1.05 * noise and np.isfinite(stripes + defects).all():
        return stripes + auto_shapes(mean, stripes, parts), merge_points(parts, mean.shape)
    return None


def reconstruct(stack):
    """Return (image, [[x, y], ...]) for one field's frames, shape (n, H, W)."""
    mean = stack.mean(axis=0, dtype=np.float64)
    # Stripes run along the axis whose median profile varies less.
    flipped = np.median(mean, axis=0).var() < np.median(mean, axis=1).var()
    if flipped:
        mean = mean.T
    height, width = mean.shape
    template, tilt, line = median_template(mean)
    raw = mean - template
    leftover, keep, found = coarse_defects(raw)
    image, points = patch_defects(template, raw, leftover, found)

    try:
        with np.errstate(all="ignore"):
            exact = exact_model(mean, raw, keep, tilt, line)
    except Exception:
        exact = None
    if exact is not None:
        image, points = exact
    if flipped:
        image = image.T
        points = [[y, x] for x, y in points]
    return np.clip(image, 0.0, 1.0).astype(np.float32), points


def run(inputs, output):
    manifest = json.loads(inputs.read_text(encoding="utf-8"))
    counts = {setting: len(slots) for setting, slots in manifest["frame_ids"].items()}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        defects = {}
        for field in manifest["cases"]:
            stacks = [
                np.load(inputs.parent / "frames" / setting / f"{field}.npy", allow_pickle=False)
                for setting, count in counts.items() if count
            ]
            image, defects[field] = reconstruct(np.concatenate(stacks))
            buffer = BytesIO()
            np.save(buffer, image, allow_pickle=False)
            archive.writestr(f"images/{field}.npy", buffer.getvalue())
        archive.writestr("submission.json", json.dumps({"frames_by_setting": counts, "defects": defects}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run(options.inputs, options.output)
