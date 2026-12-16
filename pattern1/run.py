"""SPARE Pattern 1: one joint least-squares fit of stripes and defects. NumPy only.

1. Average the declared frames and turn the image so the stripes run up and down.
2. Rough stripe template and rough defects (also the backup answer).
3. Joint model: a level and a sine wave for the stripes, plus spots for the defects, all
   fitted together. Every extra term (stripe tilt, slopes, harmonics, oval or sharp-edged
   defects, one long defect or two round ones) is kept only if the data clearly need it.
4. If what is left does not look like plain noise, return the backup answer instead.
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
Z_FIND = 5.0        # matched-filter score needed to call a defect
Z_ACCEPT = 6.5      # a bump stronger than this in the leftover means the model is wrong
MAX_PARTS = 8       # most defects fitted per field
PENALTY = 6.5       # misfit each extra number must remove to be kept, in noise variances
NO_DIP = 0.9        # two parts are one defect if brightness between them stays above this share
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
    """Starting stripes from the pixels in `use`. Returns (coefficients, period, tilt, harmonics)."""
    target = image.ravel()
    pick = use.ravel()

    def solve(p, t):
        harmonics = int(max(1, min(3, np.ceil(p / 2) - 1)))
        design = stripe_design(image.shape, p, t, harmonics)
        coef, *_ = np.linalg.lstsq(design[pick], target[pick], rcond=None)
        model = (design @ coef).reshape(image.shape)
        return float(((model.ravel() - target)[pick] ** 2).sum()), (coef, harmonics)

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
    coef, harmonics = solve(period, tilt)[1]
    return coef, period, tilt, harmonics


# ---- Joint model -----------------------------------------------------------
# image = stripes + defects. A term is kept only when it lowers the misfit, counted in
# noise variances, by more than PENALTY for each number it adds.
#
# A model is (stripes, layout, defects):
#   stripes  [period, tilt, level, cos1, sin1, cos2, sin2, ..., slope_y, slope_x]
#   layout   (number of harmonics, slopes used?, tilt used?)
#   defects  [(shape, numbers), ...] with numbers as read by unpack()
SHAPES = {"round": 4, "round_sharp": 5, "oval": 6, "oval_sharp": 7}   # numbers per defect
LOG_MIN, SHARP_MAX = np.log(0.6), np.log(6.0)   # smallest size (px) and sharpest edge, as logs


def unpack(shape, p):
    """Any shape -> (amp, cx, cy, log_sx, log_sy, theta, sharpness)."""
    if shape == "round":
        return p[0], p[1], p[2], p[3], p[3], 0.0, 1.0
    if shape == "round_sharp":
        return p[0], p[1], p[2], p[3], p[3], 0.0, np.exp(p[4])
    return p[0], p[1], p[2], p[3], p[4], p[5], (np.exp(p[6]) if shape == "oval_sharp" else 1.0)


def defect_image(defect, y, x):
    amp, cx, cy, log_sx, log_sy, theta, sharp = unpack(*defect)
    c, s = np.cos(theta), np.sin(theta)
    u = ((x - cx) * c + (y - cy) * s) * np.exp(-log_sx)
    v = (-(x - cx) * s + (y - cy) * c) * np.exp(-log_sy)
    r2 = 0.5 * (u * u + v * v)
    return amp * np.exp(-(r2 if sharp == 1.0 else r2 ** sharp))


def convert(defect, shape):
    """Starting numbers for another shape."""
    amp, cx, cy, log_sx, log_sy, theta, sharp = unpack(*defect)
    log_sharp = np.log(max(sharp, 1.5))
    mean = (log_sx + log_sy) / 2
    if abs(log_sx - log_sy) < 0.05:
        log_sx, log_sy = mean + 0.1, mean - 0.1
    return shape, np.array({"round": [amp, cx, cy, mean],
                            "round_sharp": [amp, cx, cy, mean, log_sharp],
                            "oval": [amp, cx, cy, log_sx, log_sy, theta],
                            "oval_sharp": [amp, cx, cy, log_sx, log_sy, theta, log_sharp]}[shape])


class Field:
    """Least-squares fit of stripes and defects together on one image."""

    def __init__(self, data, noise):
        self.data, self.noise = data, noise
        self.height, self.width = data.shape
        self.y, self.x = np.mgrid[:self.height, :self.width].astype(np.float64)

    def stripe_parts(self, stripes, layout):
        """Images that the stripe numbers from `level` on multiply."""
        harmonics, slopes, tilted = layout
        angle = 2 * np.pi * (self.x - (stripes[1] if tilted else 0.0) * (self.y - (self.height - 1) / 2)) / stripes[0]
        columns = [np.ones_like(angle)]
        for h in range(1, harmonics + 1):
            columns += [np.cos(h * angle), np.sin(h * angle)]
        if slopes:
            columns += [(self.y - (self.height - 1) / 2) / self.height, (self.x - (self.width - 1) / 2) / self.width]
        return np.stack(columns)

    def image(self, model):
        stripes, layout, defects = model
        out = np.tensordot(stripes[2:], self.stripe_parts(stripes, layout), 1)
        for defect in defects:
            out = out + defect_image(defect, self.y, self.x)
        return out

    def size(self, model):
        """How many numbers the model uses."""
        _, (harmonics, slopes, tilted), defects = model
        return 2 + 2 * harmonics + 2 * slopes + tilted + sum(SHAPES[s] for s, _ in defects)

    def score(self, model, cost):
        return cost + PENALTY * self.size(model)

    def jacobian(self, model):
        """Change of every pixel per unit change of every number."""
        stripes, layout, defects = model
        basis = self.stripe_parts(stripes, layout)
        base = np.tensordot(stripes[2:], basis, 1)
        columns = []
        for i, step in ((0, 1e-4), (1, 1e-5)):
            if i == 1 and not layout[2]:
                columns.append(np.zeros_like(base))
                continue
            moved = stripes.copy()
            moved[i] += step
            columns.append((np.tensordot(stripes[2:], self.stripe_parts(moved, layout), 1) - base) / step)
        columns += list(basis)
        for shape, p in defects:
            here = defect_image((shape, p), self.y, self.x)
            for i in range(p.size):
                moved = p.copy()
                moved[i] += 1e-4
                columns.append((defect_image((shape, moved), self.y, self.x) - here) / 1e-4)
        return np.stack([c.ravel() for c in columns], axis=1)

    def clip(self, model):
        """Keep defects inside sensible bounds."""
        stripes, layout, defects = model
        top = np.log(max(self.height, self.width) / 2)
        fixed = []
        for shape, p in defects:
            p = p.copy()
            p[0] = np.clip(p[0], -2, 2)
            p[1], p[2] = np.clip(p[1], -1, self.width), np.clip(p[2], -1, self.height)
            p[3] = np.clip(p[3], LOG_MIN, top)
            if p.size >= 6:
                p[4] = np.clip(p[4], LOG_MIN, top)
            if shape.endswith("sharp"):
                p[-1] = np.clip(p[-1], 0.0, SHARP_MAX)
            fixed.append((shape, p))
        return stripes, layout, fixed

    def step(self, model, move):
        stripes, layout, defects = model
        n = stripes.size
        moved = []
        for shape, p in defects:
            moved.append((shape, p + move[n:n + p.size]))
            n += p.size
        return self.clip((stripes + move[:stripes.size], layout, moved))

    def fit(self, model, rounds=25):
        """Damped least squares over all numbers at once. Returns (model, cost / noise^2)."""
        model = self.clip(model)
        error = self.data - self.image(model)
        cost, damping = float((error ** 2).sum()), 1e-3
        fresh = True
        for _ in range(rounds):
            if fresh:
                jac = self.jacobian(model)
                normal, slope = jac.T @ jac, jac.T @ error.ravel()
            scale = np.diag(np.diag(normal) + 1e-9)
            trial = self.step(model, np.linalg.solve(normal + damping * scale, slope))
            trial_error = self.data - self.image(trial)
            trial_cost = float((trial_error ** 2).sum())
            fresh = trial_cost < cost
            if fresh:
                small = cost - trial_cost < 0.01 * self.noise ** 2
                model, error, cost, damping = trial, trial_error, trial_cost, damping / 5
                if small:
                    break
            else:
                damping *= 8
                if damping > 1e6:
                    break
        return model, cost / self.noise ** 2

    def best(self, options):
        """Fit every option and return the one with the lowest penalised misfit."""
        fitted = [self.fit(option) for option in options]
        return min(fitted, key=lambda mc: self.score(*mc))

    def pick_stripes(self, model, cost):
        """Simplest stripe description the data allow."""
        stripes, (harmonics, slopes, tilted), defects = model
        most = int(max(1, min(5, np.ceil(stripes[0] / 2) - 1)))
        level, waves = stripes[2:3], stripes[3:3 + 2 * harmonics]
        best = (model, cost)
        for h in range(1, most + 1):
            for s in (False, True):
                for t in (False, True):
                    if (h, s, t) == (harmonics, slopes, tilted):
                        continue
                    w = np.zeros(2 * h)
                    w[:min(w.size, waves.size)] = waves[:w.size]
                    start = np.concatenate([[stripes[0], stripes[1] if t else 0.0], level, w, np.zeros(2 * s)])
                    trial = self.fit((start, (h, s, t), defects), 8)
                    if self.score(*trial) < self.score(*best):
                        best = trial
        return best

    def reshape(self, model, cost, i):
        """Best shape for defect i: the four single shapes, then two round spots if it came out long."""
        stripes, layout, defects = model
        before, after = defects[:i], defects[i + 1:]
        options = [(stripes, layout, before + [convert(defects[i], s)] + after) for s in SHAPES if s != defects[i][0]]
        model, cost = min([(model, cost), self.best(options)], key=lambda mc: self.score(*mc))
        return self.split(model, cost, i)

    def split(self, model, cost, i):
        """Try to describe a long defect as two round spots."""
        stripes, layout, defects = model
        amp, cx, cy, log_sx, log_sy, theta, _ = unpack(*defects[i])
        if log_sy > log_sx:
            log_sx, log_sy, theta = log_sy, log_sx, theta + np.pi / 2
        if log_sx - log_sy < np.log(1.3) or len(defects) >= MAX_PARTS:
            return model, cost
        dx, dy = np.exp(log_sx) * np.cos(theta), np.exp(log_sx) * np.sin(theta)
        rest = defects[:i] + defects[i + 1:]
        options = [(stripes, layout, rest + [("round", np.array([amp, cx + k * dx, cy + k * dy, log_sy])) for k in (-reach, reach)])
                   for reach in (0.8, 1.2)]
        return min([(model, cost), self.best(options)], key=lambda mc: self.score(*mc))

    def join(self, model, cost, i, j):
        """Try to describe defects i and j as a single one."""
        stripes, layout, defects = model
        a, b = unpack(*defects[i]), unpack(*defects[j])
        gap = np.hypot(a[1] - b[1], a[2] - b[2])
        if a[0] * b[0] < 0 or gap > 3 * np.exp(max(a[3:5])) + 3 * np.exp(max(b[3:5])):
            return model, cost
        wa, wb = (abs(p[0]) * np.exp(p[3] + p[4]) for p in (a, b))
        mix = lambda k: (wa * a[k] + wb * b[k]) / (wa + wb)
        start = ("oval", np.array([mix(0), mix(1), mix(2), np.log(np.exp(mix(3)) / 2 + gap / 2 + 0.3),
                                   mix(4), np.arctan2(b[2] - a[2], b[1] - a[1])]))
        rest = [d for k, d in enumerate(defects) if k not in (i, j)]
        options = [(stripes, layout, rest + [start if s == "oval" else convert(start, s)]) for s in SHAPES]
        return min([(model, cost), self.best(options)], key=lambda mc: self.score(*mc))

    def strongest(self, rest):
        """Best-matching bump in the leftover: (score, row, column, size)."""
        best = (0.0, 0, 0, SCALES[0])
        for scale in SCALES:
            z = match_score(rest, scale, self.noise)
            row, col = np.unravel_index(np.argmax(np.abs(z)), z.shape)
            if abs(z[row, col]) > best[0]:
                best = (abs(z[row, col]), row, col, scale)
        return best

    def solve(self, model):
        """Add defects one at a time, refitting everything each time, then settle the choices."""
        model, cost = self.fit(model)
        for _ in range(MAX_PARTS):
            rest = self.data - self.image(model)
            z, row, col, scale = self.strongest(rest)
            if z < Z_FIND or len(model[2]) >= MAX_PARTS:
                break
            stripes, layout, defects = model
            # Amplitude that best matches this bump, so the fit starts in the right place.
            bump = defect_image(("round", np.array([1.0, col, row, np.log(scale)])), self.y, self.x)
            found = ("round", np.array([(rest * bump).sum() / (bump ** 2).sum(), col, row, np.log(scale)]))
            trial, trial_cost = self.fit((stripes, layout, defects + [found]))
            before = self.score(model, cost)
            trial, trial_cost = self.reshape(trial, trial_cost, len(defects))
            for i in range(len(defects)):
                if i < len(trial[2]) - 1:
                    trial, trial_cost = self.join(trial, trial_cost, i, len(trial[2]) - 1)
            if self.score(trial, trial_cost) >= before:
                break
            model, cost = trial, trial_cost
        model, cost = self.pick_stripes(model, cost)
        for i in range(len(model[2])):
            model, cost = self.reshape(model, cost, i)
        return model, cost


def same_defect(a, b):
    """No-dip rule: two parts are one defect if brightness does not dip between them."""
    pa, pb = unpack(*a), unpack(*b)
    if np.hypot(pa[1] - pb[1], pa[2] - pb[2]) <= MERGE:
        return True
    if pa[0] * pb[0] < 0:
        return False
    xs = np.array([pa[1], pb[1], (pa[1] + pb[1]) / 2])
    ys = np.array([pa[2], pb[2], (pa[2] + pb[2]) / 2])
    values = np.abs(defect_image(a, ys, xs) + defect_image(b, ys, xs))
    return values[2] >= NO_DIP * min(values[0], values[1])


def defect_points(defects, shape):
    """One [x, y] per defect."""
    label = list(range(len(defects)))
    for i in range(len(defects)):
        for j in range(i):
            if same_defect(defects[i], defects[j]):
                label = [label[j] if k == label[i] else k for k in label]
    points = []
    for group in dict.fromkeys(label):
        members = [unpack(*d) for d, k in zip(defects, label) if k == group]
        weights = np.array([abs(p[0]) * np.exp(p[3] + p[4]) for p in members])
        x = sum(p[1] * w for p, w in zip(members, weights)) / weights.sum()
        y = sum(p[2] * w for p, w in zip(members, weights)) / weights.sum()
        points.append([int(np.clip(round(x), 0, shape[1] - 1)), int(np.clip(round(y), 0, shape[0] - 1))])
    return points


def joint_model(mean, raw, keep, tilt, line):
    """(image, points) from the joint fit, or None if what is left is not plain noise."""
    height, width = mean.shape
    spectrum = np.abs(np.fft.rfft((line - line.mean()) * np.hanning(line.size), 16 * line.size))
    freqs = np.fft.rfftfreq(16 * line.size)
    band = (freqs > 2.0 / width) & (freqs < 1 / 3)
    if not band.any() or spectrum[band].max() <= 0:
        return None
    period = 1 / freqs[band][np.argmax(spectrum[band])]
    use = ~grow(keep, 3)
    noise = robust_std(raw[use])
    coef, period, tilt, harmonics = fit_stripes(mean, use, period, tilt)
    waves = coef[3:3 + 2 * harmonics]
    stripes = np.concatenate([[period, tilt], coef[:1], waves, coef[1:3]])
    field = Field(mean, noise)
    model, _ = field.solve((stripes, (harmonics, True, True), []))
    image = field.image(model)
    rest = mean - image
    # Accept only if what is left looks like plain noise, along and across the stripes.
    fold, _, pad = tilt_line(rest, model[0][1])
    fold = fold[pad:-pad]
    fold = fold[np.isfinite(fold)]
    flat_enough = fold.std() < 1.5 * 1.2533 * noise / np.sqrt(height)
    smooth_enough = field.strongest(rest)[0] < Z_ACCEPT
    if flat_enough and smooth_enough and robust_std(rest) < 1.10 * noise and np.isfinite(image).all():
        return image, defect_points(model[2], mean.shape)
    return None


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
            exact = joint_model(mean, raw, keep, tilt, line)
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
