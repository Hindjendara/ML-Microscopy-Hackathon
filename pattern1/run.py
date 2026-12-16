"""SPARE Pattern 1: stripe template plus defect patch. NumPy only."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

K = 4.5        # defect threshold, in robust noise units
SIGMA = 1.2    # smoothing of the leftover image, in pixels
MIN_AREA = 6   # smallest blob kept as a defect, in pixels
TILT = 0.2     # largest stripe tilt searched, in pixels sideways per row


def smooth(image, sigma):
    radius = max(1, int(3 * sigma + 0.5))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    out = np.pad(image, radius, mode="reflect")
    out = np.apply_along_axis(np.convolve, 0, out, kernel, "valid")
    return np.apply_along_axis(np.convolve, 1, out, kernel, "valid")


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


def stripe_template(mean):
    """Defect-free image for near-vertical stripes, allowing a small tilt."""
    height, width = mean.shape
    pad = int(np.ceil(TILT * height / 2)) + 1
    grid = np.arange(-pad, width + pad, dtype=np.float64)
    columns = np.arange(width, dtype=np.float64)
    offsets = np.arange(height) - (height - 1) / 2

    def profile(tilt):
        rows = np.stack([
            np.interp(grid, columns - tilt * dy, row, left=np.nan, right=np.nan)
            for dy, row in zip(offsets, mean)
        ])
        enough = np.isfinite(rows).sum(axis=0) >= max(3, height // 8)
        line = np.full(grid.size, np.nan)
        line[enough] = np.nanmedian(rows[:, enough], axis=0)
        return line

    best_tilt, best_line, best_score = 0.0, profile(0.0), None
    best_score = np.nanvar(best_line[pad:-pad])
    for tilt in np.linspace(-TILT, TILT, 41):
        line = profile(tilt)
        score = np.nanvar(line[pad:-pad])
        if score > 1.02 * best_score:
            best_tilt, best_line, best_score = tilt, line, score
    known = np.isfinite(best_line)
    best_line = np.interp(grid, grid[known], best_line[known])
    return np.stack([np.interp(columns - best_tilt * dy, grid, best_line) for dy in offsets])


def reconstruct(stack):
    """Return (image, [[x, y], ...]) for one field's frames, shape (n, H, W)."""
    mean = stack.mean(axis=0, dtype=np.float64)
    # Stripes run along the axis whose median profile varies less.
    flipped = np.median(mean, axis=0).var() < np.median(mean, axis=1).var()
    if flipped:
        mean = mean.T
    template = stripe_template(mean)
    # Slow brightness change along the stripes: one offset per row.
    drift = np.median(mean - template, axis=1)
    template = template + smooth(drift[:, None], 4.0)
    if flipped:
        mean, template = mean.T, template.T
    leftover = smooth(mean - template, SIGMA)
    noise = 1.4826 * np.median(np.abs(leftover - np.median(leftover))) + 1e-12
    mask = np.abs(leftover) > K * noise
    keep = np.zeros_like(mask)
    points = []
    for rows, cols in blobs(mask):
        if rows.size < MIN_AREA:
            continue
        keep[rows, cols] = True
        weight = np.abs(leftover[rows, cols])
        x = int(round(float((cols * weight).sum() / weight.sum())))
        y = int(round(float((rows * weight).sum() / weight.sum())))
        points.append([x, y])
    soft = smooth(grow(keep, 2).astype(np.float64), 1.0)
    return (template + soft * leftover).astype(np.float32), points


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
