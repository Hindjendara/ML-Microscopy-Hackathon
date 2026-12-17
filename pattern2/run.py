"""SPARE Pattern 2: small denoising network plus line-subtraction defect finder. NumPy only.

1. Average the declared frames.
2. Clean the average with a small U-Net (weights.npz, next to this file). It was trained only
   on made-up SEM images, with noise matched to the public frames (see training/).
3. Subtract the regular line pattern (running median along the lines).
4. Report each large, compact dark spot that clearly stands out as one defect.
5. Return the cleaned image as it is. The network was trained with the portal's own recipe
   (scan noise, 8-bit rounding, 1%-99% stretch, clipping), so it needs no contrast fix.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

GRAIN = 0.0         # share of the measured grain put back into the returned image (off)
GAIN = 1.0          # contrast stretch of the returned image (off: the retrained network needs none)
PIVOT = 0.43        # grey level the stretch leaves unchanged
WINDOW = 141        # length of the running median along the lines, in pixels (3 x the longest mark)
MIN_DEPTH = 0.38    # a defect must be at least this much darker than the line pattern
MIN_MASS = 75.0     # smallest total darkness of a defect core (depth summed over its pixels)
MAX_MASS = 1e9      # largest total darkness of a defect core
MAX_ASPECT = 2.2    # longer shapes are treated as part of the pattern
BOX = 12            # half size of the window used to centre a defect, in pixels
MAX_SHIFT = 7.0     # ignore a dark core further away than this, in pixels
EDGE = 0.5          # the defect core is where the depth exceeds this share of its peak


# ---- Denoising network -----------------------------------------------------
def conv(x, weight, bias):
    """3 x 3 convolution with zero padding; x is (channels, height, width)."""
    channels, height, width = x.shape
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((weight.shape[0], height * width), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            out += weight[:, :, i, j] @ padded[:, i:i + height, j:j + width].reshape(channels, -1)
    return out.reshape(-1, height, width) + bias[:, None, None]


def block(x, weights, name):
    layer = 0
    while f"{name}.{layer}.weight" in weights:
        x = np.maximum(conv(x, weights[f"{name}.{layer}.weight"], weights[f"{name}.{layer}.bias"]), 0)
        layer += 1
    return x


def halve(x):
    c, h, w = x.shape
    return x.reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))


def double(x):
    return x.repeat(2, axis=1).repeat(2, axis=2)


def network(mean, count, weights):
    h, w = mean.shape
    split = mean.reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2) - 0.45
    x = np.concatenate([split, np.full((1, h // 2, w // 2), count ** -0.5)]).astype(np.float32)
    a = block(x, weights, "e1")
    b = block(halve(a), weights, "e2")
    c = block(halve(b), weights, "e3")
    b = block(np.concatenate([double(c), b]), weights, "d2")
    a = block(np.concatenate([double(b), a]), weights, "d1")
    out = conv(a, weights["o.weight"], weights["o.bias"])
    return out.reshape(2, 2, h // 2, w // 2).transpose(2, 0, 3, 1).reshape(h, w) + 0.45


def denoise(mean, count, weights):
    """Average the network over the four mirror images."""
    height, width = mean.shape
    padded = np.pad(mean, ((8, 8 + -height % 8), (8, 8 + -width % 8)), mode="reflect")
    total = 0.0
    for flip in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        total = total + network(padded[::flip[0], ::flip[1]], count, weights)[::flip[0], ::flip[1]]
    return (total / 4)[8:8 + height, 8:8 + width].astype(np.float64)


# ---- Defects ---------------------------------------------------------------
def line_pattern(image):
    """Running median along the rows."""
    reach = WINDOW // 2
    padded = np.pad(image, ((0, 0), (reach, reach)), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=1), axis=2)


def blobs(mask):
    """Yield (rows, cols) for each 4-connected group of True pixels."""
    seen = ~mask
    height, width = mask.shape
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        todo, group = [(r0, c0)], []
        while todo:
            r, c = todo.pop()
            group.append((r, c))
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= rr < height and 0 <= cc < width and not seen[rr, cc]:
                    seen[rr, cc] = True
                    todo.append((rr, cc))
        yield tuple(np.array(group).T)


def centre(image, x, y):
    """Halfway between the centre of the lost brightness and the centre of the dark core.

    The two differ by a few pixels when a defect touches a dark line, and either could be
    the annotated spot; the midpoint stays close to both.
    """
    top, left = max(0, int(y) - BOX), max(0, int(x) - BOX)
    patch = image[top:int(y) + BOX + 1, left:int(x) + BOX + 1]
    limit = patch.min() + 0.25 * (np.percentile(patch, 85) - patch.min())
    darkest = np.unravel_index(patch.argmin(), patch.shape)
    for rows, cols in blobs(patch < limit):
        if np.any((rows == darkest[0]) & (cols == darkest[1])):
            weight = limit - patch[rows, cols]
            core_x, core_y = left + np.average(cols, weights=weight), top + np.average(rows, weights=weight)
            if np.hypot(core_x - x, core_y - y) <= MAX_SHIFT:
                return (x + core_x) / 2, (y + core_y) / 2
    return x, y


def find_defects(image):
    """One [x, y] per dark mark that the line pattern does not explain."""
    flipped = np.median(image, axis=0).var() > np.median(image, axis=1).var()   # lines run up and down
    if flipped:
        image = image.T
    depth = line_pattern(image) - image
    points = []
    for rows, cols in blobs(depth > EDGE * MIN_DEPTH):
        values = depth[rows, cols]
        if values.max() < MIN_DEPTH:
            continue
        core = values > EDGE * values.max()
        rows, cols, values = rows[core], cols[core], values[core]
        if not MIN_MASS <= values.sum() <= MAX_MASS:
            continue
        x, y = np.average(cols, weights=values), np.average(rows, weights=values)
        spread = np.linalg.eigvalsh(np.cov(np.stack([cols, rows]), aweights=values) + np.eye(2) / 12)
        if np.sqrt(spread[1] / spread[0]) > MAX_ASPECT:
            continue
        x, y = centre(image, x, y)
        points.append([int(round(y)), int(round(x))] if flipped else [int(round(x)), int(round(y))])
    return points


def reconstruct(stack, weights):
    """Return (image, [[x, y], ...]) for one field's frames, shape (n, H, W)."""
    mean = stack.mean(axis=0, dtype=np.float64)
    raw = denoise(mean, len(stack), weights)
    clean = np.clip(raw, 0.0, 1.0)
    image = np.clip(PIVOT + GAIN * (raw - PIVOT) + GRAIN * (mean - clean), 0.0, 1.0)
    return image.astype(np.float32), find_defects(clean)


def run(inputs, output):
    weights = {k: v.astype(np.float32) for k, v in np.load(Path(__file__).with_name("weights.npz")).items()}
    manifest = json.loads(inputs.read_text(encoding="utf-8"))
    counts = {setting: len(slots) for setting, slots in manifest["frame_ids"].items()}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        defects = {}
        for field in manifest["cases"]:
            stacks = [
                np.load(inputs.parent / "frames" / setting / f"{field}.npy", allow_pickle=False)
                for setting, count in counts.items() if count
            ]
            image, defects[field] = reconstruct(np.concatenate(stacks), weights)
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
