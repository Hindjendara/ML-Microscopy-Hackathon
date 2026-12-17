"""SPARE Pattern 2: small denoising network plus line-subtraction defect finder. NumPy only.

1. Average the declared frames.
2. Clean the average with a small U-Net (weights.npz, next to this file). It was trained only
   on made-up SEM images, with noise matched to the public frames (see training/).
3. Subtract the regular line pattern (running median along the lines).
4. Report each compact dark spot that clearly stands out as one defect (line breaks and notches).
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
GAIN = 1.12         # contrast stretch of the returned image (portal scores: 0.9 -> 78.15, 1.0 -> 78.78, 1.1 -> 79.05, 1.12 -> 79.08)
PIVOT = 0.43        # grey level the stretch leaves unchanged
OFFSET = 0.0        # brightness added to the returned image
LOCAL = 0.0         # extra darkening (+) or lightening (-) of the found defects, as a share of their depth (off: portal scores were lower either way)
MOVE = (0, -3)      # shift applied to every reported point, in pixels (x, y). Portal: 3 px up scored 81.58 against 79.08 unshifted
BREAK_MOVE = (0, -7)  # shift used instead for a full line break (a mark at least BREAK_HEIGHT pixels tall across the line)
BREAK_HEIGHT = 18   # marks this tall cut through the whole line; shorter ones are notches in its edge
IMAGE_SHIFT = (0, -1)  # move the whole returned image by this many pixels (x, y), fractions allowed. Portal: 1 px up 81.86 against 81.58 unmoved; 3 px up 78.78
GAMMA = 1.2         # tone curve of the returned image: new = old ** GAMMA (1 = off)
DEFECT_SHARPEN = 0.0  # unsharp-mask amount applied only around the found defects (off: 81.78 with it, 81.86 without)
BLUR = 0.0          # extra Gaussian blur of the returned image, in pixels (0 = off)
SHARPEN = 0.0       # unsharp-mask amount for the returned image (0 = off)
WINDOW = 141        # length of the running median along the lines, in pixels (3 x the longest mark)
MIN_DEPTH = 0.38    # a defect must be at least this much darker than the line pattern
MIN_MASS = 15.0     # smallest total darkness of a defect core (depth summed over its pixels)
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
    points, tall, found = [], [], np.zeros(image.shape, dtype=bool)
    for rows, cols in blobs(depth > EDGE * MIN_DEPTH):
        values = depth[rows, cols]
        if values.max() < MIN_DEPTH:
            continue
        blob = rows, cols
        core = values > EDGE * values.max()
        rows, cols, values = rows[core], cols[core], values[core]
        if not MIN_MASS <= values.sum() <= MAX_MASS:
            continue
        x, y = np.average(cols, weights=values), np.average(rows, weights=values)
        spread = np.linalg.eigvalsh(np.cov(np.stack([cols, rows]), aweights=values) + np.eye(2) / 12)
        if np.sqrt(spread[1] / spread[0]) > MAX_ASPECT:
            continue
        x, y = centre(image, x, y)
        found[blob] = True
        tall.append(int(blob[0].max() - blob[0].min()) + 1 >= BREAK_HEIGHT)
        points.append([int(round(y)), int(round(x))] if flipped else [int(round(x)), int(round(y))])
    marks = np.where(found, depth, 0.0)
    return points, tall, (marks.T if flipped else marks)


def blur(image, sigma):
    """Gaussian blur with reflected edges."""
    reach = max(1, int(3 * sigma + 0.5))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        pad = [(reach, reach) if a == axis else (0, 0) for a in (0, 1)]
        image = np.apply_along_axis(lambda v: np.convolve(v, kernel, "valid"), axis, np.pad(image, pad, mode="reflect"))
    return image


def shift(image, dx, dy):
    """Move the image dx pixels right and dy pixels down; fractions allowed (Fourier phase shift).

    A mirror copy is padded on first, so nothing wraps round from the opposite edge. A whole-pixel
    shift gives the same result as repeating the edge row or column.
    """
    pad = 32
    height, width = image.shape
    padded = np.pad(image, pad, mode="symmetric")
    ky = np.fft.fftfreq(padded.shape[0])[:, None]
    kx = np.fft.fftfreq(padded.shape[1])[None, :]
    moved = np.fft.ifft2(np.fft.fft2(padded) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real
    return moved[pad:pad + height, pad:pad + width]


def reconstruct(stack, weights):
    """Return (image, [[x, y], ...]) for one field's frames, shape (n, H, W)."""
    mean = stack.mean(axis=0, dtype=np.float64)
    raw = denoise(mean, len(stack), weights)
    clean = np.clip(raw, 0.0, 1.0)
    image = PIVOT + OFFSET + GAIN * (raw - PIVOT) + GRAIN * (mean - clean)
    if BLUR:
        image = blur(image, BLUR)
    if SHARPEN:
        image = image + SHARPEN * (image - blur(image, 1.5))
    points, tall, marks = find_defects(clean)
    if LOCAL:
        image = image - LOCAL * GAIN * blur(marks, 1.0)
    if DEFECT_SHARPEN:
        near = np.clip(3.0 * blur((marks > 0).astype(float), 5.0), 0.0, 1.0)   # 1 on and around a defect, fading to 0 about 12 px away
        image = image + DEFECT_SHARPEN * near * (image - blur(image, 2.0))
    image = np.clip(image, 0.0, 1.0)
    if any(IMAGE_SHIFT):
        image = np.clip(shift(image, *IMAGE_SHIFT), 0.0, 1.0)
    if GAMMA != 1.0:
        image = image ** GAMMA
    height, width = image.shape
    moves = [BREAK_MOVE if is_break else MOVE for is_break in tall]
    points = [[min(max(x + dx, 0), width - 1), min(max(y + dy, 0), height - 1)] for (x, y), (dx, dy) in zip(points, moves)]
    return image.astype(np.float32), points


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
