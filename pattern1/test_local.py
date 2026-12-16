"""Local check only (not the portal score). Needs scikit-image for SSIM."""
import json, subprocess, sys, tempfile, zipfile, io
from pathlib import Path
import numpy as np
from skimage.metrics import structural_similarity as ssim

here = Path(__file__).parent
src = Path(sys.argv[1]).expanduser()
load = lambda s, i: np.load(src / "frames" / s / f"{i:02d}.npy").astype(np.float64)
all_ids = {"500v": range(1, 7), "1kv": range(1, 6)}

def go(frames):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run([sys.executable, here / "convert.py", src, tmp / "in", "--frames", *frames], check=True, capture_output=True)
        subprocess.run([sys.executable, here / "run.py", "--inputs", tmp / "in" / "inputs.json", "--output", tmp / "p.zip"], check=True)
        with zipfile.ZipFile(tmp / "p.zip") as z:   # close it, or Windows cannot delete the folder
            sub = json.loads(z.read("submission.json"))
            img = np.load(io.BytesIO(z.read("images/pattern-1.npy")))
    used = {f.split("=")[0]: [int(x) for x in f.split("=")[1].split(",")] for f in frames}
    held = [load(s, i) for s in all_ids for i in all_ids[s] if i not in used.get(s, [])]
    ref = np.mean(held, axis=0)
    rng = ref.max() - ref.min()
    raw = np.mean([load(s, i) for s in used for i in used[s]], axis=0)
    print(f"{' '.join(frames):14s} ours {ssim(img.astype(np.float64), ref, data_range=rng):.3f}  plain average {ssim(raw, ref, data_range=rng):.3f}  defects {sub['defects']['pattern-1']}  {img.dtype} {img.shape}  counts {sub['frames_by_setting']}")

for s in all_ids:
    for i in all_ids[s]:
        go([f"{s}={i}"])
go(["500v=1,2"]); go(["500v=1", "1kv=1"])
