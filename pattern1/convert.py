"""Turn the public Pattern 1 download (one file per frame) into the scorer's stack layout.

Example: python convert.py ~/Downloads/spare-pattern-1-frames local-inputs --frames 500v=1
"""

import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("target", type=Path)
parser.add_argument("--frames", nargs="+", required=True, help="setting=slot,slot  e.g. 500v=1 1kv=2,3")
options = parser.parse_args()

manifest = json.loads((options.source / "inputs.json").read_text(encoding="utf-8"))
frame_ids = {}
for item in options.frames:
    setting, slots = item.split("=")
    frame_ids[setting] = [int(slot) for slot in slots.split(",")]
fields = list(manifest["cases"])
for setting, slots in frame_ids.items():
    folder = options.target / "frames" / setting
    folder.mkdir(parents=True, exist_ok=True)
    for field in fields:
        names = [f"{slot:02d}.npy" if len(fields) == 1 else f"{field}-{slot:02d}.npy" for slot in slots]
        stack = np.stack([np.load(options.source / "frames" / setting / name) for name in names])
        np.save(folder / f"{field}.npy", stack.astype(np.float32))
manifest["frame_ids"] = frame_ids
(options.target / "inputs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("wrote", options.target, frame_ids)
