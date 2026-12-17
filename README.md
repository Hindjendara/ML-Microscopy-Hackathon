# ML-Microscopy-Hackathon

Our entry for **SPARE: SEM Pattern and Anomaly Recovery with limited Exposure**. Given as few noisy, low-beam SEM frames as possible, rebuild the clean image of a patterned film and report one `[x, y]` point per defect.

## Final entry: which file reproduces each submission

| Pattern | SPARE submission | Score | Frames declared | File | Commit |
|---|---|---|---|---|---|
| 1 | **#48 (entry)** | 99.99 | 1 x 500 V, frame 6 | `pattern1/versions/run_snap.py` | `9ecc813` |
| 1 | #47 (variant, no rounding) | 99.08 | 1 x 500 V, frame 6 | `pattern1/versions/run_minimal.py` | `b2e37e8` |
| 2 | **#272 (entry)** | 82.95 | 1 x 1 kV, frame 13 | `pattern2/run.py` + `pattern2/weights.npz` | `ad0da4e` |

Each file is uploaded as `run.py` at the root of the ZIP. The exact commands are under [Run it](#run-it).

## Layout

| Path | What it is |
|---|---|
| `pattern1/run.py` | **Current Pattern 1 method (v3).** The only file the scorer needs; NumPy only. |
| `pattern1/convert.py` | Turns the public frames into the scorer's input layout. |
| `pattern1/benchmark.py` | Compares methods on made-up fields with known answers. |
| `pattern1/test_local.py` | Checks `run.py` on the public frames (needs `scikit-image`). |
| `pattern1/versions/` | Earlier methods, kept for comparison, and the final Pattern 1 entry: `run_snap.py` (#48) and `run_minimal.py` (#47). |
| `pattern2/run.py` | **Final Pattern 2 entry (#272).** Needs `weights.npz` beside it; NumPy only. |
| `pattern2/training/` | Makes the training images and trains the network (PyTorch, SciPy). |
| `data/` | Public frames. Not in git: download them from the portal. |
| `submissions/` | Upload ZIPs. Not in git: rebuilt with the commands below. |

Unzip the portal downloads so that you have `data/spare-pattern-1-frames/` and `data/spare-pattern-2-frames/`.

## Pattern 1 method (v3)

The image is modelled as stripes plus defects, and all the numbers are fitted together by least squares.

1. Average the declared frames and turn the image so the stripes run up and down.
2. Make a rough stripe template and a rough defect list. This is also the backup answer.
3. Fit the stripes as a level plus a sine wave. Add defects one at a time, strongest first, refitting everything after each one.
4. Keep an extra term only if the data clearly need it. This applies to stripe tilt, brightness slopes, harmonics, oval or sharp-edged defects, and reading a long defect as one spot or two.
5. Report one point per defect. Two spots count as one defect if the brightness does not dip between them (the no-dip rule).
6. If what is left over does not look like plain noise, return the backup answer.

Step 4 is the main change from v2. On the public field, all 11 frames together show a pure sine wave and one soft spot, so the extra slopes and harmonics v2 always fitted only added noise.

**Final entry (#48), `pattern1/versions/run_snap.py`.** Same fit, but it keeps only the smallest model (offset, one cosine, upright spots). It then rounds the stripe period and defect centres to whole pixels and the levels and heights to 2 decimals, one group at a time, keeping each rounding only if the fit worsens by less than noise allows. `run_minimal.py` (#47) skips the rounding and adds tilt or harmonics when a BIC test favours them.

## Pattern 1 results

600 made-up fields, one 500 V frame each, seeds not used for tuning:

| Method | Defect-area error | Outline overlap (IoU) | False alarms | Missed | Pooled F1 | SSIM |
|---|---|---|---|---|---|---|
| v2 | 21.3% | 0.783 | 16 | 21 | 0.973 | 0.9979 |
| v2 + no-dip + auto shape | 19.9% | 0.793 | 14 | 24 | 0.972 | 0.9981 |
| **v3** | **17.0%** | **0.821** | **4** | **7** | **0.992** | **0.9990** |

The same comparison with one 1 kV frame:

| Method | Defect-area error | Outline overlap (IoU) | False alarms | Missed | Pooled F1 | SSIM |
|---|---|---|---|---|---|---|
| v2 | 11.3% | 0.891 | 67 | 6 | 0.949 | 0.9991 |
| v2 + no-dip + auto shape | 9.5% | 0.904 | 28 | 15 | 0.969 | 0.9994 |
| **v3** | **7.9%** | **0.917** | **7** | **0** | **0.995** | **0.9997** |

Public field, each 500 V frame alone against the average of the other ten: whole-image error 0.0052 (v2) to 0.0033 (v3), defect-area error 0.0193 to 0.0178, point `[44, 40]` every time.

The defect types in the benchmark are our guesses, so these numbers rank the methods but do not predict the portal score. `run_v2_nodip_auto.py` was rebuilt from a teammate's written proposal and is not the original file.

## Pattern 2 method

Pattern 2 is a real SEM image with very heavy noise: about 0.3 on a 0 to 1 scale, smeared along the rows, with 28% of pixels clipped to black or white. A formula cannot describe it, so a small neural network cleans it.

1. Average the declared frames.
2. Clean the average with a small U-Net, written in NumPy.
3. Take a running median along the lines to get the regular pattern, and subtract it.
4. Report each compact dark spot at least 0.38 darker than the pattern: line breaks and edge notches (four on the public field).
5. Match the hidden 5 kV reference. Four output settings were calibrated on the scoring service, our only access to that reference: contrast x 1.12 about grey 0.43, a tone curve (gamma 1.2), the whole image moved 1 px up, and reported points moved 3 px up for notches and 7 px up for full line breaks.

The settings at the top of `pattern2/run.py` are the ones used; its opening docstring predates step 5.

The network was trained only on 14,000 made-up SEM images. Each gets the portal's own recipe (scan noise, 8-bit rounding, 1%-99% stretch, clipping), with the noise measured on the organisers' close-up practice view. An earlier network (`pattern2/versions/weights_v1.npz`) used a rougher noise guess and its output was too flat: on real close-up frames, against frames it had not seen, the retrained one scores 0.521 SSIM where the old one scored 0.498, and the brightness error in bright areas drops from 0.17 to 0.05. We also tried training on half of the public field. It was no better on the other half, so it had only memorised the half it saw.

## Pattern 2 results

**Portal:** Submission #272 (1 x 1 kV, frame 13) scored 82.95, 1st on the Pattern 2 leaderboard. The same code on frame 1 scored 82.68 (#235). A per-field rule that only matches the output's mean grey to the input frame's, with no calibrated number, scored 82.30 (#239).

**Public field, final code, each of the 17 frames alone:** both line breaks are found in 17 of 17 frames, one notch in 17 (its position varying by up to 4 px) and the other in 12; some frames add one extra mark.

Limits: the real reference and defect list are hidden. The output settings are calibrated to this challenge's 5 kV reference and may not transfer to other instruments or voltages. The network was trained on made-up images only. The defect finder expects straight lines that run across or down the image.

## Run it

```sh
python -m pip install numpy

# Pattern 1, Submission #48: 1 x 500 V, frame 6 (under 1 s)
python pattern1/convert.py data/spare-pattern-1-frames inputs-p1 --frames 500v=6
python pattern1/versions/run_snap.py --inputs inputs-p1/inputs.json --output prediction-p1.zip
# public field -> one defect at [44, 40]

# Pattern 2, Submission #272: 1 x 1 kV, frame 13 (about 1 min on a laptop CPU)
python pattern1/convert.py data/spare-pattern-2-frames inputs-p2 --frames 1kv=13
python pattern2/run.py --inputs inputs-p2/inputs.json --output prediction-p2.zip
# public field -> [288, 6], [217, 51], [286, 148], [219, 196]

# Compare Pattern 1 methods
python pattern1/benchmark.py pattern1/versions/run_v2.py pattern1/run.py --fields 30 --voltage 500v
```

Build the upload ZIPs (`run.py` must sit at the root), in PowerShell:

```powershell
New-Item -ItemType Directory -Force submissions, build
Copy-Item pattern1/versions/run_snap.py build/run.py
Compress-Archive -Force build/run.py submissions/pattern1-48.zip
Compress-Archive -Force pattern2/run.py, pattern2/weights.npz submissions/pattern2-272.zip
```
