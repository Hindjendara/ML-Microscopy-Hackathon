# ML-Microscopy-Hackathon

Our entry for **SPARE: SEM Pattern and Anomaly Recovery with limited Exposure**. Given as few noisy, low-beam SEM frames as possible, rebuild the clean image of a patterned film and report one `[x, y]` point per defect.

## Layout

| Path | What it is |
|---|---|
| `pattern1/run.py` | **Current Pattern 1 method (v3).** The only file the scorer needs; NumPy only. |
| `pattern1/convert.py` | Turns the public frames into the scorer's input layout. |
| `pattern1/benchmark.py` | Compares methods on made-up fields with known answers. |
| `pattern1/test_local.py` | Checks `run.py` on the public frames (needs `scikit-image`). |
| `pattern1/versions/` | Earlier methods, kept for comparison. |
| `pattern2/run.py` | **Current Pattern 2 method.** Needs `weights.npz` beside it; NumPy only. |
| `pattern2/training/` | Makes the training images and trains the network (PyTorch, SciPy). |
| `docs/` | Proposal for the no-dip merge and auto-chosen defect shape. |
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

The defect types in the benchmark are our guesses, so these numbers rank the methods but do not predict the portal score. `run_v2_nodip_auto.py` was rebuilt from the proposal PDF and is not the original file.

## Pattern 2 method

Pattern 2 is a real SEM image with very heavy noise: about 0.3 on a 0 to 1 scale, smeared along the rows, with 28% of pixels clipped to black or white. A formula cannot describe it, so a small neural network cleans it.

1. Average the declared frames.
2. Clean the average with a small U-Net, written in NumPy.
3. Take a running median along the lines to get the regular pattern, and subtract it.
4. Report each large, compact dark spot (at least 0.38 darker than the pattern). On the public field that is the two line breaks. Whether the two smaller notches also count is still being tested on the portal.

5. Return the cleaned image as it is.

The network was trained only on 14,000 made-up SEM images. Each gets the portal's own recipe (scan noise, 8-bit rounding, 1%-99% stretch, clipping), with the noise measured on the organisers' close-up practice view. An earlier network (`pattern2/versions/weights_v1.npz`) used a rougher noise guess and its output was too flat: on real close-up frames, against frames it had not seen, the retrained one scores 0.521 SSIM where the old one scored 0.498, and the brightness error in bright areas drops from 0.17 to 0.05. We also tried training on half of the public field. It was no better on the other half, so it had only memorised the half it saw.

## Pattern 2 results

**Portal:** the first version (1 x 1 kV, no grain put back) did not qualify. It missed both the SSIM bar of 0.56 and the F1 bar of 0.80, so the table below was too optimistic about the hidden fields. That run reported exactly the four dark spots, so the hidden defect list is not simply those four. A second run (8 x 1 kV, 20% grain, the four spots plus one dash) also missed both bars. We do not yet know which marks count; the current rule (step 4) is a test of one reading.

Our own checks of that first version on the public field. The network never saw it in training, but the defect limits were set on it. SSIM is against a stand-in: our own reconstruction from the frames *not* used.

| Frames (1 kV) | SSIM, mean (lowest) | Defects found | False alarms | F1 |
|---|---|---|---|---|
| 1 (all 17 slots) | 0.920 (0.899) | 62 of 68 | 5 | 0.919 |
| 2 (12 random sets) | 0.947 (0.936) | 48 of 48 | 0 | 1.000 |
| 4 (12 random sets) | 0.964 (0.960) | 48 of 48 | 0 | 1.000 |

Limits: the real reference and defect list are hidden. We took the four dark spots visible in the 17-frame average as the defects. The stand-in comes from the same network, so its SSIM is probably optimistic. The defect finder expects straight lines that run across or down the image.

## Run it

```sh
python -m pip install numpy

# Public frames -> scorer layout -> prediction
python pattern1/convert.py data/spare-pattern-1-frames local-inputs --frames 500v=1
python pattern1/run.py --inputs local-inputs/inputs.json --output prediction.zip

# Pattern 2
python pattern1/convert.py data/spare-pattern-2-frames local-inputs-2 --frames 1kv=1
python pattern2/run.py --inputs local-inputs-2/inputs.json --output prediction-2.zip

# Compare Pattern 1 methods
python pattern1/benchmark.py pattern1/versions/run_v2.py pattern1/run.py --fields 30 --voltage 500v
```

Build the upload ZIPs (`run.py` must sit at the root), in PowerShell:

```powershell
New-Item -ItemType Directory -Force submissions
Compress-Archive -Force pattern1/run.py submissions/pattern1-v3.zip
Compress-Archive -Force pattern2/run.py, pattern2/weights.npz submissions/pattern2-v6a.zip
```

Two Pattern 2 variants are being tested on the portal. They return the same image and differ only in which marks they report:

| Variant | Reports | Settings in `pattern2/run.py` |
|---|---|---|
| v6a (the file as committed) | the two line breaks | `MIN_MASS = 75.0`, `MAX_MASS = 1e9` |
| v6b | the two notches | `MIN_MASS = 15.0`, `MAX_MASS = 75.0` |

