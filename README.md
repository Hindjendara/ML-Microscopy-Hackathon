# ML-Microscopy-Hackathon

Our entry for **SPARE: SEM Pattern and Anomaly Recovery with limited Exposure**. Given as few noisy, low-beam SEM frames as possible, rebuild the clean image of a patterned film and report one `[x, y]` point per defect.

## Layout

| Path | What it is |
|---|---|
| `pattern1/run.py` | **Current method (v3).** The only file the scorer needs; NumPy only. |
| `pattern1/convert.py` | Turns the public frames into the scorer's input layout. |
| `pattern1/benchmark.py` | Compares methods on made-up fields with known answers. |
| `pattern1/test_local.py` | Checks `run.py` on the public frames (needs `scikit-image`). |
| `pattern1/versions/` | Earlier methods, kept for comparison. |
| `docs/` | Proposal for the no-dip merge and auto-chosen defect shape. |
| `data/` | Public frames. Not in git: download them from the portal. |
| `submissions/` | Upload ZIPs. Not in git: rebuilt from `run.py`. |

Unzip the portal downloads so that you have `data/spare-pattern-1-frames/` and `data/spare-pattern-2-frames/`.

## Method (v3)

The image is modelled as stripes plus defects, and all the numbers are fitted together by least squares.

1. Average the declared frames and turn the image so the stripes run up and down.
2. Make a rough stripe template and a rough defect list. This is also the backup answer.
3. Fit the stripes as a level plus a sine wave. Add defects one at a time, strongest first, refitting everything after each one.
4. Keep an extra term only if the data clearly need it. This applies to stripe tilt, brightness slopes, harmonics, oval or sharp-edged defects, and reading a long defect as one spot or two.
5. Report one point per defect. Two spots count as one defect if the brightness does not dip between them (the no-dip rule).
6. If what is left over does not look like plain noise, return the backup answer.

Step 4 is the main change from v2. On the public field, all 11 frames together show a pure sine wave and one soft spot, so the extra slopes and harmonics v2 always fitted only added noise.

## Results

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

## Run it

```sh
python -m pip install numpy

# Public frames -> scorer layout -> prediction
python pattern1/convert.py data/spare-pattern-1-frames local-inputs --frames 500v=1
python pattern1/run.py --inputs local-inputs/inputs.json --output prediction.zip

# Compare methods
python pattern1/benchmark.py pattern1/versions/run_v2.py pattern1/run.py --fields 30 --voltage 500v
```

Build the upload ZIP (`run.py` must sit at its root), in PowerShell:

```powershell
New-Item -ItemType Directory -Force submissions
Compress-Archive -Force pattern1/run.py submissions/pattern1-v3.zip
```
