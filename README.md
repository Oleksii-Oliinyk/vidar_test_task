# foasalsa

Converts microphone-array recordings into **First-Order Ambisonics (FOA)**, then computes **SALSA features**
([Nguyen et al., 2021](https://arxiv.org/abs/2110.00275)) from that FOA:

```
mic array audio [N, C, T] ──FoaConverter──▶ FOA [N, 4, T] ──FoaSalsa──▶ features [N, 7, F, T]
```

## Setup

Requires Python ≥ 3.10. Tested on Python 3.12 with torch 2.5 and 2.16.

```bash
git clone <this repo> && cd <repo folder>
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# optional: CPU-only torch is a much smaller download
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install ".[dev]"              # the package + pytest (just "." for the package alone)
```

Check that it works:

```bash
pytest                                  # 25 tests, ~10 s
python -m foasalsa.examples out/        # writes 8 plots into out/, ~30 s
```

## Usage

```python
import torch
from foasalsa import FoaConverter, FoaSalsa

mics = torch.tensor([[.01, .01, 0], [-.01, .01, 0], [-.01, -.01, 0], [.01, -.01, 0]])  # 2 cm square, metres
audio = torch.randn(2, 4, 24000)                     # [N, C, T] at 24 kHz

foa = FoaConverter().convert(audio, mics)            # [2, 4, 24000]  channels W, Y, Z, X
features = FoaSalsa().compute(foa)                   # [2, 7, 192, 81]
```

## How it works

**FoaSalsa** (FOA → 7 channels):
1. STFT of the 4 FOA channels, keeping the bins below 9 kHz.
2. Channels 0–3: log power of W, Y, Z, X.
3. Channels 4–6: in each time-frequency bin, the principal eigenvector of the 4×4 spatial covariance matrix
   (averaged over ±3 frames). Its Y, Z, X parts, taken relative to W and normalised, give a unit arrow
   pointing at the source: the *eigenvector-based intensity vector* (EIV).
4. The EIV is kept only where one source dominates: W is louder than 1.5 × the noise floor **and** the largest
   eigenvalue is more than 5 × the second. All other bins, and bins outside 50 Hz – 9 kHz, are set to 0.

**FoaConverter** (mic array → FOA): for every frequency bin it fits a 4×C matrix `M` that maps what the mics
hear from a direction to the ideal FOA gains for that direction. The fit is ridge regression over 1000
directions spread over the sphere, built from mic geometry alone. Conversion is then STFT → multiply each bin
by its `M` → inverse STFT.

## Decisions

| Decision | Why |
|---|---|
| FOA order **W, Y, Z, X** (ACN) with SN3D gains | The standard AmbiX convention, also used by the DCASE data the paper uses. |
| Converter = per-frequency **regularized least squares** | Works for any geometry and mic count. Regularization limits noise amplification at low frequencies. |
| Training directions cover the **full sphere** | For a flat array this gives Z ≈ 0 and keeps X, Y correct. |
| STFT: 24 kHz, 512 Hann window, hop 300 (hop 128 in the converter) | Common SALSA settings. More overlap in the converter makes per-bin filtering reconstruct smoothly. |
| Noise floor = 10th percentile of each bin over the clip | A simpler stand-in for the paper's adaptive tracker (see finding 3). |
| `conj(u_W)·u` instead of `u / u_W` | Same direction after normalisation, with no division by a near-zero W. |
| FFTs in float64 | On torch 2.16 / MKL 2026.2, a float32 `rfft` round trip is wrong for some lengths (e.g. 12008). |
| All thresholds and ranges are constructor arguments | e.g. `FoaSalsa(fmax_spatial=3000)`, as finding 6 recommends. |

## Findings

All examples are simulated: far-field plane waves, no reverberation, planar arrays only.

**1. With one source, SALSA is exact.** The EIV matches the true direction in every kept bin and follows a
moving source frame by frame.

![](docs/plots/01_salsa_channels.png)
![](docs/plots/02_salsa_moving_source.png)

**2. Overlapping sources give directions *between* them.** Sources in different frequency bands separate
perfectly. When they share bins, some mixed bins still pass the coherence test and point between the sources.
The closer the sources are in angle, the worse the smearing. At 180° apart (front + back) every kept bin is exact.

![](docs/plots/03_salsa_two_sources.png)

**3. Which bins survive the single-source tests:**

| Scene | Kept bins |
|---|---|
| one short burst | 100% |
| diffuse noise | 0% (as intended) |
| two sources at 0° + 90° | 34% (mixed bins slip through, see finding 2) |
| one source playing the whole clip | 54% (it raises its own noise floor) |

A stricter coherence threshold removes more mixed bins. Single-source bins survive every threshold tried.

![](docs/plots/04_salsa_bin_selection.png)

**4. Array size decides which frequencies convert well.**

| Array | Usable band (X error < 5%) |
|---|---|
| 2 cm square | ≈ 1 – 7 kHz |
| 5 cm square | ≈ 0.4 – 3 kHz |
| 10 cm square | ≈ 0.2 – 1.5 kHz |

Too low, and all mics hear almost the same thing, so recovering X and Y amplifies mic noise (+19 dB at 50 Hz with
weak regularization). Too high (above c / (2 · spacing)), and spatial aliasing breaks the directional pattern.

![](docs/plots/05_converter_polar.png)
![](docs/plots/06_converter_error.png)

**5. Flat arrays lose elevation but keep azimuth.** A source above and its mirror below give identical
recordings, so the converter outputs Z ≈ 0 and SALSA always reports elevation 0°. Azimuth stays correct.

![](docs/plots/07_planar_elevation.png)

**6. Above aliasing, conversion errors pass straight into SALSA unnoticed.** With a 5 cm array, a source at −70°
gets azimuth errors of 50–160° above 3.4 kHz, yet ~100% of bins still pass the single-source tests. The tests
check that *one* pattern dominates, not that it is *correct*. A source on the symmetry axis (45°) hides this
until 2 × the aliasing frequency.

![](docs/plots/08_salsa_after_conversion.png)

## Conclusions

- SALSA's direction cue is only as good as the FOA it gets. On ideal FOA it is exact for single sources and
  rejects diffuse sound, but close overlapping sources can give plausible wrong directions.
- With a converted mic array, limit SALSA to the array's usable band: `fmax_spatial ≈ c / (2 · spacing)`,
  e.g. `FoaSalsa(fmax_spatial=3000)` for 5 cm. Or use a smaller array.
- Flat arrays only support azimuth (2-D) localization.
- Test directions off the array's symmetry axes; "nice" angles like 0° or 45° hide aliasing errors.

## Scope

- **Done:** both classes, the FOA (EIV) variant of SALSA, a simulator, 8 examples, 25 tests.
- **Not done:** the MIC-format SALSA variant, the paper's exact noise-floor tracker, network training.
- **Simulation only:** no reverberation or real recordings. In real rooms fewer bins would pass the coherence test.

## Repository layout

```
foasalsa/
  converter.py   FoaConverter
  salsa.py       FoaSalsa
  simulate.py    test signals, ideal FOA encoding, mic-array simulation
  stft.py        shared STFT helpers
  examples.py    python -m foasalsa.examples <output_dir>
tests/           pytest suite
docs/plots/      the plots shown above
```
