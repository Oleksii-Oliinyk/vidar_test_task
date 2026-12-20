# foasalsa

Turns recordings from an ordinary microphone array into **First-Order Ambisonics (FOA)**, then computes
**SALSA features** ([Nguyen et al., 2021](https://arxiv.org/abs/2110.00275)) from that FOA. SALSA is a
7-channel input for sound event localization and detection networks:

```
mic array audio [N, C, T] ──FoaConverter──▶ FOA [N, 4, T] ──FoaSalsa──▶ features [N, 7, F, T]
```

## Quick start

```bash
pip install .            # tip: install CPU-only torch first to keep the download small:
                         # pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m foasalsa.examples out/   # writes 8 plots, ~30 s on a laptop
pip install .[dev] && pytest       # 25 tests, ~10 s
```

```python
import torch
from foasalsa import FoaConverter, FoaSalsa

mics = torch.tensor([[.01, .01, 0], [-.01, .01, 0], [-.01, -.01, 0], [.01, -.01, 0]])  # 2 cm square, metres
audio = torch.randn(2, 4, 24000)                     # [N, C, T] at 24 kHz

foa = FoaConverter().convert(audio, mics)            # [2, 4, 24000]  channels W, Y, Z, X
features = FoaSalsa().compute(foa)                   # [2, 7, 192, 81]
```

Tested on Python 3.12 with torch 2.5 and 2.16. The package depends only on torch, numpy and matplotlib.

## How it works

### FoaSalsa: FOA → 7 feature channels

1. STFT of the 4 FOA channels, keeping the bins below 9 kHz.
2. **Channels 0–3:** log power of W, Y, Z, X (paper Eq. 2).
3. **Channels 4–6:** for each time-frequency bin:
   - build the 4×4 spatial covariance matrix, averaged over ±3 frames (Eq. 5)
   - take its principal eigenvector, divide by its W entry, keep the real Y, Z, X parts and normalise to
     length 1 (Eq. 6). This is the *eigenvector-based intensity vector* (EIV), a unit arrow pointing at the source.
4. The EIV is kept only in bins that pass two tests:
   - **magnitude:** the W level is above 1.5 × the noise floor for that frequency
   - **coherence:** the largest eigenvalue is more than 5 × the second (Eqs. 9–11)

   All other bins, and bins outside 50 Hz – 9 kHz, get 0.

### FoaConverter: mic array → FOA

After the STFT, a plane wave from direction *d* gives mic values `a(d, f) · S` and ideal FOA values `g(d) · S`.
For every frequency bin, the converter fits a complex 4×C matrix `M` with `M a(d, f) ≈ g(d)` over 1000
directions spread evenly over the sphere. This is ridge regression; the training data comes from geometry
alone, with no audio needed. Conversion is then: STFT → multiply each bin by its `M` → inverse STFT.

## Decisions

| Decision | Why |
|---|---|
| FOA channel order **W, Y, Z, X** (ACN) with SN3D gains | The standard "AmbiX" convention, also used by the DCASE data the paper trains on. The spatial channels follow the same order (Y, Z, X). |
| Per-frequency **regularized least squares** for conversion | Works for any array geometry and mic count. The regularization (λ = 0.01 × mean eigenvalue of `A Aᴴ`) caps the low-frequency gain, and with it the noise amplification. |
| Training directions cover the **full sphere** | For a planar array, regression then returns Z ≈ 0 (the average of +Z and −Z, which the array can't tell apart) and keeps X, Y correct. |
| STFT 24 kHz, 512-sample Hann window, hop 300 (SALSA); hop 128 for the converter | SALSA settings as commonly used with the paper (Section V, not re-verified). The converter uses more overlap so the per-bin filtering reconstructs smoothly. |
| Noise floor = 10th percentile of each bin's level over the clip | Simplification of the paper's adaptive floor tracker. It is fine for short clips, but see finding 3. |
| `conj(u_W)·u` instead of `u / u_W` | Gives the same direction after normalisation, without dividing by a near-zero W. |
| FFTs in float64 inside the simulator, converter and SALSA | On torch 2.16 / MKL 2026.2, a float32 `rfft` round trip is wrong for some lengths (e.g. 12008 samples: error 0.1). float64 is exact. |
| All thresholds and ranges are constructor arguments | e.g. `FoaSalsa(fmax_spatial=3000)`, which finding 6 recommends for converted audio. |

## Findings

All examples are simulated: far-field plane waves, no reverberation, planar arrays only.
`python -m foasalsa.examples <dir>` regenerates every plot.

**1. With one source, SALSA works as described.** The EIV equals the true direction in every kept bin, and it
follows a moving source frame by frame.

![](docs/plots/01_salsa_channels.png)
![](docs/plots/02_salsa_moving_source.png)

**2. Overlapping sources produce directions between the sources.** Sources in different frequency bands
separate perfectly. When sources share bins, some mixed bins still pass the coherence test, and their EIV points
*between* the sources. How much depends on how much the two FOA gain vectors overlap: (1 + cos Δ)/2. At 45° and
90° apart, the kept directions smear between the sources. At 180° (front + back) the gain vectors are orthogonal
and every kept bin is exact.

![](docs/plots/03_salsa_two_sources.png)

**3. The single-source tests: good against diffuse noise, weaker against mixtures and stationary sounds.**

| Scene | Kept bins | Reason |
|---|---|---|
| one burst | 100% | clean single source |
| diffuse noise | 0% | no dominant direction, as intended |
| two sources at 0° + 90° | 34% | about a third of mixed bins pass (finding 2) |
| one source playing the whole clip | 54% | a never-ending sound raises its own noise floor |

Raising the coherence threshold β removes more mixed bins. Without reverberation, single-source bins survive any β.

![](docs/plots/04_salsa_bin_selection.png)

**4. Array size decides which frequencies convert well.**

| Array | Usable band (X error < 5%) |
|---|---|
| 2 cm square | ≈ 1 – 7 kHz |
| 5 cm square | ≈ 0.4 – 3 kHz |
| 10 cm square | ≈ 0.2 – 1.5 kHz |

- **Too low in frequency:** all mics hear nearly the same thing. Recovering X and Y needs a large gain, which also
  amplifies mic noise: +19 dB at 50 Hz with λ = 0.001, versus −17 dB with λ = 0.1 (at the cost of a weak X).
- **Too high in frequency:** above c / (2 · spacing), the figure-of-eight breaks into lobes (spatial aliasing).

![](docs/plots/05_converter_polar.png)
![](docs/plots/06_converter_error.png)

**5. Planar arrays lose elevation completely but keep azimuth.** Sources at +θ and −θ give identical recordings,
so the converter outputs Z ≈ 0 and SALSA reports elevation 0° whatever the true elevation. Azimuth stays correct
because a flat array sees the horizontal projection, which is exactly what X and Y encode.

![](docs/plots/07_planar_elevation.png)

**6. Above aliasing, converter errors pass straight into SALSA, and SALSA's tests can't see them.**
For FOA converted from a 5 cm square:
- a source at −70° gets azimuth errors of 50–160° above 3.4 kHz
- a source on the array's symmetry axis (45°) stays exact up to 2 × aliasing, then flips front-to-back (180°)

Throughout, about 100% of bins pass the single-source tests. The tests check that *one* pattern dominates, not that
the pattern is *correct*.

![](docs/plots/08_salsa_after_conversion.png)

## Conclusions

- **SALSA's spatial cue is only as good as the FOA it receives.** On ideal FOA it is exact for single sources and
  rejects diffuse sound well. Its coherence test does not guarantee single-source bins: close sources that overlap
  in time and frequency produce plausible but wrong directions.
- **With a converted mic array, limit the spatial features to the array's usable band.** The paper's 9 kHz upper
  limit assumes a real FOA microphone. For a converted array, set `fmax_spatial` to about c / (2 · spacing),
  e.g. `FoaSalsa(fmax_spatial=3000)` for a 5 cm array, or prefer a smaller array.
- **Planar arrays can only give 2-D localization** (azimuth). The Z channel and the elevation cue carry no
  information.
- **Test directions off the array's symmetry axes.** Errors cancel on those axes, so testing only "nice" angles such
  as 0° or 45° hides most of the aliasing problem.

## Scope and limitations

- Implemented: both classes, the FOA (EIV) variant of SALSA, a simulator, 8 examples and 25 tests.
- Not implemented:
  - the MIC-format SALSA variant (EPV)
  - the paper's exact adaptive noise-floor tracker (simplified as described above)
  - any neural network training
- All evaluation uses simulated far-field plane waves without reverberation or real recordings. In real rooms,
  reverberation lowers the eigenvalue ratio, so fewer bins pass the coherence test than shown here.
- The STFT settings (512 / 300 at 24 kHz) follow the common SALSA configuration. The frequency limits
  (50 Hz – 9 kHz) and thresholds (β = 5, α = 1.5, ±3 frames) are taken from the paper's Section II.

## Repository layout

```
foasalsa/
  simulate.py    synthetic sources, ideal FOA encoding, mic-array simulation (fractional delays)
  stft.py        shared STFT helpers
  salsa.py       FoaSalsa
  converter.py   FoaConverter
  examples.py    python -m foasalsa.examples <output_dir>
tests/           test_simulate.py, test_salsa.py, test_converter.py
docs/plots/      the example plots shown above
```
