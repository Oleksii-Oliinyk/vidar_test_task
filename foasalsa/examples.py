"""Synthetic examples showing the nuances of FOA conversion and SALSA features.

Usage: python -m foasalsa.examples <output_dir>
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib import cycler  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .converter import FoaConverter  # noqa: E402
from .salsa import FoaSalsa  # noqa: E402
from .simulate import (  # noqa: E402
    SPEED_OF_SOUND, SR, foa_encode, foa_gains, make_source, place_event, simulate_mics, steering_vector,
)
from .stft import HOP, bin_frequencies  # noqa: E402

DEG = math.pi / 180
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c93435"])
DIVERGING.set_bad("#ffffff")


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
        "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "legend.frameon": False, "axes.prop_cycle": cycler(color=SERIES),
    })


def _save(fig, out: Path, name: str) -> None:
    path = out / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _square(side: float) -> torch.Tensor:
    h = side / 2
    return torch.tensor([[h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]])


def _band_noise(seconds: float, lo: float, hi: float, seed: int) -> torch.Tensor:
    n = int(seconds * SR)
    spec = torch.fft.rfft(make_source("noise", seconds, generator=_gen(seed)))
    f = torch.fft.rfftfreq(n, 1 / SR)
    return torch.fft.irfft(spec * ((f >= lo) & (f <= hi)), n=n)


def _event(total: float, start: float, length: float, seed: int, lo=None, hi=None) -> torch.Tensor:
    s = make_source("noise", length, generator=_gen(seed)) if lo is None else _band_noise(length, lo, hi, seed)
    return place_event(s, total, start=start)


def _with_sensor_noise(x: torch.Tensor, seed: int = 99) -> torch.Tensor:
    return x + 1e-4 * torch.randn(x.shape, generator=_gen(seed))


def _mask(feats: torch.Tensor) -> torch.Tensor:
    return feats[4:].norm(dim=0) > 0


def _azimuth_map(feats: torch.Tensor) -> torch.Tensor:
    """Per-bin EIV azimuth in degrees [F, T]; NaN where the bin was rejected."""
    y, _, x = feats[4:]
    az = torch.atan2(y, x) / DEG
    az[~_mask(feats)] = float("nan")
    return az


def _elevation_map(feats: torch.Tensor) -> torch.Tensor:
    el = torch.asin(feats[5].clamp(-1, 1)) / DEG
    el[~_mask(feats)] = float("nan")
    return el


def _extent(feats: torch.Tensor, freqs: torch.Tensor):
    return [0, (feats.shape[-1] - 1) * HOP / SR, 0, freqs[-1].item() / 1000]


def _wrap(deg: torch.Tensor) -> torch.Tensor:
    return (deg + 180) % 360 - 180


# --------------------------------------------------------------------------- SALSA


def salsa_channels(out: Path) -> None:
    """The 7 channels for one source at azimuth 45 deg, elevation 0, from ideal FOA."""
    salsa = FoaSalsa()
    foa = _with_sensor_noise(foa_encode(_event(3.0, 1.0, 1.5, seed=0), 45 * DEG))
    feats = salsa.compute(foa[None])[0]
    extent = _extent(feats, salsa.freqs)
    db = feats[:4] * 10 / math.log(10)

    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True, sharey=True, layout="constrained")
    for i, name in enumerate(["W", "Y", "Z", "X"]):
        im_s = axes[i, 0].imshow(db[i], origin="lower", aspect="auto", extent=extent, cmap=SEQUENTIAL,
                                 vmin=db.max() - 80, vmax=db.max())
        axes[i, 0].set_title(f"{name}: log power")
    labels = ["EIV Y  (sin az · cos el)", "EIV Z  (sin el)", "EIV X  (cos az · cos el)"]
    for i, name in enumerate(labels):
        im_d = axes[i, 1].imshow(feats[4 + i], origin="lower", aspect="auto", extent=extent, cmap=DIVERGING,
                                 vmin=-1, vmax=1)
        axes[i, 1].set_title(name)
    axes[3, 1].axis("off")
    axes[3, 1].text(0.02, 0.5,
                    "Source: noise burst 1.0-2.5 s, azimuth 45°, elevation 0°.\n"
                    "Expected EIV: Y = X = 0.707, Z = 0.\n"
                    "Spatial cues are 0 (grey) where a bin fails the magnitude or\n"
                    "coherence test, and outside 50 Hz - 9 kHz.\n"
                    "Z log power is the sensor-noise floor only (gain 0).",
                    va="center", color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("kHz")
    axes[3, 0].set_xlabel("time (s)")
    axes[2, 1].set_xlabel("time (s)")
    axes[2, 1].tick_params(labelbottom=True)
    fig.colorbar(im_s, ax=axes[:, 0], shrink=0.5, label="dB")
    fig.colorbar(im_d, ax=axes[:3, 1], shrink=0.6, label="EIV component")
    fig.suptitle("01  SALSA channels: one simulated source at 45°")
    _save(fig, out, "01_salsa_channels.png")


def salsa_moving_source(out: Path) -> None:
    """A source circling the listener: per-bin EIV azimuth tracks the true azimuth over time."""
    salsa = FoaSalsa()
    s = _event(4.0, 0.5, 3.0, seed=1)
    az_t = torch.linspace(-180, 180, s.shape[0])
    foa = _with_sensor_noise(foa_gains(az_t * DEG).T * s)
    feats = salsa.compute(foa[None])[0]
    az_map = _azimuth_map(feats)
    t = torch.arange(feats.shape[-1]) * HOP / SR
    truth = az_t[(t * SR).long().clamp(max=s.shape[0] - 1)]
    estimate = az_map.nanmedian(dim=0).values
    estimate[_mask(feats).float().mean(dim=0) < 0.1] = float("nan")

    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    im = a.imshow(az_map, origin="lower", aspect="auto", extent=_extent(feats, salsa.freqs), cmap=DIVERGING,
                  vmin=-180, vmax=180)
    a.set_ylabel("kHz")
    a.set_title("Per-bin azimuth from EIV (white = rejected bin)")
    fig.colorbar(im, ax=a, label="azimuth (°)")
    b.plot(t, truth, color=INK_2, linestyle="--", label="true azimuth")
    b.plot(t, estimate, color=SERIES[0], label="median over kept bins")
    b.set_ylabel("azimuth (°)")
    b.set_xlabel("time (s)")
    b.set_yticks(range(-180, 181, 90))
    b.grid(axis="y")
    b.legend(loc="upper left")
    fig.suptitle("02  A simulated source moving once around the array (−180° → 180° over 3 s)")
    _save(fig, out, "02_salsa_moving_source.png")


def salsa_two_sources(out: Path) -> None:
    """Disjoint bands separate cleanly; overlapping sources bias the EIV unless their gain vectors are orthogonal."""
    salsa = FoaSalsa()
    fig = plt.figure(figsize=(12, 7.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1])

    low = _event(3.0, 0.5, 2.0, seed=2, lo=300, hi=2000)
    high = _event(3.0, 0.5, 2.0, seed=3, lo=4000, hi=8000)
    foa = _with_sensor_noise(foa_encode(low, 0.0) + foa_encode(high, 90 * DEG))
    feats = salsa.compute(foa[None])[0]
    ax = top.subplots()
    im = ax.imshow(_azimuth_map(feats), origin="lower", aspect="auto", extent=_extent(feats, salsa.freqs),
                   cmap=DIVERGING, vmin=-180, vmax=180)
    ax.set_ylabel("kHz")
    ax.set_xlabel("time (s)")
    ax.text(1.5, 1.1, "source A: 0°", ha="center", color=INK)
    ax.text(1.5, 6.0, "source B: 90°", ha="center", color=INK)
    ax.set_title("Different bands: 300-2000 Hz at 0°, 4-8 kHz at 90° — each band gets its own direction")
    top.colorbar(im, ax=ax, label="azimuth (°)")

    axes = bottom.subplots(1, 3, sharey=True)
    for ax, (az1, az2) in zip(axes, [(0, 45), (0, 90), (0, 180)]):
        foa = _with_sensor_noise(foa_encode(_event(3.0, 0.5, 2.0, seed=4), az1 * DEG)
                                 + foa_encode(_event(3.0, 0.5, 2.0, seed=5), az2 * DEG))
        az = _azimuth_map(salsa.compute(foa[None])[0])
        az = az[~az.isnan()]
        ax.hist(az.numpy(), bins=72, range=(-180, 180), color=SERIES[0], density=True)
        for true_az in (az1, az2):
            ax.axvline(_wrap(torch.tensor(float(true_az))).item(), color=INK_2, linestyle="--", linewidth=1)
        overlap = (1 + math.cos((az2 - az1) * DEG)) / 2
        ax.set_title(f"Overlapping: 0° + {az2}°\ngain-vector overlap {overlap:.2f}")
        ax.set_xlabel("EIV azimuth of kept bins (°)")
        ax.set_xticks(range(-180, 181, 90))
    axes[0].set_ylabel("density")
    bottom.suptitle("Same band, same time (dashed = true directions): the closer the sources, the more kept bins "
                    "point between them", color=INK_2, fontsize=9)
    fig.suptitle("03  Two simulated sources")
    _save(fig, out, "03_salsa_two_sources.png")


def salsa_bin_selection(out: Path) -> None:
    """What the magnitude + coherence tests keep, and how the coherence threshold trades coverage for purity."""
    scenes = {
        "single source (event)": lambda: foa_encode(_event(3.0, 1.0, 1.5, seed=6), 45 * DEG),
        "single source (whole clip)": lambda: foa_encode(make_source("noise", 3.0, generator=_gen(7)), 45 * DEG),
        "two sources 0° + 90°": lambda: foa_encode(_event(3.0, 1.0, 1.5, seed=8), 0.0)
        + foa_encode(_event(3.0, 1.0, 1.5, seed=9), 90 * DEG),
        "diffuse noise (event)": lambda: torch.cat([_event(3.0, 1.0, 1.5, seed=10 + c)[None] for c in range(4)]),
    }
    foas = {k: _with_sensor_noise(v()) for k, v in scenes.items()}

    event_frames = slice(int(1.1 * SR / HOP), int(2.4 * SR / HOP))
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.9])
    axes = top.subplots(1, 4, sharey=True)
    salsa = FoaSalsa()
    for ax, (name, foa) in zip(axes, foas.items()):
        feats = salsa.compute(foa[None])[0]
        mask = _mask(feats)
        ax.imshow(mask.float(), origin="lower", aspect="auto", extent=_extent(feats, salsa.freqs),
                  cmap=SEQUENTIAL, vmin=0, vmax=1.4)
        frac = mask[salsa.spatial_band][:, event_frames].float().mean().item()
        ax.set_title(f"{name}\n{frac:.0%} of in-band bins kept (1.1-2.4 s)")
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("kHz")
    top.suptitle("Kept bins (blue) with default thresholds: DRR > 5, magnitude > 1.5 × noise floor",
                 color=INK_2, fontsize=9)

    ax = bottom.subplots()
    thresholds = [1.5, 2, 3, 5, 8, 12, 20, 40]
    for color, name in zip(SERIES, ["single source (event)", "two sources 0° + 90°", "diffuse noise (event)"]):
        fracs = []
        for th in thresholds:
            s = FoaSalsa(drr_threshold=th)
            m = _mask(s.compute(foas[name][None])[0])
            fracs.append(m[s.spatial_band][:, event_frames].float().mean().item())
        ax.plot(thresholds, fracs, marker="o", markersize=4, color=color, label=name)
    ax.axvline(5, color=AXIS, linestyle="--", linewidth=1)
    ax.text(5, 1.02, " paper's β = 5", color=INK_2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(thresholds, [str(t) for t in thresholds])
    ax.minorticks_off()
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y")
    ax.legend(loc="center right")
    ax.set_xlabel("coherence threshold β (σ₁ / σ₂)")
    ax.set_ylabel("fraction of event bins kept")
    ax.set_title("Raising β rejects mixed and diffuse bins; anechoic single-source bins survive every β tried")
    fig.suptitle("04  Which time-frequency bins get spatial features (simulated scenes)")
    _save(fig, out, "04_salsa_bin_selection.png")


# --------------------------------------------------------------------------- converter


def _response(conv: FoaConverter, mics: torch.Tensor, az: torch.Tensor, el=None):
    """Converter output for unit plane waves [D, F, 4] and ideal gains [D, 4]."""
    el = torch.zeros_like(az) if el is None else el
    f = bin_frequencies(conv.n_fft, conv.sample_rate).double()
    est = torch.einsum("fkc,dfc->dfk", conv.encoding_matrices(mics), steering_vector(mics, f, az, el))
    return est, foa_gains(az, el).double()


def _relative_error_db(est, ideal, ch):
    err = (est[..., ch] - ideal[:, None, ch]).abs().pow(2).sum(0) / ideal[:, ch].pow(2).sum()
    return 10 * torch.log10(err.clamp_min(1e-6))


def converter_polar(out: Path) -> None:
    """X-channel directivity of the converted FOA for three square arrays at four frequencies."""
    conv = FoaConverter()
    az = torch.linspace(0, 2 * math.pi, 361, dtype=torch.float64)
    freqs = bin_frequencies(conv.n_fft, conv.sample_rate)
    picks = [250, 1000, 3000, 6000]
    bins = [int((freqs - p).abs().argmin()) for p in picks]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), subplot_kw={"projection": "polar"}, layout="constrained")
    for ax, side in zip(axes, [0.02, 0.05, 0.10]):
        est, ideal = _response(conv, _square(side), az)
        ax.plot(az, ideal[:, 3].abs(), color=INK_2, linestyle="--", linewidth=1.2, label="ideal |cos az|")
        for color, b, p in zip(SERIES, bins, picks):
            ax.plot(az, est[:, b, 3].abs(), color=color, label=f"{p} Hz")
        ax.set_rmax(1.6)
        ax.set_rticks([0.5, 1.0, 1.5])
        ax.tick_params(colors=INK_2)
        ax.grid(color=GRID)
        alias = SPEED_OF_SOUND / (2 * side)
        ax.set_title(f"square, side {side * 100:.0f} cm\naliasing ≈ {alias / 1000:.1f} kHz", pad=14)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0))
    fig.suptitle("05  |X| of converted FOA vs source azimuth (simulated plane waves): "
                 "shrinks at low f (regularization), distorts above aliasing")
    _save(fig, out, "05_converter_polar.png")


def converter_error(out: Path) -> None:
    """Conversion error vs frequency: array size sets the band, regularization trades accuracy for noise gain."""
    az = torch.linspace(0, 2 * math.pi, 73, dtype=torch.float64)[:-1]
    freqs = bin_frequencies().numpy()[1:]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, layout="constrained")

    for color, side in zip(SERIES, [0.02, 0.05, 0.10]):
        est, ideal = _response(FoaConverter(), _square(side), az)
        axes[0].plot(freqs, _relative_error_db(est, ideal, 3)[1:], color=color, label=f"{side * 100:.0f} cm square")
        axes[0].axvline(SPEED_OF_SOUND / (2 * side), color=color, linestyle=":", linewidth=1)
    axes[0].set_title("X error by array size (dotted: c / 2·side)")

    mics = _square(0.05)
    for color, reg in zip(SERIES, [1e-3, 1e-2, 1e-1]):
        conv = FoaConverter(regularization=reg)
        est, ideal = _response(conv, mics, az)
        axes[1].plot(freqs, _relative_error_db(est, ideal, 3)[1:], color=color, label=f"λ = {reg:g}")
        gain = conv.encoding_matrices(mics)[:, 3].abs().pow(2).sum(-1)
        axes[2].plot(freqs, 10 * torch.log10(gain)[1:], color=color, label=f"λ = {reg:g}")
    axes[1].set_title("X error by regularization (5 cm square)")
    axes[2].set_title("X white-noise gain by regularization (5 cm square): how much uncorrelated mic noise is amplified")

    for ax in axes[:2]:
        ax.axhline(-13, color=AXIS, linestyle="--", linewidth=1)
        ax.text(freqs[0], -13, " 5 % error", color=INK_2, va="bottom")
        ax.set_ylabel("relative error (dB)")
        ax.set_ylim(-45, 8)
    axes[2].axhline(0, color=AXIS, linestyle="--", linewidth=1)
    axes[2].set_ylabel("noise gain (dB)")
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(axis="y")
        ax.legend(loc="lower left")
    axes[2].set_xlabel("frequency (Hz)")
    fig.suptitle("06  Converter accuracy vs frequency (72 simulated horizontal plane waves)")
    _save(fig, out, "06_converter_error.png")


def planar_elevation(out: Path) -> None:
    """A planar array keeps azimuth but loses elevation: SALSA on converted FOA always reports el = 0."""
    mics = _square(0.02)
    salsa = FoaSalsa(fmax_spatial=4000)
    elevations = list(range(-80, 81, 10))
    rows = {"ideal FOA": ([], []), "2 cm planar square → converter": ([], [])}
    for i, el in enumerate(elevations):
        s = _event(1.5, 0.25, 1.0, seed=20 + i)
        ideal = _with_sensor_noise(foa_encode(s, 30 * DEG, el * DEG))
        audio = simulate_mics(s, mics, 30 * DEG, el * DEG, noise_std=1e-4, generator=_gen(40 + i))
        for name, foa in [("ideal FOA", ideal), ("2 cm planar square → converter", FoaConverter().convert(audio[None], mics)[0])]:
            feats = salsa.compute(foa[None])[0]
            rows[name][0].append(_elevation_map(feats).nanmedian().item())
            rows[name][1].append(_azimuth_map(feats).nanmedian().item())

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    a.plot(elevations, elevations, color=AXIS, linestyle="--", linewidth=1)
    b.axhline(30, color=AXIS, linestyle="--", linewidth=1)
    for color, (name, (el_est, az_est)) in zip(SERIES, rows.items()):
        a.plot(elevations, el_est, marker="o", markersize=4, color=color, label=name)
        b.plot(elevations, az_est, marker="o", markersize=4, color=color, label=name)
    a.set_title("Estimated elevation (median EIV)")
    a.set_ylabel("estimated elevation (°)")
    b.set_title("Estimated azimuth (true = 30°)")
    b.set_ylabel("estimated azimuth (°)")
    b.set_ylim(0, 60)
    for ax in (a, b):
        ax.set_xlabel("true elevation (°)")
        ax.grid(axis="y")
    a.legend(loc="upper left")
    fig.suptitle("07  Planar arrays cannot see elevation; azimuth survives (simulated, spatial cues < 4 kHz)")
    _save(fig, out, "07_planar_elevation.png")


def salsa_after_conversion(out: Path) -> None:
    """Above aliasing, SALSA directions from converted FOA are biased, yet the same share of bins passes."""
    mics = _square(0.05)
    salsa = FoaSalsa()
    freqs = salsa.freqs / 1000
    event_frames = slice(int(1.1 * SR / HOP), int(2.4 * SR / HOP))
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for color, true_az in zip(SERIES, [-70, 45]):
        audio = simulate_mics(_event(3.0, 1.0, 1.5, seed=60), mics, true_az * DEG, noise_std=1e-4, generator=_gen(61))
        feats = salsa.compute(FoaConverter().convert(audio[None], mics))[0]
        err = _wrap(_azimuth_map(feats)[:, event_frames] - true_az).abs().nanmedian(dim=1).values
        kept = _mask(feats)[:, event_frames].float().mean(dim=1)
        band = salsa.spatial_band
        a.plot(freqs[band], err[band], color=color, label=f"source at {true_az}°")
        b.plot(freqs[band], kept[band], color=color, label=f"source at {true_az}°")
    alias = SPEED_OF_SOUND / (2 * 0.05) / 1000
    for ax in (a, b):
        ax.axvline(alias, color=AXIS, linestyle="--", linewidth=1)
        ax.grid(axis="y")
    a.text(alias, a.get_ylim()[1], f" aliasing ≈ {alias:.1f} kHz", color=INK_2, va="top")
    a.set_ylabel("median |azimuth error| (°)")
    a.axvline(2 * alias, color=AXIS, linestyle=":", linewidth=1)
    a.text(2 * alias, 30, " 2 × aliasing:\n spacing = wavelength,\n X flips sign", color=INK_2, va="center")
    a.set_title("Azimuth error per bin: off-axis (−70°) it grows from below aliasing;\n"
                "on the symmetry axis (45°) it is exact until 2 × aliasing, then flips front-back")
    a.legend(loc="upper left")
    b.set_ylabel("fraction of bins kept")
    b.set_ylim(0, 1.05)
    b.set_xlabel("frequency (kHz)")
    b.set_title("…while the single-source tests keep just as many bins: they cannot detect conversion errors")
    fig.suptitle("08  SALSA on FOA converted from a 5 cm square array (simulated)")
    _save(fig, out, "08_salsa_after_conversion.png")


EXAMPLES = [
    salsa_channels, salsa_moving_source, salsa_two_sources, salsa_bin_selection,
    converter_polar, converter_error, planar_elevation, salsa_after_conversion,
]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m foasalsa.examples")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    for example in EXAMPLES:
        example(args.output_dir)


if __name__ == "__main__":
    main()
