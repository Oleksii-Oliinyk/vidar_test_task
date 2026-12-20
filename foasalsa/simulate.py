from __future__ import annotations

import math

import torch

SR = 24_000
SPEED_OF_SOUND = 343.0


def n_samples(duration: float, sample_rate: int = SR) -> int:
    return int(round(duration * sample_rate))


def _time(n: int, sample_rate: int) -> torch.Tensor:
    return torch.arange(n, dtype=torch.float32) / sample_rate


def white_noise(
    duration: float,
    amplitude: float = 0.3,
    sample_rate: int = SR,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    n = n_samples(duration, sample_rate)
    return amplitude * (2 * torch.rand(n, generator=generator) - 1)


def harmonic_tone(duration: float, sample_rate: int = SR) -> torch.Tensor:
    t = _time(n_samples(duration, sample_rate), sample_rate)
    return sum(0.7 / i * torch.sin(2 * torch.pi * (200 * i + 25) * t) for i in range(1, 32, 2))


def chirp(duration: float, f0: float = 300.0, f1: float = 1400.0, sample_rate: int = SR) -> torch.Tensor:
    """Linear sweep f0 -> f1 -> f0."""
    n = n_samples(duration, sample_rate)
    n_up = n - n // 2
    t = _time(n_up, sample_rate)
    k = (f1 - f0) * sample_rate / n_up
    up = torch.cos(2 * torch.pi * (f0 * t + 0.5 * k * t**2))
    return torch.cat([up, up.flip(0)[: n // 2]])


def make_source(
    kind: str,
    duration: float,
    sample_rate: int = SR,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Clean mono source [T]; kind is 'noise', 'harmonic' or 'chirp'."""
    if kind == "noise":
        return white_noise(duration, sample_rate=sample_rate, generator=generator)
    if kind == "harmonic":
        return harmonic_tone(duration, sample_rate)
    if kind == "chirp":
        return chirp(duration, sample_rate=sample_rate)
    raise ValueError(f"unknown kind: {kind}")


def direction_vector(azimuth, elevation=0.0) -> torch.Tensor:
    """Unit vector (x, y, z) pointing toward the source. Angles in radians; broadcasts to [..., 3]."""
    az = torch.as_tensor(azimuth, dtype=torch.float32)
    el = torch.as_tensor(elevation, dtype=torch.float32)
    az, el = torch.broadcast_tensors(az, el)
    return torch.stack([torch.cos(az) * torch.cos(el), torch.sin(az) * torch.cos(el), torch.sin(el)], dim=-1)


def foa_gains(azimuth, elevation=0.0) -> torch.Tensor:
    """SN3D gains in ACN order (W, Y, Z, X), shape [..., 4]."""
    x, y, z = direction_vector(azimuth, elevation).unbind(-1)
    return torch.stack([torch.ones_like(x), y, z, x], dim=-1)


def foa_encode(source: torch.Tensor, azimuth: float, elevation: float = 0.0) -> torch.Tensor:
    """Ideal plane-wave FOA: mono [..., T] -> [..., 4, T] (ACN order, SN3D)."""
    return foa_gains(azimuth, elevation).to(source.dtype)[:, None] * source.unsqueeze(-2)


def steering_vector(
    mics: torch.Tensor, freqs: torch.Tensor, azimuth, elevation=0.0, c: float = SPEED_OF_SOUND
) -> torch.Tensor:
    """Plane-wave response of each mic relative to the array origin: complex [..., F, C]."""
    mics = torch.as_tensor(mics, dtype=torch.float64)
    advance = direction_vector(azimuth, elevation).double() @ mics.T / c  # [..., C] seconds early
    phase = 2 * torch.pi * freqs.double()[:, None] * advance[..., None, :]
    return torch.polar(torch.ones_like(phase), phase)


def simulate_mics(
    source: torch.Tensor,
    mics: torch.Tensor,
    azimuth: float,
    elevation: float = 0.0,
    sample_rate: int = SR,
    noise_std: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Far-field plane wave recorded by a mic array: mono [..., T] -> [..., C, T]."""
    mics = torch.as_tensor(mics, dtype=torch.float64)
    t = source.shape[-1]
    pad = math.ceil(mics.norm(dim=-1).max().item() / SPEED_OF_SOUND * sample_rate) + 1
    # float64 FFT: float32 rfft is inaccurate for some lengths on some MKL builds (e.g. n=12008)
    x = torch.nn.functional.pad(source.double(), (pad, pad))
    n = x.shape[-1]
    freqs = torch.fft.rfftfreq(n, 1 / sample_rate, dtype=torch.float64)
    spec = torch.fft.rfft(x).unsqueeze(-2) * steering_vector(mics, freqs, azimuth, elevation).T
    out = torch.fft.irfft(spec, n=n)[..., pad : pad + t].to(source.dtype)
    if noise_std > 0:
        out = out + noise_std * torch.randn(out.shape, generator=generator)
    return out


def place_event(
    signal: torch.Tensor,
    total_duration: float,
    start: float | None = None,
    sample_rate: int = SR,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Put signal into silence of total_duration; random start if start is None."""
    n_total = n_samples(total_duration, sample_rate)
    n_sig = signal.shape[-1]
    if n_sig > n_total:
        raise ValueError("signal is longer than total_duration")
    if start is None:
        i0 = int(torch.randint(0, n_total - n_sig + 1, (1,), generator=generator))
    else:
        i0 = n_samples(start, sample_rate)
        if i0 + n_sig > n_total:
            raise ValueError("event runs past the end")
    out = torch.zeros(n_total, dtype=signal.dtype)
    out[i0 : i0 + n_sig] = signal
    return out
