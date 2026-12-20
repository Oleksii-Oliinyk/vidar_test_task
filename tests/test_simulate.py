import math

import pytest
import torch

from foasalsa.simulate import (
    SPEED_OF_SOUND, SR, foa_encode, foa_gains, make_source, n_samples, place_event, simulate_mics,
)
from foasalsa.stft import HOP, N_FFT, bin_frequencies, istft, stft

DEG = math.pi / 180
W, Y, Z, X = range(4)
PAIR_X = torch.tensor([[0.025, 0.0, 0.0], [-0.025, 0.0, 0.0]])  # 5 cm apart on the x axis
SQUARE = torch.tensor([[0.025, 0.025, 0.0], [-0.025, 0.025, 0.0], [-0.025, -0.025, 0.0], [0.025, -0.025, 0.0]])


def noise(seconds=0.5, seed=0):
    return make_source("noise", seconds, generator=torch.Generator().manual_seed(seed))


def delay_samples(a, b, up=64):
    """Samples by which b lags a: peak of the upsampled cross-correlation."""
    n = 2 * a.shape[-1]
    cc = torch.fft.irfft(torch.fft.rfft(b, n) * torch.fft.rfft(a, n).conj(), n * up)
    lag = int(cc.argmax())
    return (lag - n * up if lag > n * up // 2 else lag) / up


def test_sources_exact_length_and_reproducible():
    for kind in ["noise", "harmonic", "chirp"]:
        for duration in [1.0, 1.00004]:
            x = make_source(kind, duration)
            assert x.shape == (n_samples(duration),) and x.dtype == torch.float32
    assert torch.equal(noise(seed=3), noise(seed=3))


def test_place_event():
    out = place_event(torch.ones(100), total_duration=1.0, start=0.5)
    assert out.shape == (SR,) and out[n_samples(0.5):].sum() == 100 == out.sum()
    with pytest.raises(ValueError):
        place_event(torch.ones(100), total_duration=1.0, start=0.9999)


def test_foa_gains_known_directions_and_unit_norm():
    cases = {(0, 0): [1, 0, 0, 1], (90, 0): [1, 1, 0, 0], (180, 0): [1, 0, 0, -1], (0, 90): [1, 0, 1, 0]}
    for (az, el), expected in cases.items():
        assert torch.allclose(foa_gains(az * DEG, el * DEG), torch.tensor(expected, dtype=torch.float32), atol=1e-6)
    g = foa_gains(torch.rand(100) * 6.28, torch.rand(100) * 3.14 - 1.57)
    assert torch.allclose(g[:, [X, Y, Z]].pow(2).sum(-1), g[:, W].pow(2), atol=1e-6)  # SN3D: |xyz| = W


def test_foa_encode_shape_batch_and_linearity():
    s1, s2 = noise(0.1, 1), noise(0.1, 2)
    assert foa_encode(torch.randn(3, 500), 0.3).shape == (3, 4, 500)
    mix = foa_encode(s1, 0.0) + foa_encode(s2, 90 * DEG)
    assert torch.equal(mix[W], s1 + s2)
    assert torch.allclose(mix[X], s1, atol=1e-6) and torch.allclose(mix[Y], s2, atol=1e-6)


@pytest.mark.parametrize("length", [999, 12000, 12008])  # 12008: float32 rfft is inaccurate on some MKL builds
def test_mic_at_origin_is_the_source(length):
    s = torch.randn(length, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(simulate_mics(s, torch.zeros(1, 3), azimuth=1.0)[0], s, atol=1e-5)


def test_mic_delays():
    s = noise()
    k = 3
    shifted = simulate_mics(s, torch.tensor([[-k * SPEED_OF_SOUND / SR, 0.0, 0.0]]), azimuth=0.0)[0]
    assert torch.allclose(shifted[k:], s[:-k], atol=1e-5) and shifted[:k].abs().max() < 1e-5

    expected = 0.05 / SPEED_OF_SOUND * SR  # 3.5 samples: fractional
    for az, sign in [(0, 1), (180, -1), (90, 0)]:
        out = simulate_mics(s, PAIR_X, azimuth=az * DEG)
        assert abs(delay_samples(out[0], out[1]) - sign * expected) < 0.05


def test_sensor_noise_and_planar_elevation_ambiguity():
    s = noise()
    out = simulate_mics(s, torch.zeros(4, 3), 0.0, noise_std=0.01, generator=torch.Generator().manual_seed(1))
    assert abs((out - s).std().item() - 0.01) < 1e-3
    assert (torch.corrcoef(out - s) - torch.eye(4)).abs().max() < 0.05
    up = simulate_mics(s, SQUARE, 0.5, elevation=30 * DEG)
    down = simulate_mics(s, SQUARE, 0.5, elevation=-30 * DEG)
    assert torch.allclose(up, down, atol=1e-6)


def test_stft_shape_roundtrip_and_bins():
    x = torch.randn(2, 4, SR, generator=torch.Generator().manual_seed(0))
    spec = stft(x)
    assert spec.shape == (2, 4, N_FFT // 2 + 1, SR // HOP + 1)
    assert torch.allclose(istft(spec, length=SR), x, atol=1e-5)
    f = bin_frequencies()
    assert f[0] == 0 and f[-1] == SR / 2
    sine = torch.sin(2 * math.pi * 1500.0 * torch.arange(SR) / SR)
    assert int(stft(sine).abs().mean(-1).argmax()) == 32  # 1500 Hz / 46.875 Hz per bin


def test_stft_turns_mic_delay_into_phase():
    spec = stft(simulate_mics(noise(4.0), PAIR_X, azimuth=0.0))
    phase = torch.angle((spec[0] * spec[1].conj()).sum(-1))
    f = bin_frequencies()
    low = (f > 0) & (f < 2500)  # below the phase wrap
    assert torch.allclose(phase[low], 2 * math.pi * f[low] * 0.05 / SPEED_OF_SOUND, atol=0.05)
