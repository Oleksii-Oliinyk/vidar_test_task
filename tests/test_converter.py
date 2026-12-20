import math

import pytest
import torch

from foasalsa import FoaConverter, FoaSalsa
from foasalsa.simulate import SR, foa_encode, foa_gains, make_source, simulate_mics, steering_vector
from foasalsa.stft import bin_frequencies

DEG = math.pi / 180
W, Y, Z, X = range(4)
FREQS = bin_frequencies().double()
AROUND = torch.linspace(0, 2 * math.pi, 73, dtype=torch.float64)[:-1]


def square(side):
    h = side / 2
    return torch.tensor([[h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]])


def band(lo, hi):
    return (FREQS >= lo) & (FREQS <= hi)


def response(mics, az=AROUND, el=None, conv=None):
    """Converter output for unit plane waves [D, F, 4] and the ideal gains [D, 4]."""
    conv = conv or FoaConverter()
    el = torch.zeros_like(az) if el is None else el
    est = torch.einsum("fkc,dfc->dfk", conv.encoding_matrices(mics), steering_vector(mics, FREQS, az, el))
    return est, foa_gains(az, el).double()


def error(est, ideal, ch):
    """Per-frequency error energy relative to the ideal energy: [F]."""
    return (est[..., ch] - ideal[:, None, ch]).abs().pow(2).sum(0) / ideal[:, ch].pow(2).sum()


def test_shape_dtype_and_validation():
    out = FoaConverter().convert(torch.randn(2, 4, SR), square(0.05))
    assert out.shape == (2, 4, SR) and out.dtype == torch.float32
    with pytest.raises(ValueError):
        FoaConverter().convert(torch.randn(1, 3, SR), square(0.05))


def test_array_size_sets_the_usable_band():
    est, ideal = response(square(0.02))
    for ch in (W, Y, X):
        assert error(est, ideal, ch)[band(1000, 5000)].max() < 0.05
    est, ideal = response(square(0.10))
    assert error(est, ideal, X)[band(200, 800)].max() < 0.05
    assert error(est, ideal, X)[band(3000, 6000)].min() > 0.5  # spatial aliasing


def test_regularization_trades_low_frequency_accuracy_for_noise_gain():
    low = band(90, 200)
    weak, strong = FoaConverter(regularization=1e-3), FoaConverter(regularization=1e-1)
    errors = [error(*response(square(0.05), conv=c), X)[low].mean() for c in (weak, strong)]
    gains = [c.encoding_matrices(square(0.05))[low, X].abs().pow(2).sum(-1).mean() for c in (weak, strong)]
    assert errors[0] < errors[1] and gains[0] > 10 * gains[1]


def test_planar_array_gives_no_z_but_correct_horizontal_projection():
    az = torch.tensor([0.3, 2.0, -1.0], dtype=torch.float64)
    el = torch.tensor([40, -40, 70], dtype=torch.float64) * DEG
    est, ideal = response(square(0.02), az, el)
    mid = band(2000, 5000)
    assert est[:, mid, Z].abs().max() < 1e-3
    assert (est[:, mid, X] - ideal[:, None, X]).abs().max() < 0.05  # X = cos(az) * cos(el)


def test_waveform_matches_ideal_foa_inside_the_usable_band():
    spec = torch.fft.rfft(make_source("noise", 1.0, generator=torch.Generator().manual_seed(0)))
    f = torch.fft.rfftfreq(SR, 1 / SR)
    s = torch.fft.irfft(spec * ((f >= 1000) & (f <= 4000)), n=SR)
    a = torch.arange(8) * 2 * math.pi / 8
    circle = torch.stack([0.02 * torch.cos(a), 0.02 * torch.sin(a), torch.zeros(8)], dim=-1)
    out = FoaConverter().convert(simulate_mics(s, circle, 30 * DEG)[None], circle)[0]
    ideal = foa_encode(s, 30 * DEG)
    inner = slice(SR // 10, -SR // 10)
    for ch in (W, Y, X):
        assert (out[ch, inner] - ideal[ch, inner]).pow(2).sum() / ideal[ch, inner].pow(2).sum() < 0.02


def salsa_azimuth_error(side, true_az, fmin, fmax):
    """Median azimuth error (deg) of SALSA on converted audio, spatial bins in [fmin, fmax]."""
    s = make_source("noise", 2.0, generator=torch.Generator().manual_seed(0))
    mics = square(side)
    audio = simulate_mics(s, mics, true_az * DEG, noise_std=1e-4, generator=torch.Generator().manual_seed(1))
    feats = FoaSalsa(fmin_spatial=fmin, fmax_spatial=fmax).compute(FoaConverter().convert(audio[None], mics))
    y, _, x = feats[0, 4:, feats[0, 4:].norm(dim=0) > 0]
    return torch.atan2(y, x).median().item() / DEG - true_az


def test_salsa_after_conversion():
    assert abs(salsa_azimuth_error(0.02, -70, 50, 4000)) < 2  # below aliasing: correct
    assert abs(salsa_azimuth_error(0.05, -70, 4000, 9000)) > 20  # above aliasing: biased
    assert abs(salsa_azimuth_error(0.05, 45, 4000, 6500)) < 1  # symmetry axis: exact ...
    assert abs(salsa_azimuth_error(0.05, 45, 7000, 9000)) > 170  # ... until 2 x aliasing: front-back flip
