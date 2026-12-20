import math

import pytest
import torch

from foasalsa import FoaSalsa
from foasalsa.simulate import SR, foa_encode, make_source, place_event
from foasalsa.stft import HOP, stft

DEG = math.pi / 180
SALSA = FoaSalsa()
EVENT = slice(int(1.1 * SR / HOP), int(2.4 * SR / HOP))  # well inside the 1.0-2.5 s event


def gen(seed):
    return torch.Generator().manual_seed(seed)


def event(seed=0):
    return place_event(make_source("noise", 1.5, generator=gen(seed)), 3.0, start=1.0)


def scene(sources, seed=99):
    """sources: (signal, azimuth_deg, elevation_deg) tuples -> FOA [1, 4, T] with faint sensor noise."""
    foa = sum(foa_encode(s, az * DEG, el * DEG) for s, az, el in sources)
    return (foa + 1e-4 * torch.randn(foa.shape, generator=gen(seed)))[None]


def kept(features):
    return features[0, 4:].norm(dim=0) > 0


def kept_fraction(features, frames=EVENT):
    return kept(features)[SALSA.spatial_band][:, frames].float().mean().item()


def test_shape_and_spectral_channels():
    assert SALSA.compute(torch.randn(2, 4, SR)).shape == (2, 7, len(SALSA.freqs), SR // HOP + 1)
    foa = scene([(event(), 45, 0)])
    feats = SALSA.compute(foa)
    expected = torch.log(stft(foa.double())[..., : len(SALSA.freqs), :].abs() ** 2 + 1e-10).float()
    assert torch.allclose(feats[:, :4], expected, atol=1e-4)
    assert abs((feats[0, 3, :, EVENT] - feats[0, 0, :, EVENT]).median() - math.log(0.5)) < 0.01  # X gain 0.707


@pytest.mark.parametrize("az, el", [(45, 0), (180, 0), (-120, 30), (10, -45)])
def test_single_source_direction(az, el):
    feats = SALSA.compute(scene([(event(), az, el)]))
    assert kept_fraction(feats) > 0.95
    a, e = az * DEG, el * DEG
    expected = torch.tensor([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    assert torch.allclose(feats[0, 4:, kept(feats)].median(dim=1).values, expected, atol=0.02)


def test_rejected_bins():
    feats = SALSA.compute(scene([(event(), 45, 0)]))
    assert not kept(feats)[~SALSA.spatial_band].any()  # outside 50 Hz - 9 kHz
    assert kept_fraction(feats, slice(0, int(0.9 * SR / HOP))) < 0.01  # before the event

    silence = SALSA.compute(torch.zeros(1, 4, SR))
    assert silence.isfinite().all() and silence[:, 4:].abs().max() == 0

    diffuse = torch.zeros(1, 4, 3 * SR)
    diffuse[..., SR : int(2.5 * SR)] = 0.3 * torch.randn(1, 4, int(1.5 * SR), generator=gen(1))
    assert kept_fraction(SALSA.compute(diffuse + 1e-4 * torch.randn(diffuse.shape, generator=gen(2)))) < 0.02


def test_known_limitations():
    stationary = SALSA.compute(scene([(make_source("noise", 3.0, generator=gen(3)), 45, 0)]))
    assert 0.3 < kept_fraction(stationary) < 0.8  # the adaptive noise floor eats a never-ending source

    mixture = SALSA.compute(scene([(event(4), 0, 0), (event(5), 90, 0)]))
    assert kept_fraction(mixture) < 0.6
    y, _, x = mixture[0, 4:, kept(mixture)]
    assert 20 < (torch.atan2(y, x) / DEG).median() < 70  # kept bins point between the sources


def test_batch_items_independent():
    a, b = scene([(event(6), 30, 0)]), scene([(event(7), -60, 0)])
    both = SALSA.compute(torch.cat([a, b]))
    assert torch.allclose(both[:1], SALSA.compute(a), atol=1e-5)
    assert torch.allclose(both[1:], SALSA.compute(b), atol=1e-5)
