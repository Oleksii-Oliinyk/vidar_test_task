import math

import torch

from .simulate import SPEED_OF_SOUND, SR, foa_gains, steering_vector
from .stft import N_FFT, bin_frequencies, istft, stft


def fibonacci_sphere(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """n near-uniform directions on the sphere: (azimuth, elevation) in radians."""
    i = torch.arange(n, dtype=torch.float64) + 0.5
    elevation = torch.asin(1 - 2 * i / n)
    azimuth = (math.pi * (1 + math.sqrt(5)) * i) % (2 * math.pi)
    return azimuth, elevation


class FoaConverter:
    """A-format -> FOA (ACN order W, Y, Z, X; SN3D) by per-frequency regularized least squares.

    For every STFT bin a complex 4 x C matrix M is fitted so that M @ a(d) ~ g(d) over
    a uniform grid of plane-wave directions d, where a(d) is the array steering vector
    and g(d) the ideal SN3D gains. Regularization is relative to the mean eigenvalue
    of A A^H, which bounds the gain (and so the noise amplification) at low frequencies.
    """

    def __init__(
        self,
        sample_rate: int = SR,
        n_fft: int = N_FFT,
        hop: int = N_FFT // 4,
        regularization: float = 1e-2,
        n_directions: int = 1000,
        speed_of_sound: float = SPEED_OF_SOUND,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop = hop
        self.regularization = regularization
        self.n_directions = n_directions
        self.speed_of_sound = speed_of_sound

    def encoding_matrices(self, mics: torch.Tensor) -> torch.Tensor:
        """complex [F, 4, C]: one A-format -> FOA matrix per STFT bin."""
        mics = torch.as_tensor(mics, dtype=torch.float64)
        freqs = bin_frequencies(self.n_fft, self.sample_rate).double()
        az, el = fibonacci_sphere(self.n_directions)
        a = steering_vector(mics, freqs, az, el, self.speed_of_sound).permute(1, 2, 0)  # [F, C, D]
        g = foa_gains(az, el).double().T.to(a.dtype)  # [4, D]
        aah = a @ a.conj().transpose(-1, -2)  # [F, C, C]
        n_mics = mics.shape[0]
        lam = self.regularization * aah.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        eye = torch.eye(n_mics, dtype=a.dtype)
        # M = G A^H (A A^H + lam I)^-1, solved as M^H = (A A^H + lam I)^-1 A G^H
        m_h = torch.linalg.solve(aah + lam[:, None, None] * eye, a @ g.conj().T)
        return m_h.conj().transpose(-1, -2)

    def convert(self, audio: torch.Tensor, mics: torch.Tensor) -> torch.Tensor:
        """Converts audio from MIC format (A-format) into First-Order Ambisonics (FOA)
        a.k.a. B-format using the SN3D convention

        Params:
            audio - an input multichannel audio [N, C, T] batch
            mics - a [C, 3] tensor of relative microphone (x, y, z) coordinates, in meters

        Returns:
            foa - output [N, 4, T] batch in FOA format.
        """
        if audio.shape[-2] != len(mics):
            raise ValueError(f"audio has {audio.shape[-2]} channels but {len(mics)} mic positions")
        spec = stft(audio.double(), self.n_fft, self.hop)  # [N, C, F, T]
        foa_spec = torch.einsum("fkc,ncft->nkft", self.encoding_matrices(mics), spec)
        return istft(foa_spec, audio.shape[-1], self.n_fft, self.hop).to(audio.dtype)
