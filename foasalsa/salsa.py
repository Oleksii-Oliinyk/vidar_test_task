import torch
import torch.nn.functional as F

from .simulate import SR
from .stft import HOP, N_FFT, bin_frequencies, stft


def _moving_average(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Centred mean over the last dim (2 * radius + 1 frames); edges average fewer frames."""
    if x.is_complex():
        return torch.complex(_moving_average(x.real, radius), _moving_average(x.imag, radius))
    y = F.avg_pool1d(x.reshape(-1, 1, x.shape[-1]), 2 * radius + 1, stride=1, padding=radius,
                     count_include_pad=False)
    return y.reshape(x.shape)


class FoaSalsa:
    """
    Output channels: 4 log-power spectrograms (W, Y, Z, X), then 3 eigenvector-based
    intensity vector channels in the same order (Y, Z, X), zero where the bin fails
    the single-source tests or lies outside [fmin_spatial, fmax_spatial].
    """

    def __init__(
        self,
        sample_rate: int = SR,
        n_fft: int = N_FFT,
        hop: int = HOP,
        fmax: float = 9000.0,
        fmin_spatial: float = 50.0,
        fmax_spatial: float = 9000.0,
        scm_radius: int = 3,
        drr_threshold: float = 5.0,
        snr_threshold: float = 1.5,
        noise_floor_quantile: float = 0.1,
        min_magnitude: float = 1e-6,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop = hop
        self.scm_radius = scm_radius
        self.drr_threshold = drr_threshold
        self.snr_threshold = snr_threshold
        self.noise_floor_quantile = noise_floor_quantile
        self.min_magnitude = min_magnitude
        freqs = bin_frequencies(n_fft, sample_rate)
        self.freqs = freqs[freqs < fmax]
        self.spatial_band = (self.freqs >= fmin_spatial) & (self.freqs <= fmax_spatial)

    def compute(self, foa: torch.Tensor) -> torch.Tensor:
        """Computes SALSA features from a batch of FOA-encoded audio

        Params:
            foa - [N, 4, T] FOA batch

        Returns:
            features - a [N, 7, F, T] tensor of features
        """
        spec = stft(foa.double(), self.n_fft, self.hop)[..., : len(self.freqs), :]  # [N, 4, F, T]
        log_power = torch.log(spec.abs() ** 2 + 1e-10)

        scm = _moving_average(spec[:, :, None] * spec[:, None].conj(), self.scm_radius)
        eigvals, eigvecs = torch.linalg.eigh(scm.permute(0, 3, 4, 1, 2))  # ascending eigenvalues
        u = eigvecs[..., -1]  # principal eigenvector [N, F, T, 4]

        eiv = (u[..., :1].conj() * u[..., 1:]).real  # Re(u_xyz / u_w) up to a positive scale
        eiv = eiv / eiv.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        mask = self.spatial_band[:, None] & self._coherence_test(eigvals) & self._magnitude_test(spec[:, 0])
        spatial = eiv.permute(0, 3, 1, 2) * mask[:, None]
        return torch.cat([log_power, spatial], dim=1).float()

    def _coherence_test(self, eigvals: torch.Tensor) -> torch.Tensor:
        """Direct-to-reverberant ratio estimate sigma_1 / sigma_2 above threshold."""
        return eigvals[..., -1] > self.drr_threshold * eigvals[..., -2].clamp_min(0)

    def _magnitude_test(self, w: torch.Tensor) -> torch.Tensor:
        """W magnitude (3-frame RMS) above snr_threshold x per-frequency noise floor."""
        rms = _moving_average(w.abs() ** 2, 1).sqrt()  # [N, F, T]
        floor = rms.quantile(self.noise_floor_quantile, dim=-1, keepdim=True)
        return (rms > self.snr_threshold * floor) & (rms > self.min_magnitude)
