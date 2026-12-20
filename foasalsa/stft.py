import torch

from .simulate import SR

N_FFT = 512
HOP = 300


def bin_frequencies(n_fft: int = N_FFT, sample_rate: int = SR) -> torch.Tensor:
    """Centre frequency of every STFT bin in Hz: [n_fft // 2 + 1]."""
    return torch.fft.rfftfreq(n_fft, 1 / sample_rate)


def stft(x: torch.Tensor, n_fft: int = N_FFT, hop: int = HOP) -> torch.Tensor:
    """[..., T] -> complex [..., n_fft // 2 + 1, frames]."""
    window = torch.hann_window(n_fft, dtype=x.dtype, device=x.device)
    spec = torch.stft(x.reshape(-1, x.shape[-1]), n_fft, hop, window=window, return_complex=True)
    return spec.reshape(*x.shape[:-1], *spec.shape[-2:])


def istft(spec: torch.Tensor, length: int, n_fft: int = N_FFT, hop: int = HOP) -> torch.Tensor:
    """complex [..., F, frames] -> [..., length]."""
    window = torch.hann_window(n_fft, dtype=spec.real.dtype, device=spec.device)
    x = torch.istft(spec.reshape(-1, *spec.shape[-2:]), n_fft, hop, window=window, length=length)
    return x.reshape(*spec.shape[:-2], length)
