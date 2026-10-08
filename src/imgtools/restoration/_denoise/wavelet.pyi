__all__ = [
    'noise_level_mad',
    'denoise_wavelet_visu',
    'denoise_wavelet_bayesian',
]

from typing import Literal

import torch

from imgtools.core._pywt_wrapping import Wavelet
from imgtools.core.math import ShrinkType

# Noise level
def noise_level_mad(
    subband: torch.Tensor,
    fast_approx: bool = True,
) -> torch.Tensor: ...

# Denoise
def denoise_wavelet_visu(
    img: torch.Tensor,
    wavelet: Wavelet | str,
    level: int = 1,
    thresh_scale: float = 0.5,
    shrinkage: ShrinkType = 'soft',
    mode: Literal['constant', 'reflect', 'replicate', 'circular'] = 'reflect',
) -> torch.Tensor: ...
def denoise_wavelet_bayesian(
    img: torch.Tensor,
    wavelet: Wavelet | str,
    level: int = 1,
    thresh_scale: float = 0.5,
    shrinkage: ShrinkType = 'soft',
    mode: Literal['constant', 'reflect', 'replicate', 'circular'] = 'reflect',
) -> torch.Tensor: ...
