"""Core math tools

- Wavelet transform and its inverse transform.
- Decomposition or matrix decomposition, such as PCA.
-
"""

__all__ = [
    'Wavelet',
    'get_families',
    'get_wavelets',
    'pca',
    'calc_padding',
    'deg_to_rad',
    'filter2d',
    'matrix_transform',
    'rad_to_deg',
    'shrink_hard',
    'shrink_soft',
    'dwt2',
    'dwt2_partial',
    'idwt2',
    'scaling_coeffs_to_wavelet_coeffs',
]

from ._pywt_wrapping import (
    Wavelet,
    get_families,
    get_wavelets,
)
from .decomposition import (
    pca,
)
from .math import (
    calc_padding,
    deg_to_rad,
    filter2d,
    matrix_transform,
    rad_to_deg,
    shrink_hard,
    shrink_soft,
)
from .wavelets import (
    dwt2,
    dwt2_partial,
    idwt2,
    scaling_coeffs_to_wavelet_coeffs,
)
