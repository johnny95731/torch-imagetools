"""This module provides Wavelet-based noise level estimation and the
Wavelet-based denoising. The hard/soft shrinkage functions can be
called from `torch.nn.functional` or `imgtools.core`.
"""

__all__ = [
    'noise_level_mad',
    'denoise_wavelet_visu',
    'denoise_wavelet_bayesian',
]

import math as pymath
from typing import Literal

import torch

from imgtools.core._pywt_wrapping import Wavelet
from imgtools.core import math
from imgtools.statistics import basic
from imgtools.utils.helpers import check_valid_image_ndim


def noise_level_mad(
    subband: torch.Tensor,
    fast_approx: bool = True,
) -> torch.Tensor:
    """Estimates the standard deviation (STD) of the Gaussian noise by
    the median absolute deviation (MAD) [1].

    .. math::
        :name: Formula

        sigma_noise = MAD(subband) / 0.6745
                    = median(|subband - median(subband)|) / 0.6745`.

    When `fast_approx` is enabled, `median(subband)` is assuemed to be 0.

    Parameters
    ----------
    subband : torch.Tensor
        Wavelet decomposed subband(s) of an image. Shape `(*, H, W)`.
    fast_approx : bool, default=True
        Approximate by assuming the `median(hh)==0`.

    Returns
    -------
    sigma_noise : torch.Tensor
        The standard deviation of the Gaussian noise in image.

    References
    ----------
    [1] D. L. Donoho and I. M. Johnstone, "Ideal spatial adaptation by wavelet
        shrinkage," Biometrika, vol. 81, no. 3, pp. 425-455, Sep. 1994

    Examples
    --------
    >>> import numpy as np
    >>> from PIL import Image
    >>> from imgtools import core, restoration, utils
    >
    >>> img = np.asarray(Image.open(file))
    >>> imgt = utils.tensorize(img)
    >>> wavelet = core.Wavelet('haar', device='cuda')
    >
    >>> subbands = wavelet.dwt2(imgt)
    >>> noise_sigma = restoration.noise_level_mad(subbands)
    """
    if fast_approx:
        flatted = subband.flatten(-2)
        sigma = flatted.abs().median(dim=-1, keepdim=True).values.unsqueeze_(-1)
    else:
        sigma = basic.median_absolute_deviation(subband)
    sigma.div_(0.6745)
    return sigma


def denoise_wavelet_visu(
    img: torch.Tensor,
    wavelet: Wavelet | str,
    level: int = 1,
    thresh_scale: float = 0.4,
    shrinkage: str = 'soft',
    mode: Literal['constant', 'reflect', 'replicate', 'circular'] = 'reflect',
) -> torch.Tensor:
    """Denoising by the visu [1] threshold. The method also known
    as the universal threshold or Donoho-Johnstone threshold.

    Parameters
    ----------
    img : torch.Tensor
        Image in the range of [0, 1] with shape `(*, C, H, W)`.
    wavelet : Wavelet | str
        Wavelet object or wavelet name.
    level : int, default=1
        The depth of wavelet decomposition.
    thresh_scale : float, default=0.4
        Scaling the threshold.
    shrinkage : {"hard", "soft", "neigh"}, default="soft"
        Shrinkage function.
    mode

    Returns
    -------
    torch.Tensor
        Denoised image. Shape is the same as the input. The output did not
        be clipped.

    References
    ----------
    [1] D. L. Donoho and I. M. Johnstone, "Ideal spatial adaptation by wavelet
        shrinkage," Biometrika, vol. 81, no. 3, pp. 425-455, Sep. 1994

    Examples
    --------
    >>> import numpy as np
    >>> from PIL import Image
    >>> from imgtools import restoration, utils
    >
    >>> img = np.asarray(Image.open(file))
    >>> imgt = utils.tensorize(img)
    >>> denoised = restoration.denoise_wavelet_visu(imgt, 'sym4')
    """
    check_valid_image_ndim(img)
    assert isinstance(wavelet, (Wavelet, str)), (
        f'`wavelet` must be a `Wavelet` object or the name of wavelet: {type(wavelet)}'
    )
    assert isinstance(level, int) and level > 0
    assert isinstance(thresh_scale, (int, float)) and thresh_scale > 0, (
        '`thresh_scale` must be a positive number.'
    )
    assert isinstance(shrinkage, str) and shrinkage in (
        'hard',
        'soft',
        'neigh',
    ), f'Invalid value for `shrinkage`: {shrinkage}'
    if isinstance(wavelet, str):
        wavelet = Wavelet(wavelet, device=img.device)
    subbands = wavelet.dwt2(img, mode=mode)
    if level > 1:
        subbands[..., 0, :, :] = denoise_wavelet_visu(
            subbands[..., 0, :, :],
            wavelet=wavelet,
            level=level - 1,
            thresh_scale=thresh_scale,
            shrinkage=shrinkage,
            mode=mode,
        )
    #
    sigma_noise = noise_level_mad(subbands[..., -1, :, :])
    shape = img.shape
    n = shape[-1] * shape[-2]
    thresh = sigma_noise.mul_(pymath.sqrt(pymath.log10(n) * 2) * thresh_scale)
    #
    _details = subbands[..., -3:, :, :]
    if shrinkage == 'hard':
        _details[:] = math.shrink_hard(_details, thresh)
    elif shrinkage == 'soft':
        _details[:] = math.shrink_soft(_details, thresh)
    elif shrinkage == 'neigh':
        _details[:] = math.shrink_neigh(_details, thresh)
    res = wavelet.idwt2(subbands, mode)
    if res.shape != (s := img.shape):
        res = res[..., : s[-2], : s[-1]]
    return res


def denoise_wavelet_bayesian(
    img: torch.Tensor,
    wavelet: Wavelet | str,
    level: int = 1,
    thresh_scale: float = 0.6,
    shrinkage: str = 'soft',
    mode: Literal['constant', 'reflect', 'replicate', 'circular'] = 'reflect',
) -> torch.Tensor:
    """Denoising by the Bayesian threshold [1].

    Parameters
    ----------
    img : torch.Tensor
        Image in the range of [0, 1] with shape `(*, C, H, W)`.
    wavelet : Wavelet | str
        Wavelet object or wavelet name.
    level : int, default=1
        The depth of wavelet decomposition.
    thresh_scale : float, default=0.6
        Scaling the threshold.
    shrinkage : {"hard", "soft", "neigh"}, default="soft"
        Shrinkage function.

    Returns
    -------
    torch.Tensor
        Denoised image. Shape is the same as the input. The output did not
        be clipped.

    References
    ----------
    [1] S. G. Chang, Bin Yu and M. Vetterli, "Adaptive wavelet thresholding for image denoising and compression," in IEEE Transactions on Image Processing, vol. 9, no. 9, pp. 1532-1546, Sept. 2000, doi: 10.1109/83.862633

    Examples
    --------
    >>> import numpy as np
    >>> from PIL import Image
    >>> from imgtools import restoration, utils
    >
    >>> img = np.asarray(Image.open(file))
    >>> imgt = utils.tensorize(img)
    >>> denoised = restoration.denoise_wavelet_bayesian(imgt, 'sym4')
    """
    check_valid_image_ndim(img)
    assert isinstance(wavelet, (Wavelet, str)), (
        f'`wavelet` must be a `Wavelet` object or the name of wavelet: {type(wavelet)}'
    )
    assert isinstance(thresh_scale, (int, float)) and thresh_scale > 0, (
        '`thresh_scale` must be a positive number.'
    )
    assert isinstance(shrinkage, str) and shrinkage in (
        'hard',
        'soft',
        'neigh',
    ), f'Invalid value for `shrinkage`: {shrinkage}'
    if isinstance(wavelet, str):
        wavelet = Wavelet(wavelet, device=img.device)
    subbands = wavelet.dwt2(img, mode=mode)
    if level > 1:
        subbands[..., 0, :, :] = denoise_wavelet_bayesian(
            subbands[..., 0, :, :],
            wavelet=wavelet,
            level=level - 1,
            thresh_scale=thresh_scale,
            shrinkage=shrinkage,
            mode=mode,
        )
    #
    sigma_noise = noise_level_mad(subbands[..., -1, :, :])
    var_noise = sigma_noise.square_().unsqueeze_(-3)  # (*, C, 1, 1, 1)
    _details = subbands[..., -3:, :, :]
    # Computes threshold.
    var_data = _details.var(dim=(-1, -2), keepdim=True)  # (*, C, 3, 1, 1)
    var_noise = var_noise.expand_as(var_data)
    std_signal = var_data.sub_(var_noise).relu_().sqrt_()
    thresh = var_noise.div(std_signal).mul_(thresh_scale)
    #
    if shrinkage == 'hard':
        _details[:] = math.shrink_hard(_details, thresh)
    elif shrinkage == 'soft':
        _details[:] = math.shrink_soft(_details, thresh)
    elif shrinkage == 'neigh':
        _details[:] = math.shrink_neigh(_details, thresh)
    res = wavelet.idwt2(subbands, mode)
    if res.shape != (s := img.shape):
        res = res[..., : s[-2], : s[-1]]
    return res
