__all__ = ['fast_bilateral']

import torch
from torch.nn.functional import interpolate

from imgtools.filters.rfft import get_gaussian_lowpass
from imgtools.utils.helpers import __default_dtype, check_valid_image_ndim


def _edge_stopping_huber(diff: torch.Tensor, coeff: float):
    # f(x) = coeff           if |x| <= coeff,
    #        1 / |x| if |x| > coeff.
    # Range: (0, coeff]
    dist = diff.abs()
    weight = torch.div(coeff, dist.clip_(coeff), out=dist)
    return weight


def _edge_stopping_lorentz(diff: torch.Tensor, coeff: float):
    # Lorentz distribution = Cauchy distribution
    # f(x) = 1 / (1 + (x / coeff)**2)
    dist2 = diff.div(coeff).square_()
    weight = torch.div(1.0, dist2.add_(1.0), out=dist2)
    return weight


def _edge_stopping_turkey(diff: torch.Tensor, coeff: float):
    # f(x) = (1 - (x/coeff)**2)**2 if |x| <= coeff
    #        0                     if |x| > coeff
    # Range: [0, 1]
    dist2 = diff.div(coeff).square_()
    weight = torch.sub(1.0, dist2, out=dist2).relu_().square_()
    return weight


def _edge_stopping_gaussian(diff: torch.Tensor, coeff: float):
    # f(x) = exp(- x**2 / coeff)
    dist2 = diff.square()
    weight = dist2.div_(-coeff).exp_()
    return weight


def _weight(
    diff: torch.Tensor,
    delta: torch.Tensor,
):
    """Computes the interpolation weight for fast bilateral filter.

    Parameters
    ----------
    diff : torch.Tensor
        The difference of input image and a color: image -
    g_j : torch.Tensor
        The influence in intensity domain.
    delta : torch.Tensor
        The delta between two intensity center.
    strategy : str, default='soft'
        The strategy of computing weights.

    Returns
    -------
    torch.Tensor
        The interpolation weight.
    """
    # Note: `g_j` can be use to compute weights.
    diff = diff.abs_()
    weight = 1.0 - diff / delta
    mask = (diff < delta).float()
    weight *= mask
    return weight


def fast_bilateral(
    img: torch.Tensor,
    sigma_c: float = 0.3,
    sigma_s: float | None = 0.7,
    downsample: float = 1,
    edge_stopping: str = 'gaussian',
):
    """Applies fast bilateral filter to an image by using Durand's work [1].

    Parameters
    ----------
    img : torch.Tensor
        An RGB image in the range of [0, 1] with shape `(*, C, H, W)`.
    sigma_c : float, default=0.3
        Sigma in the color intensity. A larger value means that the
        dissimilar intensity will cause more effect.
    sigma_s : float | None, default=0.7
        Sigma in the space/coordinate. A larger value means that the
        farther points will cause more effect. If None, `sigma_s` is set
        to be `min(H, W) * 0.02`.
    downsample : float, default=1
        Downsample rate. A smaller value means small size in iteration.
    edge_stopping : {'huber', 'lorentz', 'turkey', 'gaussian'}, default='gaussian'
        Edge-stopping function. A function for preventing diffusion between
        dissimilar intensity.

    Returns
    -------
    torch.Tensor
        Blurred image with shape `(*, C, H, W)`.

    References
    ----------
    [1] F. Durand and J. Dorsey, "Fast bilateral filtering for the display of
        high-dynamic-range images," SIGGRAPH '02', pp. 257-266, Jul. 2002
        doi: 10.1145/566570.566574.

    Examples
    --------
    >>> import numpy as np
    >>> from PIL import Image
    >>> from imgtools import filter, utils
    >
    >>> img = np.asarray(Image.open(file))
    >>> imgt = utils.tensorize(img)
    >>> blurred = filter.fast_bilateral(rgb)
    """
    is_not_batch = check_valid_image_ndim(img)
    if is_not_batch:
        img = img.unsqueeze(0)
    # Init args
    edge_stopping = edge_stopping.lower()
    if edge_stopping == 'huber':
        coeff_c = sigma_c
        color_fn = _edge_stopping_huber
    elif edge_stopping == 'lorentz':
        coeff_c = sigma_c
        color_fn = _edge_stopping_lorentz
    elif edge_stopping == 'turkey':
        coeff_c = sigma_c * 5**0.5
        color_fn = _edge_stopping_turkey
    elif edge_stopping == 'gaussian':
        coeff_c = 2 * sigma_c**2
        color_fn = _edge_stopping_gaussian
    else:
        raise ValueError(
            "`edge_stopping` must be one of 'huber', 'lorentz', 'turkey', "
            f"of 'gaussian': {edge_stopping}"
        )
    if sigma_s is None:
        sigma_s = min(img.shape[-2:]) * 0.02
    sigma_s *= downsample
    dtype = __default_dtype(img)
    # Downsample
    if not isinstance(downsample, (int, float)):
        raise TypeError(f'`downsample` must be a number: {type(downsample)}')
    elif downsample < 0 or downsample > 1:
        raise TypeError(
            f'`downsample` must be a number in (0, 1]: {downsample}'
        )
    ori_size = img.shape[-2:]
    down_size = (int(ori_size[0] * downsample), int(ori_size[1] * downsample))
    should_downsample = down_size != ori_size
    if should_downsample:
        img_t0 = interpolate(img, down_size, mode='area')
    else:
        img_t0 = img
    # Pre-computed constant
    mini = torch.amin(img_t0, dim=(-2, -1), keepdim=True)
    maxi = torch.amax(img_t0, dim=(-2, -1), keepdim=True)
    delta = maxi.sub_(mini)
    num_seg = max(int((torch.amax(delta) / sigma_c).round().item()), 2)
    delta /= num_seg - 1
    # Fast bilateral filter
    res = torch.zeros_like(img)
    irfft2_shape = img_t0.shape[-2:]
    space_kernel = get_gaussian_lowpass(
        [irfft2_shape[0], (irfft2_shape[1] + 2) // 2],
        sigma_s,
        d=1.0,
        spatial_sigma=True,
        dtype=dtype,
        device=img_t0.device,
    )
    for j in range(num_seg):
        i_j = j * delta + mini

        g_j = color_fn(img_t0 - i_j, coeff_c)
        g_j_f = torch.fft.rfft2(g_j)  # type: torch.Tensor
        k_j_f = g_j_f * space_kernel
        h_j = g_j * img_t0
        h_j_f = torch.fft.rfft2(h_j)  # type: torch.Tensor
        h_star_j_f = h_j_f.mul_(space_kernel)

        k_j = torch.fft.irfft2(k_j_f, s=g_j.shape[-2:])  # type: torch.Tensor
        h_star_j = torch.fft.irfft2(h_star_j_f, s=irfft2_shape)  # type: torch.Tensor
        j_j = h_star_j / (k_j + 1e-7)
        # Get interpolation weights
        diff = img_t0 - i_j
        weight = _weight(diff, delta)
        delta_base = j_j.mul_(weight)
        if should_downsample:
            delta_base = interpolate(
                delta_base, ori_size, mode='bilinear', align_corners=True
            )
        res += delta_base
    if is_not_batch:
        res = res.squeeze_(0)
    return res
