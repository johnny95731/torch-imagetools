"""Color balance functions including chromatic adaptation transform, gray world
algorithm, etc...
"""

__all__ = [
    'get_von_kries_transform_matrix',
    'von_kries_transform',
    'balance_in_rgb',
    'balance_in_lms',
    'simplest_color_balance',
    'general_gray_world',
    'gray_edge',
    'white_patch_balance',
    'cheng_pca_balance',
]

import math

import torch

from imgtools import filters
from imgtools.color import (
    gammaize_adobe_rgb,
    gammaize_rgb,
    linearize_adobe_rgb,
    rgb_to_gray,
    rgb_to_xyz,
    xyz_to_lms,
)
from imgtools.core.decomposition import pca
from imgtools.core.math import matrix_transform
from imgtools.statistics import histogram
from imgtools.utils.helpers import (
    __default_dtype,
    align_device_type,
    check_valid_image_ndim,
)


# Chromatic adaptation functions
def get_von_kries_transform_matrix(
    xyz_white: torch.Tensor,
    xyz_target_white: torch.Tensor,
    method: str = 'bradford',
) -> torch.Tensor:
    """Returns a transformation matrix for von Kries adaptation, which
    converts colors from a illuminant to another illuminant.

    Parameters
    ----------
    xyz_white : torch.Tensor
        The source white point in CIE XYZ space. Shape `(*, 3)`.
    xyz_target_white : torch.Tensor
        The target white point in CIE XYZ space. Shape `(*, 3)`.
    method : CATMethod, default='bradford'
        Chromatic adaptation method.

    Returns
    -------
    torch.Tensor
        Matrix with shape=`(*, 3, 3)`. Same dtype and device as `xyz_white`.

    Examples
    --------

    >>> from imgtools.balance import get_von_kries_transform_matrix
    >>> from imgtools.color import get_rgb_to_xyz_matrix, rgb_to_xyz, xyz_to_rgb
    >>> from imgtools.utils import matrix_transform
    >>>
    >>> rgb = torch.tensor((0.75, 0.1, 0.23)).reshape(3, 1, 1)
    >>> xyz, mat = rgb_to_xyz(rgb, 'srgb', 'D65', ret_matrix=True)
    >>> white_d65 = mat.sum(1)
    >>> white_d50 = get_rgb_to_xyz_matrix('srgb', 'D50').sum(1)
    >>>
    >>> mat_adap = get_von_kries_transform_matrix(white_d65, white_d50)
    >>> new_xyz = matrix_transform(xyz, mat_adap)
    >>> # Equivalent to: new_xyz = von_kries_transform(xyz, white_d65, white_d50)
    >>> new_rgb = xyz_to_rgb(xyz, 'srgb', 'D50')  # tensor([0.6935, 0.1019, 0.2713])
    """
    xyz_target_white = align_device_type(xyz_target_white, xyz_white)

    xyz_white = xyz_white.view(-1, 3, 1, 1)
    xyz_target_white = xyz_target_white.view(-1, 3, 1, 1)
    lms_white, lms_matrix = xyz_to_lms(xyz_white, method, ret_matrix=True)
    lms_target_white = matrix_transform(xyz_target_white, lms_matrix)
    lms_target_white = align_device_type(lms_target_white, lms_white)
    ratio = (lms_target_white / lms_white).view(-1, 3, 1)

    # Chromatic apaptation transformation matrix
    lms_matrix = align_device_type(lms_matrix, ratio)
    cat_matrix = lms_matrix.inverse() @ (ratio * lms_matrix)
    cat_matrix.squeeze_(0)
    return cat_matrix


def von_kries_transform(
    xyz: torch.Tensor,
    xyz_white: torch.Tensor,
    xyz_target_white: torch.Tensor,
    method: str = 'bradford',
    ret_matrix: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Applies chromatic adaptation transformation to an image in CIE XYZ
    space with given source and target white points.

    If method is set to be 'xyz', the transformation matrix between XYZ and
    LMS is the identity matrix. Thus, the result is a wrong von Kries
    transformation and the

    Parameters
    ----------
    xyz : torch.Tensor
        An image in CIE XYZ space with shape `(*, 3, H, W)`.
    xyz_white : torch.Tensor
        The source white point in CIE XYZ space. A tensor with numel = 3.
    xyz_target_white : torch.Tensor
        The target white point in CIE XYZ space. A tensor with numel = 3.
    method : CATMethod, default='bradford'
        Chromatic adaptation method. If method is a
        Tensor, then it will be regarded as the transformation matrix (
        XYZ -> LMS -> scaling LMS -> XYZ).
    ret_matrix : bool, default=False
        If false, only the image is returned.
        If true, also returns the transformation matrix.

    Returns
    -------
    new_xyz : torch.Tensor
        An image in CIE XYZ space with the shape `(*, 3, H, W)`.
    mat : torch.Tensor
        A chromatic adaptation matrix.
        `mat` is returned only if `ret_matrix` is true.

    Examples
    --------

    >>> from imgtools.balance import von_kries_transform
    >>> from imgtools.color import get_rgb_to_xyz_matrix, rgb_to_xyz, xyz_to_rgb
    >>> from imgtools.utils import matrix_transform
    >>>
    >>> rgb = torch.tensor((0.75, 0.1, 0.23)).reshape(3, 1, 1)
    >>> xyz, mat = rgb_to_xyz(rgb, 'srgb', 'D65', ret_matrix=True)
    >>> white_d65 = mat.sum(1)
    >>> white_d50 = get_rgb_to_xyz_matrix('srgb', 'D50').sum(1)
    >>>
    >>> new_xyz = von_kries_transform(xyz, white_d65, white_d50)
    >>> # Equivalent to:
    >>> # mat_adap = get_von_kries_transform_matrix(white_d65, white_d50)
    >>> # new_xyz = matrix_transform(xyz, mat_adap)
    >>> new_rgb = xyz_to_rgb(xyz, 'srgb', 'D50')  # tensor([0.6935, 0.1019, 0.2713])
    """
    mat = get_von_kries_transform_matrix(xyz_white, xyz_target_white, method)
    new_xyz = matrix_transform(xyz, mat)
    if ret_matrix:
        return new_xyz, mat
    return new_xyz


def balance_in_rgb(
    rgb: torch.Tensor,
    illum: torch.Tensor,
    ch_gain: str = 'green',
):
    """White balance by a given illuminant color in RGB space.

    Parameters
    ----------
    rgb : torch.Tensor
        An RGB image with shape `(*, 3, H, W)`.
    illum : torch.Tensor
        Illuminant color of image. Shape `(*, 3, H or 1, W or 1)`.
    ch_gain : {"green", "bri", "mean"}, default="green"
        The formula of channel gain.

    Returns
    -------
    torch.Tensor
        A balanced image with shape `(*, C, H, W)`.

    Examples
    --------
    >>> import cv2
    >>> from imgtools import balance, color, utils
    >>>
    >>> rgb = cv2.imread(file, cv2.IMREAD_RGB)
    >>> rgb = utils.tensorize(rgb) / 255
    >>> illum = balance.gray_world(rgb, est_only=True)
    >>> illum = color.gammaize_adobe_rgb(illum)
    >>> balanced = balance.balance_in_rgb(rgb, illum)
    >>> balanced2 = balance.balance_in_rgb(rgb, illum, ch_gain="mean")
    """
    assert ch_gain in ('green', 'bri', 'mean'), (
        f'`ch_gain` must be one of ("green", "bri", "mean"), but got {ch_gain}.'
    )
    check_valid_image_ndim(rgb)
    illum = align_device_type(illum, rgb)

    if ch_gain == 'green':
        gain = illum[..., 1:2, :, :] / illum
    elif ch_gain == 'bri':
        gain = rgb_to_gray(illum) / illum
    elif ch_gain == 'mean':
        gain = illum.mean(-3, keepdim=True) / illum

    res = rgb * gain
    return res


def balance_in_lms(
    rgb: torch.Tensor,
    illum: torch.Tensor,
    rgb_spec: str = 'srgb',
    white: str = 'D65',
    obs: str | int = 10,
    lms_trans: str = 'bradford',
):
    """White balance by a given illuminant color in LMS space.

    Parameters
    ----------
    rgb : torch.Tensor
        An RGB image with shape `(*, 3, H, W)`.
    illum : torch.Tensor
        Illuminant color of image. Shape `(*, 3, H or 1, W or 1)`.
    rgb_spec : str, default="srgb"
        The name of RGB specification. The argument is case-insensitive.
    white : StandardIlluminants, default='D65'
        Reference white point for the rgb to xyz conversion.
        The input is case-insensitive.
    obs : {2, '2', 10, '10'}, default=10
        Degree of the standard observer (2° or 10°).
    lms_trans : str, default="bradford"
        Chromatic adaptation method.

    Returns
    -------
    torch.Tensor
        A balanced image with shape `(*, C, H, W)`.

    Examples
    --------
    >>> import cv2
    >>> from imgtools import balance, color, utils
    >>>
    >>> rgb = cv2.imread(file, cv2.IMREAD_RGB)
    >>> rgb = utils.tensorize(rgb) / 255
    >>> illum = balance.gray_world(rgb, est_only=True)
    >>> illum = color.gammaize_adobe_rgb(illum)
    >>> balanced = balance.balance_in_lms(rgb, illum)
    >>> balanced2 = balance.balance_in_lms(rgb, illum, white='D50')
    """
    illum = illum.view(3, 1, 1)
    xyz, xyz_mat = rgb_to_xyz(rgb, rgb_spec, white, obs, ret_matrix=True)
    white_est = rgb_to_xyz(illum, rgb_spec, white, obs)

    white_est = white_est / white_est[1]  # Normalize to Y = 1
    white_std = xyz_mat.sum(1)
    res_xyz = von_kries_transform(
        xyz,
        white_est,
        white_std,
        method=lms_trans,
    )  # type: torch.Tensor
    # xyz_to_rgb
    res = matrix_transform(res_xyz, xyz_mat.inverse())
    res = gammaize_rgb(res, rgb_spec).clip_(0.0, 1.0)
    return res


def simplest_color_balance(
    img: torch.Tensor,
    dark_percent: float = 0.1,
    light_percent: float = 0.1,
    bins: int = 256,
):
    """Clip top-k1 and bottom-k2 percentage values and normalize to `[0, 1]`.
    The algorithm is proposed by Limare et al [1].

    This function will not estimate the illuminant.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    dark_percent : float, default=0.1
        The percentage value for clipping the lowest `dark_percent`% values.
    light_percent : float, default=0.1
        The percentage value for clipping the highest `light_percent`% values.
    bins : int, default=256
        The number of groups in data range. An argument for histogram.

    Returns
    -------
    torch.Tensor
        A balanced image with shape `(*, C, H, W)`.

    References
    ----------
    [1] Nicolas Limare, Jose-Luis Lisani, Jean-Michel Morel, Ana Belén Petro, and Catalina Sbert, Simplest Color Balance, Image Processing On Line, 1 (2011), pp. 297-315. https://doi.org/10.5201/ipol.2011.llmps-scb
    """
    assert isinstance(bins, int) and bins >= 2
    dtype = __default_dtype(img)
    hist, img_idx = histogram(img, bins=bins, ret_index=True)
    cdf = hist.cumsum(-1)  # shape: [..., bins]
    cdf = cdf / cdf[..., -1:]
    # Index of percentile
    maxi_idx = (cdf < (1 - light_percent)).count_nonzero(-1).clip_(0, bins - 1)
    mini_idx = (cdf < dark_percent).count_nonzero(-1).clip_(0, bins - 1)
    #
    x = torch.linspace(0, 1, bins, dtype=dtype, device=img.device)
    mini = torch.take(x, index=mini_idx).unsqueeze_(-1)
    maxi = torch.take(x, index=maxi_idx).unsqueeze_(-1)
    table = ((x - mini) / (maxi - mini)).clip(0.0, 1.0).unsqueeze_(-1)
    balanced = torch.take(table, img_idx)
    return balanced


# Illuminant color estimation
def general_gray_world(
    rgb: torch.Tensor,
    p: float = 1.0,
    sigma: float = 0.0,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor:
    """White balance by the General Gray-World assumption.

    .. math::
        color = (mean(Red), mean(Green), mean(Blue))

    If `est_only` is `True`, the function only estimate illuminant
    color without applying white balance.

    Parameters
    ----------
    rgb : torch.Tensor
        A non-negative RGB Image with shape `(*, C, H, W)`.
    p : int | float, default=1.0
        The exponent parameter of p-norm.
    sigma : int | float, default=0.0
        The blurrness parameter.
    est_only : bool, default=False
        Return the estimated illuminant color instead of returning the
        balanced image.
    is_linear : bool, default=False
        Whether `rgb` is linear RGB. If `False` is given, `rgb` will be
        converted to linear RGB before estimating.

    Returns
    -------
    balanced : torch.Tensor
        A balanced image with the shape `(*, C, H, W)` when `est_only` is
        `False`.
    illum : torch.Tensor
        Estimated illuminant color (linear RGB) with shape `(*, C, 1, 1)` when
        `est_only` is `True`.

    Examples
    --------
    >>> import cv2
    >>> from imgtools import balance, utils
    >>>
    >>> rgb = cv2.imread(file, cv2.IMREAD_RGB)
    >>> rgb = utils.tensorize(rgb) / 255
    >>> balanced = balance.gray_world(rgb)
    >>>
    >>> illum = balance.gray_world(rgb, est_only=True)
    >>> balanced2 = rgb * (illum.mean() / illum)
    """
    assert isinstance(p, (int, float)) and 0 < p < torch.inf
    assert isinstance(sigma, (int, float)) and sigma >= 0
    check_valid_image_ndim(rgb)
    lrgb = rgb if is_linear else linearize_adobe_rgb(rgb)
    _lrgb = (  # General Gray world: blurrness + p-norm
        lrgb if abs(sigma) < 1e-7 else filters.gaussian_blur(lrgb, 0, sigma)
    )
    # Estimation
    if abs(1 - p) < 1e-7:
        illum = _lrgb.mean((-1, -2), keepdim=True)
    else:
        illum = _lrgb.pow(p).mean((-1, -2), keepdim=True).pow_(1 / p)

    if est_only:
        return illum
    balanced = balance_in_rgb(lrgb, illum, ch_gain='green').clip_(0.0, 1.0)
    if not is_linear:
        balanced = gammaize_adobe_rgb(balanced)
    return balanced


def gray_edge(
    rgb: torch.Tensor,
    edge: torch.Tensor | None = None,
    p: float = 6.0,
    sigma: float = 5.0,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor:
    """White balance by the gray-edge algorithm.

    .. math::
        color = (mean(diff(Red)), mean(diff(Green)), mean(diff(Blue)))

    If `est_only` is `True`, the function only estimate illuminant
    color without applying white balance.

    Parameters
    ----------
    rgb : torch.Tensor
        Image in RGB space with shape `(*, C, H, W)`.
    edge : torch.Tensor
        The edge of the image with shape `(*, C, H, W)`.
    p : int | float, default=6.0
        The exponent parameter of p-norm.
    sigma : int | float, default=5.0
        The blurrness parameter.
    est_only : bool, default=False
        Return the estimated illuminant color instead of returning the
        balanced image.
    is_linear : bool, default=False
        Whether `rgb` is linear RGB. If `False` is given, `rgb` will be
        converted to linear RGB before estimating.

    Returns
    -------
    balanced : torch.Tensor
        A balanced image with the shape `(*, C, H, W)` when `est_only` is
        `False`.
    illum : torch.Tensor
        Estimated illuminant color (linear RGB) with shape `(*, C, 1, 1)` when
        `est_only` is `True`.

    Examples
    --------
    >>> import cv2
    >>> from imgtools import balance, filters, utils
    >>>
    >>> rgb = cv2.imread(file, cv2.IMREAD_RGB)
    >>> rgb = utils.tensorize(rgb) / 255
    >>> edge = filters.laplacian(rgb)
    >>> balanced = balance.gray_edge_balance(rgb, edge)
    >>> balanced2 = balance.gray_edge_balance(rgb)
    >>>
    >>> illum = gray_edge_balance(rgb, est_only=True)
    >>> balanced3 = rgb * (illum.mean() / illum)
    """
    assert isinstance(p, (int, float)) and p > 0
    assert isinstance(sigma, (int, float)) and sigma >= 0
    check_valid_image_ndim(rgb)
    if edge is None:
        edge = filters.laplacian(rgb).abs_()
    elif isinstance(edge, torch.Tensor):
        check_valid_image_ndim(edge)
        edge = edge.abs()
    else:
        raise TypeError(
            f'`edge` must be "None" or a tensor, but got "{type(edge)}"'
        )
    if math.isinf(p):
        illum = white_patch_balance(
            edge,
            sigma=sigma,
            est_only=True,
            is_linear=is_linear,
        )
    else:
        illum = general_gray_world(
            edge,
            p=p,
            sigma=sigma,
            est_only=True,
            is_linear=is_linear,
        )

    if est_only:
        return illum
    lrgb = rgb if is_linear else linearize_adobe_rgb(rgb)
    balanced = balance_in_rgb(lrgb, illum, ch_gain='green').clip_(0.0, 1.0)
    if not is_linear:
        balanced = gammaize_adobe_rgb(balanced)
    return balanced


def white_patch_balance(
    rgb: torch.Tensor,
    q: int | float | torch.Tensor = 1.0,
    sigma: float = 0.0,
    bins: int = 256,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor:
    """White balance by generalized white patch algorithm.

    .. math::
        color = (quantile(Red, q), quantile(Gerrn, q), quantile(Blue, q))

    When q = 1.0, it is the standard white patch balance and equivalent to
    balance by scaling for maximum = 1.

    Parameters
    ----------
    rgb : torch.Tensor
        An RGB Image in range of [0, 1] with shape `(*, C, H, W)`.
        If ndim > 3, the quantile value is calculated across images,
        and images will be scaled by same factors.
    q : int | float | torch.Tensor, default=1.0
        q-quantile. The values will be cliped to [0, 1].
        - A single number: the quantile for all channels.
        - Tensor with shape `(3,)`: the quantiles of channels.
    sigma : int | float, default=0.0
        The blurrness parameter.
    bins : int, default=256
        The number of groups in data range. An argument for histogram.
    est_only : bool, default=False
        Return the estimated illuminant color instead of returning the
        balanced image.
    is_linear : bool, default=False
        Whether `rgb` is linear RGB. If `False` is given, `rgb` will be
        converted to linear RGB before estimating.

    Returns
    -------
    balanced : torch.Tensor
        A balanced image with the shape `(*, C, H, W)` when `est_only` is
        `False`.
    illum : torch.Tensor
        Estimated illuminant color with shape `(*, C, 1, 1)` when
        `est_only` is `True`.

    Examples
    --------
    >>> import cv2
    >>> from imgtools import balance, utils
    >>>
    >>> rgb = cv2.imread(file, cv2.IMREAD_RGB)
    >>> rgb = utils.tensorize(rgb) / 255
    >>> balanced = balance.white_patch_balance(rgb, 0.9)
    >>>
    >>> illum = balance.white_patch_balance(rgb, 0.8, est_only=True)
    >>> balanced2 = rgb * (illum.mean() / illum)
    """
    assert isinstance(sigma, (int, float)) and sigma >= 0
    assert isinstance(bins, int) and bins >= 2
    dtype = __default_dtype(rgb)
    is_not_batch = check_valid_image_ndim(rgb)
    if is_not_batch:
        rgb = rgb.unsqueeze(0)

    lrgb = rgb if is_linear else linearize_adobe_rgb(rgb)
    _lrgb = (  # General Gray world: blurrness + p-norm
        lrgb if abs(sigma) < 1e-7 else filters.gaussian_blur(lrgb, 0, sigma)
    )

    hist = histogram(_lrgb, bins=bins)
    cdf = hist.cumsum(-1)  # shape: [..., bins]
    cdf = cdf / cdf[..., -1:]

    shape = rgb.shape[:-2]
    if isinstance(q, (float, int)):
        q = torch.full(shape, q, device=rgb.device)
    else:
        q = q.to(rgb.device).broadcast_to(shape)
    q = q.clip(0, 1).unsqueeze_(-1)

    x = torch.linspace(0, 1, bins, dtype=dtype, device=rgb.device)
    index = (cdf < q).count_nonzero(-1).unsqueeze_(-1).unsqueeze_(-1)
    illum = torch.take(x, index=index)
    if est_only:
        if is_not_batch:
            illum = illum.squeeze_(0)
        return illum

    balanced = balance_in_rgb(lrgb, illum, ch_gain='green').clip_(0.0, 1.0)
    if not is_linear:
        balanced = gammaize_adobe_rgb(balanced)
    if is_not_batch:
        balanced = balanced.squeeze_(0)
    return balanced


def _estimate_illuminant_pca(
    img: torch.Tensor,
    n_selected: int | float = 3.5,
) -> torch.Tensor:
    """Estimate the illuminant in the image by Cheng's PCA method [1].

    Parameters
    ----------
    img : torch.Tensor
        An RGB image in the range of [0, 1] with shape `(*, C, H, W)`.
    n_selected : int | float, default=3.5
        Percentage for selecting top-n and bottom-n points.
        Select (2 * n_selected)%  points in total.

    Returns
    -------
    torch.Tensor
        The illuminant of the image. An RGB value with shape `(*, C)`.

    References
    ----------
    [1] Cheng, Dongliang, Dilip K. Prasad, and Michael S. Brown. "Illuminant
        estimation for color constancy: why spatial-domain methods work and
        the role of the color distribution."
        JOSA A 31.5 (2014): 1049-1058.
    """
    is_not_batch = check_valid_image_ndim(img)
    shape = img.shape

    ch_mean = img.mean(dim=(-1, -2), keepdim=True)
    # Calculate distance
    proj = torch.sum(img * ch_mean, dim=-3)
    norm = torch.norm(img, 2, dim=-3) * torch.norm(ch_mean, 2)
    dist = (proj / norm).nan_to_num(0.0, 0.0)

    # Select top n-percent and bottom n-percent
    flatted = img.flatten(-2)
    flatted_dist = dist.flatten(int(is_not_batch) ^ 1)
    sorted_key = torch.argsort(flatted_dist)
    selected_num = int(n_selected / 100 * shape[-1] * shape[-2])
    if is_not_batch:
        selected_keys = torch.concat((
            sorted_key[..., :selected_num],
            sorted_key[..., -selected_num:],
        ))
        selected = flatted[:, selected_keys]
    else:
        selected_keys = torch.concat(
            (
                sorted_key[..., :selected_num],
                sorted_key[..., -selected_num:],
            ),
            dim=1,
        )
        selected = torch.stack([
            flatted[i, :, selected_keys[i]] for i in range(shape[0])
        ])
    # Estimate the illuminant by PCA.
    _, Vt = pca(selected.unsqueeze(-1))  # noqa: N806
    illum = Vt[..., -1]
    illum = illum.abs().unsqueeze_(-1).unsqueeze_(-1)
    return illum


def cheng_pca_balance(
    rgb: torch.Tensor,
    n_selected: float = 3.5,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor:
    """White balance by Cheng's PCA method [1]. Estimate the illuminant and
    applies chromatic adaptation transformation.

    If you want to estimate the illuminant, call
    `balance.estimate_illuminant_cheng`.

    Parameters
    ----------
    rgb : torch.Tensor
        An RGB image in the range of [0, 1] with shape `(*, C, H, W)`.
    n_selected : float, default=3.5
        A percentage value for picking pixels to estimate illuminant.
    est_only : bool, default=False
        Return the estimated illuminant color instead of returning the
        balanced image.
    is_linear : bool, default=False
        Whether `rgb` is linear RGB. If `False` is given, `rgb` will be
        converted to linear RGB before estimating.

    Returns
    -------
    torch.Tensor
        A balanced image with shape `(*, C, H, W)`.

    References
    ----------
    [1] Cheng, Dongliang, Dilip K. Prasad, and Michael S. Brown. "Illuminant
        estimation for color constancy: why spatial-domain methods work and
        the role of the color distribution." JOSA A 31.5 (2014): 1049-1058.

    Examples
    --------
    >>> import cv2
    >>> from imgtools import balance, utils
    >>>
    >>> rgb = cv2.imread(file, cv2.IMREAD_RGB)
    >>> rgb = utils.tensorize(rgb) / 255
    >>> balanced = balance.cheng_pca_balance(rgb)
    """
    check_valid_image_ndim(rgb)
    lrgb = rgb if is_linear else linearize_adobe_rgb(rgb)
    illum = _estimate_illuminant_pca(lrgb, n_selected)
    if est_only:
        return illum

    balanced = balance_in_rgb(lrgb, illum, ch_gain='green').clip_(0.0, 1.0)
    if not is_linear:
        balanced = gammaize_adobe_rgb(balanced)
    return balanced
