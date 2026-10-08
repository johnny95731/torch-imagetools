__all__ = [
    'gradient_magnitude',
    'laplacian',
    'robinson',
    'kirsch',
    'difference',
    'prewitt',
    'sobel',
    'scharr',
]

import torch
from torch.nn.functional import pad

from imgtools.core import math
from imgtools.utils.helpers import align_device_type


def gradient_magnitude(
    grad_y: torch.Tensor,
    grad_x: torch.Tensor,
    magnitude: str | int | float = 2,
) -> torch.Tensor:
    """Computes the magnitude of the gradients: norm(gradients)

    Parameters
    ----------
    grad_y
        The derivatives with respect to y of an image. Shape `(*, C, H, W)`.
    grad_x
        The derivatives with respect to x of an image. Shape `(*, C, H, W)`.
    magnitude : {'stack', 'inf', '-inf'} | int | float, default=2
        The strategy of magnitude computation.

        - 'stack' : Stack derivatives.
        - 'inf' : Take the maximum alone all derivatives.
        - '-inf' : Take the minimum alone all derivatives.
        - int or float : Apply p-norm to the derivatives if p > 0.

    Returns
    -------
    torch.Tensor
        The magnitude of gradient.
        The shape is `(*, C, H, W)` if `magnitude` is *NOT* 'stack';
        and is `(2, *, C, H, W)` if `magnitude` is 'stack'.

    Raises
    ------
    ValueError
        When magnitude <= 0.
    TypeError
        When the magnitude != 'stack' and magnitude cant not be converted to a
        number.

    Examples
    --------

    >>> from imgtools.filters import gradient_magnitude
    >>>
    >>> grad_y = torch.rand(3, 512, 512)
    >>> grad_x = torch.rand(3, 512, 512)
    >>>
    >>> mag = gradient_magnitude(grad_y, grad_x)
    >>> mag.shape  # (3, 512, 512)
    >>>
    >>> mag = gradient_magnitude(grad_y, grad_x, 'stack')
    >>> mag.shape  # (2, 3, 512, 512)
    """
    grad_x = align_device_type(grad_x, grad_y)
    if isinstance(magnitude, str) and magnitude == 'stack':
        mag = torch.stack((grad_y, grad_x))
        return mag
    elif isinstance(magnitude, str):
        magnitude = float(magnitude)
    elif isinstance(magnitude, int):
        magnitude = float(magnitude)

    mag = torch.stack((grad_y, grad_x))
    mag = mag.abs()
    if magnitude == float('inf'):
        mag = torch.amax(mag, dim=0)
    elif magnitude == float('-inf'):
        mag = torch.amin(mag, dim=0)
    elif isinstance(magnitude, float):
        if magnitude < 0:
            raise ValueError(
                "Argument `magnitude` must be 'stack', 'inf', '-inf', or a "
                + f'positive number, but got {magnitude}'
            )
        if magnitude == 1.0:
            mag = mag.sum(0)
        elif magnitude == 2.0:
            mag = mag.square().sum(0).sqrt()
        else:
            mag = mag.pow(magnitude).sum(0).pow(1 / magnitude)
    else:
        raise TypeError(
            "Argument `magnitude` must be 'stack', 'inf', '-inf', or a "
            + f'positive number, but got {magnitude}'
        )
    return mag


# 2nd order operators
def laplacian(
    img: torch.Tensor,
    diagonal: bool = False,
    inflection_only: bool = False,
    mode: str = 'reflect',
) -> torch.Tensor:
    """Computes the laplacian of an image.

    Parameters
    ----------
    img : torch.Tensor
        Image with shape `(*, C, H, W)`.
    diagonal : bool, default=False
        The kernel detects 45 degree and 135 degree.
    inflection_only : bool, default=False
        Set non-inflection points to 0.
        A inflection point means that the sign of laplacian changes near
        the point.
    mode : {'constant', 'reflect', 'replicate', 'circular'}, default='reflect'
        Padding mode. Same as the argument `mode` in
        `torch.nn.functional.pad`.

    Returns
    -------
    torch.Tensor
        The laplacian of an image with shape `(*, C, H, W)`.

    Examples
    --------

    >>> from imgtools.filters import laplacian
    >>>
    >>> img = torch.rand(3, 512, 512)
    >>> grad = laplacian(img)
    """
    if not diagonal:
        kernel = torch.tensor((
            (0, -1, 0),
            (-1, 4, -1),
            (0, -1, 0),
        ))
    else:
        kernel = torch.tensor((
            (-1, -1, -1),
            (-1, 8, -1),
            (-1, -1, -1),
        ))
    kernel = align_device_type(kernel, img)
    grad = math.filter2d(img, kernel, (1, 1, 1, 1), mode)
    if inflection_only:
        padded = torch.nn.functional.pad(grad, (1, 1, 1, 1))
        x_check = padded[..., 1:-1, :-2] * padded[..., 1:-1, 2:] < 0.0
        y_check = padded[..., :-2, 1:-1] * padded[..., 2:, 1:-1] < 0.0
        mask = x_check | y_check
        grad = torch.where(mask, grad, 0.0)
    return grad


# Compass operators
def robinson(
    img: torch.Tensor,
    ret_angle: bool = False,
    angle_unit: str = 'deg',
    mode: str = 'reflect',
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Edge detection by the Robinson compass operators.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    ret_angle : bool, default=False
        Returns the direction of gradient or not.
    angle_unit : {'rad', 'deg'}, default='deg'
        The representation of angle is in radian or in degree.
    mode : {'constant', 'reflect', 'replicate', 'circular'}, default='reflect'
        Padding mode. Same as the argument `mode` in
        `torch.nn.functional.pad`.

    Returns
    -------
    mag : torch.Tensor
        Image gradient's magnitude. The value is the maximum along all compass
        kernel.
    angle : torch.Tensor
        Image gradient's direction with shape `(*, C, H, W)`.
        `angle` is returned only if `ret_angle` is true.
    """
    kernel_y = torch.tensor((
        (-1, -2, -1),
        (0, 0, 0),
        (1, 2, 1),
    ))
    kernel_45 = torch.tensor((
        (-2, -1, 0),
        (-1, 0, 1),
        (0, 1, 2),
    ))
    kernel_y = align_device_type(kernel_y, img)
    kernel_45 = align_device_type(kernel_45, img)

    img = pad(img, (1, 1, 1, 1), mode)
    grad_y = math.filter2d(img, kernel_y, None)
    grad_x = math.filter2d(img, kernel_y.T, None)
    grad_45 = math.filter2d(img, kernel_45, None)
    grad_135 = math.filter2d(img, kernel_45.flip(0), None)

    mag = torch.stack((grad_y, grad_x, grad_45, grad_135))
    mag = mag.abs().amax(dim=0)
    if ret_angle:
        angle = torch.atan2(grad_y, grad_x)
        if angle_unit == 'deg':
            angle = math.rad_to_deg(angle)
        return mag, angle
    return mag


def kirsch(
    img: torch.Tensor,
    ret_angle: bool = False,
    angle_unit: str = 'deg',
    mode: str = 'reflect',
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Edge detection by the Kirsch compass operators.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    ret_angle : bool, default=False
        Returns the direction of gradient or not.
    angle_unit : {'rad', 'deg'}, default='deg'
        The representation of angle is in radian or in degree.
    mode : {'constant', 'reflect', 'replicate', 'circular'}, default='reflect'
        Padding mode. Same as the argument `mode` in
        `torch.nn.functional.pad`.

    Returns
    -------
    mag : torch.Tensor
        Image gradient's magnitude. The value is the maximum along all compass
        kernel.
    angle : torch.Tensor
        Image gradient's direction with shape `(*, C, H, W)`.
        `angle` is returned only if `ret_angle` is true.
    """
    kernel_y = torch.tensor((
        (-3, -3, -3),
        (-3, 0, -3),
        (5, 5, 5),
    ))
    kernel_45 = torch.tensor((
        (-3, -3, -3),
        (-3, 0, 5),
        (-3, 5, 5),
    ))
    kernel_y = align_device_type(kernel_y, img)
    kernel_45 = align_device_type(kernel_45, img)

    # flipped kernel
    kernel_y2 = kernel_y.flip(0)
    kernel_135 = kernel_y.flip(1)

    img = pad(img, (1, 1, 1, 1), mode)
    grad_south = math.filter2d(img, kernel_y, None)
    grad_north = math.filter2d(img, kernel_y2, None)
    grad_east = math.filter2d(img, kernel_y.T, None)
    grad_west = math.filter2d(img, kernel_y2.T, None)

    grad_se = math.filter2d(img, kernel_45, None)
    grad_sw = math.filter2d(img, kernel_135, None)
    grad_ne = math.filter2d(img, kernel_45.flip(0), None)
    grad_nw = math.filter2d(img, kernel_135.flip(0), None)

    mag = torch.stack((
        grad_south,
        grad_north,
        grad_east,
        grad_west,
        grad_se,
        grad_sw,
        grad_ne,
        grad_nw,
    ))
    mag = mag.abs().amax(dim=0)
    if ret_angle:
        angle = torch.atan2(grad_south, grad_east)
        if angle_unit == 'deg':
            angle = math.rad_to_deg(angle)
        return mag, angle
    return mag


# 1st order operators
def difference(
    img: torch.Tensor,
    magnitude: str | int | float = 2,
    ret_angle: bool = False,
    angle_unit: str = 'deg',
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """The forward difference of image along y- and x-axis.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    magnitude : {'stack', 'inf', '-inf'} | int | float, default=2
        Norm for computing gradient's magnitude.
    ret_angle : bool, default=False
        Returns the direction of gradient or not.
    angle_unit : {'rad', 'deg'}, default='deg'
        The representation of angle is in radian or in degree.

    Returns
    -------
    mag : torch.Tensor
        Image gradient's magnitude.\\
        The magnitude stacks (y-direction, x-direction) if `magnitude`
        is 'stack'.\\
        For details, check `torch_imagetools.filters.gradient_magnitude`.
    angle : torch.Tensor
        Image gradient's direction with shape `(*, C, H, W)`.
        `angle` is returned only if `ret_angle` is true.
    """
    dy = torch.diff(img, dim=-2, append=img[..., -1:, :])
    dx = torch.diff(img, dim=-1, append=img[..., -1:])

    mag = gradient_magnitude(dy, dx, magnitude=magnitude)
    if ret_angle:
        angle = torch.atan2(dy, dx)
        if angle_unit == 'deg':
            angle = math.rad_to_deg(angle)
        return mag, angle
    return mag


def prewitt(
    img: torch.Tensor,
    magnitude: str | int | float = 2,
    ret_angle: bool = False,
    angle_unit: str = 'deg',
    mode: str = 'reflect',
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Edge detection by the Prewitt operators.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    magnitude : {'stack', 'inf', '-inf'} | int | float, default=2
        Norm for computing gradient's magnitude.
    ret_angle : bool, default=False
        Returns the direction of gradient or not.
    angle_unit : {'rad', 'deg'}, default='deg'
        The representation of angle is in radian or in degree.
    mode : {'constant', 'reflect', 'replicate', 'circular'}, default='reflect'
        Padding mode. Same as the argument `mode` in
        `torch.nn.functional.pad`.

    Returns
    -------
    mag : torch.Tensor
        Image gradient's magnitude.\\
        The magnitude stacks (y-direction, x-direction) if `magnitude`
        is 'stack'.\\
        For details, check `torch_imagetools.filters.gradient_magnitude`.
    angle : torch.Tensor
        Image gradient's direction with shape `(*, C, H, W)`.
        `angle` is returned only if `ret_angle` is true.
    """
    kernel_y = torch.tensor((
        (-1, -1, -1),
        (0, 0, 0),
        (1, 1, 1),
    ))
    kernel_y = align_device_type(kernel_y, img)
    # Note: Filtering twice with 2 directional kernel is faster than
    # filtering by a kernel that stacked 2 kernels
    img = pad(img, (1, 1, 1, 1), mode)
    grad_y = math.filter2d(img, kernel_y, None)
    grad_x = math.filter2d(img, kernel_y.T, None)

    mag = gradient_magnitude(grad_y, grad_x, magnitude=magnitude)
    if ret_angle:
        angle = torch.atan2(grad_y, grad_x)
        if angle_unit == 'deg':
            angle = math.rad_to_deg(angle)
        return mag, angle
    return mag


def sobel(
    img: torch.Tensor,
    magnitude: str | int | float = 2,
    ret_angle: bool = False,
    angle_unit: str = 'deg',
    mode: str = 'reflect',
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Edge detection by the Sobel operators.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    magnitude : {'stack', 'inf', '-inf'} | int | float, default=2
        Stratge for computing gradient's magnitude.
    ret_angle : bool, default=False
        Returns the direction of gradient or not.
    angle_unit : {'rad', 'deg'}, default='deg'
        The representation of angle is in radian or in degree.
    mode : {'constant', 'reflect', 'replicate', 'circular'}, default='reflect'
        Padding mode. Same as the argument `mode` in
        `torch.nn.functional.pad`.

    Returns
    -------
    mag : torch.Tensor
        Image gradient's magnitude.\\
        The magnitude stacks (y-direction, x-direction) if `magnitude`
        is 'stack'.\\
        For details, check `torch_imagetools.filters.gradient_magnitude`.
    angle : torch.Tensor
        Image gradient's direction with shape `(*, C, H, W)`.
        `angle` is returned only if `ret_angle` is true.
    """
    kernel_y = torch.tensor((
        (-1, -2, -1),
        (0, 0, 0),
        (1, 2, 1),
    ))
    kernel_y = align_device_type(kernel_y, img)
    # Note: Filtering twice with 2 directional kernel is faster than
    # filtering by a kernel that stacked 2 kernels
    img = pad(img, (1, 1, 1, 1), mode)
    grad_y = math.filter2d(img, kernel_y, None)
    grad_x = math.filter2d(img, kernel_y.T, None)

    mag = gradient_magnitude(grad_y, grad_x, magnitude=magnitude)
    if ret_angle:
        angle = torch.atan2(grad_y, grad_x)
        if angle_unit == 'deg':
            angle = math.rad_to_deg(angle)
        return mag, angle
    return mag


def scharr(
    img: torch.Tensor,
    magnitude: str | int | float = 2,
    ret_angle: bool = False,
    angle_unit: str = 'deg',
    mode: str = 'reflect',
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Edge detection by the Scharr operators.

    Parameters
    ----------
    img : torch.Tensor
        An image with shape `(*, C, H, W)`.
    magnitude : {'stack', 'inf', '-inf'} | int | float, default=2
        Norm for computing gradient's magnitude.
    ret_angle : bool, default=False
        Returns the direction of gradient or not.
    angle_unit : {'rad', 'deg'}, default='deg'
        The representation of angle is in radian or in degree.
    mode : {'constant', 'reflect', 'replicate', 'circular'}, default='reflect'
        Padding mode. Same as the argument `mode` in
        `torch.nn.functional.pad`.

    Returns
    -------
    mag : torch.Tensor
        Image gradient's magnitude.\\
        The magnitude stacks (y-direction, x-direction) if `magnitude`
        is 'stack'.\\
        For details, check `torch_imagetools.filters.gradient_magnitude`.
    angle : torch.Tensor
        Image gradient's direction with shape `(*, C, H, W)`.
        `angle` is returned only if `ret_angle` is true.
    """
    kernel_y = torch.tensor((
        (-3, -10, -3),
        (0, 0, 0),
        (3, 10, 3),
    ))
    kernel_y = align_device_type(kernel_y, img)
    # Note: Filtering twice with 2 directional kernel is faster than
    # filtering by a kernel that stacked 2 kernels
    img = pad(img, (1, 1, 1, 1), mode)
    grad_y = math.filter2d(img, kernel_y, None)
    grad_x = math.filter2d(img, kernel_y.T, None)

    mag = gradient_magnitude(grad_y, grad_x, magnitude=magnitude)
    if ret_angle:
        angle = torch.atan2(grad_y, grad_x)
        if angle_unit == 'deg':
            angle = math.rad_to_deg(angle)
        return mag, angle
    return mag
