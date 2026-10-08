"""Image denoising by partial differential equation (PDE)"""

__all__ = ['denoise_tv_bregman']

import torch

from imgtools import filters
from imgtools.utils import helpers


def denoise_tv_bregman(
    img: torch.Tensor,
    lbd: float = 10,
    gamma: float = 5,
    iteration: int = 3,
):
    """Denoising by ROF total variation equation [1] with split bregman
    method [2].

    The function performs algorithm 5 in [2].

    Parameters
    ----------
    img : torch.Tensor
        Image with shape `(*, C, H, W)`.
    lbd : float, default=10
        Strength of data fidelity. A higher value means the more data
        preservation.
    gamma : float, default=5
        The penalty parameter. A higher value means more blurrness.
    iteration : int, default=3
        The total number of iteration.

    Returns
    -------
    torch.Tensor
        Denoised image. Shape is the same as the input. The output did not
        be clipped.

    References
    ----------
    [1] Leonid I. Rudin, Stanley Osher, Emad Fatemi, "Nonlinear total variation based noise removal algorithms," Physica D: Nonlinear Phenomena, Vol. 60, Issues 1-4, 1992, Pages 259-268, ISSN 0167-2789, https://doi.org/10.1016/0167-2789(92)90242-F.
    [2] Pascal Getreuer, "Rudin-Osher-Fatemi Total Variation Denoising using Split Bregman," Image Processing On Line, 2 (2012), pp. 74-95. https://doi.org/10.5201/ipol.2012.g-tvd

    Examples
    --------
    >>> import numpy as np
    >>> from PIL import Image
    >>> from imgtools import restoration, utils
    >
    >>> img = np.asarray(Image.open(file))
    >>> imgt = utils.tensorize(img)
    >>> denoised = restoration.denoise_tv_bregman(imgt)
    """
    # Init
    dtype = helpers.__default_dtype(img)
    device = img.device
    fft_img = torch.fft.rfft2(img)  # type: torch.Tensor
    laplacian = filters.get_freq_laplacian(
        fft_img.shape[-2:], dtype=dtype, device=device
    )
    laplacian = lbd - gamma * laplacian
    d: tuple[torch.Tensor, torch.Tensor] = (0, 0)
    b: tuple[torch.Tensor, torch.Tensor] = (0, 0)
    #
    res = torch.zeros_like(img)
    u_dy = torch.diff(res, dim=-2, append=res[..., -1:, :])
    u_dx = torch.diff(res, dim=-1, append=res[..., -1:])
    for _ in range(iteration):
        # Subproblem d
        grad_u0 = (u_dy + b[0], u_dx + b[1])
        abs_grad_u0 = grad_u0[0].square().add_(grad_u0[1].square())
        abs_grad_u0 = abs_grad_u0.sqrt_()
        factor = abs_grad_u0.mul_(gamma).reciprocal_()
        factor = torch.sub(1, factor, out=factor).relu_()
        d = (grad_u0[0] * factor, grad_u0[1] * factor)
        # Subproblem u
        temp = (b[0] - d[0], b[1] - d[1])
        temp_dy = torch.diff(temp[0], dim=-2, append=temp[0][..., -1:, :])
        temp_dx = torch.diff(temp[1], dim=-1, append=temp[1][..., -1:])
        div = temp_dy + temp_dx
        ## Solve in Fourier domain.
        fft_div = torch.fft.rfft2(div)  # type: torch.Tensor
        nume = torch.sub(fft_img * lbd, fft_div, alpha=gamma, out=fft_div)
        fft_res = nume.div_(laplacian)
        res = torch.fft.irfft2(fft_res, s=img.shape[-2:], out=div)  # type: torch.Tensor
        # Subproblem b
        u_dy = torch.diff(res, dim=-2, append=res[..., -1:, :])
        u_dx = torch.diff(res, dim=-1, append=res[..., -1:])
        b = (u_dy - temp[0], u_dx - temp[1])
    return res
