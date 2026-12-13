__all__ = [
    'pca',
]


import torch

from imgtools.utils.helpers import check_valid_image_ndim


def pca(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Image PCA.

    Parameters
    ----------
    img : torch.Tensor
        Image with shape `(*, C, H, W)`

    Returns
    -------
    eign_vals : torch.Tensor
        Eigenvalues in ascending order.
    eign_vecs : torch.Tensor
        Corresponding eigenvectors. The eigen vectors are row vector.
        Uses `eign_vecs[..., index]` to get a single vector.
    """
    check_valid_image_ndim(img)
    flatted = img.flatten(-2)
    # Covariance
    mean = flatted.mean(dim=-1, keepdim=True)
    cov = (flatted @ flatted.movedim(-1, -2)) / (flatted.size(-1) - 1)
    cov -= mean * mean.movedim(-1, -2)

    eign_vals, eign_vecs = torch.linalg.eigh(cov)  # noqa: N806
    torch.split(eign_vecs, 1, dim=-1)
    return eign_vals, eign_vecs
