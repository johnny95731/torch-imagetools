__all__ = [
    'matrix_transform',
    'calc_padding',
    'filter2d',
    'deg_to_rad',
    'rad_to_deg',
    'shrink_hard',
    'shrink_soft',
]

from typing import Literal

import torch

def matrix_transform(
    img: torch.Tensor,
    matrix: torch.Tensor,
) -> torch.Tensor: ...

#
def _check_ksize(
    ksize: int | tuple[int, int],
    positive: bool = True,
    odd: bool = False,
) -> tuple[int, int]: ...
def calc_padding(ksize: tuple[int, int]) -> tuple[int, int, int, int]: ...
def filter2d(
    img: torch.Tensor,
    kernel: torch.Tensor,
    padding: int | list[int] | Literal['same'] | None = 'same',
    mode: Literal['constant', 'reflect', 'replicate', 'circular'] = 'reflect',
) -> torch.Tensor: ...

#
def deg_to_rad(deg: torch.Tensor): ...
def rad_to_deg(deg: torch.Tensor): ...

#
ShrinkType = Literal['hard', 'soft', 'sqrt']

def shrink_hard(
    img: torch.Tensor, thresh: float | torch.Tensor
) -> torch.Tensor: ...
def shrink_soft(
    img: torch.Tensor, thresh: float | torch.Tensor
) -> torch.Tensor: ...
def shrink_neigh(
    img: torch.Tensor,
    thresh: float | torch.Tensor,
    k: int = 3,
) -> torch.Tensor: ...
