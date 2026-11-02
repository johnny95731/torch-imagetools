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

from typing import Literal, overload

import torch

from ..color._ciexyz import StandardIlluminants
from ..color._lms import CATMethod
from ..color._rgb import RGBSpec

def get_von_kries_transform_matrix(
    xyz_white: torch.Tensor,
    xyz_target_white: torch.Tensor,
    method: str | CATMethod = 'bradford',
) -> torch.Tensor: ...

#
@overload
def von_kries_transform(
    xyz: torch.Tensor,
    xyz_white: torch.Tensor,
    xyz_target_white: torch.Tensor,
    method: str | CATMethod | torch.Tensor = 'bradford',
    ret_matrix: Literal[False] = False,
) -> torch.Tensor: ...
@overload
def von_kries_transform(
    xyz: torch.Tensor,
    xyz_white: torch.Tensor,
    xyz_target_white: torch.Tensor,
    method: str | CATMethod | torch.Tensor = 'bradford',
    ret_matrix: Literal[True] = True,
) -> tuple[torch.Tensor, torch.Tensor]: ...

#

def balance_in_rgb(
    rgb: torch.Tensor,
    illum: torch.Tensor,
    ch_gain: Literal['green', 'bri', 'mean'] = 'green',
) -> torch.Tensor: ...
def balance_in_lms(
    rgb: torch.Tensor,
    illum: torch.Tensor,
    rgb_spec: RGBSpec = 'srgb',
    white: StandardIlluminants = 'D65',
    obs: Literal[2, '2', 10, '10'] | str | int = 10,
    lms_trans: CATMethod = 'bradford',
) -> torch.Tensor: ...
def simplest_color_balance(
    img: torch.Tensor,
    dark_percent: float = 0.1,
    light_percent: float = 0.1,
    bins: int = 256,
) -> torch.Tensor: ...

#
def general_gray_world(
    rgb: torch.Tensor,
    p: float = 1.0,
    sigma: float = 0.0,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor: ...

#
def gray_edge(
    rgb: torch.Tensor,
    edge: torch.Tensor | None = None,
    p: float = 6.0,
    sigma: float = 5.0,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor: ...

#
def white_patch_balance(
    rgb: torch.Tensor,
    q: int | float | torch.Tensor = 1.0,
    sigma: float = 0.0,
    bins: int = 256,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor: ...

#
def _estimate_illuminant_pca(
    img: torch.Tensor,
    n_selected: int | float = 3.5,
) -> torch.Tensor: ...
def cheng_pca_balance(
    rgb: torch.Tensor,
    n_selected: float = 3.5,
    est_only: bool = False,
    is_linear: bool = False,
) -> torch.Tensor: ...
