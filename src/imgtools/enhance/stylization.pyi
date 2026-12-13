from typing import Literal

import torch

from imgtools.color._ciexyz import StandardIlluminants
from imgtools.color._lms import CATMethod
from imgtools.color._rgb import RGBSpec

def transfer_reinhard(
    src: torch.Tensor,
    tar: torch.Tensor,
    rgb_spec: str | RGBSpec,
    white: str | StandardIlluminants,
    obs: Literal[2, '2', 10, '10'] | str | int = 10,
    adap_method: CATMethod = 'bradford',
) -> torch.Tensor: ...
