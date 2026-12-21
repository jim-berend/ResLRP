"""Localization: the share of relevance mass inside the target-object mask.

This is quantus' `AttributionLocalisation` (Kohlbrenner et al., IJCNN 2020) without its weighting:
`sum(relevance inside mask) / sum(relevance)`, where negative relevance is either dropped (`relu`) or
counted as mass (`abs`). 1 means all relevance lies on the object.
"""

import torch
from einops import reduce
from torch import Tensor

SIGNS = ("relu", "abs")


def mass_ratio(relevance: Tensor, mask: Tensor, sign: str = "relu") -> Tensor:
    """Per-sample inside-mask share of relevance.

    Args:
        relevance: `(b, h, w)` relevance maps (sum input relevance over channels first).
        mask: `(b, h, w)` boolean target masks at the same resolution.
        sign: `relu` drops negative relevance, `abs` counts it as mass.

    Returns:
        The mass ratio, `(b,)`; NaN where the mask is empty or the map carries no mass.
    """
    if sign not in SIGNS:
        raise ValueError(f"sign must be one of {SIGNS}, got {sign!r}")
    mass = relevance.abs() if sign == "abs" else relevance.clamp(min=0)
    inside = reduce(mass * mask, "b h w -> b", "sum")
    total = reduce(mass, "b h w -> b", "sum")
    ratio = inside / total
    return torch.where((reduce(mask.float(), "b h w -> b", "sum") > 0) & (total > 0), ratio, torch.nan)
