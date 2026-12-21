"""SRG (symmetric relevance gain): faithfulness by occluding the input most- vs least-relevant first.

The image is split into a `grid x grid` grid of cells, ranked by their mean relevance. In `steps` steps
the cells are replaced by `fill`, once most-relevant first (MoRF) and once least-relevant first (LeRF),
tracking the target's logit and softmax probability. A faithful attribution makes the MoRF curve fall
fast and the LeRF curve stay high:

    SRG = (AUC_LeRF - AUC_MoRF) / (steps + 1)

References: Samek et al., IEEE TNNLS 2017; Blücher et al., arXiv:2401.06654 (2024).
"""

import torch
from einops import rearrange, reduce, repeat
from torch import Tensor, nn


def occlusion_masks(score: Tensor, steps: int) -> Tensor:
    """`(b, units)` relevance -> `(2, steps + 1, b, units)` bool, True = occluded: MoRF steps, then LeRF steps.

    After step k, MoRF has occluded the `k * units // steps` most relevant units (rounding down) and LeRF the
    `units - (steps - k) * units // steps` least relevant ones (rounding up), so both run from 0 to all units.
    """
    units = score.shape[-1]
    rank = score.argsort(-1).argsort(-1)  # 0 = least relevant unit
    k = torch.arange(steps + 1, device=score.device)
    morf, lerf = k * units // steps, units - (steps - k) * units // steps
    return torch.stack([rank >= (units - morf)[:, None, None], rank < lerf[:, None, None]])


def gain(curve_morf: Tensor, curve_lerf: Tensor) -> Tensor:
    """`(AUC_LeRF - AUC_MoRF) / (steps + 1)` over curves of shape `(steps + 1, ...)`."""
    return (torch.trapezoid(curve_lerf, dim=0) - torch.trapezoid(curve_morf, dim=0)) / curve_morf.shape[0]


@torch.no_grad()
def srg(
    model: nn.Module,
    x: Tensor,
    relevance: Tensor,
    target: Tensor,
    grid: int = 14,
    steps: int = 20,
    fill: float = 0.0,
    batch_size: int | None = None,
) -> dict[str, Tensor]:
    """SRG of `relevance` for `model` on images `x`.

    Args:
        model: The unpatched classifier, `(b, c, h, w) -> (b, classes)`.
        x: `(b, c, h, w)` preprocessed images; `h`, `w` divisible by `grid`.
        relevance: `(b, c, h, w)` input relevance of `x`.
        target: `(b,)` class indices whose logit is tracked.
        grid: Occlusion grid side.
        steps: Number of occlusion steps.
        fill: Value written into occluded cells (0 = the normalization mean for standardized inputs).
        batch_size: Chunk size for the occluded forward passes.

    Returns:
        `srg_logit`, `srg_prob` of shape `(b,)`, and the curves `logit_morf`, `logit_lerf`, `prob_morf`,
            `prob_lerf` of shape `(steps + 1, b)`.
    """
    b, _, h, w = x.shape
    score = reduce(relevance, "b c (gh ph) (gw pw) -> b (gh gw)", "mean", gh=grid, gw=grid)
    masks = occlusion_masks(score, steps)

    curves = {key: x.new_empty(steps + 1, b) for key in ("logit_morf", "logit_lerf", "prob_morf", "prob_lerf")}
    rows, targets = torch.arange(2 * b, device=x.device), target.repeat(2)
    both, fill_value = torch.cat([x, x]), torch.as_tensor(fill, dtype=x.dtype, device=x.device)
    for k in range(steps + 1):
        occluded = rearrange(masks[:, k], "two b cells -> (two b) cells")  # MoRF rows, then LeRF rows
        pixels = repeat(occluded, "b (gh gw) -> b 1 (gh ph) (gw pw)", gh=grid, ph=h // grid, pw=w // grid)
        xs = torch.where(pixels, fill_value, both)
        out = torch.cat([model(chunk) for chunk in ([xs] if batch_size is None else xs.split(batch_size))])
        logit, prob = out[rows, targets], out.softmax(-1)[rows, targets]
        curves["logit_morf"][k], curves["logit_lerf"][k] = logit[:b], logit[b:]
        curves["prob_morf"][k], curves["prob_lerf"][k] = prob[:b], prob[b:]

    return {
        "srg_logit": gain(curves["logit_morf"], curves["logit_lerf"]),
        "srg_prob": gain(curves["prob_morf"], curves["prob_lerf"]),
        **curves,
    }
