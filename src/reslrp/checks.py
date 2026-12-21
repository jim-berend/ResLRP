"""Checks for porting LRP to a new model: zero biases, test conservation, find where it breaks.

LRP conserves relevance only through bias-free operations: a bias (and any other additive
parameter, such as a learned position embedding) absorbs a share of the relevance. With every
additive term zeroed, a correctly patched conservative method (CP-LRP, CP-ResLRP) must deliver the
target logit to the input exactly, so any remaining gap is a missing or wrong rule.
"""

import fnmatch
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import torch
from einops import reduce
from torch import Tensor, nn

from reslrp.patcher import Forward, Inputs, PatchMap, Target, as_tuple, attribute, find_patch, patched_backward


def per_sample_sum(t: Tensor) -> Tensor:
    """Sum over every dimension but the batch: `(b, ...) -> (b,)`."""
    return reduce(t, "b ... -> b", "sum")


@contextmanager
def zero_biases(model: nn.Module, additive: Sequence[str] = ()) -> Iterator[nn.Module]:
    """Zero every bias parameter (and every parameter matching `additive`), restore on exit.

    Args:
        model: Modified in place for the duration of the block.
        additive: Extra additive parameters, as globs over `named_parameters()` names, e.g.
            `("pos_embed", "cls_token")`. Matched against the full name and its last component.
            A bias is any parameter whose last name component contains `bias` (`bias`, `q_bias`, ...).
    """

    def is_additive(name: str) -> bool:
        leaf = name.rsplit(".", 1)[-1]
        return "bias" in leaf or any(fnmatch.fnmatchcase(n, g) for g in additive for n in (name, leaf))

    params = {name: p for name, p in model.named_parameters() if is_additive(name)}
    saved = {name: p.detach().clone() for name, p in params.items()}
    with torch.no_grad():
        for p in params.values():
            p.zero_()
    try:
        yield model
    finally:
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(saved[name])


def check_conservation(
    model: nn.Module, x: Inputs, target: Target, patch_map: PatchMap, forward: Forward | None = None
) -> tuple[Tensor, Tensor]:
    """Total input relevance (summed over all inputs) next to the explained score, per sample.

    Equal (to float precision) iff relevance is conserved end to end. Run inside
    :func:`zero_biases` and with a conservative method, otherwise biases and non-conservative
    rules account for the gap.

    Returns:
        A tuple `(relevance_sum, score)`, both of shape `(b,)`.
    """
    relevance, score = attribute(model, x, target, patch_map, forward)
    return sum(per_sample_sum(r) for r in as_tuple(relevance)), score


def trace_relevance(
    model: nn.Module,
    x: Inputs,
    target: Target,
    patch_map: PatchMap,
    sites: Sequence[str],
    forward: Forward | None = None,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Relevance entering and leaving each site, to find the module where conservation breaks.

    A site is a module (qualified name or glob over `named_modules()`), called once per forward.
    Its relevance in / out is `sum(t * grad_t)` over its first floating-point tensor input / output.
    Inside :func:`zero_biases` and with a conservative method, every correctly patched site has
    `in == out`, so the first site with a gap (walking from the output back) contains the missing or
    wrong rule. Choose sites whose input reaches the output only through the site (e.g. transformer
    blocks), else `in` also counts relevance arriving by other paths.

    Returns:
        A dict mapping each site name to `(relevance_in, relevance_out)`, in forward order, each of shape `(b,)`.
    """
    modules = {n: m for n, m in model.named_modules() if any(fnmatch.fnmatchcase(n, s) for s in sites)}
    calls: dict[str, list[tuple[Tensor, Tensor]]] = {}

    def first_float(values) -> Tensor:
        return next(v for v in values if isinstance(v, Tensor) and v.is_floating_point())

    def record(name):
        def hook(module, args, kwargs, output):
            out = output if isinstance(output, Tensor) else first_float(output)
            calls.setdefault(name, []).append((first_float([*args, *kwargs.values()]), out))

        return hook

    def captured(_inputs) -> list[Tensor]:
        for name, seen in calls.items():
            if len(seen) > 1:
                raise ValueError(f"site {name!r} was called {len(seen)} times in one forward; pick sites called once")
        return [t for (pair,) in calls.values() for t in pair]

    handles = [m.register_forward_hook(record(n), with_kwargs=True) for n, m in modules.items()]
    try:
        _, tensors, grads = patched_backward(model, x, target, patch_map, wrt=captured, forward=forward)
    finally:
        for h in handles:
            h.remove()

    relevance = {
        id(t): torch.zeros(t.shape[0], device=t.device) if g is None else per_sample_sum(t * g).detach()
        for t, g in zip(tensors, grads)
    }
    return {name: (relevance[id(t_in)], relevance[id(t_out)]) for name, ((t_in, t_out),) in calls.items()}


class RuleSite(NamedTuple):
    """A module that needs an LRP rule; `kind` is `norm`, `act`, `attn` or `block`."""

    name: str
    kind: str
    covered: bool


#: Class-name fragments (lower case) that mark a module as needing an LRP rule, per kind.
RULE_KINDS = {
    "norm": ("layernorm", "rmsnorm"),
    "act": ("gelu", "silu", "swish", "mish", "tanh", "sigmoid"),
    "attn": ("attention",),
}


def is_block_stack(module: nn.Module) -> bool:
    """An `nn.ModuleList` / `nn.Sequential` of two or more modules of one class that have submodules."""
    if not isinstance(module, nn.ModuleList | nn.Sequential) or len(module) < 2:
        return False
    same_class = len({type(c) for c in module}) == 1
    composite = len(list(module[0].children())) > 0
    return same_class and composite


def find_rule_sites(model: nn.Module, patch_map: PatchMap) -> list[RuleSite]:
    """Modules that need an LRP rule, and whether `patch_map` covers them.

    A heuristic inventory by class name: norms (statistics must become constants), element-wise
    activations (identity rule), attention (AttnLRP / CP-LRP rule) and blocks, i.e. the entries of
    an `nn.ModuleList` / `nn.Sequential` of two or more identical composite modules, whose forwards
    hold the residual merges (ResLRP rule). It cannot see inline ops (`F.gelu`, `softmax`, `+`) —
    those are covered by patching the module whose forward contains them, which is why attention
    and blocks are listed.

    Returns:
        The rule sites in `named_modules()` order.
    """
    blocks = set()
    for name, module in model.named_modules():
        if is_block_stack(module):
            blocks.update(f"{name}.{child}" if name else child for child, _ in module.named_children())

    sites = []
    for name, module in model.named_modules():
        cls = type(module).__name__.lower()
        kind = (
            "block"
            if name in blocks
            else next((k for k, frags in RULE_KINDS.items() if any(f in cls for f in frags)), None)
        )
        if kind is not None:
            sites.append(RuleSite(name, kind, find_patch(patch_map, name, module) is not None))
    return sites
