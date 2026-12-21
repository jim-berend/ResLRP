"""LRP patch maps per model family: one file each, read top to bottom to see every rule site.

Every family's `patch_map(method, ..., input_rule)` turns a method name into the same choices, resolved here
once: the attention rule, the residual gamma (`gamma`, or `gamma_vision` / `gamma_text` for a VLM) and the input
rule. Each family file also names its `PIXEL_EMBEDDING` module and its `ADDITIVE` parameters.
"""

from typing import NamedTuple

#: method -> (cp, default gamma). cp: attention pattern constant (CP-LRP) instead of split (AttnLRP);
#: gamma: residual rule strength (0 = plain sum). `inputxgradient` installs no rules at all.
METHODS = {
    "attn_lrp": (False, 0.0),
    "cp_lrp": (True, 0.0),
    "reslrp": (False, 1.0),
    "cp_reslrp": (True, 1.0),
}
INPUT_RULES = ("zplus", "gradient")


class Recipe(NamedTuple):
    """What an LRP method changes: the attention rule, the residual gamma and the input rule."""

    cp: bool
    gamma: float
    zplus: bool


def resolve(method: str, gamma: float | None = None, input_rule: str = "zplus") -> Recipe | None:
    """The recipe for `method`, or None for `inputxgradient`; an explicit `gamma` overrides the default."""
    if input_rule not in INPUT_RULES:
        raise ValueError(f"unknown input_rule {input_rule!r}; expected one of {INPUT_RULES}")
    if method == "inputxgradient":
        return None
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected 'inputxgradient' or one of {list(METHODS)}")
    cp, default = METHODS[method]
    return Recipe(cp, default if gamma is None else gamma, input_rule == "zplus")
