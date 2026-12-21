"""ResLRP for LXT: the reslrp patch maps in the format of LXT's efficient-mode `monkey_patch`.

    from lxt.efficient import monkey_patch
    from torchvision.models import vision_transformer
    import reslrp.lxt

    monkey_patch(vision_transformer, reslrp.lxt.torchvision_vit("reslrp"))
    # every torchvision ViT in this process now explains with ResLRP: x * x.grad after one backward

Same rules as :class:`reslrp.Patcher`, different mechanics. LXT patches *classes*, for the whole process
and without undo: every instance of a patched class is affected (`nn.LayerNorm`, `nn.GELU`, and
`nn.Conv2d` for the z+ input rule included). One method per process: these patches refuse a class that
is already patched with a different rule, by LXT, reslrp or your own map (re-patching would mix rule
sets, and stacking on LXT's own maps recurses), so switching method or gamma needs a fresh process; maps
of different model families can be combined. Use `Patcher` to compare rules interactively; use this for
a fixed setup.

Needs the `lxt` extra.
"""

from collections.abc import Callable
from functools import partial

from torch import nn

from reslrp.models import tv_vit
from reslrp.patcher import PatchMap

try:
    from lxt.efficient.patches import patch_method
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("reslrp.lxt needs LXT: pip install 'reslrp[lxt]'") from e

LxtMap = dict[type, Callable[[type], bool]]  # LXT's monkey_patch format: class -> patch function


def patch_once(fn: Callable, target: type) -> bool:
    """`patch_method(fn, target, keep_original=True)`, refusing a class whose forward is already patched.

    A class counts as patched if it holds an `original_forward` (left by every `patch_method(...,
    keep_original=True)`, so also by your own patch maps and functions applied through :func:`to_lxt`), or
    if its forward comes from LXT or reslrp (LXT patches that kept no original). Re-applying the identical
    rule function is a no-op, so maps of two families that share a class patch (e.g. `nn.GELU` in
    torchvision's ViT and in Qwen2.5-VL's merger) can both be applied.
    """
    if target.__dict__.get("forward") is fn:
        return True
    owner = getattr(target.forward, "__module__", "") or ""
    if "original_forward" in target.__dict__ or owner.split(".")[0] in ("lxt", "reslrp"):
        raise RuntimeError(
            f"{target.__name__}.forward is already patched (by {owner}); "
            "LXT patches cannot be undone or stacked, apply one map in a fresh process"
        )
    return patch_method(fn, target, keep_original=True)


def to_lxt(patch_map: PatchMap, name_classes: dict[str, type] | None = None) -> LxtMap:
    """Translate a reslrp patch map to LXT's `{class: patch_fn}` format.

    LXT patches classes, so name keys (single modules in `Patcher`) must be mapped to the class whose
    instances they name via `name_classes`; LXT will then patch every instance of that class. Originals
    are kept as `original_forward`, which `non_linear_forward` calls.
    """
    name_classes = name_classes or {}
    lxt_map = {}
    for key, fn in patch_map.items():
        if isinstance(key, str):
            if key not in name_classes:
                raise ValueError(f"name key {key!r} needs a class in name_classes: LXT patches classes only")
            key = name_classes[key]
        lxt_map[key] = partial(patch_once, fn)
    return lxt_map


def torchvision_vit(method: str = "reslrp", gamma: float | None = None, input_rule: str = "zplus") -> LxtMap:
    """LXT patch map for torchvision's `VisionTransformer`, see :func:`reslrp.models.tv_vit.patch_map`.

    A superset of LXT's built-in map for this family (CP-LRP only), adding AttnLRP, ResLRP, CP-ResLRP and
    the z+ input rule; it replaces that map, apply one or the other. The z+ rule patches `nn.Conv2d`, which in
    a torchvision ViT is only `conv_proj`.
    """
    return to_lxt(tv_vit.patch_map(method, gamma, input_rule), {tv_vit.PIXEL_EMBEDDING: nn.Conv2d})


def qwen2_5_vl(
    method: str = "reslrp",
    gamma_vision: float | None = None,
    gamma_text: float = 0.0,
    input_rule: str = "zplus",
) -> LxtMap:
    """LXT patch map for Qwen2.5-VL (both towers), see :func:`reslrp.models.qwen2_5_vl.patch_map`.

    New to LXT, which has no Qwen2.5-VL map. Apply it to `transformers.models.qwen2_5_vl.modeling_qwen2_5_vl`.
    The z+ rule patches `nn.Conv3d`, which in Qwen2.5-VL is only the patch embedding.
    """
    from reslrp.models import qwen2_5_vl as qwen

    return to_lxt(qwen.patch_map(method, gamma_vision, gamma_text, input_rule), {qwen.PIXEL_EMBEDDING: nn.Conv3d})
