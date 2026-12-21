"""LRP patch maps for timm's `VisionTransformer` (ViT, DeiT, AugReg, CLIP, timm-hosted DINOv2, ...).

Rule sites, top to bottom:
- `patch_embed.proj` (Conv2d): input rule, z+ or plain gradient x input.
- `Block`: the two residual merges, `x + attn(...)` and `x + mlp(...)` — ResLRP's gamma rule.
- `Attention`: softmax attention — AttnLRP (uniform split) or CP-LRP (constant pattern).
- `LayerNorm`: statistics as constants. `GELU`: identity rule.
Linear layers, LayerScale and token / average pooling need no rule: Gradient x Input on them already is
LRP-epsilon. Not covered: attention-pool heads (`global_pool="map"`, as in SigLIP) and gated attention.
Use in eval mode: the patched attention omits attention dropout.
"""

from collections.abc import Callable

import torch.nn.functional as F
from einops import rearrange
from timm.layers import LayerNorm
from timm.models.vision_transformer import Attention, Block
from torch import Tensor, nn

from reslrp.models import resolve
from reslrp.patcher import PatchMap
from reslrp.rules import (
    attention_qkv_rule,
    layer_norm_forward,
    non_linear_forward,
    residual_gamma,
    zplus_conv_forward,
)

PIXEL_EMBEDDING = "patch_embed.proj"  # module that receives the pixels (input rule)

#: Additive parameters besides biases, for `zero_biases(model, additive=ADDITIVE)`.
ADDITIVE = ("pos_embed", "cls_token", "reg_token")


def attention_forward(cp: bool) -> Callable[..., Tensor]:
    """Self-attention forward with the CP-LRP (`cp=True`) or AttnLRP rule."""

    def forward(self: Attention, x: Tensor, attn_mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        if getattr(self, "gate", None) is not None:
            raise NotImplementedError("gated timm attention has no LRP rule here")
        q, k, v = rearrange(self.qkv(x), "b n (three h d) -> three b h n d", three=3, h=self.num_heads)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = attention_qkv_rule(q, k, v, cp)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        x = self.norm(rearrange(x, "b h n d -> b n (h d)"))
        return self.proj_drop(self.proj(x))

    return forward


def block_forward(gamma: float) -> Callable[..., Tensor]:
    """Block forward with the ResLRP gamma rule on both residual merges (`gamma=0`: plain sums)."""

    def forward(self: Block, x: Tensor, attn_mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        branch = self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        x = residual_gamma(x, branch, gamma)
        return residual_gamma(x, self.drop_path2(self.ls2(self.mlp(self.norm2(x)))), gamma)

    return forward


def patch_map(method: str = "reslrp", gamma: float | None = None, input_rule: str = "zplus") -> PatchMap:
    """Patch map for `Patcher` / `attribute`.

    Args:
        method: `reslrp`, `cp_reslrp`, `attn_lrp`, `cp_lrp`, or `inputxgradient` (no rules).
        gamma: Residual gamma; defaults to the method's (1 for the ResLRP variants, 0 otherwise).
        input_rule: `zplus` or `gradient` at the patch embedding.
    """
    recipe = resolve(method, gamma, input_rule)
    if recipe is None:
        return {}
    return {
        LayerNorm: layer_norm_forward,
        nn.LayerNorm: layer_norm_forward,
        nn.GELU: non_linear_forward,
        Attention: attention_forward(recipe.cp),
        Block: block_forward(recipe.gamma),
        **({PIXEL_EMBEDDING: zplus_conv_forward} if recipe.zplus else {}),
    }
